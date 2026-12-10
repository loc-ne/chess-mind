"""
Đo ĐỘ ĐA DẠNG của Golden Dataset v4 và kết luận có cần cải tiến + cào lại hay không.

Cách dùng (Colab):
    pip install -q duckdb chess pyarrow
    python check_diversity_v4.py /content/shards_gold_v4 [--neighbor-sample 200000] [--threads 4]

Đo trên TOÀN BỘ Train ∪ Val bằng DuckDB (nhanh, ngoài RAM), riêng phép đo hàng xóm dùng python-chess trên mẫu.

Chỉ số:
  A. Cụm ván (quan trọng nhất): tỷ lệ thế gốc mà thế sau 1 hoặc 2 nửa nước theo PV1 CŨNG là một thế gốc
     trong dataset (= nhiều thế liên tiếp của cùng một ván phân tích). Cao => dữ liệu dồn cụm, ít thông tin mới/mẫu.
  B. Cấu trúc tốt: số cấu trúc khác nhau, entropy, số hiệu dụng 2^H, thị phần top-100 / top-1000, cấu trúc lớn nhất.
  C. Tổ hợp quân (material signature): số loại, entropy; riêng cờ tàn ≤ 7 quân: số loại tàn cuộc.
  D. Vị trí 2 vua: độ phủ cặp (K, k) trên ~3,612 cặp hợp lệ.
  E. Độ bão hòa: tỷ lệ cấu trúc tốt "mới" ở nửa sau dataset so với nửa đầu (theo thứ tự shard).
  F. Cân bằng lượt đi Trắng/Đen.
Thoát mã 0 = ĐẠT, 2 = NÊN CẢI TIẾN (kèm khuyến nghị cụ thể).
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import random
import sys

import duckdb

try:
    import chess
except ImportError:  # pragma: no cover
    chess = None

# Ngưỡng (hiệu chỉnh trên dữ liệu thật lichess_db_eval, xem dataset_master_v4 §6.1)
TH = {
    "neighbor_rate_max": 0.10,      # A: > 10% thế gốc có hàng xóm (1 nửa nước bất kỳ / 2 nửa nước PV) trong dataset
    "top1000_pawn_share_max": 0.30, # B: 1000 cấu trúc tốt phổ biến nhất chiếm > 30%
    "max_pawn_share_max": 0.02,     # B: 1 cấu trúc tốt chiếm > 2%
    "king_pair_cov_min": 0.85,      # D: phủ < 85% cặp vua hợp lệ
    "stm_balance_tol": 0.05,        # F: lệch Trắng/Đen > 5 điểm %
}

EXPAND = "replace(replace(replace(replace(replace(replace(replace(replace(split_part(fen,' ',1),'8','........'),'7','.......'),'6','......'),'5','.....'),'4','....'),'3','...'),'2','..'),'1','.')"


def entropy_stats(con: duckdb.DuckDBPyConnection, col: str, where: str = "TRUE"):
    r = con.execute(f"""
        WITH c AS (SELECT {col} AS k, COUNT(*) AS n FROM d WHERE {where} GROUP BY 1),
             t AS (SELECT SUM(n) AS tot FROM c)
        SELECT COUNT(*), MAX(tot),
               -SUM(n / tot * log2(n / tot)),
               MAX(n) / MAX(tot)
        FROM c, t
    """).fetchone()
    uniq, tot, h, top1 = r
    tops = {}
    for k in (100, 1000):
        tops[k] = con.execute(f"""
            SELECT SUM(n) / (SELECT COUNT(*) FROM d WHERE {where}) FROM
            (SELECT COUNT(*) AS n FROM d WHERE {where} GROUP BY {col} ORDER BY n DESC LIMIT {k})
        """).fetchone()[0]
    return {"unique": uniq, "total": tot, "entropy": h, "eff": 2 ** h, "top1": top1, "top100": tops[100], "top1000": tops[1000]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir")
    ap.add_argument("--neighbor-sample", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--memory", default="8GB")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.shard_dir, "train_*.parquet"))) + \
        sorted(glob.glob(os.path.join(args.shard_dir, "val_*.parquet")))
    if not files:
        print("Không thấy shard"); return 1
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}; PRAGMA memory_limit='{args.memory}';")
    flist = "[" + ",".join(f"'{f}'" for f in files) + "]"
    print(">> Nạp dữ liệu vào DuckDB...")
    con.execute(f"""
        CREATE TABLE d AS
        SELECT fen, phase, piece_count, pv_moves, filename,
               split_part(fen,' ',2) AS stm,
               regexp_replace({EXPAND}, '[^pP/]', '.', 'g') AS pawn_key,
               array_to_string(list_sort(string_split(regexp_replace(split_part(fen,' ',1), '[^A-Za-z]', '', 'g'), '')), '') AS mat_key,
               strpos(replace({EXPAND}, '/', ''), 'K') * 100 + strpos(replace({EXPAND}, '/', ''), 'k') AS king_key
        FROM read_parquet({flist}, filename=true)
    """)
    N = con.execute("SELECT COUNT(*) FROM d").fetchone()[0]
    print(f">> {N:,} thế cờ, {len(files)} shard\n")

    verdict_bad: list[str] = []
    advice: list[str] = []

    # ---------- A. Cụm ván ----------
    print("=" * 72); print("A. CỤM VÁN (thế con 1 nửa nước qua mọi nước hợp lệ, hoặc 2 nửa nước theo PV1, cũng nằm trong dataset)"); print("=" * 72)
    neighbor_rate = None
    if chess is None:
        print("  Bỏ qua: chưa cài python-chess")
    else:
        rows = con.execute(f"SELECT fen, pv_moves FROM d USING SAMPLE {min(args.neighbor_sample, N)} ROWS (reservoir, 7)").fetchall()
        kids = []
        for i, (fen, moves) in enumerate(rows):
            b = chess.Board(fen)
            mv = moves.split()
            for m in b.legal_moves:  # ply 0 = hàng xóm qua BẤT KỲ nước hợp lệ nào (phép đo độc lập với builder)
                b.push(m); kids.append((i, 0, b.epd())); b.pop()
            for ply in range(min(2, len(mv))):
                b.push(chess.Move.from_uci(mv[ply]))
                kids.append((i, ply + 1, b.epd()))
        import pyarrow as pa
        kids_arrow = pa.table({"i": [k[0] for k in kids], "ply": [k[1] for k in kids], "epd": [k[2] for k in kids]})
        con.register("kids_arrow", kids_arrow)
        con.execute("CREATE TABLE kids AS SELECT * FROM kids_arrow")
        r = con.execute("""
            WITH hit AS (SELECT DISTINCT k.i, k.ply FROM kids k JOIN d ON d.fen = k.epd)
            SELECT COUNT(DISTINCT i), COUNT(DISTINCT CASE WHEN ply=0 THEN i END),
                   COUNT(DISTINCT CASE WHEN ply=1 THEN i END), COUNT(DISTINCT CASE WHEN ply=2 THEN i END) FROM hit
        """).fetchone()
        S = len(rows)
        neighbor_rate = r[0] / S
        print(f"  Mẫu {S:,} thế gốc | có hàng xóm: {neighbor_rate:.2%}")
        print(f"    qua bất kỳ nước hợp lệ (1 nửa nước): {r[1] / S:.2%} | theo PV1: 1 nửa nước {r[2] / S:.2%}, 2 nửa nước {r[3] / S:.2%}")
        print("  Diễn giải: ≈ tỷ lệ mẫu là 'thế kế tiếp' của một mẫu khác trong cùng ván phân tích.")
        # Dataset càng dày thì càng nhiều hàng xóm "tình cờ" (không cùng ván): ngưỡng 10% hiệu chỉnh ở ~150K mẫu,
        # nới lên 15% từ 10M mẫu (đo thật ở 20M golden-2: 10.1%, trong khi builder không chống chuỗi cho 32.5% ở 150K).
        nb_max = TH["neighbor_rate_max"] if N < 10_000_000 else 0.15
        if neighbor_rate > nb_max:
            verdict_bad.append(f"Cụm ván {neighbor_rate:.1%} > {nb_max:.0%}")
            advice.append("Bật diversity=1 trong builder (chống chuỗi ván) rồi cào lại.")

    # ---------- B. Cấu trúc tốt ----------
    print("\n" + "=" * 72); print("B. CẤU TRÚC TỐT"); print("=" * 72)
    pk = entropy_stats(con, "pawn_key")
    print(f"  Số cấu trúc khác nhau : {pk['unique']:,} ({pk['unique'] / N:.1%} số mẫu)")
    print(f"  Entropy               : {pk['entropy']:.2f} bit  (số hiệu dụng 2^H = {pk['eff']:,.0f})")
    print(f"  Top-1 / top-100 / top-1000 thị phần: {pk['top1']:.2%} / {pk['top100']:.2%} / {pk['top1000']:.2%}")
    for ph, name in enumerate(["Opening", "Middlegame", "Endgame"]):
        s = entropy_stats(con, "pawn_key", f"phase={ph}")
        print(f"    {name:<10}: {s['unique']:,} cấu trúc / {s['total']:,} mẫu | top-1000 {s['top1000']:.1%} | top-1 {s['top1']:.2%}")
    top = con.execute("SELECT pawn_key, COUNT(*) n FROM d GROUP BY 1 ORDER BY n DESC LIMIT 3").fetchall()
    for k, n in top:
        print(f"    phổ biến: {k}  ({n:,} = {n / N:.2%})")
    if pk["top1000"] > TH["top1000_pawn_share_max"]:
        verdict_bad.append(f"Top-1000 cấu trúc tốt chiếm {pk['top1000']:.1%} > {TH['top1000_pawn_share_max']:.0%}")
        advice.append("Thêm hạn mức theo cấu trúc tốt (cap mỗi pawn_key) vào builder rồi cào lại toàn file.")
    if pk["top1"] > TH["max_pawn_share_max"]:
        verdict_bad.append(f"1 cấu trúc tốt chiếm {pk['top1']:.2%} > {TH['max_pawn_share_max']:.0%}")
        if not any("cấu trúc tốt" in a for a in advice):
            advice.append("Thêm hạn mức theo cấu trúc tốt (cap mỗi pawn_key) vào builder rồi cào lại.")

    # ---------- C. Tổ hợp quân ----------
    print("\n" + "=" * 72); print("C. TỔ HỢP QUÂN"); print("=" * 72)
    mk = entropy_stats(con, "mat_key")
    eg = entropy_stats(con, "mat_key", "piece_count <= 7")
    print(f"  Toàn bộ   : {mk['unique']:,} loại | entropy {mk['entropy']:.2f} bit | top-1 {mk['top1']:.2%}")
    print(f"  Tàn ≤7 quân: {eg['unique']:,} loại tàn cuộc / {eg['total']:,} mẫu | entropy {eg['entropy']:.2f} bit | top-1 {eg['top1']:.2%}")
    for k, n in con.execute("SELECT mat_key, COUNT(*) n FROM d WHERE piece_count<=7 GROUP BY 1 ORDER BY n DESC LIMIT 5").fetchall():
        print(f"    tàn cuộc phổ biến: {k:<12} {n:,}")

    # ---------- D. Vị trí vua ----------
    print("\n" + "=" * 72); print("D. VỊ TRÍ 2 VUA"); print("=" * 72)
    kp = con.execute("SELECT COUNT(DISTINCT king_key) FROM d").fetchone()[0]
    cov = kp / 3612
    print(f"  Cặp (K, k) khác nhau: {kp:,} / ~3,612 hợp lệ = {cov:.1%}")
    if N >= 1_000_000 and cov < TH["king_pair_cov_min"]:
        verdict_bad.append(f"Phủ cặp vua {cov:.1%} < {TH['king_pair_cov_min']:.0%}")

    # ---------- E. Bão hòa ----------
    print("\n" + "=" * 72); print("E. ĐỘ BÃO HÒA (cấu trúc tốt mới ở nửa sau so với nửa đầu)"); print("=" * 72)
    tr = [f for f in files if os.path.basename(f).startswith("train_")]
    if len(tr) >= 2:
        half = set(tr[: len(tr) // 2])
        con.execute("CREATE TABLE h AS SELECT pawn_key, filename IN (SELECT unnest(?)) AS first FROM d WHERE filename LIKE '%train_%'", [list(half)])
        r = con.execute("""
            WITH a AS (SELECT DISTINCT pawn_key FROM h WHERE first),
                 b AS (SELECT pawn_key FROM h WHERE NOT first)
            SELECT AVG(CASE WHEN pawn_key IN (SELECT pawn_key FROM a) THEN 0 ELSE 1 END) FROM b
        """).fetchone()[0]
        print(f"  {r:.1%} mẫu nửa sau có cấu trúc tốt chưa từng xuất hiện ở nửa đầu")
        print("  (càng cao càng tốt: dữ liệu vẫn mang thông tin mới; < 20% => gần bão hòa)")

    # ---------- F. Lượt đi ----------
    w = con.execute("SELECT AVG(CASE WHEN stm='w' THEN 1.0 ELSE 0 END) FROM d").fetchone()[0]
    print("\n" + "=" * 72); print("F. LƯỢT ĐI"); print("=" * 72)
    print(f"  Trắng {w:.1%} / Đen {1 - w:.1%}")
    if abs(w - 0.5) > TH["stm_balance_tol"]:
        verdict_bad.append(f"Lệch lượt đi Trắng {w:.1%}")

    # ---------- Kết luận ----------
    print("\n" + "=" * 72)
    if verdict_bad:
        print("KẾT LUẬN: NÊN CẢI TIẾN")
        for v in verdict_bad:
            print("  -", v)
        print("KHUYẾN NGHỊ:")
        for a in dict.fromkeys(advice):
            print("  *", a)
        return 2
    print("KẾT LUẬN: ĐẠT — độ đa dạng tốt, không cần cào lại.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
