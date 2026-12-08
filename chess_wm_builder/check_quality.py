# Nếu Kaggle chưa có sẵn 2 thư viện này thì bỏ dấu # dòng dưới:
# !pip install -q python-chess duckdb

import chess
import duckdb
import numpy as np
import pandas as pd
from collections import Counter

PARQUET_PATH = "/kaggle/working/chess_wm_10m.parquet"  # <-- Đổi nếu bạn lưu tên khác
SAMPLE_VALIDATE = 5000  # Số mẫu đem mô phỏng thực tế bằng python-chess

con = duckdb.connect()
warnings = []
failures = []

print("=" * 72)
print("1. KIỂM ĐỊNH CẤU TRÚC, NULL & GIỚI HẠN GIÁ TRỊ (TOÀN BỘ FILE)")
print("=" * 72)

summary = con.sql(f"""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT fen) AS unique_fens,
        SUM(CASE WHEN fen IS NULL OR moves_uci IS NULL OR eval_cp IS NULL THEN 1 ELSE 0 END) AS null_rows,
        MIN(depth) AS min_depth,
        ROUND(AVG(depth), 1) AS avg_depth,
        MAX(depth) AS max_depth,
        MIN(piece_count) AS min_pieces,
        MAX(piece_count) AS max_pieces,
        SUM(CASE WHEN NOT is_mate AND ABS(eval_cp) > 900 THEN 1 ELSE 0 END) AS bad_eval_range,
        SUM(CASE WHEN is_mate AND ABS(eval_cp) != 10000 THEN 1 ELSE 0 END) AS bad_mate_cp,
        SUM(CASE WHEN SPLIT_PART(fen, ' ', 2) = 'w' THEN 1 ELSE 0 END) AS white_turn,
        SUM(CASE WHEN SPLIT_PART(fen, ' ', 2) = 'b' THEN 1 ELSE 0 END) AS black_turn,
        SUM(CASE WHEN eval_cp > 0 THEN 1 ELSE 0 END) AS pos_eval,
        SUM(CASE WHEN eval_cp < 0 THEN 1 ELSE 0 END) AS neg_eval,
        SUM(CASE WHEN eval_cp = 0 THEN 1 ELSE 0 END) AS zero_eval
    FROM '{PARQUET_PATH}'
""").df().iloc[0]

total = int(summary["total_rows"])
unique_fens = int(summary["unique_fens"])
dup_rate = (1.0 - unique_fens / max(total, 1)) * 100

print(f"Tổng số mẫu     : {total:,}")
print(f"FEN duy nhất    : {unique_fens:,} (Trùng lặp: {dup_rate:.3f}%)")
print(f"Depth           : min={summary['min_depth']} | avg={summary['avg_depth']} | max={summary['max_depth']}")
print(f"Số quân         : min={summary['min_pieces']} | max={summary['max_pieces']}")
print(f"Lượt đi (W / B) : {summary['white_turn']:,} ({summary['white_turn']/total*100:.1f}%) / "
      f"{summary['black_turn']:,} ({summary['black_turn']/total*100:.1f}%)")
print(f"Dấu Eval (+/0/-): {summary['pos_eval']:,} / {summary['zero_eval']:,} / {summary['neg_eval']:,}")

if summary["null_rows"] > 0:
    failures.append(f"Có {summary['null_rows']} dòng bị NULL ở cột lõi.")
if dup_rate > 0.1:
    warnings.append(f"Tỷ lệ trùng FEN = {dup_rate:.2f}% (kỳ vọng ~0%).")
if summary["min_depth"] < 22:
    failures.append(f"Lọt mẫu depth < 22 (min={summary['min_depth']}).")
if summary["bad_eval_range"] > 0 or summary["bad_mate_cp"] > 0:
    failures.append(f"Lỗi miền giá trị eval_cp: bad_range={summary['bad_eval_range']}, bad_mate={summary['bad_mate_cp']}.")

print("\n" + "=" * 72)
print("2. PHÂN PHỐI PHA VÁN CỜ & MỨC ĐỘ CHÊNH LỆCH")
print("=" * 72)

dist = con.sql(f"""
    SELECT
        CASE
            WHEN piece_count >= 25 THEN '1_Opening (25-32)'
            WHEN piece_count >= 15 THEN '2_Middlegame (15-24)'
            ELSE '3_Endgame (6-14)'
        END AS phase,
        COUNT(*) AS cnt,
        ROUND(COUNT(*) * 100.0 / {total}, 2) AS pct
    FROM '{PARQUET_PATH}'
    GROUP BY 1 ORDER BY 1
""").df()
print(dist.to_string(index=False))

print("-" * 40)
eval_dist = con.sql(f"""
    SELECT
        CASE
            WHEN is_mate THEN '4_Forced Mate'
            WHEN ABS(eval_cp) <= 100 THEN '1_Equal (0-100)'
            WHEN ABS(eval_cp) <= 350 THEN '2_Advantage (101-350)'
            ELSE '3_Decisive (351-900)'
        END AS eval_bucket,
        COUNT(*) AS cnt,
        ROUND(COUNT(*) * 100.0 / {total}, 2) AS pct
    FROM '{PARQUET_PATH}'
    GROUP BY 1 ORDER BY 1
""").df()
print(eval_dist.to_string(index=False))

print("\n" + "=" * 72)
print(f"3. KIỂM ĐỊNH SÂU LUẬT CỜ & ĐỘNG HỌC ({SAMPLE_VALIDATE:,} MẪU NGẪU NHIÊN)")
print("=" * 72)

n_sample = min(SAMPLE_VALIDATE, total)
df_s = con.sql(f"SELECT * FROM '{PARQUET_PATH}' USING SAMPLE {n_sample}").df()

illegal_cnt = 0
invalid_fen_cnt = 0
piece_mismatch_cnt = 0
chess960_leak_cnt = 0
castling_ok_cnt = 0
promo_ok_cnt = 0
ep_ok_cnt = 0
repetition_loop_cnt = 0
tactical_capture_cnt = 0
unique_moves = set()

chess960_castles = {"e1h1", "e1a1", "e8h8", "e8a8"}

for _, row in df_s.iterrows():
    fen = row["fen"]
    moves = row["moves_uci"].split()

    try:
        board = chess.Board(fen)
    except Exception:
        invalid_fen_cnt += 1
        continue

    if not board.is_valid() or board.is_game_over():
        invalid_fen_cnt += 1
        continue

    if len(board.piece_map()) != int(row["piece_count"]):
        piece_mismatch_cnt += 1

    if len(moves) != 6:
        illegal_cnt += 1
        continue

    seen_fens = {board.board_fen()}
    has_capture = False
    ok = True

    for uci in moves:
        if uci in chess960_castles:
            chess960_leak_cnt += 1
        try:
            mv = chess.Move.from_uci(uci)
        except Exception:
            ok = False
            break
        if mv not in board.legal_moves:
            ok = False
            break

        if board.is_castling(mv):
            castling_ok_cnt += 1
        if mv.promotion is not None:
            promo_ok_cnt += 1
        if board.is_en_passant(mv):
            ep_ok_cnt += 1
        if board.is_capture(mv):
            has_capture = True

        unique_moves.add(uci)
        board.push(mv)
        seen_fens.add(board.board_fen())

    if not ok:
        illegal_cnt += 1
        continue

    if has_capture:
        tactical_capture_cnt += 1
    if len(seen_fens) <= 4:
        repetition_loop_cnt += 1

rep_rate = repetition_loop_cnt / n_sample * 100
cap_rate = tactical_capture_cnt / n_sample * 100

print(f"FEN lỗi / đã kết thúc   : {invalid_fen_cnt}")
print(f"Chuỗi nước bất hợp lệ   : {illegal_cnt}")
print(f"Lệch piece_count        : {piece_mismatch_cnt}")
print(f"Lọt ký hiệu Chess960    : {chess960_leak_cnt}")
print(f"Nước đặc biệt hợp lệ    : Nhập thành={castling_ok_cnt} | Phong cấp={promo_ok_cnt} | Bắt tốt qua đường={ep_ok_cnt}")
print(f"Số Action UCI duy nhất  : {len(unique_moves)} / 1,858 (Độ phủ hành động)")
print(f"Chuỗi có ăn quân        : {tactical_capture_cnt:,} ({cap_rate:.1f}%)")
print(f"Chuỗi lặp đi lặp lại    : {repetition_loop_cnt:,} ({rep_rate:.2f}%)")

if invalid_fen_cnt > 0 or illegal_cnt > 0 or piece_mismatch_cnt > 0 or chess960_leak_cnt > 0:
    failures.append("Phát hiện lỗi luật cờ / FEN / ký hiệu Chess960 khi kiểm định bằng python-chess.")
if rep_rate > 3.0:
    warnings.append(f"Tỷ lệ chuỗi nước đi lặp lại (repetition/hòa vĩnh viễn) hơi cao: {rep_rate:.2f}%.")

print("\n" + "=" * 72)
print("4. KIỂM TRA ĐỘ GOM CỤM TUẦN TỰ (ANTI-CLUSTERING)")
print("=" * 72)

df_seq = con.sql(f"SELECT fen FROM '{PARQUET_PATH}' LIMIT 20000").df()
same_prefix = sum(
    df_seq["fen"].iloc[i][:15] == df_seq["fen"].iloc[i - 1][:15]
    for i in range(1, len(df_seq))
)
cluster_rate = same_prefix / max(len(df_seq) - 1, 1) * 100
print(f"Tỷ lệ 2 dòng kề nhau giống cấu trúc đầu FEN: {cluster_rate:.2f}%")
if cluster_rate > 15.0:
    warnings.append(f"Dữ liệu đang gom cụm theo thứ tự ({cluster_rate:.1f}%) -> BẮT BUỘC chạy Global Shuffle bằng DuckDB trước khi train.")

print("\n" + "=" * 72)
print("5. SOI TRỰC TIẾP 4 MẪU ĐẠI DIỆN (MỖI LOẠI 1 THẾ CỜ)")
print("=" * 72)

spot_queries = {
    "OPENING": "piece_count >= 25 AND NOT is_mate",
    "MIDDLEGAME_TACTICAL": "piece_count BETWEEN 15 AND 24 AND ABS(eval_cp) BETWEEN 150 AND 600 AND NOT is_mate",
    "ENDGAME": "piece_count <= 14 AND NOT is_mate",
    "FORCED_MATE": "is_mate = true",
}

for label, cond in spot_queries.items():
    sub = con.sql(f"SELECT * FROM '{PARQUET_PATH}' WHERE {cond} USING SAMPLE 1").df()
    if len(sub) == 0:
        print(f"\n[{label}] Không có mẫu nào.")
        continue
    r = sub.iloc[0]
    b = chess.Board(r["fen"])
    turn_str = "Trắng" if b.turn == chess.WHITE else "Đen"
    san_line = []
    for uci in r["moves_uci"].split():
        mv = chess.Move.from_uci(uci)
        san_line.append(b.san(mv))
        b.push(mv)
    print(f"\n[{label}] Lượt: {turn_str} | Depth: {r['depth']} | Quân: {r['piece_count']} | Eval (góc nhìn Trắng): {r['eval_cp']} cp")
    print(f"  FEN      : {r['fen']}")
    print(f"  PV (SAN) : {' '.join(san_line)}")
    print(f"  PV (UCI) : {r['moves_uci']}")

print("\n" + "=" * 72)
print("6. KẾT LUẬN KIỂM ĐỊNH (VERDICT)")
print("=" * 72)
if failures:
    print("TRẠNG THÁI: [FAIL - CÓ BUG, KHÔNG NÊN CÀO FULL]")
    for f in failures:
        print("  - LỖI:", f)
elif warnings:
    print("TRẠNG THÁI: [GOLD CÓ LƯU Ý - ĐỦ CHUẨN CÀO FULL 10M]")
    for w in warnings:
        print("  - LƯU Ý:", w)
else:
    print("TRẠNG THÁI: [100% GOLD - BUNG FULL 10M NGAY]")
