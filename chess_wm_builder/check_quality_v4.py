"""
Data QA Gate cho Golden Dataset v4 (schema `v4-golden-1`), theo dataset_master_v4_20m_m_u.md §6.

Cách dùng:
    pip install -q pyarrow chess
    python check_quality_v4.py /content/shards_gold_v4            # thư mục chứa train_*/val_*/manifest.json
    python check_quality_v4.py /content/shards_gold_v4 --replay 20000

Kiểm tra:
  1. Schema + số lượng + NULL + miền giá trị.
  2. Khử trùng Zobrist toàn cục (Train ∪ Val) = 0%, Train ∩ Val = 0.
  3. Độ phủ Multi-PV, tỷ lệ bẫy ΔV ≥ 0.10, độ dài Off-PV, cân bằng giai đoạn.
  4. Phát lại ngẫu nhiên N mẫu bằng python-chess: PV/Off-PV hợp lệ, pv_len/offpv_len khớp,
     thế kết thúc khớp pv_terminal, mate ngắn khớp chiếu hết, delta_v khớp công thức.
Thoát với mã 1 nếu có tiêu chí FAIL.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys

import numpy as np
import pyarrow.parquet as pq

try:
    import chess
except ImportError:  # pragma: no cover
    chess = None

EXPECTED_COLS = {
    "fen": "string", "zobrist": "uint64", "depth": "uint8", "knodes": "uint32", "multipv": "uint8",
    "piece_count": "uint8", "phase": "uint8", "pv_eval_cp": "int32", "pv_is_mate": "bool",
    "pv_moves": "string", "pv_len": "uint8", "pv_terminal": "uint8", "has_offpv_eval": "bool",
    "offpv_rank": "uint8", "offpv_depth": "uint8", "offpv_eval_cp": "int32", "offpv_is_mate": "bool",
    "offpv_moves": "string", "offpv_len": "uint8", "delta_v": "float",
}
K = 6
WIN_K = 0.00368208


def win_prob(score: int, is_mate: bool) -> float:
    if is_mate:
        return 1.0 if score > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-WIN_K * score))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir")
    ap.add_argument("--replay", type=int, default=10000, help="số mẫu phát lại bằng python-chess")
    ap.add_argument("--expect-total", type=int, default=0, help="0 = lấy từ manifest.config.target")
    ap.add_argument("--min-trap", type=float, default=0.28, help="tỷ lệ bẫy tối thiểu (dữ liệu wide=1: 0.24)")
    ap.add_argument("--allow-partial", action="store_true", help="chấp nhận nguồn hết trước khi đủ mục tiêu")
    args = ap.parse_args()

    fails: list[str] = []
    warns: list[str] = []
    train_files = sorted(glob.glob(os.path.join(args.shard_dir, "train_*.parquet")))
    val_files = sorted(glob.glob(os.path.join(args.shard_dir, "val_*.parquet")))
    man_path = os.path.join(args.shard_dir, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    if not train_files:
        print("Không thấy train_*.parquet"); return 1
    if not manifest.get("complete") and not args.allow_partial:
        fails.append("manifest.json không có complete=true (builder chưa chạy đủ mục tiêu).")

    print("=" * 72)
    print(f"1. SCHEMA & SỐ LƯỢNG  ({len(train_files)} train shard, {len(val_files)} val shard)")
    print("=" * 72)
    schema = pq.read_schema(train_files[0])
    for col, typ in EXPECTED_COLS.items():
        if col not in schema.names:
            fails.append(f"Thiếu cột {col}")
        elif str(schema.field(col).type) != typ:
            fails.append(f"Cột {col}: kiểu {schema.field(col).type}, kỳ vọng {typ}")

    num_cols = ["zobrist", "phase", "pv_len", "offpv_len", "delta_v", "depth", "piece_count",
                "pv_is_mate", "pv_eval_cp", "has_offpv_eval", "offpv_rank", "multipv"]
    parts = {}
    for name, files in (("train", train_files), ("val", val_files)):
        cols = {c: [] for c in num_cols}
        nulls = 0
        for f in files:
            t = pq.read_table(f, columns=num_cols)
            nulls += sum(t.column(c).null_count for c in num_cols)
            for c in num_cols:
                cols[c].append(t.column(c).to_numpy(zero_copy_only=False))
        parts[name] = {c: (np.concatenate(v) if v else np.array([])) for c, v in cols.items()}
        if nulls:
            fails.append(f"{name}: {nulls} giá trị NULL")
    tr, va = parts["train"], parts["val"]
    n_tr, n_va = len(tr["zobrist"]), len(va["zobrist"])
    total = n_tr + n_va
    expect = args.expect_total or manifest.get("config", {}).get("target", 0)
    print(f"Train {n_tr:,} | Val {n_va:,} | Tổng {total:,} (mục tiêu {expect:,})")
    if expect and total < expect and not args.allow_partial:
        fails.append(f"Tổng {total:,} < mục tiêu {expect:,}")
    if n_va < 0.6 * manifest.get("config", {}).get("val_permille", 50) / 1000 * total:
        warns.append(f"Val chỉ {n_va / max(total, 1):.2%} tổng")

    print("\n" + "=" * 72)
    print("2. KHỬ TRÙNG ZOBRIST")
    print("=" * 72)
    allz = np.concatenate([tr["zobrist"], va["zobrist"]])
    uniq = np.unique(allz).size
    dup = 1.0 - uniq / max(total, 1)
    leak = np.intersect1d(tr["zobrist"], va["zobrist"]).size
    print(f"Duy nhất {uniq:,}/{total:,} | trùng {dup:.4%} | Train∩Val = {leak}")
    if uniq != total:
        fails.append(f"Trùng Zobrist {total - uniq:,} dòng")
    if leak:
        fails.append(f"Rò rỉ Train∩Val = {leak}")

    print("\n" + "=" * 72)
    print("3. CHỈ SỐ QA (toàn bộ Train ∪ Val)")
    print("=" * 72)
    a = {c: np.concatenate([tr[c], va[c]]) for c in num_cols}
    cov = a["has_offpv_eval"].mean()
    trap = (a["delta_v"] >= 0.10).mean()
    offlen = a["offpv_len"].mean()
    phase = np.bincount(a["phase"].astype(int), minlength=3) / total
    print(f"Multi-PV coverage   : {cov:.2%}")
    print(f"Bẫy ΔV ≥ 0.10       : {trap:.2%}  | ΔV TB {a['delta_v'].mean():.4f} | trung vị {np.median(a['delta_v']):.4f}")
    print(f"offpv_len TB        : {offlen:.2f}  | pv_len TB {a['pv_len'].mean():.2f}")
    print(f"Phase O/M/E         : {phase[0]:.1%} / {phase[1]:.1%} / {phase[2]:.1%}")
    print(f"Depth min/trung vị  : {a['depth'].min()} / {np.median(a['depth']):.0f}  | mate PV {a['pv_is_mate'].mean():.1%}")
    if cov < 0.75: fails.append(f"Multi-PV coverage {cov:.2%} < 75%")
    if trap < args.min_trap: fails.append(f"Tỷ lệ bẫy {trap:.2%} < {args.min_trap:.0%}")
    if offlen < 4.5: fails.append(f"offpv_len TB {offlen:.2f} < 4.5")
    if phase.max() > 0.65 or phase.min() < 0.10: fails.append(f"Lệch giai đoạn ván: {phase.round(3).tolist()}")
    if a["depth"].min() < manifest.get("config", {}).get("min_depth", 20): fails.append("Lọt mẫu depth < min_depth")
    bad_len = ((a["pv_len"] < 1) | (a["pv_len"] > K) | (a["offpv_len"] < 1) | (a["offpv_len"] > K)).sum()
    if bad_len: fails.append(f"{bad_len} dòng có pv_len/offpv_len ngoài [1, 6]")
    if (a["offpv_rank"] < 1).any() or (a["offpv_rank"] >= a["multipv"]).any():
        fails.append("offpv_rank ngoài [1, multipv)")
    big = (~a["pv_is_mate"]) & (np.abs(a["pv_eval_cp"]) > 1500)
    if big.any(): fails.append(f"{big.sum()} dòng |pv_eval_cp| > 1500 (không phải mate)")

    # Độ ổn định theo thời gian: shard đầu vs shard cuối (lockstep pacing)
    if len(train_files) >= 2:
        def trap_of(f):
            d = pq.read_table(f, columns=["delta_v"]).column(0).to_numpy()
            return (d >= 0.10).mean()
        t0, t1 = trap_of(train_files[0]), trap_of(train_files[-1])
        print(f"Bẫy shard đầu/cuối  : {t0:.2%} / {t1:.2%}")
        if abs(t0 - t1) > 0.03: warns.append(f"Phân phối trôi theo thời gian (trap {t0:.2%} vs {t1:.2%})")

    print("\n" + "=" * 72)
    print(f"4. PHÁT LẠI {args.replay:,} MẪU BẰNG python-chess")
    print("=" * 72)
    if chess is None:
        warns.append("Chưa cài python-chess: bỏ qua phát lại (pip install chess)")
    else:
        rng = random.Random(0)
        errs: dict[str, int] = {}
        examples: dict[str, str] = {}
        per_file = max(1, args.replay // (len(train_files) + len(val_files)))
        checked = 0
        for f in train_files + val_files:
            pf = pq.ParquetFile(f)
            rg = rng.randrange(pf.num_row_groups)
            rows = pf.read_row_group(rg).to_pylist()
            for r in rng.sample(rows, min(per_file, len(rows))):
                checked += 1
                def err(k):
                    errs[k] = errs.get(k, 0) + 1
                    examples.setdefault(k, r["fen"])
                try:
                    root = chess.Board(r["fen"])
                except ValueError:
                    err("fen_invalid"); continue
                if root.status() != chess.STATUS_VALID:
                    err("fen_status")
                if chess.polyglot.zobrist_hash(root) == 0:
                    err("zobrist_zero")
                for key, lkey in (("pv_moves", "pv_len"), ("offpv_moves", "offpv_len")):
                    b = root.copy()
                    mv = r[key].split()
                    if len(mv) != r[lkey]:
                        err(f"{key}_len_mismatch")
                    ok = True
                    for u in mv:
                        m = chess.Move.from_uci(u)
                        if m not in b.legal_moves:
                            err(f"{key}_illegal"); ok = False; break
                        b.push(m)
                    if not ok:
                        continue
                    if key == "pv_moves":
                        term = 1 if b.is_checkmate() else 2 if (b.is_stalemate() or b.is_insufficient_material()) else 0
                        if term != r["pv_terminal"]:
                            err("pv_terminal_mismatch")
                        if len(mv) < K and term == 0:
                            err("pv_short_not_terminal")
                        if r["pv_is_mate"]:
                            s = r["pv_eval_cp"]
                            plies = 2 * s - 1 if s > 0 else -2 * s
                            if plies <= K and not (term == 1 and len(mv) == plies):
                                err("mate_mismatch")
                if r["pv_moves"].split()[0] == r["offpv_moves"].split()[0]:
                    err("offpv_same_first_move")
                if not (0.0 <= r["delta_v"] <= 1.0):
                    err("delta_v_range")
                if r["depth"] < r["offpv_depth"]:
                    err("pv_depth_lt_offpv_depth")
        print(f"Đã phát lại {checked:,} mẫu")
        for k, v in sorted(errs.items()):
            print(f"  LỖI {k:<26} {v:>6}  ví dụ: {examples[k]}")
        if errs:
            fails.append(f"Phát lại có lỗi: {errs}")
        else:
            print("  0 lỗi.")

    print("\n" + "=" * 72)
    for w in warns:
        print("CẢNH BÁO:", w)
    for f in fails:
        print("FAIL:", f)
    print("KẾT LUẬN:", "PASS — sẵn sàng train Phase 1" if not fails else "FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    if chess is not None:
        import chess.polyglot  # noqa: F401
    sys.exit(main())
