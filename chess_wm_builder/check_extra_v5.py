"""
QA cho dữ liệu MỞ RỘNG (golden-4): chứng minh không lẫn dữ liệu đã train/val, độc lập với builder.

    python check_extra_v5.py <thư mục mới> --old DIR [--old DIR2 ...] [--sample 20000]

  1. Không thế nào trùng dữ liệu cũ (so FEN của toàn bộ file mới với toàn bộ file cũ).
  2. Rò rỉ gián tiếp: lấy mẫu thế VAL cũ, xét mọi thế sau 1 nước hợp lệ (python-chess) có nằm trong dữ liệu train mới không.
  3. Cụm ván: lấy mẫu thế mới, tỷ lệ có thế kế tiếp cũng nằm trong dữ liệu mới.
Thoát mã 1 nếu FAIL. Đọc lần lượt từng file, RAM ~3 GB ở 50M + 20M mẫu.
"""
from __future__ import annotations
import argparse
import glob
import os
import sys

import chess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def files(d, kind="*"):
    return sorted(glob.glob(os.path.join(d, f"{kind}.parquet")))


def keys(f):
    """Băm 64 bit của FEN 4 trường (không dùng cột zobrist của builder để phép kiểm độc lập)."""
    import pandas as pd
    s = pq.read_table(f, columns=["fen"]).column(0).to_pandas()
    return pd.util.hash_array(s.to_numpy(dtype=object), categorize=False)


def sample(fs, n, seed):
    rng, out = np.random.default_rng(seed), []
    for f in fs:
        pf = pq.ParquetFile(f)
        col = pf.read_row_group(int(rng.integers(pf.num_row_groups)), columns=["fen"]).column(0).to_pylist()
        out += [col[i] for i in rng.choice(len(col), min(len(col), -(-n // len(fs))), replace=False)]
    return out


def children(fens):
    owner, kids = [], []
    for i, f in enumerate(fens):
        b = chess.Board(f)
        for m in b.legal_moves:
            b.push(m)
            owner.append(i)
            kids.append(b.epd())
            b.pop()
    return np.array(owner), pa.array(kids)


def hit_rate(kids, owner, n, fs):
    hit = np.zeros(len(kids), bool)
    for f in fs:
        hit |= pc.is_in(kids, value_set=pq.read_table(f, columns=["fen"]).column(0).combine_chunks()).to_numpy(zero_copy_only=False)
    return len(np.unique(owner[hit])) / max(1, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("--old", action="append", required=True)
    ap.add_argument("--sample", type=int, default=20_000)
    args = ap.parse_args()
    new, old = files(args.new), [f for d in args.old for f in files(d)]
    fails = []
    if not new or not old:
        print("FAIL: thiếu file parquet mới hoặc cũ")
        return 1

    old_k = np.unique(np.concatenate([keys(f) for f in old]))
    n = dup = 0
    for f in new:
        k = keys(f)
        n += len(k)
        dup += int(np.isin(k, old_k).sum())
    print(f"1. Trùng dữ liệu cũ: {dup} / {n:,} thế mới (so với {len(old_k):,} thế cũ)")
    if dup:
        fails.append(f"{dup} thế trùng dữ liệu cũ")
    del old_k

    train = files(args.new, "train_*")
    val_old = [f for f in old if os.path.basename(f).startswith("val_")]
    if val_old:
        s = sample(val_old, args.sample, 1)
        o, k = children(s)
        r = hit_rate(k, o, len(s), train)
        # Builder chỉ chặn thế con qua các nước Multi-PV; phần còn lại là hai ván khác nhau tình cờ gặp nhau
        print(f"2. Thế VAL cũ có thế kế tiếp nằm trong TRAIN mới: {r:.2%} của {len(s):,} (cảnh báo > 10%, hỏng > 20%)")
        if r > 0.10:
            print("CẢNH BÁO: VAL cũ hơi gần TRAIN mới, VAL golden có thể đẹp hơn thực tế; quyết định bằng trận đấu")
        if r > 0.20:
            fails.append(f"VAL cũ gần TRAIN mới {r:.1%}")
    else:
        fails.append("không thấy val_*.parquet trong --old: không kiểm được rò rỉ")

    s = sample(train, args.sample, 2)
    o, k = children(s)
    r = hit_rate(k, o, len(s), new)
    print(f"3. Cụm ván trong dữ liệu mới: {r:.2%} của {len(s):,} (cảnh báo > 15%, hỏng > 30%)")
    if r > 0.15:
        print("CẢNH BÁO: dữ liệu hơi dồn cụm (dữ liệu càng dày càng nhiều thế kế nhau tình cờ)")
    if r > 0.30:
        fails.append(f"cụm ván {r:.1%}")
    for f in fails:
        print("FAIL:", f)
    print("KẾT LUẬN:", "FAIL" if fails else "PASS — không lẫn dữ liệu cũ")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
