"""Filter, cross-shard mix, and push a Chess Mind V5 Batch 2 dataset to Kaggle.

Default mix (100M rows, ~47.4 GB):
  - 62M BT4 positions with <= 25 pieces (drops skewed UHO openings >= 26 pieces)
  - 38M fresh t91c positions after skipping first 115M already trained on Modal
  - Cross-shard shuffled in clusters of 10 output shards (5M rows) so every shard
    has uniform phase/opening/source distribution for mmap TPU streaming.

Usage:
    python scripts/mix_push_kaggle.py \
        --bt4-dir /content/drive/MyDrive/ckpt_v4_1_pro/bt4c \
        --t91-dir /content/drive/MyDrive/ckpt_v4_1_pro/t91c \
        --out /content/v5_b2_100m \
        --total 100000000 --bt4-rows 62000000 --bt4-max-pieces 25 --skip-t91 115000000 \
        --kaggle-user <username> --slug chessmind-v5-b2-100m
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from typing import List, Optional

import numpy as np


def find_data_dir(root: str) -> str:
    for d in (os.path.join(root, "data"), root):
        if glob.glob(os.path.join(d, "train_*.npy")):
            return d
    raise FileNotFoundError(f"No train_*.npy found under {root}")


def npy_rows(fp: str) -> int:
    """Read row count from .npy header only (avoids Drive FUSE mmap crashes)."""
    for attempt in range(4):
        try:
            with open(fp, "rb") as f:
                ver = np.lib.format.read_magic(f)
                if ver == (1, 0):
                    shape = np.lib.format.read_array_header_1_0(f)[0]
                else:
                    shape = np.lib.format.read_array_header_2_0(f)[0]
                return int(shape[0])
        except OSError:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed reading header: {fp}")


def safe_load(fp: str) -> np.ndarray:
    """Sequential full load with retry for Google Drive FUSE stability."""
    for attempt in range(4):
        try:
            return np.load(fp)
        except OSError:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed loading shard: {fp}")


def count_pieces(arr: np.ndarray) -> np.ndarray:
    b = arr["board"]
    return ((b & 0x0F) != 0).sum(axis=1) + ((b >> 4) != 0).sum(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter & mix BT4 + t91c shards and push to Kaggle Dataset")
    ap.add_argument("--bt4-dir", required=True, help="Path to bt4c root or data dir")
    ap.add_argument("--t91-dir", required=True, help="Path to t91c root or data dir")
    ap.add_argument("--out", default="/content/v5_b2_100m", help="Output directory for mixed shards")
    ap.add_argument("--total", type=int, default=100_000_000, help="Total target rows")
    ap.add_argument("--bt4-rows", type=int, default=62_000_000, help="Target rows from BT4")
    ap.add_argument("--bt4-max-pieces", type=int, default=25, help="Keep BT4 positions with <= N pieces (25 drops openings)")
    ap.add_argument("--skip-t91", type=int, default=115_000_000, help="Skip whole t91c shards covering first N rows")
    ap.add_argument("--skip-bt4", type=int, default=0, help="Skip first N BT4 shards (in seeded order) already used in earlier batch")
    ap.add_argument("--shard-size", type=int, default=500_000, help="Rows per output shard")
    ap.add_argument("--chunk-shards", type=int, default=10, help="Output shards per cross-shard shuffle cluster")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--kaggle-user", default="", help="Kaggle username for dataset-metadata.json")
    ap.add_argument("--slug", default="chessmind-v5-b2-100m", help="Kaggle dataset slug")
    ap.add_argument("--title", default="ChessMind V5 Batch2 100M", help="Kaggle dataset title")
    ap.add_argument("--no-push", action="store_true", help="Build shards only, skip Kaggle upload")
    args = ap.parse_args()

    if args.total % args.shard_size != 0:
        raise SystemExit(f"ERROR: --total ({args.total}) must be divisible by --shard-size ({args.shard_size})")

    bt4_dir = find_data_dir(args.bt4_dir)
    t91_dir = find_data_dir(args.t91_dir)
    bt4_files = sorted(glob.glob(os.path.join(bt4_dir, "train_*.npy")))
    t91_files_all = sorted(glob.glob(os.path.join(t91_dir, "train_*.npy")))
    print(f"BT4 : {len(bt4_files)} shards ({bt4_dir})", flush=True)
    print(f"t91c: {len(t91_files_all)} shards ({t91_dir})", flush=True)

    t91_files: List[str] = []
    skipped = 0
    for fp in t91_files_all:
        if skipped < args.skip_t91:
            skipped += npy_rows(fp)
        else:
            t91_files.append(fp)
    print(f"Skipped first {skipped:,} t91c rows -> {len(t91_files)} fresh t91c shards available.", flush=True)

    rng = np.random.default_rng(args.seed)
    bt4_order_all = [bt4_files[i] for i in rng.permutation(len(bt4_files))]
    bt4_order = bt4_order_all[args.skip_bt4:]
    t91_order = t91_files
    print(f"Skipped first {args.skip_bt4} BT4 shards (seed={args.seed}) -> {len(bt4_order)} BT4 shards remaining.", flush=True)

    os.makedirs(args.out, exist_ok=True)
    bt4_iter, t91_iter = iter(bt4_order), iter(t91_order)
    bt4_buf: Optional[np.ndarray] = None
    t91_buf: Optional[np.ndarray] = None
    bt4_exhausted = False
    bt4_done, t91_done = 0, 0
    bt4_shards_used: List[str] = []
    t91_shards_used: List[str] = []
    t91_raw_rows_consumed = 0

    def pop_bt4(need: int) -> Optional[np.ndarray]:
        nonlocal bt4_buf, bt4_exhausted
        chunks: List[np.ndarray] = []
        got = 0
        if bt4_buf is not None and len(bt4_buf) > 0:
            take = min(need, len(bt4_buf))
            chunks.append(bt4_buf[:take])
            bt4_buf = bt4_buf[take:]
            got += take
        while got < need and not bt4_exhausted:
            try:
                fp = next(bt4_iter)
            except StopIteration:
                bt4_exhausted = True
                break
            bt4_shards_used.append(os.path.basename(fp))
            arr = safe_load(fp)
            if args.bt4_max_pieces < 32:
                arr = arr[count_pieces(arr) <= args.bt4_max_pieces]
            if len(arr) == 0:
                continue
            take = min(need - got, len(arr))
            chunks.append(arr[:take])
            if take < len(arr):
                bt4_buf = arr[take:]
            got += take
        return np.concatenate(chunks) if chunks else None

    def pop_t91(need: int) -> np.ndarray:
        nonlocal t91_buf, t91_raw_rows_consumed
        chunks: List[np.ndarray] = []
        got = 0
        if t91_buf is not None and len(t91_buf) > 0:
            take = min(need, len(t91_buf))
            chunks.append(t91_buf[:take])
            t91_buf = t91_buf[take:]
            got += take
        while got < need:
            try:
                fp = next(t91_iter)
            except StopIteration:
                raise SystemExit(f"ERROR: Ran out of fresh t91c shards (needed {need - got:,} more rows).")
            t91_shards_used.append(os.path.basename(fp))
            arr = safe_load(fp)
            t91_raw_rows_consumed += len(arr)
            take = min(need - got, len(arr))
            chunks.append(arr[:take])
            if take < len(arr):
                t91_buf = arr[take:]
            got += take
        return np.concatenate(chunks)

    stat_pcs = np.zeros(5, dtype=np.int64)
    stat_z_wl = 0
    stat_total = 0
    out_idx = 0
    n_shards_total = args.total // args.shard_size
    bt4_frac = args.bt4_rows / args.total
    t0 = time.time()

    for block_start in range(0, n_shards_total, args.chunk_shards):
        k = min(args.chunk_shards, n_shards_total - block_start)
        block_rows = k * args.shard_size
        want_bt4 = min(int(round(block_rows * bt4_frac)), args.bt4_rows - bt4_done)
        part_bt4 = pop_bt4(want_bt4) if want_bt4 > 0 else None
        got_bt4 = 0 if part_bt4 is None else len(part_bt4)
        want_t91 = block_rows - got_bt4
        part_t91 = pop_t91(want_t91) if want_t91 > 0 else None

        bt4_done += got_bt4
        t91_done += 0 if part_t91 is None else len(part_t91)

        if part_bt4 is None:
            mixed = part_t91
        elif part_t91 is None:
            mixed = part_bt4
        else:
            mixed = np.concatenate([part_bt4, part_t91])
        assert mixed is not None and len(mixed) == block_rows
        mixed = mixed[rng.permutation(len(mixed))]

        pcs = count_pieces(mixed)
        stat_pcs[0] += int((pcs >= 26).sum())
        stat_pcs[1] += int(((pcs >= 17) & (pcs <= 25)).sum())
        stat_pcs[2] += int(((pcs >= 10) & (pcs <= 16)).sum())
        stat_pcs[3] += int(((pcs >= 6) & (pcs <= 9)).sum())
        stat_pcs[4] += int((pcs <= 5).sum())
        stat_z_wl += int((mixed["zd"] < 0.5).sum())
        stat_total += len(mixed)

        for j in range(k):
            sub = mixed[j * args.shard_size : (j + 1) * args.shard_size]
            np.save(os.path.join(args.out, f"train_{out_idx:04d}.npy"), sub)
            out_idx += 1
        del mixed, part_bt4, part_t91
        print(
            f"[{out_idx:03d}/{n_shards_total}] BT4={bt4_done/1e6:.2f}M | t91c={t91_done/1e6:.2f}M | {time.time()-t0:.0f}s",
            flush=True,
        )

    for src, dst_name in [(os.path.join(t91_dir, "val.npy"), "val.npy"), (os.path.join(bt4_dir, "val.npy"), "val_bt4.npy")]:
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(args.out, dst_name))

    next_skip_t91 = skipped + t91_raw_rows_consumed
    next_skip_bt4 = args.skip_bt4 + len(bt4_shards_used)
    manifest = {
        "seed": args.seed,
        "total": stat_total,
        "bt4_rows": bt4_done,
        "t91_rows": t91_done,
        "bt4_max_pieces": args.bt4_max_pieces,
        "prev_skip_t91": skipped,
        "prev_skip_bt4": args.skip_bt4,
        "next_skip_t91": next_skip_t91,
        "next_skip_bt4": next_skip_bt4,
        "bt4_shards_used": bt4_shards_used,
        "t91_shards_used": t91_shards_used,
    }
    with open(os.path.join(args.out, "mix_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== MEASURED DISTRIBUTION OF OUTPUT DATASET ===", flush=True)
    for lb, c in zip(
        ["Opening (26-32)", "Middlegame (17-25)", "Late mid (10-16)", "Endgame (6-9)", "Syzygy (<=5)"],
        stat_pcs,
    ):
        print(f"  {lb:20s}: {c/1e6:6.2f}M ({c/stat_total*100:5.1f}%)", flush=True)
    print(
        f"  Decisive games (z)  : {stat_z_wl/stat_total*100:5.1f}% | BT4={bt4_done/1e6:.2f}M ({len(bt4_shards_used)} shards), t91c={t91_done/1e6:.2f}M ({len(t91_shards_used)} shards)",
        flush=True,
    )
    print(
        f"\n>>> NEXT BATCH RESUME FLAGS (0% overlap): --skip-t91 {next_skip_t91} --skip-bt4 {next_skip_bt4} --seed {args.seed}",
        flush=True,
    )

    if args.no_push:
        print(f"Done (--no-push). Shards written to {args.out}", flush=True)
        return

    if not args.kaggle_user:
        raise SystemExit("ERROR: --kaggle-user is required to push to Kaggle (or pass --no-push).")

    meta = {
        "title": args.title,
        "id": f"{args.kaggle_user}/{args.slug}",
        "licenses": [{"name": "ODbL-1.0"}],
    }
    with open(os.path.join(args.out, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    cmd = ["kaggle", "datasets", "create", "-p", args.out]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise SystemExit(f"ERROR: kaggle datasets create exited with code {rc}")


if __name__ == "__main__":
    main()
