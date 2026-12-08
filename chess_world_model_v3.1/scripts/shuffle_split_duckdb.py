"""
Global out-of-core shuffle & 98/2 Train-Val split using DuckDB.
Run immediately after finishing the 10M Parquet scrape (`chess_wm_10m.parquet`).

Usage:
    python scripts/shuffle_split_duckdb.py \
        --input /kaggle/working/chess_wm_10m.parquet \
        --out-dir /kaggle/working/dataset_split \
        --val-ratio 0.02
"""
from __future__ import annotations
import argparse
import os
import time
import duckdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to raw 10M parquet file")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Validation fraction (default 0.02)")
    parser.add_argument("--row-group-size", type=int, default=65536, help="Parquet row group size")
    parser.add_argument("--memory-limit", type=str, default="10GB", help="DuckDB RAM limit")
    parser.add_argument("--temp-dir", type=str, default="/tmp/duckdb_spill", help="Spill directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.temp_dir, exist_ok=True)

    train_path = os.path.join(args.out_dir, "train_wm.parquet")
    val_path = os.path.join(args.out_dir, "val_wm.parquet")

    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{args.memory_limit}';")
    con.execute(f"PRAGMA temp_directory='{args.temp_dir}';")
    con.execute("PRAGMA threads=4;")

    t0 = time.time()
    total = con.execute(f"SELECT COUNT(*) FROM read_parquet('{args.input}')").fetchone()[0]
    val_count = int(total * args.val_ratio)
    train_count = total - val_count
    print(f"Total rows: {total:,} -> Train: {train_count:,} | Val: {val_count:,}")

    # Deterministic seeded global shuffle via hash(fen) or setseed + random()
    print("Shuffling and exporting train_wm.parquet (98%) & val_wm.parquet (2%)...")
    con.execute("SELECT setseed(0.42);")
    con.execute(f"""
        CREATE TEMP TABLE shuffled AS
        SELECT fen, moves_uci, eval_cp, is_mate,
               row_number() OVER () AS rn
        FROM (
            SELECT fen, moves_uci, eval_cp, is_mate
            FROM read_parquet('{args.input}')
            ORDER BY random()
        );
    """)

    con.execute(f"""
        COPY (
            SELECT fen, moves_uci, eval_cp, is_mate
            FROM shuffled
            WHERE rn <= {val_count}
        ) TO '{val_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {args.row_group_size});
    """)

    con.execute(f"""
        COPY (
            SELECT fen, moves_uci, eval_cp, is_mate
            FROM shuffled
            WHERE rn > {val_count}
        ) TO '{train_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {args.row_group_size});
    """)

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s!")
    print(f"  Val  : {val_path}")
    print(f"  Train: {train_path}")


if __name__ == "__main__":
    main()
