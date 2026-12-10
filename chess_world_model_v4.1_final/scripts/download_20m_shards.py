"""
Download & extract 20M Multi-PV v4.1 Final Shards (+ leakage-free val_wm.parquet)
using the 2-Pass Rust `chess_wm_builder` (Zobrist dedup + Short Mates + Stratified Quotas +
Multi-PV Soft-Q + 1-Ply Human Blunder Mining + Zero Train/Val Leakage).
"""
import glob
import os
import subprocess
import time
from tqdm.auto import tqdm

TARGET_SHARDS = 20
TARGET_GIB = 19.0  # Extra headroom for stratified filtering + zero-leakage val split
OUT_FILE = "/content/lichess_db_eval.jsonl.zst"
SHARD_DIR = "/content/shards_v4_1_20m"
DRIVE_DIR = "/content/drive/MyDrive/chess_wm_v4_1_shards_20m"
RUST_BIN = "/content/chess-mind/rust/chess_wm_builder/target/release/chess_wm_builder"


def main():
    subprocess.run("apt-get update -qq && apt-get install -qq -y aria2 zstd", shell=True, check=True)
    os.makedirs(SHARD_DIR, exist_ok=True)

    target_gib = TARGET_GIB
    while True:
        target_bytes = int(target_gib * 1024**3)
        cmd = [
            "aria2c", "-c", "-x", "5", "-s", "5", "-k", "10M",
            "--stream-piece-selector=inorder",
            "--file-allocation=none", "--max-tries=10", "--retry-wait=3",
            "--quiet=true",
            "-d", "/content", "-o", os.path.basename(OUT_FILE),
            "https://database.lichess.org/lichess_db_eval.jsonl.zst",
        ]
        proc = subprocess.Popen(cmd)
        pbar = tqdm(total=int(target_gib * 1024), unit="MiB", desc=f"Downloading ({target_gib:.1f} GiB)")
        last_mib = 0

        try:
            while proc.poll() is None:
                if os.path.exists(OUT_FILE):
                    cur_bytes = os.stat(OUT_FILE).st_blocks * 512
                    cur_mib = int(cur_bytes / (1024 * 1024))
                    if cur_mib > last_mib:
                        pbar.update(min(cur_mib, pbar.total) - last_mib)
                        last_mib = cur_mib
                    if cur_bytes >= target_bytes:
                        proc.terminate()
                        proc.wait()
                        break
                time.sleep(2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            pbar.close()

        subprocess.run(
            f"rm -rf {SHARD_DIR}/train {SHARD_DIR}/val_wm.parquet && "
            f"zstd -dc -T0 {OUT_FILE} 2>/dev/null | {RUST_BIN} -raw {SHARD_DIR} {TARGET_SHARDS} || true",
            shell=True,
            check=False,
        )

        shards = sorted(glob.glob(f"{SHARD_DIR}/train/shard_*.parquet"))
        if len(shards) >= TARGET_SHARDS:
            break
        print(f"Got {len(shards)}/{TARGET_SHARDS} train shards — pulling +1.5 GiB more...")
        target_gib += 1.5

    if os.path.exists("/content/drive/MyDrive"):
        os.makedirs(f"{DRIVE_DIR}/train", exist_ok=True)
        subprocess.run(f"cp -v {SHARD_DIR}/train/shard_*.parquet {DRIVE_DIR}/train/", shell=True, check=True)
        if os.path.exists(f"{SHARD_DIR}/val_wm.parquet"):
            subprocess.run(f"cp -v {SHARD_DIR}/val_wm.parquet {DRIVE_DIR}/", shell=True, check=True)
        print(f"\n>>> DONE: {len(shards)} train shards + leakage-free val_wm.parquet copied to {DRIVE_DIR}!")
        if os.path.exists(OUT_FILE):
            os.remove(OUT_FILE)
            print(f">>> Freed ~{target_gib:.1f} GiB by deleting {OUT_FILE}.")
    else:
        print(f"\n>>> DONE: {len(shards)} shards ready at {SHARD_DIR} (Drive not mounted).")


if __name__ == "__main__":
    main()
