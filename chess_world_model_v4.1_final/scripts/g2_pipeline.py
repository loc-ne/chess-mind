"""
G2 — một vòng dữ liệu nóng trọn vẹn: thu thế cờ -> Stockfish chấm -> tinh chỉnh -> đo. Chạy bởi colab_g2.py.

Mỗi giai đoạn ghi kết quả vào --round-dir (trên Drive). Chạy lại cùng lệnh sau khi runtime ngắt => làm tiếp từ chỗ dở.
Muốn làm lại một giai đoạn thì xóa file/thư mục của nó:
  1 games/                          2 selected.jsonl, labels.jsonl, parquet_*/       3 train/       4 eval_*.json
"""
from __future__ import annotations
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)


def sh(cmd: list):
    print("\n$ " + " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    r = subprocess.run(cmd, cwd=CODE, env=env)
    if r.returncode != 0:
        raise SystemExit(f"LỖI (exit {r.returncode}): {cmd[1] if len(cmd) > 1 else cmd[0]} — sửa rồi chạy lại cell để tiếp tục")


def stage(name: str):
    print(f"\n{'=' * 90}\n=== {time.strftime('%H:%M')} | {name}\n{'=' * 90}", flush=True)


def elo_line(path: str):
    from eval_arena import elo_diff, match_pairs, pair_ci
    with open(path, encoding="utf-8") as f:
        m = json.load(f)[0]
    elo, _ = elo_diff(m["w"], m["d"], m["l"])
    return elo, pair_ci(match_pairs({int(g): v for g, v in m["scores"].items()})), m


def verdict(rd: str):
    with open(f"{rd}/eval_offline.json", encoding="utf-8") as f:
        off = json.load(f)
    print("\nKẾT LUẬN VÒNG G2 (mới so với gốc)")
    for k, r in off.items():
        d, c = r["delta"], r["ci"]
        print(f"  {k.split('/')[0]:<7} regret policy {d[0]:+.4f} ±{c[0]:.4f} | MAE value {d[1]:+.4f} ±{c[1]:.4f}   (âm = tốt hơn)")
    res = {}
    for tag in ("0search", "puct"):
        elo, ci, m = elo_line(f"{rd}/eval_{tag}.json")
        res[tag] = (elo, ci)
        print(f"  {tag:<7} Elo {elo:+.1f} ±{ci:.1f}  (W{m['w']} D{m['d']} L{m['l']})")
    g = off.get("golden/1")
    if g and g["delta"][0] - g["ci"][0] > 0:
        print("  CẢNH BÁO: regret trên golden tăng rõ rệt => model quên kiến thức cũ. Giảm HOT_FRAC hoặc LR.")
    elo, ci = res["puct"]
    if elo - ci > 0:
        print("  => ĐẠT: puct mạnh hơn rõ rệt. Đặt ROUND = 2 để chạy vòng tiếp (tự lấy model này làm gốc).")
    elif elo + ci < 0:
        print("  => KHÔNG ĐẠT: model mới yếu hơn. Giữ model gốc.")
    else:
        print("  => CHƯA RÕ: chênh lệch nằm trong sai số. Nếu 0-search cũng không tăng thì chuyển sang G3 (HANDOFF).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Checkpoint gốc của vòng này")
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--golden", required=True, help="Thư mục golden trên SSD local")
    ap.add_argument("--local", default="/content/g2_local")
    ap.add_argument("--builder", required=True)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--positions", type=int, default=300_000)
    ap.add_argument("--actor-nodes", type=int, default=160)
    ap.add_argument("--labels", type=int, default=100_000)
    ap.add_argument("--sf-nodes", type=int, default=250_000)
    ap.add_argument("--hot-frac", type=float, default=0.25)
    ap.add_argument("--hot-passes", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--games-0search", type=int, default=2000)
    ap.add_argument("--games-puct", type=int, default=400)
    ap.add_argument("--eval-nodes", type=int, default=400)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    py, rd = sys.executable, args.round_dir
    ncpu = os.cpu_count() or 2
    workers = args.workers or max(1, ncpu - 1)
    this = int(os.path.basename(rd.rstrip("/")).replace("round", ""))
    os.makedirs(rd, exist_ok=True)
    os.makedirs(args.local, exist_ok=True)

    # Gốc của vòng không được đổi giữa chừng (dữ liệu và phép so đều gắn với nó)
    meta_path = f"{rd}/round.json"
    meta = {"base": args.base, "actor_nodes": args.actor_nodes, "sf_nodes": args.sf_nodes}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        if old["base"] != args.base:
            raise SystemExit(f"LỖI: vòng này đã bắt đầu với gốc {old['base']}, không phải {args.base}. Dùng ROUND khác.")
    else:
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
    base = f"{args.local}/base.pt"
    shutil.copyfile(args.base, base)

    stage("1/4 Thu thế cờ (puct tự chơi + đấu Stockfish)")
    if os.path.exists(f"{rd}/selected.jsonl"):
        print("Đã xong, bỏ qua")
    else:
        sh([py, "scripts/collect_positions.py", "--ckpt", base, "--out", f"{rd}/games",
            "--openings", f"{args.golden}/train_*.parquet", "--positions", str(args.positions),
            "--nodes", str(args.actor_nodes), "--workers", str(workers), "--stockfish", args.stockfish,
            "--seed", str(this)]
           + (["--syzygy", args.syzygy] if args.syzygy else []))

    stage("2/4 Stockfish chấm nhãn")
    if os.path.exists(f"{rd}/parquet_train/manifest.json") and os.path.exists(f"{rd}/parquet_val/manifest.json"):
        print("Đã xong, bỏ qua")
    else:
        sh([py, "scripts/sf_label.py", "--games", f"{rd}/games", "--out", rd, "--builder", args.builder,
            "--stockfish", args.stockfish, "--labels", str(args.labels), "--sf-nodes", str(args.sf_nodes),
            "--workers", str(ncpu)])

    stage("3/4 Tinh chỉnh (golden + dữ liệu nóng)")
    new_drive = f"{rd}/train/ckpt_v4_phase1_final.pt"
    hot = f"{args.local}/hot"
    shutil.rmtree(hot, ignore_errors=True)
    os.makedirs(hot)
    # Dữ liệu nóng = mọi vòng tới vòng này; val = vòng này. Chia theo băm khai cuộc nên val không trùng train của vòng cũ
    for r in range(1, this + 1):
        for p in glob.glob(f"{os.path.dirname(rd.rstrip('/'))}/round{r}/parquet_train/train_*.parquet"):
            shutil.copyfile(p, f"{hot}/train_r{r}_{os.path.basename(p)}")
    for p in glob.glob(f"{rd}/parquet_val/val_*.parquet"):
        shutil.copyfile(p, f"{hot}/{os.path.basename(p)}")
    if os.path.exists(new_drive):
        print("Đã xong, bỏ qua")
    else:
        from train_phase1 import count_rows
        n_hot = count_rows(f"{hot}/train_*.parquet")
        steps = math.ceil(n_hot * args.hot_passes / (args.hot_frac * args.batch_size * args.grad_accum))
        sh([py, "train_phase1.py", "--train-parquet", f"{args.golden}/train_*.parquet",
            "--val-parquet", f"{args.golden}/val_*.parquet", "--hot-parquet", f"{hot}/train_*.parquet",
            "--hot-val-parquet", f"{hot}/val_*.parquet", "--hot-frac", str(args.hot_frac),
            "--init-from", base, "--resume", "auto", "--out-dir", f"{rd}/train", "--preset", "pro",
            "--batch-size", str(args.batch_size), "--grad-accum", str(args.grad_accum), "--max-steps", str(steps),
            "--lr", str(args.lr), "--min-lr", str(args.lr / 10), "--warmup-steps", str(min(100, steps // 5)),
            "--rewarm-steps", "0", "--precision", "bf16", "--num-workers", str(max(2, ncpu - 2)), "--log-every", "50",
            "--val-every", "250", "--val-batches", "40", "--val-at-start", "--save-every", "250", "--keep-last", "1",
            "--seed", str(2026 + this), "--brain-states", "sampled"] + ([] if args.no_compile else ["--compile"]))

    stage("4/4 Đo model mới với gốc")
    new = f"{args.local}/new.pt"
    shutil.copyfile(new_drive, new)
    if not os.path.exists(f"{rd}/eval_offline.json"):
        sh([py, "scripts/eval_offline.py", base, new, "--data", f"golden={args.golden}/val_*.parquet",
            "--data", f"hot={hot}/val_*.parquet", "--out", f"{rd}/eval_offline.json"])
    common = [py, "eval_arena.py", "--ckpt-a", new, "--ckpt-b", base, "--openings", "book", "--workers", str(workers)]
    if not os.path.exists(f"{rd}/eval_0search.json"):
        sh(common + ["--mode-a", "0-search", "--mode-b", "0-search", "--games", str(args.games_0search), "--pgn-out", "",
                     "--result-json", f"{rd}/eval_0search.json"])
    if not os.path.exists(f"{rd}/eval_puct.json"):
        sh(common + ["--mode-a", "puct", "--mode-b", "puct", "--nodes-a", str(args.eval_nodes), "--nodes-b",
                     str(args.eval_nodes), "--games", str(args.games_puct), "--pgn-out", f"{rd}/arena_puct.pgn",
                     "--result-json", f"{rd}/eval_puct.json"] + (["--syzygy", args.syzygy] if args.syzygy else []))
    verdict(rd)
    print(f"\nModel mới: {new_drive}\n>>> XONG VÒNG G2", flush=True)


if __name__ == "__main__":
    main()
