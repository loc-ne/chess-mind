"""
G3 trọn gói: train Brain lặp + head WDL trên bàn cờ thật -> đo -> chọn cấu hình search -> đấu model gốc -> ladder Stockfish.
Chạy bởi colab_g3.py. Mỗi giai đoạn ghi một file vào --out-dir (trên Drive); chạy lại cùng lệnh thì làm tiếp chỗ dở.
Muốn làm lại một giai đoạn thì xóa file của nó (train/ hoặc *.json).

Mọi trận giữa các cấu hình tốc độ khác nhau đều chia nodes theo tốc độ ĐO ĐƯỢC trên GPU này => công bằng theo thời gian.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))
from g2_pipeline import elo_line, stage  # noqa: E402

OOM_EXIT, COMPILE_EXIT = 3, 4  # mã thoát của train_g3.py khi hết VRAM / torch.compile hỏng


TIMEOUT = -999


def run(cmd: list, timeout=None) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    p = subprocess.Popen(cmd, cwd=CODE, env=env, start_new_session=timeout is not None)
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:  # dừng cả nhóm: arena con và Stockfish
        if hasattr(os, "killpg"):
            os.killpg(p.pid, signal.SIGKILL)
        else:
            p.kill()
        p.wait()
        return TIMEOUT


def sh(cmd: list):
    rc = run(cmd)
    if rc != 0:
        raise SystemExit(f"LỖI (exit {rc}): {cmd[1]} — sửa rồi chạy lại cell để tiếp tục")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def auto_batch() -> int:
    """Batch theo VRAM. Hết VRAM thì train() tự hạ một nửa."""
    import torch
    gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if torch.cuda.is_available() else 0
    return 256 if gb >= 38 else 128 if gb >= 20 else 64


def train(args, base: str, hot: str):
    bs = args.batch_size or auto_batch()
    compile_ = not args.no_compile
    while True:
        cmd = [sys.executable, "train_g3.py", "--init-from", base, "--train-parquet", f"{args.golden}/train_*.parquet",
               "--val-parquet", f"{args.golden}/val_*.parquet", "--out-dir", f"{args.out_dir}/train",
               "--epochs", str(args.epochs), "--batch-size", str(bs), "--grad-accum", str(max(1, args.eff_batch // bs)),
               "--num-workers", str(max(2, (os.cpu_count() or 2) - 2)), "--save-every", str(args.save_every),
               "--val-every", str(args.val_every), "--lr", str(args.lr)]
        if hot:
            cmd += ["--hot-parquet", f"{hot}/train_*.parquet", "--hot-val-parquet", f"{hot}/val_*.parquet"]
        if args.max_steps:
            cmd += ["--max-steps", str(args.max_steps)]
        rc = run(cmd + (["--compile"] if compile_ else []))
        if rc == 0:
            return
        if rc == COMPILE_EXIT and compile_:
            compile_ = False
            print("torch.compile không chạy được => train không compile (chậm hơn)", flush=True)
            continue
        if rc != OOM_EXIT or bs <= 16:
            raise SystemExit(f"LỖI (exit {rc}): train_g3.py — sửa rồi chạy lại cell để tiếp tục")
        bs //= 2
        print(f"Hết VRAM => batch {bs}, gấp đôi grad-accum", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Checkpoint gốc (G2 vòng 1)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--golden", default="")
    ap.add_argument("--hot-dir", default="", help="Thư mục g2/round<N> chứa parquet_train, parquet_val")
    ap.add_argument("--local", default="/content/g3_local")
    ap.add_argument("--stockfish", default="/usr/games/stockfish", help="Ladder: bản apt, cùng thước với mốc 2965")
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = theo VRAM")
    ap.add_argument("--eff-batch", type=int, default=1024)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--trained", default="", help="Bỏ qua train: dùng luôn checkpoint G3 này (đấu ở máy khác)")
    ap.add_argument("--skip-offline", action="store_true", help="Bỏ phần đo trên tập val (máy không có dữ liệu golden)")
    ap.add_argument("--workers", type=int, default=1, help="Số tiến trình mỗi trận (Kaggle T4 x2: 2, mỗi GPU một tiến trình)")
    ap.add_argument("--hours", type=float, default=0, help="Tự dừng gọn sau ngần ấy giờ; chạy lại thì làm tiếp")
    ap.add_argument("--games-0search", type=int, default=2000)
    ap.add_argument("--games-config", type=int, default=400)
    ap.add_argument("--games-final", type=int, default=600)
    ap.add_argument("--nodes", type=int, default=400, help="nodes/nước của các trận chọn cấu hình và trận với gốc")
    ap.add_argument("--ladder-elo", default="2600,2900,3100")
    ap.add_argument("--ladder-elo-1s", default="2900,3100")
    ap.add_argument("--ladder-games", type=int, default=50)
    ap.add_argument("--ladder-games-1s", type=int, default=100)
    ap.add_argument("--ladder-nodes", type=int, default=1400)
    ap.add_argument("--sf-movetime", type=float, default=1.0)
    ap.add_argument("--sf-workers", type=int, default=0)
    args = ap.parse_args()
    py, rd, t_start = sys.executable, args.out_dir, time.time()
    sf_workers = args.sf_workers or max(1, (os.cpu_count() or 2) - 2)
    os.makedirs(rd, exist_ok=True)
    os.makedirs(args.local, exist_ok=True)

    meta = f"{rd}/run.json"
    if os.path.exists(meta):
        old = load_json(meta)["base"]
        if old != args.base:
            raise SystemExit(f"LỖI: thư mục này đã bắt đầu với gốc {old}, không phải {args.base}")
    else:
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"base": args.base}, f)
    base, new = f"{args.local}/base.pt", f"{args.local}/g3.pt"
    shutil.copyfile(args.base, base)

    hot = ""
    if args.hot_dir and glob.glob(f"{args.hot_dir}/parquet_train/train_*.parquet"):
        hot = f"{args.local}/hot"
        shutil.rmtree(hot, ignore_errors=True)
        os.makedirs(hot)
        for p in glob.glob(f"{args.hot_dir}/parquet_train/train_*.parquet") + glob.glob(f"{args.hot_dir}/parquet_val/val_*.parquet"):
            shutil.copyfile(p, f"{hot}/{os.path.basename(p)}")
    elif args.hot_dir:
        raise SystemExit(f"LỖI: không thấy dữ liệu nóng trong {args.hot_dir}")

    stage("1/6 Train G3")
    final = args.trained or f"{rd}/train/ckpt_g3_final.pt"
    if os.path.exists(final):
        print("Đã xong, bỏ qua")
    else:
        train(args, base, hot)
    shutil.copyfile(final, new)

    def arena(name: str, a: str, b: str = None, mode="puct", games=0, extra=()):
        """Một trận, ghi <name>.json; đã có thì bỏ qua. Trả (elo, ±95%, trận)."""
        out = f"{rd}/{name}.json"
        if not os.path.exists(out):
            cmd = [py, "eval_arena.py", "--ckpt-a", a, "--mode-a", mode, "--games", str(games), "--pgn-out", f"{rd}/{name}.pgn",
                   "--result-json", out + ".tmp", "--workers", str(args.workers), *map(str, extra)]
            if b:
                cmd += ["--ckpt-b", b, "--mode-b", mode, "--openings", "book"]
            if mode == "puct" and args.syzygy:
                cmd += ["--syzygy", args.syzygy]
            left = args.hours * 3600 - (time.time() - t_start) if args.hours else None
            rc = run(cmd, left) if left is None or left > 60 else TIMEOUT
            if rc == TIMEOUT:
                print(f"\n>>> HẾT GIỜ khi đang ở trận {name}. Các trận đã xong được giữ; chạy lại để làm tiếp.", flush=True)
                raise SystemExit(0)
            if rc != 0:
                raise SystemExit(f"LỖI (exit {rc}): trận {name}")
            os.replace(out + ".tmp", out)
        r = elo_line(out)
        print(f">>> {name}: Elo {r[0]:+.1f} ±{r[1]:.1f} (W{r[2]['w']} D{r[2]['d']} L{r[2]['l']})", flush=True)
        return r

    stage("2/6 Đo trên tập val và đo tốc độ")
    if not args.skip_offline and not os.path.exists(f"{rd}/eval_offline.json"):
        sh([py, "scripts/eval_offline.py", base, f"{new}@1", f"{new}@2", "--data", f"golden={args.golden}/val_*.parquet",
            "--out", f"{rd}/eval_offline.json"] + (["--data", f"hot={hot}/val_*.parquet"] if hot else []))
    # Đo lại mỗi lần chạy cell: runtime mới có thể là GPU khác. Trận đã đấu xong thì giữ nguyên
    bench_path = f"{args.local}/bench.json"
    sh([py, "scripts/bench_g3.py", "--base", base, "--new", new, "--out", bench_path]
       + (["--syzygy", args.syzygy] if args.syzygy else []))
    bench = load_json(bench_path)

    def budget(n: int, key: str, ref: str) -> int:
        """Số nodes của cấu hình key trong đúng thời gian cấu hình ref đi n nodes."""
        return max(16, round(n * bench[key] / bench[ref]))

    stage("3/6 Không search: G3 với gốc (chất lượng thuần của mạng)")
    for r in (1, 2):
        arena(f"m0_rounds{r}", new, base, "0-search", args.games_0search, ["--rounds-a", r])

    stage("4/6 Chọn cấu hình search cho G3")
    elo_r, _, _ = arena("m1_rounds2_vs_1", new, new, games=args.games_config, extra=[
        "--rounds-a", 2, "--rounds-b", 1, "--nodes-a", budget(args.nodes, "new2", "new1"), "--nodes-b", args.nodes])
    rounds = 2 if elo_r > 0 else 1
    elo_w, _, _ = arena("m2_wdl", new, new, games=args.games_config, extra=[
        "--rounds-a", rounds, "--rounds-b", rounds, "--wdl-mix-a", 0.5, "--nodes-a", args.nodes, "--nodes-b", args.nodes])
    mix = 0.5 if elo_w > 0 else 0.0
    print(f">>> Cấu hình G3: Brain {rounds} vòng, WDL mix {mix}", flush=True)

    stage("5/6 G3 với gốc, cùng thời gian nghĩ")
    vs = arena("m3_vs_base", new, base, games=args.games_final, extra=[
        "--rounds-a", rounds, "--wdl-mix-a", mix, "--nodes-a", budget(args.nodes, f"new{rounds}", "base"), "--nodes-b", args.nodes])
    win = vs[0] > 0
    best = new if win else base
    cfg = ["--rounds-a", rounds, "--wdl-mix-a", mix] if win else []
    print(f">>> Đem đi ladder: {'G3' if win else 'model GỐC (G3 không mạnh hơn)'}", flush=True)

    stage("6/6 Ladder Stockfish")
    from eval_arena import rating_from_ladder
    sf = ["--stockfish-path", args.stockfish, "--sf-movetime", args.sf_movetime, "--sf-workers", sf_workers]
    one_s = f"{rd}/nodes_1s.json"  # giữ một ngân sách cho cả ladder dù runtime đổi giữa chừng
    if not os.path.exists(one_s):
        sh([py, "scripts/bench_g3.py", "--final", best, "--rounds", str(rounds if win else 1), "--wdl-mix", str(mix if win else 0.0),
            "--vl", str(bench["vl"]), "--out", one_s] + (["--syzygy", args.syzygy] if args.syzygy else []))
    real = load_json(one_s)
    report = []
    for tag, nodes, vl, elos, games in (("1400", args.ladder_nodes, 32, args.ladder_elo, args.ladder_games),
                                        ("1s", real["nodes"], real["vl"], args.ladder_elo_1s, args.ladder_games_1s)):
        rows = []
        for e in elos.split(","):
            _, _, m = arena(f"sf_{tag}_{e}", best, games=games,
                            extra=[*cfg, "--stockfish-elo", e, "--nodes-a", nodes, "--vl-batch", vl, *sf])
            rows.append((int(m["name_b"].split("=")[1].rstrip("]")), m["w"], m["d"], m["l"]))
        report.append((tag, nodes, rows, rating_from_ladder(rows)))

    print(f"\n{'=' * 90}\nKẾT QUẢ G3\n{'=' * 90}")
    off = f"{rd}/eval_offline.json"
    for k, r in (load_json(off) if os.path.exists(off) else {}).items():
        name, i = k.split("/")
        d, c = r["delta"], r["ci"]
        print(f"  {name:<7} nghĩ {i} vòng so với gốc: regret {d[0]:+.4f} ±{c[0]:.4f} | MAE value {d[1]:+.4f} ±{c[1]:.4f}  (âm = tốt hơn)")
    for n in ("m0_rounds1", "m0_rounds2", "m1_rounds2_vs_1", "m2_wdl", "m3_vs_base"):
        e, c, m = elo_line(f"{rd}/{n}.json")
        print(f"  {n:<16} Elo {e:+6.1f} ±{c:.1f}  (W{m['w']} D{m['d']} L{m['l']})")
    for tag, nodes, rows, (r, ci) in report:
        what = "cùng thước mốc cũ 2965" if tag == "1400" else f"1 giây/nước thật trên {real['gpu']}"
        print(f"  ELO {nodes} nodes/nước ({what}): {r:.0f} ± {ci:.0f}   " +
              ", ".join(f"SF{e} {w}-{d}-{l}" for e, w, d, l in rows))
    lo, mid = report[1][3][0] - report[1][3][1], report[1][3][0]
    print("  => " + ("ĐẠT 3000+ (cả cận dưới của sai số)" if lo >= 3000 else
                     "Ước lượng trên 3000 nhưng sai số còn chạm dưới 3000" if mid >= 3000 else "CHƯA đạt 3000"))
    if all(w + .5 * d > .9 * (w + d + l) for _, w, d, l in report[1][2]):
        print("  Lưu ý: điểm trên 90% ở mọi mức, ước lượng Elo kém tin cậy.")
    print(f"\nModel: {final if win else args.base}\nCấu hình đấu: " + (f"--rounds-a {rounds} --wdl-mix-a {mix}" if win else "mặc định") +
          "\n>>> XONG G3", flush=True)


if __name__ == "__main__":
    main()
