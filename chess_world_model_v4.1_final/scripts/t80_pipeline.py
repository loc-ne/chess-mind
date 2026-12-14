"""Train G3 trên test80 theo từng mốc (mặc định 5M rồi 50M thế, đều bắt đầu từ G3) và đo bằng nhãn Stockfish trên thế chưa học.
Mốc đầu không giảm được regret thì dừng, không đốt tiếp giờ A100. Chạy bởi colab_t80.py; chạy lại = làm tiếp."""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--t80", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--hot-val", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="5,50", help="triệu thế")
    ap.add_argument("--force", action="store_true", help="Không dừng dù mốc trước không hơn G3")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    run = lambda cmd: subprocess.run([sys.executable, *cmd], cwd=ROOT).returncode
    for i, m in enumerate(sizes):
        d = f"{a.out}/{m}m"
        os.makedirs(d, exist_ok=True)
        final, res = f"{d}/ckpt_t80_{m}m.pt", f"{d}/offline.json"
        print(f"\n===== {m} TRIỆU THẾ =====", flush=True)
        bs, acc, comp = 1024, 2, ["--compile"]
        val = ["--val-every", "500" if m <= 10 else "1000", "--val-sf", f"golden={a.golden}/val_*.parquet"] + (["--val-sf", f"nong={a.hot_val}"] if a.hot_val else [])
        while not os.path.exists(final):
            rc = run(["train_t80.py", "--init-from", a.base, "--t80", a.t80, "--limit", str(m * 10 ** 6), "--golden", f"{a.golden}/train_*.parquet",
                      "--out-dir", d, "--name", os.path.basename(final), "--batch-size", str(bs), "--golden-batch", str(bs // 8), "--grad-accum", str(acc), *comp, *val])
            if rc == 3 and bs > 256:
                bs, acc = bs // 2, acc * 2
                print(f">>> Hết VRAM: chạy tiếp với batch {bs} x {acc}", flush=True)
            elif rc:
                raise SystemExit(f"LỖI: train dừng với mã {rc}. Chạy lại cell để tiếp tục từ checkpoint gần nhất")
        if not os.path.exists(res):
            data = ["--data", f"golden={a.golden}/val_*.parquet"] + (["--data", f"hot={a.hot_val}"] if a.hot_val else [])
            if run(["scripts/eval_offline.py", a.base, final, *data, "--out", res]):
                raise SystemExit("LỖI: đo offline hỏng")
        with open(res) as f:
            r = json.load(f)
        better = False
        for k, v in r.items():
            x, ci = v["delta"], v["ci"]
            better |= x[0] < -ci[0]
            print(f">>> {m}M, tập {k.split('/')[0]}: regret {x[0]:+.4f} ±{ci[0]:.4f}, sai số value {x[1]:+.4f} ±{ci[1]:.4f} (âm = tốt hơn G3)", flush=True)
        worse = any(v["delta"][0] > v["ci"][0] for v in r.values())
        if i + 1 < len(sizes) and (worse or not better) and not a.force:
            print(f">>> DỪNG: {m}M thế không giảm regret rõ ràng so với G3, chưa nên đốt tiếp A100. Muốn chạy luôn: FORCE = True", flush=True)
            return
    print("\n>>> XONG. Regret tốt hơn CHƯA phải Elo: đấu với G3 (600 ván) rồi mới kết luận.", flush=True)


main()
