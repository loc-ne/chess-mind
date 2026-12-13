"""Đọc kết quả thử nhanh G4 (quick_g4.py): các bản module nghĩ lại (4.1 gốc, 4.2) có chọn nước đúng hơn không.
  python scripts/g4_quick.py --ckpt G3.pt --out DIR      (DIR/test/data_*.npz, DIR/train/mod_*.pt)"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chess_wm.rethink import Rethinker, base_logits, run_module  # noqa: E402
from scripts.g4_rethink import KEYS, load_search, regret_at  # noqa: E402


def ci(d):
    return float(d.mean()), 1.96 * float(d.std()) / len(d) ** 0.5


NAMES = {"scalar": "4.1 chỉ xem con số", "latent": "4.1 xem thế cờ (2 nước)", "deep": "4.2a đọc cả biến (6 nước)", "brain": "4.2b đọc biến + Brain nghĩ lại"}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.wdl_mix, args.syzygy, args.shard = 0.5, "", "chấm"
    files = [x for x in sorted(glob.glob(f"{args.out}/test/data_*.npz")) if ".tmp" not in x]
    z = [np.load(x) for x in files]
    a = {k: torch.from_numpy(np.concatenate([f[k] for f in z])) for k in (*KEYS, "line", "p", "best")}
    use = (a["aid"] >= 0).sum(1) >= 2
    a = {k: v[use] for k, v in a.items()}
    r0 = (a["best"] - a["p"][:, 0]).clamp(min=0)
    b0 = float(r0.mean())
    pct = lambda d: (lambda m, c: f"{m / b0:+.1%} ±{c / b0:.1%}")(*ci(d))
    model, s, dev = load_search(args)
    R = {}
    print(f"\n=== {len(r0)} thế G3 chưa học | regret càng thấp càng tốt ===")
    print(f"  {'cách':<32}{'regret':>9}{'so với search':>18}{'so với 4.1':>18}{'đổi nước':>10}{'tốt hơn':>9}{'kém hơn':>9}")
    print(f"  {'search (mốc)':<32}{b0:>9.4f}")
    for name, what in NAMES.items():
        p = f"{args.out}/train/mod_{name}.pt"
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = Rethinker(**ck["args"])
        net.load_state_dict(ck["model"])
        net.to(dev).eval()
        lg = []
        with torch.no_grad():
            for i in range(0, len(r0), 64):
                x = {k: a[k][i:i + 64].to(dev) for k in (*KEYS, "line")}
                lg.append(run_module(net, model, x, s.use_history, s.amp_dtype if s.amp else None).float().cpu())
        r, _, ch = regret_at(torch.cat(lg), base_logits(a["stat"], a["aid"]), a["p"], a["best"], ck["play"]["margin"])
        R[name] = r
        vs = pct(r - R["latent"]) if "latent" in R and name != "latent" else ""
        print(f"  {what:<32}{r.mean():>9.4f}{pct(r - r0):>18}{vs:>18}{ch.float().mean():>10.1%}"
              f"{(r < r0 - .005).float().mean():>9.1%}{(r > r0 + .005).float().mean():>9.1%}")
    top = a["p"].masked_fill(a["aid"] < 0, -1).max(1).values
    print(f"  {'trần: chọn đúng nhất trong 4 nước':<32}{(a['best'] - top).clamp(min=0).mean():>9.4f}")
    win = min((k for k in R), key=lambda k: float(R[k].mean()))
    with open(f"{args.out}/quick.json", "w", encoding="utf-8") as f:
        json.dump({"pick": win if float(R[win].mean()) < b0 else None, "search": b0, "regret": {k: float(v.mean()) for k, v in R.items()}}, f)
    big = [k for k in ("deep", "brain") if k in R and sum(ci(R[k] - R["latent"])) < 0]
    good = [k for k in ("deep", "brain") if k in R and sum(ci(R[k] - r0)) < 0]
    print("\n=> 4.2: " + (f"HƠN 4.1 vượt sai số ({', '.join(NAMES[k] for k in big)}): làm bản đủ" if big else
                         "giúp được search, nhưng CHƯA hơn 4.1 vượt sai số" if good else "chưa thấy tác dụng vượt sai số"), flush=True)


if __name__ == "__main__":
    main()
