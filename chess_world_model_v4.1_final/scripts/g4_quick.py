"""Đọc kết quả thử nhanh G4 (quick_g4.py): module nghĩ lại (4.1 gốc, nền của 4.2) có chọn nước đúng hơn không, và cắt nhánh (4.3) còn chỗ ăn không.
  python scripts/g4_quick.py --ckpt G3.pt --out DIR      (DIR/test/data_*.npz, DIR/train/mod_{latent,scalar}.pt)"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chess_wm.rethink import Rethinker, base_logits, board_latents  # noqa: E402
from scripts.g4_rethink import KEYS, load_search, regret_at  # noqa: E402


def ci(d):
    return float(d.mean()), 1.96 * float(d.std()) / len(d) ** 0.5


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.wdl_mix, args.syzygy, args.shard = 0.5, "", "chấm"
    files = [x for x in sorted(glob.glob(f"{args.out}/test/data_*.npz")) if ".tmp" not in x]
    z = [np.load(x) for x in files]
    d = {k: torch.from_numpy(np.concatenate([f[k] for f in z])) for k in (*KEYS, "p", "known", "best", "snap")}
    lo, hi = int(d["snap"].min()), int(d["snap"].max())
    at = {s: {k: v[d["snap"] == s] for k, v in d.items()} for s in (lo, hi)}   # cùng thứ tự thế ở hai lần chụp
    use = ((at[lo]["aid"] >= 0).sum(1) >= 2) & ((at[hi]["aid"] >= 0).sum(1) >= 2)
    a, b = ({k: v[use] for k, v in at[s].items()} for s in (lo, hi))
    r0, r1 = ((x["best"] - x["p"][:, 0]).clamp(min=0) for x in (a, b))
    print(f"\n=== {len(r0)} thế G3 chưa học | regret càng thấp càng tốt ===")
    print(f"  {'cách':<34}{'regret':>9}{'so với mốc':>20}{'đổi nước':>10}{'tốt hơn':>9}{'kém hơn':>9}")
    print(f"  {f'search {lo} nodes (mốc)':<34}{r0.mean():>9.4f}")
    m, c = ci(r1 - r0)
    gain2 = -m / float(r0.mean())
    print(f"  {f'search {hi} nodes':<34}{r1.mean():>9.4f}{f'{m / float(r0.mean()):+.1%} ±{c / float(r0.mean()):.1%}':>20}")
    model, s, dev = load_search(args)
    res = {}
    for name, what in (("scalar", "nghĩ lại, chỉ xem con số"), ("latent", "nghĩ lại, xem cả thế cờ")):
        ck = torch.load(f"{args.out}/train/mod_{name}.pt", map_location="cpu", weights_only=False)
        net = Rethinker(**ck["args"])
        net.load_state_dict(ck["model"])
        net.to(dev).eval()
        lg = []
        with torch.no_grad():
            for i in range(0, len(r0), 64):
                x = {k: a[k][i:i + 64].to(dev) for k in KEYS}
                zt = None
                if name == "latent":
                    with torch.autocast(dev.type, dtype=s.amp_dtype, enabled=s.amp):
                        zt = board_latents(model, x)
                    zt = zt.float()
                lg.append(net(zt, x["mask"], x["aid"], x["stat"], x["root_v"]).cpu())
        r, _, ch = regret_at(torch.cat(lg), base_logits(a["stat"], a["aid"]), a["p"], a["best"], ck["play"]["margin"])
        m, c = ci(r - r0)
        res[name] = (m, c)
        print(f"  {what:<34}{r.mean():>9.4f}{f'{m / float(r0.mean()):+.1%} ±{c / float(r0.mean()):.1%}':>20}{ch.float().mean():>10.1%}"
              f"{(r < r0 - .005).float().mean():>9.1%}{(r > r0 + .005).float().mean():>9.1%}")
    top = a["p"].masked_fill(a["aid"] < 0, -1).max(1).values
    print(f"  {'trần: chọn đúng nhất trong 4 nước':<34}{(a['best'] - top).clamp(min=0).mean():>9.4f}")
    n = a["stat"][..., 0]
    w2, w3 = (1 - n[:, :k].sum(1) / lo for k in (2, 3))
    print(f"\n=== 4.3 cắt nhánh ===\n  Nodes rơi ngoài 2 nước đầu: {w2.clamp(0, 1).mean():.0%} | ngoài 3 nước đầu: {w3.clamp(0, 1).mean():.0%}"
          f"\n  Trần ước lượng (cắt hoàn hảo, dồn hết cho 2 nước đầu): giảm regret ~{gain2 * np.log2(1 / max(0.05, 1 - float(w2.clamp(0, 1).mean()))):.0%}")
    ok = [k for k, (m, c) in res.items() if m + c < 0]
    print("\n=> 4.1 gốc: " + ("CÓ TÁC DỤNG vượt sai số: làm bản đủ rồi 4.2" if ok else
                              "CHƯA THẤY tác dụng vượt sai số ở bản thử nhanh này") +
          ("; bản xem thế cờ hơn hẳn mốc => 4.2 có cơ sở" if "latent" in ok else ""), flush=True)


if __name__ == "__main__":
    main()
