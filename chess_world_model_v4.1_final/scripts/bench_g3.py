"""Đo số nodes MỘT ván nghĩ được trong 1 giây trên GPU này (search Rust), để quy đổi ngân sách công bằng theo thời gian.

  python scripts/bench_g3.py --base BASE.pt --new G3.pt --out bench.json
Ghi {"base": nodes/s, "new1": ..., "new2": ...} đo cùng một vl_batch, và "vl".
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_search import make_positions  # noqa: E402
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT  # noqa: E402


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def nps(model, device, rounds, vl, positions, seconds=1.0, syzygy=None, wdl_mix=0.0, compile_model="") -> float:
    """Trung bình nodes/s khi nghĩ đúng `seconds` giây mỗi nước, một ván một lúc, cache xóa trước mỗi nước."""
    s = GroundedPUCT(model, device, vl_batch=vl, rounds=rounds, syzygy_path=syzygy, backend="rust", wdl_mix=wdl_mix,
                     compile_model=compile_model)
    s.pick_precision()
    s.warmup()
    s.search(positions[:1], nodes=512)
    n = t = 0.0
    for b in positions:
        s.clear_cache()
        r = s.search([b], movetime=seconds)[0]
        n, t = n + r.stats.nodes, t + r.stats.seconds
    return n / t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--new")
    ap.add_argument("--final", help="Chỉ đo model này ở cấu hình thi đấu (thử cả torch.compile), ghi số nodes của 1 giây")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--wdl-mix", type=float, default=0.0)
    ap.add_argument("--vl", type=int, default=64)
    ap.add_argument("--syzygy", default=None)
    ap.add_argument("--positions", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos = make_positions(args.positions, seed=7)
    if args.final:
        m, speed = load(args.final, device), {}
        for mode in ("", "default", "reduce-overhead"):
            try:
                speed[mode] = nps(m, device, args.rounds, args.vl, pos, syzygy=args.syzygy, wdl_mix=args.wdl_mix, compile_model=mode)
                print(f"  compile={mode or 'không'}: {speed[mode]:.0f} nodes/s", flush=True)
            except Exception as e:  # compile chỉ để nhanh hơn: hỏng thì bỏ qua
                if not mode:
                    raise
                print(f"  compile={mode}: không chạy được ({type(e).__name__})", flush=True)
        mode = max(speed, key=speed.get)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"nodes": int(speed[mode]), "compile": mode, "vl": args.vl, "all": speed,
                       "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}, f, indent=1)
        return
    base = load(args.base, device)
    r64, r128 = (nps(base, device, 1, vl, pos, syzygy=args.syzygy) for vl in (64, 128))
    vl = 128 if r128 > 1.25 * r64 else 64  # gom lá lớn làm search kém chính xác hơn: chỉ dùng khi nhanh hơn rõ
    res = {"vl": vl, "base": r128 if vl == 128 else r64, "base_vl64": r64, "base_vl128": r128,
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    del base
    new = load(args.new, device)
    for r in range(1, new.cfg.brain_rounds + 1):
        res[f"new{r}"] = nps(new, device, r, vl, pos, syzygy=args.syzygy)
    t = time.strftime("%H:%M")
    print(f"{t} | {res['gpu']} | vl_batch {vl} | nodes/s khi nghĩ 1 ván: " +
          ", ".join(f"{k} {v:.0f}" for k, v in res.items() if isinstance(v, float)), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
