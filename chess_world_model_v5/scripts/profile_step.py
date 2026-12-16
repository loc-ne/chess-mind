"""Đo thời gian TỪNG PHẦN của một bước train_v5 (sau khởi động) để biết nút thắt.  python scripts/profile_step.py --t80 DIR"""
from __future__ import annotations
import argparse, copy, os, sys, time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_v5  # noqa: E402
from chess_v5.config import make_config  # noqa: E402
from chess_v5.features import mirror_batch_gpu  # noqa: E402
from chess_v5.losses import V5LossSuite  # noqa: E402
from chess_v5.model import ChessModelV5  # noqa: E402
from chess_v5.optim import MuonAdamW  # noqa: E402
from chess_v5.t80 import unpack_ctx  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t80", required=True)
    ap.add_argument("--preset", default="pro_v2")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--flag", action="append", default=[])
    ap.add_argument("--torch-prof", action="store_true")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    cast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    cfg = make_config(a.preset, **train_v5.parse_flags(a.flag))
    torch.manual_seed(1)
    model = ChessModelV5(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    crit = V5LossSuite().to(dev)
    opt = MuonAdamW(model, width_mult=cfg.width_mult, use_mup=cfg.use_mup)
    fmodel = torch.compile(model, dynamic=True) if a.compile else model
    fema = torch.compile(ema, dynamic=True) if a.compile else ema
    take, n, w = train_v5.discover_shards([a.t80], 200_000)
    rows = train_v5.load_shards_in_ram(take, n, w)
    rng = np.random.default_rng(0)
    T = defaultdict(float)

    def tick(name, t):
        torch.cuda.synchronize()
        now = time.time()
        T[name] += now - t
        return now

    total = 1000                                   # bước 300/1000 => Bellman [C] (sau 15%) và lật gương [B] (sau 10%) đều bật
    for s in range(a.warmup + a.steps):
        if s == a.warmup:
            T.clear()
            t_all = time.time()
        torch.cuda.synchronize()
        t = time.time()
        raw = torch.from_numpy(rows[rng.integers(0, len(rows), a.batch_size)]).to(dev)
        b = unpack_ctx(raw)
        t = tick("1 nạp + unpack", t)
        b = train_v5.attach_rust_features(b, cfg)
        t = tick("2 Rust (tấn công, nước, khái niệm)", t)
        b, _ = mirror_batch_gpu(b, prob=0.5)
        t = tick("3 lật gương batch", t)
        opp_pi, opp_idx = None, None
        if cfg.threat_mode != "none":
            opp_pi, opp_idx = train_v5.compute_null_move_opp_targets(fema, b, cfg, torch.arange(a.batch_size // 5, device=dev), cast=cast)
        t = tick("4 [F] nhãn nước rỗng (EMA)", t)
        with cast():
            out = train_v5.forward_model_from_batch(fmodel, b, cfg, training=True, return_aux=True)
        t = tick("5 forward chính", t)
        loss, _ = crit.compute_leela_loss(out=out, batch=b, step=300, total_steps=total, ema_model=fema, use_history=cfg.use_history,
                                          use_attack_bias=cfg.use_attack_bias, opp_pi_targets=opp_pi, opp_sub_idx=opp_idx, cast=cast)
        t = tick("6 loss (gồm Bellman [C] EMA)", t)
        elig = torch.nonzero(b["castling"].sum(-1) == 0).squeeze(-1)[: a.batch_size // 10]
        sub = {k: (v[elig] if torch.is_tensor(v) and v.shape[0] == a.batch_size else v) for k, v in b.items()}
        sf, _ = mirror_batch_gpu(sub, prob=1.0)
        with cast():
            of = train_v5.forward_model_from_batch(fmodel, sf, cfg, training=True, return_aux=False)
        loss = loss + 0.08 * (of["policy_logits"].float().logsumexp(-1).mean() * 0)
        t = tick("7 [B] forward lật gương", t)
        loss.backward()
        t = tick("8 backward", t)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        t = tick("9 optimizer (Muon + AdamW)", t)
        with torch.no_grad():
            torch._foreach_lerp_([q.data for q in ema.parameters()], [p.data for p in model.parameters()], 0.001)
        t = tick("10 EMA", t)
    dt = time.time() - t_all
    if a.torch_prof:
        from torch.profiler import profile, ProfilerActivity
        raw = torch.from_numpy(rows[:a.batch_size]).to(dev)
        b = train_v5.attach_rust_features(unpack_ctx(raw), cfg)
        for name, fn in (("forward+backward chính", lambda: train_v5.forward_model_from_batch(model, b, cfg, True, True)),
                         ("[F] nhãn nước rỗng", lambda: train_v5.compute_null_move_opp_targets(ema, b, cfg, torch.arange(a.batch_size // 5, device=dev), cast=cast))):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                for _ in range(3):
                    with cast():
                        o = fn()
                    if isinstance(o, dict):
                        (o["policy_logits"].float().mean() + o["wdl_logits"].float().mean()).backward()
                torch.cuda.synchronize()
            print(f"\n===== {name} (3 lần) =====")
            print(pr.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=60))
    print(f"\n{a.preset} bs={a.batch_size} cờ={a.flag or 'mặc định'} compile={a.compile}: {a.steps * a.batch_size / dt:,.0f} thế/s ({dt / a.steps * 1000:.0f} ms/bước)")
    for k, v in sorted(T.items(), key=lambda kv: int(kv[0].split()[0])):
        print(f"  {k:<38} {v / a.steps * 1000:8.1f} ms  ({v / dt:5.1%})")
    print(f"  VRAM đỉnh {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
