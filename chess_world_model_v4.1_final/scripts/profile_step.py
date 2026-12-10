"""
Profile 1 bước train trên GPU: in các op tốn thời gian GPU nhất + backend attention đang dùng.
  python scripts/profile_step.py /content/data_gold_v4 [batch=128]
"""
from __future__ import annotations
import os
import sys

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench_speed import load_batches  # noqa: E402
from chess_wm.config import get_config  # noqa: E402
from chess_wm.ema import EMAEncoder  # noqa: E402
from chess_wm.losses import Phase1LossV4  # noqa: E402
from chess_wm.model import ChessWorldModelV4  # noqa: E402


def sdpa_backend_probe(cfg):
    """Kernel attention nào chạy được với hình dạng của model (d_head = d_model / n_heads, bias có grad)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    B, H, T, Dh = 4, cfg.n_heads, cfg.total_tokens, cfg.d_model // cfg.n_heads
    q, k, v = (torch.randn(B, H, T, Dh, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    bias = torch.randn(B, H, T, T, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    res = {}
    for name, be in [("efficient", SDPBackend.EFFICIENT_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH)]:
        try:
            with sdpa_kernel(be):
                F.scaled_dot_product_attention(q, k, v, attn_mask=bias).sum().backward()
            res[name] = "OK"
        except Exception as e:
            res[name] = f"KHÔNG ({str(e).splitlines()[0][:80]})"
    print(f"d_head={Dh}: " + " | ".join(f"{k}: {v}" for k, v in res.items()))


def main():
    data_dir = sys.argv[1]
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    cfg = get_config("pro")
    sdpa_backend_probe(cfg)
    model = ChessWorldModelV4(cfg).cuda().train()
    ema = EMAEncoder(model.encoder).cuda()
    crit = Phase1LossV4(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    batches = load_batches(data_dir, bs, 2)

    def step(b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b["sq_feats_all"][:, 0], b["rule_feats_all"][:, 0], b["pv_actions"], off_pv_actions=b["off_pv_actions"])
            with torch.no_grad():
                ez = ema(b["sq_feats_all"][:, 3], b["rule_feats_all"][:, 3])
            loss = crit(out, b, ema_z_target=ez, ema_step_idx=3)["total"]
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model.encoder)

    for i in range(3):
        step(batches[i % 2])
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(2):
            step(batches[i % 2])
        torch.cuda.synchronize()
    ka = prof.key_averages()
    key = "self_device_time_total" if hasattr(ka[0], "self_device_time_total") else "self_cuda_time_total"
    print(ka.table(sort_by=key, row_limit=30, max_name_column_width=70))


if __name__ == "__main__":
    main()
