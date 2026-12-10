"""
Đo tốc độ train thật (pos/s) + VRAM đỉnh trên GPU cho nhiều cấu hình, dùng batch dữ liệu thật.
Mỗi cấu hình: <ckpt_scope>:<batch>[:compile]   ckpt_scope ∈ none | brain | dyn_brain | all

  python scripts/bench_speed.py /content/data_gold_v4 all:256 dyn_brain:256 brain:128 none:96 all:256:compile

Mọi cấu hình cho cùng phép toán (cùng loss/gradient); chỉ khác tốc độ và bộ nhớ.
"""
from __future__ import annotations
import gc
import glob
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm.config import get_config  # noqa: E402
from chess_wm.dataset import ChessWorldModelParquetDataset  # noqa: E402
from chess_wm.ema import EMAEncoder  # noqa: E402
from chess_wm.losses import Phase1LossV4, sample_brain_picks  # noqa: E402
from chess_wm.model import ChessWorldModelV4  # noqa: E402

WARMUP, TIMED = 3, 8


def load_batches(data_dir: str, bs: int, n: int):
    f = sorted(glob.glob(os.path.join(data_dir, "train_*.parquet")))[0]
    ds = ChessWorldModelParquetDataset(f, batch_size=bs, shuffle_row_groups=False)
    out = []
    for b in ds:
        out.append({k: torch.as_tensor(v).cuda(non_blocking=True) for k, v in b.items()})
        if len(out) == n:
            return out
    raise RuntimeError("không đủ batch")


def bench(data_dir: str, spec: str, preset: str = "pro"):
    parts = spec.split(":")
    scope, bs = parts[0], int(parts[1])
    use_compile, sampled = "compile" in parts[2:], "sampled" in parts[2:]
    torch.manual_seed(0)
    cfg = get_config(preset)
    model = ChessWorldModelV4(cfg).cuda().train()
    model.set_grad_checkpointing(scope)
    ema = EMAEncoder(model.encoder).cuda()
    crit = Phase1LossV4(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    fwd = torch.compile(model) if use_compile else model
    loss_fn = torch.compile(crit) if use_compile else crit
    batches = load_batches(data_dir, bs, 4)
    torch.cuda.reset_peak_memory_stats()

    def step(b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            picks = sample_brain_picks(b, cfg.rollout_k, cfg.offpv_k) if sampled else None
            out = fwd(b["sq_feats_all"][:, 0], b["rule_feats_all"][:, 0], b["pv_actions"], off_pv_actions=b["off_pv_actions"],
                      brain_picks=picks)
            with torch.no_grad():
                ez = ema(b["sq_feats_all"][:, 3], b["rule_feats_all"][:, 3])
            loss = loss_fn(out, b, ema_z_target=ez, ema_step_idx=3)["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model.encoder)

    t0 = time.time()
    for i in range(WARMUP):
        step(batches[i % 4])
    torch.cuda.synchronize()
    warm = time.time() - t0
    t0 = time.time()
    for i in range(TIMED):
        step(batches[i % 4])
    torch.cuda.synchronize()
    dt = time.time() - t0
    pos_s = TIMED * bs / dt
    peak = torch.cuda.max_memory_allocated() / 2**30
    epoch_h = 19_000_000 / pos_s / 3600
    print(f"{spec:22s} | {pos_s:7.0f} pos/s | VRAM đỉnh {peak:5.1f} GB | khởi động {warm:5.0f}s | 1 epoch ~{epoch_h:4.1f} h", flush=True)


def main():
    data_dir = sys.argv[1]
    specs = sys.argv[2:] or ["none:128:compile", "none:128:compile:sampled", "none:192:compile:sampled"]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name()} | torch {torch.__version__}")
    for spec in specs:
        try:
            bench(data_dir, spec)
        except torch.OutOfMemoryError:
            print(f"{spec:22s} | HẾT VRAM (OOM)", flush=True)
        except Exception as e:  # compile lỗi... vẫn đo tiếp cấu hình khác
            print(f"{spec:22s} | LỖI {type(e).__name__}: {str(e)[:200]}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()


if __name__ == "__main__":
    main()
