"""
Phase 1 Pretraining script for Chess World Model v3 Final.
Supports:
  - Kaggle GPU (T4 / 2xT4 / P100) with FP16/BF16 AMP & Gradient Accumulation
  - Kaggle TPU (via --tpu flag using torch_xla)
  - Multi-worker Rust/Python streaming DataLoader over train_wm.parquet & val_wm.parquet
  - Sampled EMA Latent Consistency (1 random step t* in 1..K per step)
  - Off-PV Counterfactual Branch for Phase 2 RL OOD robustness
  - Periodic validation & checkpoint saving/resuming

Example (Kaggle T4, 60M Sweet-Spot):
    python train_phase1.py \
        --train-parquet /kaggle/working/dataset_split/train_wm.parquet \
        --val-parquet   /kaggle/working/dataset_split/val_wm.parquet \
        --preset 60m \
        --batch-size 64 \
        --grad-accum 4 \
        --lr 3e-4 \
        --precision fp16 \
        --num-workers 2 \
        --out-dir /kaggle/working/checkpoints_v3
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from chess_wm import (
    ChessWorldModelV3,
    EMAEncoder,
    Phase1Loss,
    get_config,
)
from chess_wm.dataset import ChessWorldModelParquetDataset, HAS_RUST_LOADER


def parse_args():
    p = argparse.ArgumentParser(description="Train Chess World Model v3 (Phase 1)")
    p.add_argument("--train-parquet", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--preset", type=str, default="60m", choices=["compact", "60m", "100m"])
    p.add_argument("--out-dir", type=str, default="./checkpoints_v3")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume")

    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch_size * grad_accum")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--total-steps", type=int, default=40000, help="Cosine schedule horizon")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.996)

    p.add_argument("--precision", type=str, default="fp16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    p.add_argument("--tpu", action="store_true", help="Run on Kaggle TPU via torch_xla")
    p.add_argument("--no-rust", action="store_true", help="Force Python fallback dataloader")

    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-batches", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name or "emb" in name or "token" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def get_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(
    model: ChessWorldModelV3,
    ema_enc: EMAEncoder,
    criterion: Phase1Loss,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    max_batches: int = 50,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    exact_t6_hits = 0
    total_samples = 0
    top1_t0_hits = 0
    n_batches = 0

    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_phase1(
                batch["sq_feats_all"][:, 0],
                batch["rule_feats_all"][:, 0],
                batch["pv_actions"],
                off_pv_action=batch["off_pv_action"],
            )
            t_star = 3
            ema_z = ema_enc(batch["sq_feats_all"][:, t_star], batch["rule_feats_all"][:, t_star])
            losses = criterion(out, batch, ema_z_target=ema_z, ema_step_idx=t_star)

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.item())

        # Quick acceptance KPIs: Root Policy Top-1 and Step-6 Exact Board State Accuracy
        p0_pred = out["preds"][0]["policy_logits"].argmax(dim=-1)
        top1_t0_hits += int((p0_pred == batch["pv_actions"][:, 0]).sum().item())

        sq6_pred = out["preds"][-1]["square_logits"].argmax(dim=-1)
        sq6_tgt = batch["square_targets"][:, -1]
        exact_t6_hits += int((sq6_pred == sq6_tgt).all(dim=-1).sum().item())

        total_samples += sq6_tgt.shape[0]
        n_batches += 1

    model.train()
    if n_batches == 0:
        return {}
    metrics = {f"val_{k}": v / n_batches for k, v in totals.items()}
    metrics["val_policy_top1_t0"] = top1_t0_hits / max(1, total_samples)
    metrics["val_exact_board_t6"] = exact_t6_hits / max(1, total_samples)
    return metrics


def save_checkpoint(
    path: str,
    model: ChessWorldModelV3,
    ema_enc: EMAEncoder,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    epoch: int,
    cfg,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "cfg": cfg.__dict__,
            "model": raw_model.state_dict(),
            "ema_encoder": ema_enc.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        },
        path,
    )


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.tpu:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
        amp_dtype = torch.bfloat16
        use_amp = False  # XLA handles bf16 via XLA_USE_BF16=1
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.precision == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            use_amp = True
        elif args.precision == "fp16":
            amp_dtype = torch.float16
            use_amp = True
        else:
            amp_dtype = torch.float32
            use_amp = False
    else:
        device = torch.device("cpu")
        amp_dtype = torch.float32
        use_amp = False

    cfg = get_config(args.preset)
    model = ChessWorldModelV3(cfg).to(device)
    ema_enc = EMAEncoder(model.encoder, decay=args.ema_decay).to(device)
    criterion = Phase1Loss(cfg).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    p_counts = model.count_parameters()
    print(f"=== Chess World Model v3 Final ({args.preset}) ===")
    print(f"Device: {device} | AMP: {use_amp} ({amp_dtype}) | Rust Loader: {HAS_RUST_LOADER and not args.no_rust}")
    print(
        f"Params: Total={p_counts['total']/1e6:.2f}M "
        f"(Enc={p_counts['encoder']/1e6:.2f}M, Dyn={p_counts['dynamics']/1e6:.2f}M, Heads={p_counts['heads']/1e6:.2f}M)"
    )

    global_step = 0
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema_enc.load_state_dict(ckpt["ema_encoder"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        global_step = int(ckpt["step"])
        start_epoch = int(ckpt["epoch"])
        print(f"Resumed from {args.resume} at epoch={start_epoch}, step={global_step}")

    if args.compile and not args.tpu and hasattr(torch, "compile"):
        print("Compiling model with torch.compile()...")
        model = torch.compile(model)

    use_rust = not args.no_rust
    train_ds = ChessWorldModelParquetDataset(
        args.train_parquet,
        batch_size=args.batch_size,
        rollout_k=cfg.rollout_k,
        shuffle_row_groups=True,
        seed=args.seed,
        use_rust=use_rust,
    )
    val_ds = ChessWorldModelParquetDataset(
        args.val_parquet,
        batch_size=args.batch_size,
        rollout_k=cfg.rollout_k,
        shuffle_row_groups=False,
        seed=args.seed + 999,
        use_rust=use_rust,
        max_batches=args.val_batches,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=None,
        num_workers=min(2, args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    micro_step = 0
    t_start = time.time()
    running: Dict[str, float] = {}
    running_n = 0

    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        for batch in train_loader:
            batch = move_batch(batch, device)

            # Sample 1 random step t* in 1..K for EMA Latent Consistency (~5x faster than all 6)
            t_star = random.randint(1, cfg.rollout_k)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_phase1(
                    batch["sq_feats_all"][:, 0],
                    batch["rule_feats_all"][:, 0],
                    batch["pv_actions"],
                    off_pv_action=batch["off_pv_action"],
                )
                with torch.no_grad():
                    ema_z = ema_enc(batch["sq_feats_all"][:, t_star], batch["rule_feats_all"][:, t_star])
                losses = criterion(out, batch, ema_z_target=ema_z, ema_step_idx=t_star)
                loss_scaled = losses["total"] / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.item())
            running_n += 1
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                lr = get_lr(global_step, args.warmup_steps, args.total_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if args.tpu:
                        import torch_xla.core.xla_model as xm
                        xm.optimizer_step(optimizer)
                    else:
                        optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
                ema_enc.update(raw_model.encoder)
                global_step += 1

                if global_step % args.log_every == 0:
                    dt = time.time() - t_start
                    samples_per_sec = (args.log_every * args.batch_size * args.grad_accum) / max(dt, 1e-6)
                    avg = {k: v / max(1, running_n) for k, v in running.items()}
                    msg = (
                        f"[Ep {epoch} | Step {global_step:6d}] "
                        f"lr={lr:.2e} | {samples_per_sec:6.1f} pos/s | "
                        f"tot={avg['total']:.3f} | pol={avg['policy']:.3f} val={avg['value']:.3f} "
                        f"sq={avg['square']:.4f} tac={avg['tactical']:.3f} "
                        f"rule={avg['rule']:.3f} leg={avg['legal']:.3f} "
                        f"ema={avg['ema']:.4f} off={avg['off_pv']:.3f}"
                    )
                    print(msg, flush=True)
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": global_step, "epoch": epoch, "lr": lr, **avg}) + "\n")
                    running.clear()
                    running_n = 0
                    t_start = time.time()

                if global_step % args.val_every == 0:
                    val_metrics = evaluate(
                        model, ema_enc, criterion, val_loader, device, amp_dtype, use_amp, args.val_batches
                    )
                    print(
                        f"  >>> VAL @ Step {global_step}: "
                        f"tot={val_metrics.get('val_total', 0):.3f} | "
                        f"pol_top1(t=0)={val_metrics.get('val_policy_top1_t0', 0)*100:.2f}% | "
                        f"exact_board(t=6)={val_metrics.get('val_exact_board_t6', 0)*100:.2f}%",
                        flush=True,
                    )
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": global_step, **val_metrics}) + "\n")

                if global_step % args.save_every == 0:
                    ckpt_path = os.path.join(args.out_dir, f"ckpt_step_{global_step}.pt")
                    save_checkpoint(ckpt_path, model, ema_enc, optimizer, scaler, global_step, epoch, cfg)
                    save_checkpoint(
                        os.path.join(args.out_dir, "ckpt_latest.pt"),
                        model, ema_enc, optimizer, scaler, global_step, epoch, cfg,
                    )
                    print(f"  >>> Saved checkpoint: {ckpt_path}", flush=True)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_path = os.path.join(args.out_dir, "ckpt_phase1_final.pt")
    save_checkpoint(final_path, model, ema_enc, optimizer, scaler, global_step, epoch, cfg)
    print(f"Phase 1 training complete! Final checkpoint saved to: {final_path}")


if __name__ == "__main__":
    main()
