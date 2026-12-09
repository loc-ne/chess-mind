"""
Phase 1 Pretraining script for Chess World Model v3.1 (Rollout Curriculum Ready).
Supports:
  - Rollout Curriculum via `--rollout-k` (recommended: K=1 -> K=2 -> K=6)
  - Clean checkpoint resume across curriculum stages (`--resume ... --rollout-k 6 --reset-optim`)
  - Kaggle/Colab GPU (T4 / 2xT4 / L4 / A100) with FP16/BF16 AMP & Gradient Accumulation
  - Kaggle TPU (via --tpu flag using torch_xla)
  - Multi-worker Rust/Python streaming DataLoader over train_wm.parquet & val_wm.parquet
  - Sampled EMA Latent Consistency (1 random step t* in 1..K per step)
  - Off-PV Counterfactual Branch for Phase 2 RL OOD robustness

Example — Stage 1 Prototype (K=1, compact 21M on T4):
    python train_phase1.py \
        --train-parquet /kaggle/working/dataset_split/train_wm.parquet \
        --val-parquet   /kaggle/working/dataset_split/val_wm.parquet \
        --preset compact --rollout-k 1 \
        --batch-size 128 --grad-accum 2 --lr 3e-4 --precision fp16 \
        --max-steps 5000 --out-dir /kaggle/working/ckpt_k1

Example — Stage 2/3 Curriculum Expansion (Resume K=1 -> K=6):
    python train_phase1.py \
        --train-parquet /kaggle/working/dataset_split/train_wm.parquet \
        --val-parquet   /kaggle/working/dataset_split/val_wm.parquet \
        --preset compact --rollout-k 6 \
        --resume /kaggle/working/ckpt_k1/ckpt_phase1_final.pt --reset-optim \
        --batch-size 64 --grad-accum 4 --lr 2e-4 --precision fp16 \
        --out-dir /kaggle/working/ckpt_k6
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import time
from typing import Dict

# Prevent Rayon thread oversubscription when PyTorch DataLoader uses multiple workers (e.g. 4 vCPU on Kaggle)
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from chess_wm import (
    ChessWorldModelV3,
    EMAEncoder,
    Phase1Loss,
    get_config,
)
from chess_wm.dataset import ChessWorldModelParquetDataset, HAS_RUST_LOADER


def parse_args():
    p = argparse.ArgumentParser(description="Train Chess World Model v3.1 (Phase 1)")
    p.add_argument("--train-parquet", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--preset", type=str, default="60m", choices=["compact", "60m", "100m"])
    p.add_argument("--rollout-k", type=int, default=6, choices=[1, 2, 3, 4, 5, 6],
                   help="Number of unrolled dynamics half-moves (use 1 -> 2 -> 6 for curriculum)")
    p.add_argument("--out-dir", type=str, default="./checkpoints_v3.1")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume")
    p.add_argument("--reset-optim", action="store_true",
                   help="Load only model & EMA weights from --resume and reset optimizer/step (for K=1->K=6)")
    p.add_argument("--skip-steps", type=int, default=0,
                   help="Fast-forward this many optimizer steps in the starting epoch (for exact resume without repeating data)")

    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch_size * grad_accum")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--total-steps", type=int, default=None, help="Cosine schedule horizon (defaults to --max-steps if >0, else 40000)")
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
    rollout_k: int,
    max_batches: int = 50,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    exact_t1_hits = 0
    exact_tk_hits = 0
    off_exact_hits = 0
    top1_t0_hits = 0
    total_samples = 0
    n_batches = 0

    t_star = min(3, rollout_k)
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
            ema_z = ema_enc(batch["sq_feats_all"][:, t_star], batch["rule_feats_all"][:, t_star])
            losses = criterion(out, batch, ema_z_target=ema_z, ema_step_idx=t_star)

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.item())

        p0_pred = out["preds"][0]["policy_logits"].argmax(dim=-1)
        top1_t0_hits += int((p0_pred == batch["pv_actions"][:, 0]).sum().item())

        sq1_pred = out["preds"][1]["square_logits"].argmax(dim=-1)
        exact_t1_hits += int((sq1_pred == batch["square_targets"][:, 1]).all(dim=-1).sum().item())

        sqk_pred = out["preds"][-1]["square_logits"].argmax(dim=-1)
        exact_tk_hits += int((sqk_pred == batch["square_targets"][:, -1]).all(dim=-1).sum().item())

        off_pred = out["off_pv_pred"]["square_logits"].argmax(dim=-1)
        off_exact_hits += int((off_pred == batch["off_square_target"]).all(dim=-1).sum().item())

        total_samples += batch["pv_actions"].shape[0]
        n_batches += 1

    model.train()
    if n_batches == 0:
        return {}
    metrics = {f"val_{k}": v / n_batches for k, v in totals.items()}
    metrics["val_policy_top1_t0"] = top1_t0_hits / max(1, total_samples)
    metrics["val_exact_board_t1"] = exact_t1_hits / max(1, total_samples)
    metrics[f"val_exact_board_t{rollout_k}"] = exact_tk_hits / max(1, total_samples)
    metrics["val_off_pv_exact"] = off_exact_hits / max(1, total_samples)
    return metrics


def unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        model = model.module if hasattr(model, "module") else model._orig_mod
    return model


def save_checkpoint(
    path: str,
    model: nn.Module,
    ema_enc: EMAEncoder,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    epoch: int,
    cfg,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw_model = unwrap_model(model)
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
    if args.total_steps is None:
        args.total_steps = args.max_steps if args.max_steps > 0 else 40000

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = (world_size > 1) and (not args.tpu) and torch.cuda.is_available()
    is_main = (rank == 0)

    if is_ddp:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl")
    elif args.tpu:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    if args.tpu:
        amp_dtype = torch.bfloat16
        use_amp = False
    elif device.type == "cuda":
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
        amp_dtype = torch.float32
        use_amp = False

    cfg = get_config(args.preset)
    cfg.rollout_k = args.rollout_k

    model = ChessWorldModelV3(cfg).to(device)
    ema_enc = EMAEncoder(model.encoder, decay=args.ema_decay).to(device)
    criterion = Phase1Loss(cfg).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    if is_main:
        p_counts = model.count_parameters()
        print(f"=== Chess World Model v3.1 ({args.preset} | rollout_k={cfg.rollout_k}) ===")
        print(
            f"Device: {device} | DDP: {is_ddp} (world_size={world_size}) | "
            f"AMP: {use_amp} ({amp_dtype}) | Rust Loader: {HAS_RUST_LOADER and not args.no_rust}"
        )
        print(
            f"Params: Total={p_counts['total']/1e6:.2f}M "
            f"(Enc={p_counts['encoder']/1e6:.2f}M, Dyn={p_counts['dynamics']/1e6:.2f}M, Heads={p_counts['heads']/1e6:.2f}M)"
        )

    global_step = 0
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "ema_encoder" in ckpt:
            ema_enc.load_state_dict(ckpt["ema_encoder"])
        if not args.reset_optim:
            optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scaler") is not None and scaler.is_enabled():
                scaler.load_state_dict(ckpt["scaler"])
            global_step = int(ckpt["step"])
            start_epoch = int(ckpt["epoch"])
            if is_main:
                print(f"Resumed full state from {args.resume} at epoch={start_epoch}, step={global_step}")
        else:
            if is_main:
                print(
                    f"Loaded model & EMA weights from {args.resume} "
                    f"(curriculum transition -> rollout_k={cfg.rollout_k}, optimizer & step reset)"
                )

    if args.compile and not args.tpu and hasattr(torch, "compile"):
        if is_main:
            print("Compiling model with torch.compile()...")
        model = torch.compile(model)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    use_rust = not args.no_rust
    skip_batches_per_rank = (args.skip_steps * args.grad_accum) // (world_size if is_ddp else 1)
    if args.skip_steps > 0 and is_main:
        print(f"Fast-forwarding {args.skip_steps} steps (~{skip_batches_per_rank} batches/rank) in starting epoch...")

    train_ds = ChessWorldModelParquetDataset(
        args.train_parquet,
        batch_size=args.batch_size,
        rollout_k=cfg.rollout_k,
        shuffle_row_groups=True,
        seed=args.seed,
        use_rust=use_rust,
        rank=rank,
        world_size=world_size if is_ddp else 1,
        skip_batches=skip_batches_per_rank,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = None
    if is_main:
        val_ds = ChessWorldModelParquetDataset(
            args.val_parquet,
            batch_size=args.batch_size,
            rollout_k=cfg.rollout_k,
            shuffle_row_groups=False,
            seed=args.seed + 999,
            use_rust=use_rust,
            max_batches=args.val_batches,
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
        if epoch > start_epoch:
            train_ds.skip_batches = 0
        train_ds.set_epoch(epoch)
        join_ctx = model.join() if is_ddp else nullcontext()
        with join_ctx:
            for batch in train_loader:
                batch = move_batch(batch, device)
                t_star = random.randint(1, cfg.rollout_k)

                is_accum_step = ((micro_step + 1) % args.grad_accum != 0)
                sync_ctx = model.no_sync() if (is_ddp and is_accum_step) else nullcontext()

                with sync_ctx:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model(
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
                    raw_model = unwrap_model(model)
                    ema_enc.update(raw_model.encoder)
                    global_step += 1

                    if global_step % args.log_every == 0 and is_main:
                        dt = time.time() - t_start
                        eff_world = world_size if is_ddp else 1
                        samples_per_sec = (args.log_every * args.batch_size * args.grad_accum * eff_world) / max(dt, 1e-6)
                        vram_str = ""
                        if device.type == "cuda":
                            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                            vram_str = f" | vram={vram_mb:.0f}MB"
                        avg = {k: v / max(1, running_n) for k, v in running.items()}
                        msg = (
                            f"[Ep {epoch} | K={cfg.rollout_k} | Step {global_step:6d}] "
                            f"lr={lr:.2e} | {samples_per_sec:6.1f} pos/s{vram_str} | "
                            f"tot={avg['total']:.3f} | pol={avg['policy']:.3f} val={avg['value']:.3f} "
                            f"sq={avg['square']:.4f} tac={avg['tactical']:.3f} "
                            f"rule={avg['rule']:.3f} leg={avg['legal']:.3f} "
                            f"ema={avg['ema']:.4f} off={avg['off_pv']:.3f}"
                        )
                        print(msg, flush=True)
                        with open(log_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"step": global_step, "epoch": epoch, "k": cfg.rollout_k, "lr": lr, **avg}) + "\n")
                        running.clear()
                        running_n = 0
                        t_start = time.time()

                    if global_step % args.val_every == 0:
                        if is_ddp:
                            dist.barrier()
                        if is_main:
                            val_metrics = evaluate(
                                unwrap_model(model), ema_enc, criterion, val_loader, device, amp_dtype, use_amp,
                                cfg.rollout_k, args.val_batches,
                            )
                            k_key = f"val_exact_board_t{cfg.rollout_k}"
                            print(
                                f"  >>> VAL @ Step {global_step}: "
                                f"tot={val_metrics.get('val_total', 0):.3f} | "
                                f"pol_top1(t=0)={val_metrics.get('val_policy_top1_t0', 0)*100:.2f}% | "
                                f"exact(t=1)={val_metrics.get('val_exact_board_t1', 0)*100:.2f}% | "
                                f"exact(t={cfg.rollout_k})={val_metrics.get(k_key, 0)*100:.2f}% | "
                                f"off_pv={val_metrics.get('val_off_pv_exact', 0)*100:.2f}%",
                                flush=True,
                            )
                            with open(log_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps({"step": global_step, "k": cfg.rollout_k, **val_metrics}) + "\n")
                        if is_ddp:
                            dist.barrier()
                        t_start = time.time()

                    if global_step % args.save_every == 0:
                        if is_main:
                            ckpt_path = os.path.join(args.out_dir, f"ckpt_k{cfg.rollout_k}_step_{global_step}.pt")
                            save_checkpoint(ckpt_path, model, ema_enc, optimizer, scaler, global_step, epoch, cfg)
                            save_checkpoint(
                                os.path.join(args.out_dir, "ckpt_latest.pt"),
                                model, ema_enc, optimizer, scaler, global_step, epoch, cfg,
                            )
                            print(f"  >>> Saved checkpoint: {ckpt_path}", flush=True)
                        if is_ddp:
                            dist.barrier()
                        t_start = time.time()

                    if args.max_steps > 0 and global_step >= args.max_steps:
                        break

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if is_ddp:
        dist.barrier()
    if is_main:
        final_path = os.path.join(args.out_dir, f"ckpt_k{cfg.rollout_k}_final.pt")
        save_checkpoint(final_path, model, ema_enc, optimizer, scaler, global_step, epoch, cfg)
        print(f"Phase 1 (K={cfg.rollout_k}) complete! Final checkpoint saved to: {final_path}")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
