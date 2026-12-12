"""
Phase 1 Pretraining script for Chess World Model v4.1 Final (20M Multi-PV + Soft-Q Edition).
Supports:
  - 3-Tier ChessWorldModelV4 (19ch sq / 16ch rule, ~29-30% ReasoningBrain w/ Zero-Init)
  - Dynamic `pv_len` masking (preserves short Mate-in-1..5 tactical sequences)
  - Multi-PV Soft-Q Policy Distillation + 1-Ply Mined Human Blunder & Off-PV Refutation
  - Counterfactual Regret (Delta V) & VoC Volatility (u_vol) supervision
  - Cosine-decayed Tactical-Graph scaffolding, DDP, TPU/XLA, FP16/BF16 AMP, torch.compile
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import shutil
import time
from typing import Dict

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from chess_wm import (
    ChessWorldModelV4,
    EMAEncoder,
    Phase1LossV4,
    WorldModelConfig,
    cp_to_win_prob,
    get_config,
)
from chess_wm.dataset import ChessWorldModelParquetDataset, HAS_RUST_LOADER, MixedParquetDataset
from chess_wm.losses import sample_brain_picks, regret_target


def parse_args():
    p = argparse.ArgumentParser(description="Train Chess World Model v4.1 Final (Phase 1)")
    p.add_argument("--train-parquet", type=str, required=True,
                   help="File, glob hoặc thư mục. Golden Dataset: '<dir>/train_*.parquet'")
    p.add_argument("--val-parquet", type=str, required=True, help="Golden Dataset: '<dir>/val_*.parquet'")
    p.add_argument("--preset", type=str, default="pro", choices=["compact", "pro", "frontier"])
    p.add_argument("--rollout-k", type=int, default=6, choices=[1, 2, 3, 4, 5, 6])
    p.add_argument("--offpv-k", type=int, default=6, choices=[1, 2, 3, 4, 5, 6])
    p.add_argument("--out-dir", type=str, default="./checkpoints_v4.1")
    p.add_argument("--resume", type=str, default=None, help="Đường dẫn ckpt, hoặc 'auto' = <out-dir>/ckpt_latest.pt nếu có")
    p.add_argument("--reset-optim", action="store_true")
    # --- G2: tinh chỉnh từ một checkpoint với dữ liệu nóng trộn vào golden ---
    p.add_argument("--init-from", type=str, default=None,
                   help="Bắt đầu lượt train MỚI (step 0, lịch LR mới) từ trọng số + EMA + moment Adam của checkpoint này. "
                        "Bị bỏ qua nếu --resume đã nạp được checkpoint của chính lượt này")
    p.add_argument("--hot-parquet", type=str, default=None, help="Parquet dữ liệu nóng (glob), trộn vào mỗi batch")
    p.add_argument("--hot-frac", type=float, default=0.25, help="Tỉ lệ mẫu nóng trong mỗi batch")
    p.add_argument("--hot-val-parquet", type=str, default=None, help="Val riêng từ các ván nóng không train")
    p.add_argument("--val-at-start", action="store_true", help="Đo val trước step đầu tiên (mốc so sánh)")
    p.add_argument("--rewarm-steps", type=int, default=500,
                   help="Sau resume, nếu LR theo lịch cao hơn hẳn LR lúc lưu (vd train thêm epoch sau khi cosine đã "
                        "về min), tăng dần LR trong N step thay vì nhảy vọt")
    p.add_argument("--skip-steps", type=int, default=-1,
                   help="-1 = tự tính khi resume (bỏ qua phần epoch đã train); >= 0 = số optimizer step bỏ qua")
    p.add_argument("--keep-last", type=int, default=3, help="Giữ N checkpoint ckpt_v4_step_* gần nhất (0 = giữ hết)")

    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.996)

    p.add_argument("--precision", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--brain-states", default="sampled", choices=["sampled", "all"],
                   help="sampled: Brain chạy 5/13 trạng thái mỗi mẫu (t0, t1, Off m0 + 1 PV sâu + 1 Off sâu ngẫu nhiên, "
                        "trọng số importance -> cùng hàm mục tiêu về kỳ vọng), nhanh ~1.4x. all: đủ 13 trạng thái")
    p.add_argument("--grad-ckpt", nargs="?", const="all", default="none", choices=["none", "brain", "dyn_brain", "all"],
                   help="Gradient checkpointing: all = mọi block (~49 MB/mẫu pro), none = tắt (~277 MB/mẫu); "
                        "brain/dyn_brain = ở giữa. Checkpoint càng nhiều càng tốn thêm thời gian tính lại")
    p.add_argument("--tpu", action="store_true")
    p.add_argument("--no-rust", action="store_true")

    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-batches", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, fused: bool = False) -> torch.optim.Optimizer:
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "norm" in name
            or "bias" in name
            or "emb" in name
            or "token" in name
            or "alpha" in name
        ):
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
        **({"fused": True} if fused else {}),
    )


def get_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def get_tactical_scale(step: int, total_steps: int, min_scale: float = 0.25) -> float:
    if total_steps <= 0:
        return 1.0
    progress = min(1.0, max(0.0, step / float(total_steps)))
    if progress < 0.4:
        return 1.0
    decay_p = (progress - 0.4) / 0.6
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * decay_p))


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        model = model.module if hasattr(model, "module") else model._orig_mod
    return model


@torch.no_grad()
def evaluate(
    model: ChessWorldModelV4,
    ema_enc: EMAEncoder,
    criterion: Phase1LossV4,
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
    tk_valid_cnt = 0
    off_exact_hits = 0
    top1_t0_hits = 0
    regret_abs_err = 0.0
    voc_abs_err = 0.0
    regret_count = 0
    voc_count = 0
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
                off_pv_actions=batch["off_pv_actions"],
            )
            ema_z = ema_enc(batch["sq_feats_all"][:, t_star], batch["rule_feats_all"][:, t_star])
            losses = criterion(out, batch, ema_z_target=ema_z, ema_step_idx=t_star, tactical_scale=1.0)

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.item())

        p0_pred = out["preds"][0]["policy_logits"].argmax(dim=-1)
        top1_t0_hits += int((p0_pred == batch["pv_actions"][:, 0]).sum().item())

        sq1_pred = out["preds"][1]["square_logits"].argmax(dim=-1)
        exact_t1_hits += int((sq1_pred == batch["square_targets"][:, 1]).all(dim=-1).sum().item())

        pv_len = batch["pv_len"].long()
        full_k_mask = (pv_len >= rollout_k)
        if full_k_mask.any():
            sqk_pred = out["preds"][-1]["square_logits"].argmax(dim=-1)
            exact_tk_hits += int(((sqk_pred == batch["square_targets"][:, -1]).all(dim=-1) & full_k_mask).sum().item())
            tk_valid_cnt += int(full_k_mask.sum().item())

        off0_pred = out["off_pv_preds"][0]["square_logits"].argmax(dim=-1)
        off_exact_hits += int((off0_pred == batch["off_square_targets"][:, 0]).all(dim=-1).sum().item())

        has_eval = batch["has_offpv_eval"].bool()
        if has_eval.any():
            p0_true = cp_to_win_prob(batch["eval_cp"], batch["is_mate"])
            poff_true = cp_to_win_prob(batch["off_eval_cp"], batch["off_is_mate"])
            reg_true = regret_target(batch, p0_true, poff_true)
            v0_hat = model.heads.value_head.expected_win_prob(out["preds"][0]["value_logits"])
            voff_hat = model.heads.value_head.expected_win_prob(out["off_pv_preds"][0]["value_logits"])
            reg_hat = v0_hat - (1.0 - voff_hat)
            regret_abs_err += float((reg_hat - reg_true).abs()[has_eval].sum().item())

            u_hat = torch.sigmoid(out["preds"][0]["voc_vol_logit"].float())
            u_true = batch["cliff_delta_v"].float().clamp(0.0, 1.0)
            cliff_ok = has_eval & batch["cliff_mask"].bool() if "cliff_mask" in batch else has_eval
            voc_abs_err += float((u_hat - u_true).abs()[cliff_ok].sum().item())
            voc_count += int(cliff_ok.sum().item())
            regret_count += int(has_eval.sum().item())

        total_samples += batch["pv_actions"].shape[0]
        n_batches += 1

    model.train()
    if n_batches == 0:
        return {}
    metrics = {f"val_{k}": v / n_batches for k, v in totals.items()}
    metrics["val_policy_top1_t0"] = top1_t0_hits / max(1, total_samples)
    metrics["val_exact_board_t1"] = exact_t1_hits / max(1, total_samples)
    metrics[f"val_exact_board_t{rollout_k}"] = exact_tk_hits / max(1, tk_valid_cnt)
    metrics["val_off_pv_exact"] = off_exact_hits / max(1, total_samples)
    metrics["val_regret_mae"] = regret_abs_err / max(1, regret_count)
    metrics["val_voc_mae"] = voc_abs_err / max(1, voc_count)
    return metrics


def count_rows(path: str) -> int:
    import glob as _glob
    import pyarrow.parquet as pq
    if os.path.isdir(path):
        files = _glob.glob(os.path.join(path, "*.parquet"))
    elif "*" in path:
        files = _glob.glob(path)
    else:
        files = [path]
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def prune_checkpoints(out_dir: str, keep_last: int):
    import glob as _glob
    if keep_last <= 0:
        return
    ck = sorted(_glob.glob(os.path.join(out_dir, "ckpt_v4_step_*.pt")),
                key=lambda f: int(os.path.basename(f).split("_")[-1].split(".")[0]))
    for f in ck[:-keep_last]:
        os.remove(f)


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
    tmp = path + ".tmp"
    torch.save(
        {
            "version": "v4.1-final",
            "step": step,
            "epoch": epoch,
            "cfg": cfg.__dict__,
            "model": raw_model.state_dict(),
            "ema_encoder": ema_enc.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        },
        tmp,
    )
    os.replace(tmp, path)  # nguyên tử: Colab ngắt giữa lúc lưu cũng không hỏng file cũ


def main():
    args = parse_args()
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
        amp_dtype, use_amp = torch.bfloat16, False
    elif device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.precision == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype, use_amp = torch.bfloat16, True
        elif args.precision == "fp16":
            amp_dtype, use_amp = torch.float16, True
        else:
            amp_dtype, use_amp = torch.float32, False
    else:
        amp_dtype, use_amp = torch.float32, False

    eff_world = world_size if is_ddp else 1
    n_train_rows = count_rows(args.train_parquet)
    hot_bs = 0
    if args.hot_parquet:
        hot_bs = max(1, min(args.batch_size - 1, round(args.batch_size * args.hot_frac)))
    golden_bs = args.batch_size - hot_bs  # epoch tính theo golden; tập nóng lặp lại vô hạn
    steps_per_epoch = max(1, n_train_rows // (golden_bs * args.grad_accum * eff_world))
    if args.total_steps is None:
        args.total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    if is_main:
        print(f"Train rows: {n_train_rows:,} | steps/epoch: {steps_per_epoch:,} | total_steps (lịch LR): {args.total_steps:,}")

    cfg = get_config(args.preset)
    if args.init_from:  # kiến trúc theo đúng checkpoint gốc, không theo --preset
        cfg = WorldModelConfig(**torch.load(args.init_from, map_location="cpu", mmap=True, weights_only=False)["cfg"])
    cfg.rollout_k = args.rollout_k
    cfg.offpv_k = args.offpv_k

    model = ChessWorldModelV4(cfg).to(device)
    ema_enc = EMAEncoder(model.encoder, decay=args.ema_decay).to(device)
    if args.grad_ckpt != "none":
        n_ck = model.set_grad_checkpointing(args.grad_ckpt)
        if is_main:
            print(f"Gradient checkpointing ({args.grad_ckpt}): {n_ck} Transformer block")
    criterion = Phase1LossV4(cfg).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, fused=(device.type == "cuda"))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    if is_main:
        pc = model.count_parameters()
        print(f"=== Chess World Model v4.1 Final ({args.preset} | PV_K={cfg.rollout_k} | OffPV_K={cfg.offpv_k}) ===")
        print(
            f"Device: {device} | DDP: {is_ddp} (ws={world_size}) | "
            f"AMP: {use_amp} ({amp_dtype}) | Rust Loader: {HAS_RUST_LOADER and not args.no_rust}"
        )
        print(
            f"Params: Total={pc['total']/1e6:.2f}M | Enc={pc['encoder']/1e6:.2f}M | "
            f"Dyn={pc['dynamics']/1e6:.2f}M | Reasoning={pc['reasoning']/1e6:.2f}M ({pc['reasoning_pct']}%) | "
            f"Heads={pc['heads']/1e6:.2f}M"
        )

    global_step = 0
    start_epoch = 0
    if args.resume == "auto":
        # Lấy bản có step lớn nhất: ckpt_latest (lưu mỗi save-every) hoặc ckpt_v4_phase1_final (cuối epoch, mới hơn)
        best, best_step = None, -1
        for name in ("ckpt_latest.pt", "ckpt_v4_phase1_final.pt"):
            cand = os.path.join(args.out_dir, name)
            if os.path.exists(cand):
                st = int(torch.load(cand, map_location="cpu", mmap=True, weights_only=False)["step"])
                if st > best_step:
                    best, best_step = cand, st
        args.resume = best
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
            print(f"Resume từ {args.resume} @ step {global_step} (epoch {start_epoch})")
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_enc.load_state_dict(ckpt["ema_encoder"])
        if not args.reset_optim and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])  # giữ moment Adam: không cần warmup dài
        if is_main:
            print(f"Khởi tạo từ {args.init_from} (step gốc {ckpt.get('step', '?')}); lượt train mới từ step 0")
        del ckpt
    if args.max_steps > 0 and global_step >= args.max_steps:
        if is_main:
            print(f"Checkpoint đã ở step {global_step} >= --max-steps {args.max_steps}: không còn gì để train.")
        return
    resume_step = global_step
    lr_at_resume = optimizer.param_groups[0]["lr"] if global_step > 0 else None
    if args.skip_steps < 0:
        args.skip_steps = max(0, global_step - start_epoch * steps_per_epoch)

    ema_fwd = ema_enc
    if args.compile and not args.tpu and hasattr(torch, "compile"):
        model = torch.compile(model)
        ema_fwd = torch.compile(ema_enc)  # chỉ forward (no_grad); update()/state_dict vẫn dùng ema_enc gốc
        criterion = torch.compile(criterion)  # loss không còn nhánh phụ thuộc dữ liệu -> hợp nhất được ~hàng trăm op nhỏ
        import torch._dynamo as _dynamo
        for _k in ("recompile_limit", "cache_size_limit"):  # ema_step_idx có 6 giá trị -> 6 bản biên dịch loss
            if hasattr(_dynamo.config, _k):
                setattr(_dynamo.config, _k, 64)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    use_rust = not args.no_rust
    skip_batches_per_rank = args.skip_steps * args.grad_accum  # mỗi rank chạy grad_accum micro-batch / step
    if is_main and skip_batches_per_rank > 0:
        print(f"Resume: bỏ qua {args.skip_steps:,} step = {skip_batches_per_rank:,} micro-batch đã train trong epoch {start_epoch}", flush=True)

    train_ds = ChessWorldModelParquetDataset(
        args.train_parquet,
        batch_size=golden_bs,
        rollout_k=cfg.rollout_k,
        offpv_k=cfg.offpv_k,
        max_soft_q=cfg.max_soft_q_moves,
        shuffle_row_groups=True,
        seed=args.seed,
        use_rust=use_rust,
        rank=rank,
        world_size=world_size if is_ddp else 1,
        skip_batches=skip_batches_per_rank,
    )
    if hot_bs > 0:
        hot_ds = ChessWorldModelParquetDataset(
            args.hot_parquet, batch_size=hot_bs, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k,
            max_soft_q=cfg.max_soft_q_moves, shuffle_row_groups=True, seed=args.seed + 1, use_rust=use_rust,
            shard_by_worker=False,
        )
        train_ds = MixedParquetDataset(train_ds, hot_ds, hot_seed=global_step)  # resume: thứ tự nóng mới
        if is_main:
            n_hot = count_rows(args.hot_parquet)
            passes = args.total_steps * args.grad_accum * eff_world * hot_bs / max(1, n_hot)
            print(f"Dữ liệu nóng: {n_hot:,} mẫu | mỗi batch {golden_bs} golden + {hot_bs} nóng | ~{passes:.1f} lượt nóng")
    train_loader = DataLoader(train_ds, batch_size=None, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    val_loader = None
    hot_val_loader = None
    if is_main and args.hot_val_parquet:
        hot_val_ds = ChessWorldModelParquetDataset(
            args.hot_val_parquet, batch_size=args.batch_size, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k,
            max_soft_q=cfg.max_soft_q_moves, shuffle_row_groups=False, use_rust=use_rust, max_batches=args.val_batches,
        )
        hot_val_loader = DataLoader(hot_val_ds, batch_size=None, num_workers=1, pin_memory=(device.type == "cuda"))
    if is_main:
        val_ds = ChessWorldModelParquetDataset(
            args.val_parquet,
            batch_size=args.batch_size,
            rollout_k=cfg.rollout_k,
            offpv_k=cfg.offpv_k,
            max_soft_q=cfg.max_soft_q_moves,
            shuffle_row_groups=False,
            seed=args.seed + 999,
            use_rust=use_rust,
            max_batches=args.val_batches,
        )
        val_loader = DataLoader(val_ds, batch_size=None, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    def run_val(step: int):
        for tag, loader in (("VAL", val_loader), ("VAL-NÓNG", hot_val_loader)):
            if loader is None:
                continue
            vm = evaluate(
                unwrap_model(model), ema_enc, criterion, loader,
                device, amp_dtype, use_amp, cfg.rollout_k, args.val_batches,
            )
            k_key = f"val_exact_board_t{cfg.rollout_k}"
            print(
                f"  >>> {tag} @ Step {step}: tot={vm.get('val_total',0):.3f} | "
                f"pol_top1={vm.get('val_policy_top1_t0',0)*100:.2f}% | "
                f"exact_t1={vm.get('val_exact_board_t1',0)*100:.2f}% | "
                f"exact_t{cfg.rollout_k}={vm.get(k_key,0)*100:.2f}% | "
                f"regret_mae={vm.get('val_regret_mae',0):.4f} | "
                f"voc_mae={vm.get('val_voc_mae',0):.4f}",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "set": tag, **vm}) + "\n")

    if args.val_at_start and is_main and global_step == 0:
        run_val(0)

    micro_step = 0
    t_start = time.time()
    running: Dict[str, float] = {}
    running_n = 0

    epoch = start_epoch - 1
    if start_epoch >= args.epochs and is_main:
        print(f"Checkpoint đã xong {start_epoch} epoch >= --epochs {args.epochs}: không còn gì để train "
              f"(tăng EPOCHS để train thêm).")
    for epoch in range(start_epoch, args.epochs):
        if epoch > start_epoch:
            train_ds.skip_batches = 0
        train_ds.set_epoch(epoch)
        join_ctx = model.join() if is_ddp else nullcontext()
        with join_ctx:
            for batch in train_loader:
                batch = move_batch(batch, device)
                t_star = random.randint(1, cfg.rollout_k)
                # Lịch giảm loss chiến thuật chạy trong epoch ĐẦU; các epoch sau giữ ở mức min (không reset về ~1)
                tac_scale = (cfg.tactical_min_scale if args.init_from else
                             get_tactical_scale(global_step, min(args.total_steps, steps_per_epoch), cfg.tactical_min_scale))

                is_accum_step = ((micro_step + 1) % args.grad_accum != 0)
                sync_ctx = model.no_sync() if (is_ddp and is_accum_step) else nullcontext()

                with sync_ctx:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        picks = (sample_brain_picks(batch, cfg.rollout_k, cfg.offpv_k)
                                 if args.brain_states == "sampled" else None)
                        out = model(
                            batch["sq_feats_all"][:, 0],
                            batch["rule_feats_all"][:, 0],
                            batch["pv_actions"],
                            off_pv_actions=batch["off_pv_actions"],
                            brain_picks=picks,
                        )
                        with torch.no_grad():
                            ema_z = ema_fwd(batch["sq_feats_all"][:, t_star], batch["rule_feats_all"][:, t_star])
                        losses = criterion(
                            out, batch, ema_z_target=ema_z, ema_step_idx=t_star,
                            tactical_scale=torch.tensor(tac_scale, device=device),  # tensor: không biên dịch lại mỗi bước
                        )
                        loss_scaled = losses["total"] / args.grad_accum

                    if scaler.is_enabled():
                        scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()

                for k, v in losses.items():  # cộng dồn trên GPU, chỉ đồng bộ CPU khi log
                    running[k] = running.get(k, 0.0) + v.detach().float()
                running_n += 1
                micro_step += 1

                if micro_step % args.grad_accum == 0:
                    lr = get_lr(global_step, args.warmup_steps, args.total_steps, args.lr, args.min_lr)
                    if lr_at_resume is not None and args.rewarm_steps > 0:
                        done = global_step - resume_step
                        if done < args.rewarm_steps and lr > 1.5 * lr_at_resume:
                            lr = lr_at_resume + (lr - lr_at_resume) * (done + 1) / args.rewarm_steps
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
                    ema_enc.update(unwrap_model(model).encoder)
                    global_step += 1

                    if global_step % args.log_every == 0 and is_main:
                        dt = time.time() - t_start
                        eff_world = world_size if is_ddp else 1
                        pos_s = (args.log_every * args.batch_size * args.grad_accum * eff_world) / max(dt, 1e-6)
                        avg = {k: float(v) / max(1, running_n) for k, v in running.items()}
                        print(
                            f"[Ep {epoch} | K={cfg.rollout_k} | Step {global_step:6d}] "
                            f"lr={lr:.2e} | {pos_s:6.1f} pos/s | tot={avg['total']:.3f} | "
                            f"pol(sq)={avg['policy']:.3f} val={avg['value']:.3f} sq={avg['square']:.4f} "
                            f"off={avg['off_pv']:.3f} reg={avg['regret']:.4f} voc={avg['voc']:.4f} "
                            f"ema={avg['ema']:.4f}",
                            flush=True,
                        )
                        with open(log_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"step": global_step, "epoch": epoch, "lr": lr, **avg}) + "\n")
                        running.clear()
                        running_n = 0
                        t_start = time.time()

                    if global_step % args.val_every == 0:
                        if is_ddp:
                            dist.barrier()
                        if is_main:
                            run_val(global_step)
                        if is_ddp:
                            dist.barrier()
                        t_start = time.time()

                    if global_step % args.save_every == 0:
                        if is_main:
                            ckpt_path = os.path.join(args.out_dir, f"ckpt_v4_step_{global_step}.pt")
                            save_checkpoint(ckpt_path, model, ema_enc, optimizer, scaler, global_step, epoch, cfg)
                            save_checkpoint(os.path.join(args.out_dir, "ckpt_latest.pt"), model, ema_enc, optimizer, scaler, global_step, epoch, cfg)
                            prune_checkpoints(args.out_dir, args.keep_last)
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
    if is_main and global_step > resume_step:
        finished_epochs = args.max_steps <= 0 or global_step < args.max_steps
        ep_saved = (epoch + 1) if finished_epochs else epoch  # hết epoch => resume với EPOCHS lớn hơn đi thẳng epoch sau
        final_path = os.path.join(args.out_dir, "ckpt_v4_phase1_final.pt")
        save_checkpoint(final_path, model, ema_enc, optimizer, scaler, global_step, ep_saved, cfg)
        if finished_epochs:  # giữ riêng model của từng epoch (bản final ở trên bị ghi đè mỗi epoch)
            shutil.copyfile(final_path, os.path.join(args.out_dir, f"ckpt_v4_phase1_ep{epoch + 1}.pt"))
        print(f"Phase 1 v4.1 Final complete! Saved to: {final_path}")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
