"""
Phase 2 RL Training Script (v3.2 Parity-Verified & Fully Wired).
- Uses Phase2RootParquetDataset (reuses your Rust `chess_wm_loader` + yields exact FENs & legal masks).
- Pushes top 8% highest-variance / Illusion Trap FENs directly to AsyncStockfishOracle on CPU.
- Never blocks GPU; overwrites Replay Buffer value targets in-place when Stockfish returns.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import time
from typing import Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

os.environ.setdefault("RAYON_NUM_THREADS", "1")

from .config import Phase2Config
from .utils import load_phase1_checkpoint, BoardFeatureEncoder, GPUZobristHasher
from .data_stream import Phase2RootParquetDataset
from .pondering import LatentPonderingModule, ConceptBottleneckProbes
from .mcts_arena import StaticTensorGumbelMCTS
from .replay_buffer import PrioritizedSurpriseReplayBuffer
from .async_oracle import AsyncStockfishOracle
from .losses import apply_asymmetric_physics_freeze, Phase2Loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Chess World Model Phase 2 RL (v3.2)")
    p.add_argument("--phase1-ckpt", type=str, required=True)
    p.add_argument("--train-parquet", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="./checkpoints_phase2_v3.2")
    p.add_argument("--preset", type=str, default="compact", choices=["compact", "60m", "100m"])
    p.add_argument("--stockfish-path", type=str, default="/usr/games/stockfish")
    p.add_argument("--no-stockfish", action="store_true")
    p.add_argument("--sf-workers", type=int, default=4)
    p.add_argument("--sf-depth", type=int, default=14)
    p.add_argument("--sims", type=int, default=32)
    p.add_argument("--batch-games", type=int, default=128)
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--kl-beta", type=float, default=0.05)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def get_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def compute_surprise_weight(
    pi_mcts: torch.Tensor,
    p_phase1: torch.Tensor,
    v_mcts: torch.Tensor,
    v_phase1: torch.Tensor,
    gamma: float = 2.0,
    clip_range=(0.2, 5.0),
) -> torch.Tensor:
    kl = (pi_mcts * (torch.log(pi_mcts.clamp(min=1e-7)) - torch.log(p_phase1.clamp(min=1e-7)))).sum(dim=-1)
    val_diff = (v_mcts - v_phase1).abs()
    return (kl + gamma * val_diff).clamp(clip_range[0], clip_range[1])


def save_phase2_checkpoint(
    path: str,
    model: nn.Module,
    ponder_mod: Optional[nn.Module],
    concept_probes: Optional[nn.Module],
    optimizer: torch.optim.Optimizer,
    step: int,
    wm_cfg,
    p2_cfg: Phase2Config,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "step": step,
            "wm_cfg": wm_cfg.__dict__,
            "p2_cfg": p2_cfg.__dict__,
            "model": model.state_dict(),
            "ponder_mod": ponder_mod.state_dict() if ponder_mod is not None else None,
            "concept_probes": concept_probes.state_dict() if concept_probes is not None else None,
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def main():
    args = parse_args()
    cfg = Phase2Config(
        phase1_ckpt=args.phase1_ckpt,
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        out_dir=args.out_dir,
        preset=args.preset,
        stockfish_path=args.stockfish_path,
        use_async_stockfish=(not args.no_stockfish) and os.path.exists(args.stockfish_path),
        sf_workers=args.sf_workers,
        sf_depth=args.sf_depth,
        num_simulations=args.sims,
        batch_games=args.batch_games,
        train_batch_size=args.train_batch_size,
        max_steps=args.max_steps,
        lr=args.lr,
        kl_beta=args.kl_beta,
        precision=args.precision,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        amp_dtype = torch.bfloat16 if (cfg.precision == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
        use_amp = (cfg.precision != "fp32")
    else:
        amp_dtype = torch.float32
        use_amp = False

    # 1. Load Phase 1 model + frozen Reference Anchor
    model, wm_cfg, _ = load_phase1_checkpoint(cfg.phase1_ckpt, device, preset_override=cfg.preset)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    freeze_stats = apply_asymmetric_physics_freeze(model, cfg)
    ponder_mod = LatentPonderingModule(
        wm_cfg.d_model, wm_cfg.n_heads, wm_cfg.d_ff, wm_cfg.total_tokens
    ).to(device) if cfg.enable_pondering else None
    concept_probes = ConceptBottleneckProbes(wm_cfg.d_model).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if ponder_mod is not None:
        trainable_params += list(ponder_mod.parameters())
    trainable_params += list(concept_probes.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    criterion = Phase2Loss(cfg).to(device)

    feat_enc = BoardFeatureEncoder(wm_cfg.in_square_dim, wm_cfg.in_rule_dim)
    zobrist = GPUZobristHasher().to(device)
    mcts = StaticTensorGumbelMCTS(model, cfg, feat_enc, zobrist)
    buffer = PrioritizedSurpriseReplayBuffer(
        capacity=cfg.buffer_capacity,
        in_square_dim=wm_cfg.in_square_dim,
        in_rule_dim=wm_cfg.in_rule_dim,
        sf_mix_alpha=cfg.sf_mix_alpha,
    )

    oracle = None
    if cfg.use_async_stockfish:
        oracle = AsyncStockfishOracle(cfg.stockfish_path, cfg.sf_workers, cfg.sf_depth)
        oracle.start()

    print(f"=== Chess World Model Phase 2 RL (v3.2 Parity-Verified | {cfg.preset}) ===")
    print(f"Trainable: {freeze_stats['trainable']/1e6:.2f}M | Frozen Physics: {freeze_stats['frozen']/1e6:.2f}M")
    print(f"Gumbel MCTS: batch={cfg.batch_games}, sims={cfg.num_simulations} | Async Stockfish: {oracle is not None}")

    root_ds = Phase2RootParquetDataset(
        cfg.train_parquet,
        batch_size=cfg.batch_games,
        shuffle_row_groups=True,
        seed=cfg.seed,
        use_rust=True,
    )
    root_loader = DataLoader(root_ds, batch_size=None, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    root_iter = iter(root_loader)

    log_path = os.path.join(cfg.out_dir, "phase2_log.jsonl")
    t0 = time.time()
    running = {}
    running_n = 0
    traps_found = 0
    sf_submitted = 0

    try:
        for step in range(1, cfg.max_steps + 1):
            if step == 1 or (step % cfg.selfplay_every == 0) or (buffer.size < cfg.min_buffer_size):
                try:
                    raw_batch = next(root_iter)
                except StopIteration:
                    root_iter = iter(root_loader)
                    raw_batch = next(root_iter)

                fens = raw_batch["fens"]
                sq0 = raw_batch["sq_feats"].to(device, non_blocking=True)
                ru0 = raw_batch["rule_feats"].to(device, non_blocking=True)
                leg0 = raw_batch["legal_mask"].to(device, non_blocking=True)

                model.eval()
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    z0 = model.encode(sq0, ru0)
                    mcts_out = mcts.search(z0, root_legal_mask_override=leg0, add_gumbel_noise=True)

                surprise_w = compute_surprise_weight(
                    mcts_out.pi_mcts,
                    mcts_out.p_phase1,
                    mcts_out.v_mcts,
                    mcts_out.v_phase1,
                    gamma=cfg.surprise_gamma,
                    clip_range=cfg.surprise_clip,
                )
                traps_found += int(mcts_out.trap_mask.sum().item())

                slot_ids = buffer.add_batch(
                    sq_feats=sq0,
                    rule_feats=ru0,
                    pi_mcts=mcts_out.pi_mcts,
                    v_mcts=mcts_out.v_mcts,
                    root_var=mcts_out.root_var,
                    surprise_w=surprise_w,
                    is_trap=mcts_out.trap_mask,
                    pv_action0=mcts_out.pv_actions[:, 0].clamp(min=0),
                )

                # Wired Async Selective Stockfish Grounding (Top sf_query_ratio + Illusion Traps)
                if oracle is not None:
                    B_cur = len(slot_ids)
                    n_query = max(1, int(B_cur * cfg.sf_query_ratio))
                    # Score = HL-Gauss variance + bonus if Illusion Trap
                    priority_score = mcts_out.root_var + 1.0 * mcts_out.trap_mask.float()
                    top_q_idx = torch.topk(priority_score, k=min(n_query, B_cur)).indices.tolist()
                    for bi in top_q_idx:
                        if oracle.submit_nonblocking(slot_ids[bi], fens[bi]):
                            sf_submitted += 1
                    for res in oracle.drain_results():
                        buffer.apply_stockfish_update(res.slot_id, res.win_prob_sf)

            if buffer.size < cfg.min_buffer_size:
                continue

            model.train()
            train_batch = buffer.sample(cfg.train_batch_size, device)
            lr = get_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.lr, cfg.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                losses = criterion(model, ref_model, train_batch, ponder_mod=ponder_mod, concept_probes=concept_probes)
            losses["total"].backward()
            nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
            optimizer.step()

            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.item())
            running_n += 1

            if step % cfg.log_every == 0:
                dt = time.time() - t0
                avg = {k: v / max(1, running_n) for k, v in running.items()}
                vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                msg = (
                    f"[Phase2 | Step {step:5d}] lr={lr:.2e} | buf={buffer.size} | traps={traps_found} | "
                    f"sf_ok={buffer.sf_updates_applied}/{sf_submitted} | vram={vram_mb:.0f}MB | "
                    f"tot={avg['total']:.3f} | pol={avg['policy']:.3f} val={avg['value']:.3f} "
                    f"kl={avg['kl']:.4f} symp={avg['symplectic']:.4f} "
                    f"conc={avg['concept']:.3f} ortho={avg['ortho']:.4f} ({dt:.1f}s)"
                )
                print(msg, flush=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "lr": lr, "traps": traps_found, "sf_ok": buffer.sf_updates_applied, **avg}) + "\n")
                running.clear()
                running_n = 0
                t0 = time.time()

            if step % cfg.save_every == 0:
                ckpt_p = os.path.join(cfg.out_dir, f"ckpt_phase2_step_{step}.pt")
                save_phase2_checkpoint(ckpt_p, model, ponder_mod, concept_probes, optimizer, step, wm_cfg, cfg)
                print(f"  >>> Saved Phase 2 checkpoint: {ckpt_p}", flush=True)

        final_p = os.path.join(cfg.out_dir, "ckpt_phase2_final.pt")
        save_phase2_checkpoint(final_p, model, ponder_mod, concept_probes, optimizer, cfg.max_steps, wm_cfg, cfg)
        print(f"Phase 2 complete! Final checkpoint: {final_p}")
    finally:
        if oracle is not None:
            oracle.close()


if __name__ == "__main__":
    main()
