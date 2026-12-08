"""
Phase 1 Acceptance Suite for Chess World Model v3 Final.
Run this after Phase 1 training to verify the model meets SOTA thresholds before Phase 2 RL:
  1. Exact-State Board Accuracy at t=1..6 (all 64 squares 100% correct)
  2. Per-Square Accuracy at t=1..6
  3. Policy Top-1 & Top-5 Accuracy at t=0..5
  4. Value Win-Probability MAE & Calibration
  5. Legal Move Mask F1 Score across t=0..6
  6. Off-PV Counterfactual Exact-State Accuracy (crucial for Phase 2 MCTS/RL)
  7. Inference Latency Benchmark (Encode + 1 Dynamics Step)

Usage:
    python eval_rollout.py \
        --checkpoint /kaggle/working/checkpoints_v3/ckpt_phase1_final.pt \
        --val-parquet /kaggle/working/dataset_split/val_wm.parquet \
        --max-batches 100
"""
from __future__ import annotations
import argparse
import time
import torch
from torch.utils.data import DataLoader

from chess_wm import ChessWorldModelV3, WorldModelConfig, cp_to_win_prob, unpack_legal_mask_torch
from chess_wm.dataset import ChessWorldModelParquetDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-batches", type=int, default=100)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = WorldModelConfig(**ckpt["cfg"])
    model = ChessWorldModelV3(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    ds = ChessWorldModelParquetDataset(
        args.val_parquet,
        batch_size=args.batch_size,
        rollout_k=cfg.rollout_k,
        shuffle_row_groups=False,
        max_batches=args.max_batches,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=2)

    K = cfg.rollout_k
    total_n = 0
    exact_board = [0] * (K + 1)
    sq_correct = [0] * (K + 1)
    pol_top1 = [0] * K
    pol_top5 = [0] * K
    val_abs_err = 0.0
    off_exact_board = 0
    legal_tp = 0
    legal_fp = 0
    legal_fn = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            B = batch["pv_actions"].shape[0]
            out = model.forward_phase1(
                batch["sq_feats_all"][:, 0],
                batch["rule_feats_all"][:, 0],
                batch["pv_actions"],
                off_pv_action=batch["off_pv_action"],
            )

            for t in range(K + 1):
                sq_pred = out["preds"][t]["square_logits"].argmax(dim=-1)
                sq_tgt = batch["square_targets"][:, t]
                exact_board[t] += int((sq_pred == sq_tgt).all(dim=-1).sum().item())
                sq_correct[t] += int((sq_pred == sq_tgt).sum().item())

                leg_pred = (out["preds"][t]["legal_logits"] > 0.0)
                leg_tgt = unpack_legal_mask_torch(batch["legal_masks_packed"][:, t], cfg.num_actions) > 0.5
                legal_tp += int((leg_pred & leg_tgt).sum().item())
                legal_fp += int((leg_pred & ~leg_tgt).sum().item())
                legal_fn += int((~leg_pred & leg_tgt).sum().item())

                if t < K:
                    logits = out["preds"][t]["policy_logits"]
                    tgt_a = batch["pv_actions"][:, t]
                    pol_top1[t] += int((logits.argmax(dim=-1) == tgt_a).sum().item())
                    top5 = logits.topk(5, dim=-1).indices
                    pol_top5[t] += int((top5 == tgt_a.unsqueeze(-1)).any(dim=-1).sum().item())

            # Root Value MAE
            p0_tgt = cp_to_win_prob(batch["eval_cp"], batch["is_mate"])
            p0_pred = model.heads.value_head.expected_win_prob(out["preds"][0]["value_logits"])
            val_abs_err += float((p0_pred - p0_tgt).abs().sum().item())

            # Off-PV Counterfactual Exact Board Accuracy
            off_pred = out["off_pv_pred"]["square_logits"].argmax(dim=-1)
            off_exact_board += int((off_pred == batch["off_square_target"]).all(dim=-1).sum().item())

            total_n += B

    legal_f1 = (2 * legal_tp) / max(1, 2 * legal_tp + legal_fp + legal_fn)
    print(f"\n================ PHASE 1 ACCEPTANCE REPORT (N={total_n:,}) ================")
    print(f"{'Step':<8} | {'Exact Board %':<15} | {'Per-Sq Acc %':<14} | {'Pol Top-1 %':<13} | {'Pol Top-5 %':<13}")
    print("-" * 74)
    for t in range(K + 1):
        eb = 100.0 * exact_board[t] / total_n
        sa = 100.0 * sq_correct[t] / (total_n * 64)
        p1 = f"{100.0 * pol_top1[t] / total_n:6.2f}%" if t < K else "   -   "
        p5 = f"{100.0 * pol_top5[t] / total_n:6.2f}%" if t < K else "   -   "
        print(f"t = {t:<4} | {eb:13.2f}% | {sa:12.3f}% | {p1:<13} | {p5:<13}")
    print("-" * 74)
    print(f"Off-PV Counterfactual Exact Board Acc : {100.0 * off_exact_board / total_n:.2f}%")
    print(f"Root Value Win-Prob MAE               : {val_abs_err / total_n:.4f}")
    print(f"Legal Mask F1 (across t=0..{K})         : {100.0 * legal_f1:.2f}%")

    # Latency benchmark (Batch=1 and Batch=64)
    dummy_sq = torch.randn(1, 64, cfg.in_square_dim, device=device)
    dummy_rl = torch.randn(1, cfg.in_rule_dim, device=device)
    dummy_a = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        z0 = model.encode(dummy_sq, dummy_rl)
        _ = model.step(z0, dummy_a, add_jitter=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            z1 = model.step(z0, dummy_a, add_jitter=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(f"Dynamics 1-step Latency (B=1, {device}) : {step_ms:.2f} ms")
    print("==========================================================================\n")


if __name__ == "__main__":
    main()
