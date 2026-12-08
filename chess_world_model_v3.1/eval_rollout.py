"""
Phase 1 Acceptance Suite for Chess World Model v3.1.
Evaluates:
  1. Exact-State Board Accuracy (64/64) & Per-Square Accuracy at t=0..K
  2. Policy Top-1 & Top-5 Accuracy at t=0..K-1
  3. Value Win-Probability MAE
  4. Legal Move Mask Precision, Recall, F1, and False Negative Rate (FNR)
  5. Special-Rule Transition Breakdown (Castling, En Passant, Promotion, In-Check)
  6. Off-PV Counterfactual Exact-State Accuracy & Legal Recall
  7. Inference Latency Benchmark (Dynamics 1-step)

Usage:
    python eval_rollout.py \
        --checkpoint /kaggle/working/checkpoints_v3.1/ckpt_k6_final.pt \
        --val-parquet /kaggle/working/dataset_split/val_wm.parquet \
        --max-batches 100
"""
from __future__ import annotations
import argparse
import time
from typing import Dict
import torch
from torch.utils.data import DataLoader

from chess_wm import ChessWorldModelV3, WorldModelConfig, cp_to_win_prob, unpack_legal_mask_torch
from chess_wm.action_space import ACTION_SRC, ACTION_DST
from chess_wm.dataset import ChessWorldModelParquetDataset


def classify_special_transitions(
    sq_before: torch.Tensor,
    action_ids: torch.Tensor,
    in_check_before: torch.Tensor,
    src_lut: torch.Tensor,
    dst_lut: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Exact boolean masks for special chess transitions in canonical perspective:
      - castling:   own King (cls=6) on e1 (sq=4) moves to g1 (sq=6) or c1 (sq=2)
      - en_passant: own Pawn (cls=1) moves diagonally (file changes) onto an EMPTY square (cls=0)
      - promotion:  own Pawn (cls=1) moves from rank 6 (sq 48..55) to rank 7 (sq 56..63)
      - in_check:   side-to-move was in check before making the move
    """
    B = action_ids.shape[0]
    b_idx = torch.arange(B, device=action_ids.device)
    src = src_lut[action_ids]
    dst = dst_lut[action_ids]
    piece_src = sq_before[b_idx, src]
    piece_dst = sq_before[b_idx, dst]

    is_castling = (piece_src == 6) & (src == 4) & ((dst == 6) | (dst == 2))
    is_en_passant = (piece_src == 1) & ((src % 8) != (dst % 8)) & (piece_dst == 0)
    is_promotion = (piece_src == 1) & (src >= 48) & (src < 56) & (dst >= 56)
    is_in_check = in_check_before > 0.5

    return {
        "castling": is_castling,
        "en_passant": is_en_passant,
        "promotion": is_promotion,
        "in_check": is_in_check,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--rollout-k", type=int, default=0, help="Override rollout_k (0 = use checkpoint cfg)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-batches", type=int, default=100)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = WorldModelConfig(**ckpt["cfg"])
    if args.rollout_k > 0:
        cfg.rollout_k = args.rollout_k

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

    src_lut = torch.from_numpy(ACTION_SRC).to(device)
    dst_lut = torch.from_numpy(ACTION_DST).to(device)

    K = cfg.rollout_k
    total_n = 0
    exact_board = [0] * (K + 1)
    sq_correct = [0] * (K + 1)
    pol_top1 = [0] * K
    pol_top5 = [0] * K
    val_abs_err = 0.0

    # Legal mask confusion counts across PV steps & Off-PV
    legal_tp = legal_fp = legal_fn = 0
    off_exact_board = 0
    off_legal_tp = off_legal_fn = 0

    # Special-rule accumulators across all dynamics transitions (t -> t+1)
    special_stats = {
        k: {"n": 0, "exact": 0, "sq_ok": 0}
        for k in ["castling", "en_passant", "promotion", "in_check"]
    }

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
                exact_vec = (sq_pred == sq_tgt).all(dim=-1)
                sq_ok_vec = (sq_pred == sq_tgt).sum(dim=-1)

                exact_board[t] += int(exact_vec.sum().item())
                sq_correct[t] += int(sq_ok_vec.sum().item())

                leg_pred = out["preds"][t]["legal_logits"] > 0.0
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

                # Special-rule check on dynamics transition (t-1 -> t)
                if t >= 1:
                    sp_masks = classify_special_transitions(
                        batch["square_targets"][:, t - 1],
                        batch["pv_actions"][:, t - 1],
                        batch["check_targets"][:, t - 1],
                        src_lut,
                        dst_lut,
                    )
                    for name, mask in sp_masks.items():
                        cnt = int(mask.sum().item())
                        if cnt > 0:
                            special_stats[name]["n"] += cnt
                            special_stats[name]["exact"] += int(exact_vec[mask].sum().item())
                            special_stats[name]["sq_ok"] += int(sq_ok_vec[mask].sum().item())

            p0_tgt = cp_to_win_prob(batch["eval_cp"], batch["is_mate"])
            p0_pred = model.heads.value_head.expected_win_prob(out["preds"][0]["value_logits"])
            val_abs_err += float((p0_pred - p0_tgt).abs().sum().item())

            off_pred = out["off_pv_pred"]["square_logits"].argmax(dim=-1)
            off_exact_board += int((off_pred == batch["off_square_target"]).all(dim=-1).sum().item())
            off_leg_pred = out["off_pv_pred"]["legal_logits"] > 0.0
            off_leg_tgt = unpack_legal_mask_torch(batch["off_legal_mask_packed"], cfg.num_actions) > 0.5
            off_legal_tp += int((off_leg_pred & off_leg_tgt).sum().item())
            off_legal_fn += int((~off_leg_pred & off_leg_tgt).sum().item())

            total_n += B

    legal_prec = legal_tp / max(1, legal_tp + legal_fp)
    legal_rec = legal_tp / max(1, legal_tp + legal_fn)
    legal_f1 = (2 * legal_tp) / max(1, 2 * legal_tp + legal_fp + legal_fn)
    legal_fnr = legal_fn / max(1, legal_tp + legal_fn)
    off_legal_rec = off_legal_tp / max(1, off_legal_tp + off_legal_fn)

    print(f"\n================ PHASE 1 ACCEPTANCE REPORT v3.1 (N={total_n:,}, K={K}) ================")
    print(f"{'Step':<8} | {'Exact Board %':<15} | {'Per-Sq Acc %':<14} | {'Pol Top-1 %':<13} | {'Pol Top-5 %':<13}")
    print("-" * 76)
    for t in range(K + 1):
        eb = 100.0 * exact_board[t] / max(1, total_n)
        sa = 100.0 * sq_correct[t] / max(1, total_n * 64)
        p1 = f"{100.0 * pol_top1[t] / max(1, total_n):6.2f}%" if t < K else "   -   "
        p5 = f"{100.0 * pol_top5[t] / max(1, total_n):6.2f}%" if t < K else "   -   "
        print(f"t = {t:<4} | {eb:13.2f}% | {sa:12.3f}% | {p1:<13} | {p5:<13}")

    print("-" * 76)
    print("SPECIAL-RULE DYNAMICS BREAKDOWN (across all transitions t -> t+1):")
    print(f"{'Rule Category':<16} | {'Count':<8} | {'Exact Board 64/64':<18} | {'Per-Sq Acc %':<14}")
    print("-" * 64)
    for name, st in special_stats.items():
        if st["n"] > 0:
            eb = 100.0 * st["exact"] / st["n"]
            sa = 100.0 * st["sq_ok"] / (st["n"] * 64)
            print(f"{name:<16} | {st['n']:<8d} | {eb:16.2f}% | {sa:12.3f}%")
        else:
            print(f"{name:<16} | {0:<8d} | {'N/A':>17} | {'N/A':>13}")

    print("-" * 76)
    print(f"Legal Mask (t=0..{K})  : Prec={100*legal_prec:.2f}% | Recall={100*legal_rec:.2f}% | F1={100*legal_f1:.2f}% | FNR={100*legal_fnr:.2f}%")
    print(f"Off-PV Counterfactual: Exact Board={100*off_exact_board/max(1, total_n):.2f}% | Legal Recall={100*off_legal_rec:.2f}%")
    print(f"Root Value MAE       : {val_abs_err / max(1, total_n):.4f}")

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
            _ = model.step(z0, dummy_a, add_jitter=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(f"Dynamics Latency (B=1): {step_ms:.2f} ms")
    print("==================================================================================\n")


if __name__ == "__main__":
    main()
