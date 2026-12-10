"""
Comprehensive 10-Point Verification Suite for Chess World Model v4.1 Final:
  1. Exact 1,858 action space + canonical flip round-trip.
  2. Exact PerspectiveInvolution: T(T(Z)) == Z.
  3. ZeroInitResidualGate & ReasoningBrain history_proj exact Step-0 identity.
  4. Exact parameter audit across compact / pro / frontier (clean 19ch/16ch inputs).
  5. Phase 1 forward + Phase1LossV4 with dynamic `pv_len` (including Mate-in-1!) +
     Multi-PV Soft-Q Policy Distillation + Regret + VoC + EMA + Backward.
  6. Soft-Q exact reduction to One-Hot CE when only 1 candidate is active.
  7. Terminal-Aware Adaptive VoC Inference (`infer_voc`) parallel Top-M rollout.
  8. VoC Calibrator (`calibrate_thresholds_from_arrays`) verifying Recall >= 95%.
  9. GPU-Batched Parallel Latent MCTS (`BatchedLatentMCTS.search_batch`) across B=4 trees.
 10. Phase 2 RL Freeze Discipline + exact Step-0 KL == 0.0 (even with non-zero history_feats!).
"""
import copy
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess_wm import (
    NUM_ACTIONS,
    BatchedLatentMCTS,
    ChessWorldModelV4,
    EMAEncoder,
    PerspectiveInvolution,
    Phase1LossV4,
    ZeroInitResidualGate,
    action_id_to_uci,
    get_config,
    uci_to_action_id,
)
from scripts.calibrate_voc import calibrate_thresholds_from_arrays


def make_synthetic_batch(B: int = 4, K: int = 6, K_off: int = 4, M_sq: int = 6):
    # Include a short Mate-in-1 (pv_len=1) and Mate-in-2 (pv_len=3) alongside full 6-ply lines!
    pv_actions = torch.randint(0, NUM_ACTIONS, (B, K))
    soft_q_actions = torch.randint(0, NUM_ACTIONS, (B, M_sq))
    soft_q_actions[:, 0] = pv_actions[:, 0]
    soft_q_win_probs = torch.tensor([
        [0.62, 0.60, 0.41, 0.12, 0.0, 0.0],  # Multi-PV + mined blunder
        [0.995, 0.0, 0.0, 0.0, 0.0, 0.0],    # Single-PV Mate-in-1
        [0.52, 0.51, 0.49, 0.0, 0.0, 0.0],   # Co-optimal moves
        [0.75, 0.25, 0.0, 0.0, 0.0, 0.0],    # Sharp cliff
    ][:B], dtype=torch.float32)
    soft_q_mask = torch.tensor([
        [True, True, True, True, False, False],
        [True, False, False, False, False, False],
        [True, True, True, False, False, False],
        [True, True, False, False, False, False],
    ][:B], dtype=torch.bool)

    return {
        "sq_feats_all": torch.randn(B, K + 1, 64, 19),
        "rule_feats_all": torch.randn(B, K + 1, 16),
        "pv_actions": pv_actions,
        "pv_len": torch.tensor([6, 1, 3, 6][:B], dtype=torch.long),
        "eval_cp": torch.tensor([120, 10000, 15, 310][:B], dtype=torch.int32),
        "is_mate": torch.tensor([False, True, False, False][:B], dtype=torch.bool),
        "square_targets": torch.randint(0, 13, (B, K + 1, 64)),
        "tactical_maps": torch.rand(B, K + 1, 64, 4),
        "castling_targets": torch.randint(0, 2, (B, K + 1, 4)).float(),
        "ep_targets": torch.randint(0, 9, (B, K + 1)),
        "check_targets": torch.randint(0, 2, (B, K + 1)).float(),
        "term_targets": torch.randint(0, 4, (B, K + 1)),
        "legal_masks_packed": torch.randint(0, 256, (B, K + 1, 233), dtype=torch.uint8),
        "soft_q_actions": soft_q_actions,
        "soft_q_win_probs": soft_q_win_probs,
        "soft_q_mask": soft_q_mask,
        "off_pv_actions": torch.randint(0, NUM_ACTIONS, (B, K_off)),
        "off_pv_len": torch.tensor([4, 1, 3, 4][:B], dtype=torch.long),
        "off_eval_cp": torch.tensor([-240, 0, -60, -180][:B], dtype=torch.int32),
        "off_is_mate": torch.tensor([False, False, False, False][:B], dtype=torch.bool),
        "has_offpv_eval": torch.tensor([True, False, True, True][:B], dtype=torch.bool),
        "cliff_delta_v": torch.tensor([0.38, 0.0, 0.04, 0.50][:B], dtype=torch.float32),
        "off_square_targets": torch.randint(0, 13, (B, K_off, 64)),
        "off_tactical_maps": torch.rand(B, K_off, 64, 4),
        "off_castling_targets": torch.randint(0, 2, (B, K_off, 4)).float(),
        "off_ep_targets": torch.randint(0, 9, (B, K_off)),
        "off_check_targets": torch.randint(0, 2, (B, K_off)).float(),
        "off_term_targets": torch.randint(0, 4, (B, K_off)),
        "off_legal_masks_packed": torch.randint(0, 256, (B, K_off, 233), dtype=torch.uint8),
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("1. Testing Action Space (1,858)...")
    assert NUM_ACTIONS == 1858
    for uci, is_blk in [("e2e4", False), ("e7e5", True), ("a7a8n", False), ("h2h1r", True)]:
        aid = uci_to_action_id(uci, is_black_turn=is_blk)
        assert action_id_to_uci(aid, is_black_turn=is_blk) == uci
    print("   PASS")

    print("2. Testing PerspectiveInvolution (T(T(Z)) == Z)...")
    inv = PerspectiveInvolution(480, 72)
    z_rand = torch.randn(2, 72, 480)
    assert torch.allclose(inv(inv(z_rand)), z_rand, atol=1e-6)
    print("   PASS")

    print("3. Testing ZeroInitResidualGate & Zero-Init Phase 2 history_proj...")
    gate = ZeroInitResidualGate(256, zero_init=True)
    x = torch.randn(2, 72, 256)
    assert torch.allclose(gate(x, torch.randn_like(x)), x, atol=1e-7)
    print("   PASS")

    print("4. Auditing Preset Parameter Counts (19ch sq / 16ch rule)...")
    for preset in ["compact", "pro", "frontier"]:
        cfg = get_config(preset)
        assert cfg.in_square_dim == 19 and cfg.in_rule_dim == 16
        m = ChessWorldModelV4(cfg)
        pc = m.count_parameters()
        print(
            f"   [{preset:8s}] Total={pc['total']/1e6:5.2f}M | Enc={pc['encoder']/1e6:5.2f}M | "
            f"Dyn={pc['dynamics']/1e6:5.2f}M | Reasoning={pc['reasoning']/1e6:5.2f}M ({pc['reasoning_pct']:4.1f}%) | "
            f"Heads={pc['heads']/1e6:4.2f}M"
        )
        assert 25.0 <= pc["reasoning_pct"] <= 35.0

    print("5. Testing Phase 1 Forward + Dynamic pv_len (Mate-in-1!) + Soft-Q + Regret + VoC + Backward...")
    cfg = get_config("compact")
    cfg.d_model, cfg.n_heads, cfg.d_ff = 128, 4, 256
    cfg.n_enc_layers, cfg.n_dyn_layers, cfg.n_reason_layers = 2, 2, 2
    cfg.rollout_k, cfg.offpv_k = 6, 4

    model = ChessWorldModelV4(cfg)
    ema = EMAEncoder(model.encoder)
    criterion = Phase1LossV4(cfg)
    batch = make_synthetic_batch(B=4, K=6, K_off=4)

    out = model(
        batch["sq_feats_all"][:, 0],
        batch["rule_feats_all"][:, 0],
        batch["pv_actions"],
        off_pv_actions=batch["off_pv_actions"],
    )
    ema_z = ema(batch["sq_feats_all"][:, 3], batch["rule_feats_all"][:, 3])
    losses = criterion(out, batch, ema_z_target=ema_z, ema_step_idx=3, tactical_scale=0.6)
    losses["total"].backward()

    assert model.encoder.sq_proj.weight.grad is not None
    assert model.dynamics.action_emb.weight.grad is not None
    assert model.reasoning.zero_gate.alpha.grad is not None
    assert model.heads.voc_head.mlp[0].weight.grad is not None
    print(
        f"   PASS: tot={losses['total'].item():.3f} | pol(softQ)={losses['policy'].item():.3f} | "
        f"off={losses['off_pv'].item():.3f} | reg={losses['regret'].item():.4f} | voc={losses['voc'].item():.4f}"
    )

    print("6. Testing Soft-Q Exact Identity to One-Hot CE for Single-PV...")
    logits = torch.randn(4, NUM_ACTIONS)
    acts = torch.randint(0, NUM_ACTIONS, (4, 1))
    b_single = {
        "pv_actions": acts,
        "soft_q_actions": acts,
        "soft_q_win_probs": torch.full((4, 1), 0.7),
        "soft_q_mask": torch.ones((4, 1), dtype=torch.bool),
    }
    l_sq = criterion._root_soft_q_policy_loss(logits, b_single)
    l_ce = F.cross_entropy(logits, acts[:, 0])
    assert torch.allclose(l_sq, l_ce, atol=1e-5), f"{l_sq} vs {l_ce}"
    print("   PASS: Single-PV Soft-Q == One-Hot CE identically.")

    print("7. Testing Terminal-Aware Adaptive VoC Inference...")
    legal_mask = torch.zeros(4, NUM_ACTIONS, dtype=torch.bool)
    legal_mask[:, :20] = True
    voc_out = model.infer_voc(
        batch["sq_feats_all"][:, 0],
        batch["rule_feats_all"][:, 0],
        legal_mask,
        top_m=4,
        max_depth=4,
    )
    assert voc_out["action_id"].shape == (4,) and voc_out["depth_used"].shape == (4,)
    print(f"   PASS: triggered={voc_out['voc_triggered'].tolist()}, depth={voc_out['depth_used'].tolist()}")

    print("8. Testing VoC Recall-First Threshold Calibrator (>=95% recall)...")
    rng = np.random.default_rng(0)
    N = 1000
    cliffs = rng.exponential(0.10, size=N).clip(0, 1)
    stds = (0.03 + 0.25 * cliffs + rng.normal(0, 0.02, size=N)).clip(0.005, 0.5)
    u_vols = (0.04 + 0.70 * cliffs + rng.normal(0, 0.05, size=N)).clip(0.0, 1.0)
    margins = (0.75 - 0.80 * cliffs + rng.normal(0, 0.15, size=N)).clip(0.0, 1.0)
    cal = calibrate_thresholds_from_arrays(stds, u_vols, margins, cliffs, sharp_cliff=0.15, target_recall=0.95)
    assert cal["sharp_recall"] >= 0.95
    print(
        f"   PASS: sharp_recall={cal['sharp_recall']*100:.1f}% | early_exit={cal['early_exit_rate']*100:.1f}% | "
        f"thresholds=(std<{cal['voc_std_thresh']:.3f}, vol<{cal['voc_vol_thresh']:.3f}, margin>={cal['voc_policy_margin_thresh']:.2f})"
    )

    print("9. Testing GPU-Batched Parallel Latent MCTS (B=4 simultaneous trees, 8 sims)...")
    bmcts = BatchedLatentMCTS(model, num_simulations=8)
    acts_b, pis_b, qs_b = bmcts.search_batch(
        batch["sq_feats_all"][:, 0],
        batch["rule_feats_all"][:, 0],
        legal_mask,
        history_feats=torch.tensor([[0.2, 0.0, 0.0], [0.85, 1.0, 0.0], [0.0, 0.0, 0.0], [0.5, 1.0, 1.0]]),
        add_noise=True,
        temperatures=[1.0, 0.0, 0.5, 0.0],
    )
    assert len(acts_b) == 4 and pis_b.shape == (4, NUM_ACTIONS) and np.allclose(pis_b.sum(axis=-1), 1.0, atol=1e-4)
    print(f"   PASS: actions={acts_b}, root_qs={[round(float(q), 3) for q in qs_b]}")

    print("10. Testing Phase 2 RL Freeze Discipline & Step-0 KL == 0.0 (with history_feats)...")
    ref_model = copy.deepcopy(model)
    p2_stats = model.configure_phase2_rl(freeze_grounding_heads=True)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(not p.requires_grad for p in model.dynamics.parameters())
    assert all(p.requires_grad for p in model.reasoning.parameters())
    assert model.reasoning.history_proj.weight.requires_grad

    model.eval()
    ref_model.eval()
    hist_nonzero = torch.tensor([[0.9, 1.0, 1.0], [0.5, 1.0, 0.0]])
    with torch.no_grad():
        z0 = model.encode(batch["sq_feats_all"][:2, 0], batch["rule_feats_all"][:2, 0])
        p_cur = F.log_softmax(model.predict(z0, history_feats=hist_nonzero)["policy_logits"], dim=-1)
        p_ref = F.log_softmax(ref_model.predict(z0, history_feats=None)["policy_logits"], dim=-1)
        kl0 = (p_ref.exp() * (p_ref - p_cur)).sum(dim=-1).mean().item()
    assert kl0 < 1e-7, f"Expected KL=0 even with nonzero history_feats at Step 0, got {kl0}"
    print(f"   PASS: trainable={p2_stats['trainable']} / frozen={p2_stats['frozen']} | Step-0 KL={kl0:.8f}")

    print("\nALL 10/10 V4.1 FINAL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
