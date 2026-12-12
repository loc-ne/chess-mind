"""
Configuration & Presets for Chess World Model v4.1 Final (20M Multi-PV Edition).
Key architectural decisions finalized:
  - Clean 19-ch square & 16-ch [RULE] inputs for frozen Tier 1 Encoder (zero dead channels
    from Lichess 4-field FENs; 50-move & 3-fold draw rules are enforced exactly at the
    MCTS/Arena level and optionally injected via Zero-Init history gate into unlocked Tier 3
    ReasoningBrain during Phase 2 RL).
  - Balanced 3-Tier depth (Encoder 5L : Dynamics 4L : ReasoningBrain 4L, ~29-30% capacity).
  - Supports variable-length PV1 (`pv_len` in 1..6) so short Mate-in-1..5 positions are preserved.
  - Multi-PV Soft-Q Policy Distillation + 1-Ply Mined Human Blunder supervision.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class WorldModelConfig:
    # Model dimensions (d_model MUST be divisible by 8 for exact PerspectiveInvolution)
    d_model: int = 480
    n_heads: int = 8
    d_ff: int = 1216
    dropout: float = 0.0

    # 3-Tier balanced depth (Encoder : Dynamics : ReasoningBrain)
    n_enc_layers: int = 5
    n_dyn_layers: int = 4
    n_reason_layers: int = 4

    # Token layout: 64 squares + 1 [RULE] + 7 [REG] = 72 tokens (TensorCore/TPU aligned)
    num_squares: int = 64
    num_registers: int = 7
    total_tokens: int = 72

    # Clean v4.1 Input Feature Dimensions (100% populated in Lichess Phase 1 — ZERO dead channels)
    # 19 square channels:
    #   0..11:  12 piece planes (own P,N,B,R,Q,K; opp P,N,B,R,Q,K)
    #   12:     empty square mask
    #   13..16: castling rights broadcast (own K/Q, opp K/Q)
    #   17:     en passant target square mask
    #   18:     in-check broadcast
    in_square_dim: int = 19

    # 16 global [RULE] channels:
    #   0..3:   castling (4)
    #   4..12:  ep file one-hot + none (9)
    #   13:     in_check (1)
    #   14:     normalized material balance [-1, 1] (1)
    #   15:     game phase [0=endgame, 1=opening] (1)
    in_rule_dim: int = 16

    # Optional Phase 2 history dim injected ONLY into unlocked Tier 3 ReasoningBrain (Zero-Init):
    # [halfmove_clock / 100.0, rep_1, rep_2]
    phase2_history_dim: int = 3

    # Action & Output head dims
    num_actions: int = 1858
    num_value_bins: int = 64
    num_square_classes: int = 13
    hl_gauss_sigma: float = 0.025

    # Rollout & Multi-PV Soft-Q horizons
    rollout_k: int = 6
    offpv_k: int = 6
    max_soft_q_moves: int = 6          # Up to 5 Stockfish PVs + 1 mined human blunder
    soft_q_temperature: float = 0.04   # Win-prob softmax temperature (~16 cp sensitivity)

    # Stability & Regularization
    jitter_sigma: float = 0.015
    dynamics_grad_scale: float = 0.5   # MuZero-style 0.5x gradient scaling along dynamics unroll
    # Phase 1: KHÔNG zero-init cổng Brain. Với alpha=0, gradient vào 4 lớp Brain bị nhân tanh(alpha)~0 nên Brain
    # gần như không học ở đầu Phase 1, Policy/Value học tắt qua Z. Tính chất "KL=0 ở bước 0" của Phase 2 vẫn giữ
    # nguyên vì Phase 2 nạp đúng trọng số Phase 1.
    zero_init_reasoning: bool = False

    # Phase 1 Loss Weights (v4.1 Final)
    w_policy: float = 1.0
    w_value: float = 1.0
    w_square: float = 1.0
    w_tactical: float = 0.4            # Moderate weight + cosine decay so it doesn't crowd out strategy
    tactical_min_scale: float = 0.25
    w_rule: float = 0.5
    w_legal: float = 0.5
    w_ema_latent: float = 0.5
    w_off_pv: float = 0.8              # Full Multi-PV / Mined-Blunder refutation trajectory
    w_regret: float = 1.0              # Counterfactual Regret (Delta V) supervision
    w_volatility: float = 0.5          # VoC future cliff predictor u_vol supervision

    # Counterfactual Regret weighting (upweight genuine traps/blunders, no false penalty on equal moves)
    regret_trap_threshold: float = 0.15
    regret_trap_weight: float = 2.0

    # Adaptive Value-of-Computation (VoC) Inference Defaults (Calibrated via scripts/calibrate_voc.py)
    voc_std_thresh: float = 0.055
    voc_vol_thresh: float = 0.08
    voc_policy_margin_thresh: float = 0.55
    voc_top_m: int = 4
    voc_max_depth: int = 6
    voc_prior_blend: float = 0.10

    # G3: Brain lặp chung trọng số (1 = kiến trúc Phase 1) và head Thắng/Hòa/Thua
    brain_rounds: int = 1
    use_wdl: bool = False

    # Phase 2 RL Anchor Settings
    phase2_kl_coef: float = 0.05
    phase2_kl_target: float = 0.04     # Strict target window [0.02, 0.08]
    phase2_kl_max: float = 0.09


def get_config(preset: str = "pro") -> WorldModelConfig:
    preset = preset.lower().strip()
    if preset == "compact":
        # ~21.1M params (Reasoning Brain ~6.1M, ~29%)
        return WorldModelConfig(
            d_model=352,
            n_heads=8,
            d_ff=896,
            n_enc_layers=5,
            n_dyn_layers=4,
            n_reason_layers=4,
        )
    elif preset == "pro":
        # ~38.5M params (Reasoning Brain ~11.2M, ~29%) — Sweet-spot for 20M Multi-PV
        return WorldModelConfig(
            d_model=480,
            n_heads=8,
            d_ff=1216,
            n_enc_layers=5,
            n_dyn_layers=4,
            n_reason_layers=4,
        )
    elif preset == "frontier":
        # ~75.4M params (Reasoning Brain ~22.2M, ~29%) — High-capacity tier
        return WorldModelConfig(
            d_model=672,
            n_heads=12,
            d_ff=1728,
            n_enc_layers=5,
            n_dyn_layers=4,
            n_reason_layers=4,
        )
    else:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: compact, pro, frontier.")
