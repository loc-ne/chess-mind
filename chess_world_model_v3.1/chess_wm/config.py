"""
Configuration presets for Chess World Model v3 Final.
Supports:
  - 'compact' (~22M params): rapid debugging / laptop T4 testing
  - '60m'     (~60M params): Sweet-Spot recommended for 10M samples on Kaggle T4/TPU
  - '100m'    (~100M params): Heavy Frontier model for Kaggle TPU v3-8 / multi-GPU
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class WorldModelConfig:
    # Core dimensions (d_model must be divisible by 8 for exact Channel-Swap Involution)
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1536
    n_enc_layers: int = 12
    n_dyn_layers: int = 4

    # Tokenization (Tensor Core aligned: 64 + 1 [RULE] + 7 [REG] = 72)
    num_squares: int = 64
    num_registers: int = 7
    in_square_dim: int = 18   # 12 piece types (canonical) + 4 castling + 1 ep_sq + 1 in_check
    in_rule_dim: int = 16     # 4 castling + 9 ep_file_onehot + 1 halfmove_norm + 1 in_check + 1 phase_norm

    # Action & Value heads
    num_actions: int = 1858
    num_value_bins: int = 64
    hl_gauss_sigma: float = 0.025  # ~1.6x bin width (1/64 = 0.0156)
    num_square_classes: int = 13   # 0=empty, 1..6=own P,N,B,R,Q,K, 7..12=opp P,N,B,R,Q,K

    # Dynamics stability & regularization
    jitter_sigma: float = 0.02
    dropout: float = 0.0
    rollout_k: int = 6

    # Loss weights (Phase 1 Pretraining)
    w_policy: float = 1.0
    w_value: float = 1.0
    w_square: float = 1.5
    w_tactical: float = 0.5
    w_rule: float = 0.5
    w_legal: float = 0.5
    w_ema_latent: float = 0.25
    w_off_pv: float = 0.5

    @property
    def total_tokens(self) -> int:
        return self.num_squares + 1 + self.num_registers  # 72

    @property
    def rule_token_idx(self) -> int:
        return self.num_squares  # 64

    @property
    def reg_start_idx(self) -> int:
        return self.num_squares + 1  # 65


def get_config(preset: str = "60m") -> WorldModelConfig:
    preset = preset.lower()
    if preset == "compact":
        return WorldModelConfig(
            d_model=384, n_heads=6, d_ff=1024, n_enc_layers=8, n_dyn_layers=3
        )
    elif preset == "60m":
        return WorldModelConfig(
            d_model=512, n_heads=8, d_ff=1536, n_enc_layers=12, n_dyn_layers=4
        )
    elif preset == "100m":
        return WorldModelConfig(
            d_model=640, n_heads=10, d_ff=1792, n_enc_layers=16, n_dyn_layers=6
        )
    else:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: 'compact', '60m', '100m'.")
