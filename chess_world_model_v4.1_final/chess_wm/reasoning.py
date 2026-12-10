"""
Tier 3 Reasoning Brain (~29-30% of model params) for Chess World Model v4.1 Final.
  - Decouples strategic evaluation (Policy/Value/VoC) from frozen Tier 1/2 physics.
  - Bridged via ZeroInitResidualGate.
  - Includes an optional Zero-Init `history_proj` on the [RULE] token (index 64) for
    Phase 2 RL / live play when 50-move clock & 3-fold repetition history is available.
    Because ReasoningBrain is UNLOCKED in Phase 2 (unlike frozen Encoder), this avoids
    the dead-channel bug completely while keeping Phase 1 100% clean.
"""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from .config import WorldModelConfig
from .layers import (
    RMSNorm,
    DynamicGeometricBias,
    GABTransformerBlock,
    ZeroInitResidualGate,
)


class ReasoningBrain(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        # Optional Phase 2 draw-history injection on [RULE] token (Zero-Init -> 0 effect in Phase 1)
        self.history_proj = nn.Linear(cfg.phase2_history_dim, D, bias=False)
        nn.init.zeros_(self.history_proj.weight)

        self.in_norm = RMSNorm(D)
        self.gab = DynamicGeometricBias(D, cfg.n_heads, cfg.total_tokens)
        self.blocks = nn.ModuleList([
            GABTransformerBlock(D, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_reason_layers)
        ])
        self.zero_gate = ZeroInitResidualGate(D, zero_init=cfg.zero_init_reasoning)
        self.out_norm = RMSNorm(D)

    def forward(
        self,
        z: torch.Tensor,
        history_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            z:             (B, 72, D) physical latent state
            history_feats: optional (B, 3) [halfmove_clock/100, rep_1, rep_2] used in Phase 2 RL
        """
        if history_feats is not None:
            h_in = z.clone()
            h_in[:, 64, :] = h_in[:, 64, :] + self.history_proj(history_feats.to(z.dtype))
        else:
            h_in = z

        h = self.in_norm(h_in)
        attn_bias = self.gab(h)
        for blk in self.blocks:
            h = blk(h, attn_bias)
        return self.out_norm(self.zero_gate(z, h))
