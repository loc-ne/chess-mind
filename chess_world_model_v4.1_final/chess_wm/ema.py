"""Exponential Moving Average (EMA) Encoder for Single-Step Sampled Latent Consistency."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn


class EMAEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, decay: float = 0.996):
        super().__init__()
        self.decay = decay
        self.encoder = copy.deepcopy(encoder)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    @torch.no_grad()
    def update(self, online_encoder: nn.Module):
        ema_p = [p.data for p in self.encoder.parameters()]
        on_p = [p.data for p in online_encoder.parameters()]
        torch._foreach_lerp_(ema_p, on_p, 1.0 - self.decay)  # = p_ema*d + p_on*(1-d), 1 kernel thay vì ~200

    @torch.no_grad()
    def forward(self, square_feats: torch.Tensor, rule_feats: torch.Tensor) -> torch.Tensor:
        self.encoder.eval()
        return self.encoder(square_feats, rule_feats)
