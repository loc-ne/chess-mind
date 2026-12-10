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
        d = self.decay
        for p_ema, p_on in zip(self.encoder.parameters(), online_encoder.parameters()):
            p_ema.data.mul_(d).add_(p_on.data, alpha=1.0 - d)

    @torch.no_grad()
    def forward(self, square_feats: torch.Tensor, rule_feats: torch.Tensor) -> torch.Tensor:
        self.encoder.eval()
        return self.encoder(square_feats, rule_feats)
