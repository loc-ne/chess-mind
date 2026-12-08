"""Exponential Moving Average (EMA) wrapper for the RepresentationEncoder."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn


class EMAEncoder:
    def __init__(self, encoder: nn.Module, decay: float = 0.996):
        self.decay = decay
        self.model = copy.deepcopy(encoder).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def to(self, device: torch.device) -> "EMAEncoder":
        self.model.to(device)
        return self

    @torch.no_grad()
    def update(self, encoder: nn.Module) -> None:
        d = self.decay
        for p_ema, p_src in zip(self.model.parameters(), encoder.parameters()):
            p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)

    @torch.no_grad()
    def __call__(self, square_feats: torch.Tensor, rule_feats: torch.Tensor) -> torch.Tensor:
        return self.model(square_feats, rule_feats)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)
