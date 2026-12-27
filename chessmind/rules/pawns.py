"""Pawn structure: concepts that depend only on the pawns and kings, with their own small transformer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import RMSNorm, SwiGLU
from .tables import PAWN_MASKS

NUM_PAWN_CONCEPTS = 29


def pawn_concepts(sq: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """(B, 64, 29): pawn-structure concepts that depend only on the pawns and the two kings. Own pawns move up
    (+8).
    """
    P, Q, K, k = (sq[..., i].float() for i in (0, 6, 5, 11))
    # one matmul instead of ten
    y = (torch.cat([P, Q]) @ masks.permute(1, 0, 2).reshape(64, 512)).view(2, -1, 8, 64)
    att1, sup1, ahead1, cnt1, adj1 = (y[0, :, i] for i in (0, 2, 4, 6, 7))
    att2, sup2, ahead2, cnt2, adj2 = (y[1, :, i] for i in (1, 3, 5, 6, 7))
    z = lambda x: (x < 0.5).float()
    c = lambda x: (x > 0.5).float()
    # is the square in front of an own / opposing pawn covered by an enemy pawn?
    fwd, bwd = (F.pad(att2, (0, 8))[:, 8:], F.pad(att1, (8, 0))[:, :64])
    k1, k2 = z(cnt1 + P), z(cnt2 + Q)
    return torch.stack(
        [
            P,
            Q,
            K,
            k,
            att1 / 2,
            att2 / 2,
            c(sup1),
            c(sup2),
            c(ahead1),
            c(ahead2),
            P * z(ahead2) * z(sup2),
            Q * z(ahead1) * z(sup1),
            P * z(adj1),
            Q * z(adj2),
            P * c(cnt1),
            Q * c(cnt2),
            P * c(att1),
            Q * c(att2),
            P * z(sup1) * c(fwd),
            Q * z(sup2) * c(bwd),
            k1 * k2,
            k1,
            k2,
            c(att1) * z(sup2),
            c(att2) * z(sup1),
            z(sup1),
            z(sup2),
            P * c(ahead1 + ahead2),
            Q * c(ahead1 + ahead2),
        ],
        -1,
    )


class PawnLayer(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.h = h
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.w_q, self.w_k, self.w_v, self.w_o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.q_norm, self.k_norm = RMSNorm(d // h), RMSNorm(d // h)
        self.bias = nn.Parameter(torch.zeros(1, h, 64, 64))
        self.ffn = SwiGLU(d, 2 * d)

    def forward(self, x):
        B, T, d = x.shape
        y = self.norm1(x)
        q, k, v = (w(y).view(B, T, self.h, -1) for w in (self.w_q, self.w_k, self.w_v))
        q, k, v = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        o = F.scaled_dot_product_attention(
            q.to(v.dtype), k.to(v.dtype), v, attn_mask=self.bias.to(v.dtype), scale=(d // self.h) ** -0.5
        )
        x = x + self.w_o(o.transpose(1, 2).reshape(B, T, d))
        return x + self.ffn(self.norm2(x))


class PawnStream(nn.Module):
    def __init__(self, d_model: int, layers: int, d: int, std: float):
        super().__init__()
        self.register_buffer("masks", PAWN_MASKS.clone(), persistent=False)
        self.inp = nn.Linear(NUM_PAWN_CONCEPTS, d if layers else d_model)
        self.layers = nn.ModuleList(PawnLayer(d, max(1, d // 32)) for _ in range(layers))
        for m in self.layers.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, std)
        if layers:
            self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
            self.norm_r, self.out = RMSNorm(d), nn.Linear(d, d_model, bias=False)
            nn.init.zeros_(self.out.weight)
        else:
            nn.init.zeros_(self.inp.weight)
            nn.init.zeros_(self.inp.bias)

    def forward(self, sq_cur):
        x = self.inp(pawn_concepts(sq_cur, self.masks))
        if not len(self.layers):
            return x
        x = x + self.pos.to(x.dtype)
        for t in self.layers:
            x = t(x)
        return self.out(self.norm_r(x))
