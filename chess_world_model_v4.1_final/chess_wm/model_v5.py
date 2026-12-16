"""
Model v5 cho quy trình kiến trúc (QUY_TRINH_KIEN_TRUC.md, bước 0a).

Chỉ còn Encoder -> heads (policy / WDL / value). Bỏ Dynamics, VoC, Brain vòng 2.
Mỗi ý là một cờ trong V5Config. Tắt hết cờ = bản gốc (khối giống Encoder v4.1: RMSNorm, SwiGLU, QK-Norm, [REG], GAB động).
Các cờ được thiết kế để ở bước 0 cho KẾT QUẢ Y HỆT bản gốc (khởi tạo 0), trừ khi ý không cho phép:
  use_gated_attn   (AC): đầu ra attention nhân 2*sigmoid(W h), W = 0  -> hệ số 1 ở bước 0.
  use_value_residual (AD): v_l = a*v_l + (1-a)*v_1 (v_1 của lớp đầu), a = 1 -> y hệt ở bước 0.
  gab_mode          (V) : "dynamic" (gốc) | "static" (chỉ trọng số tĩnh) | "none" (không bias hình học).
Ý mới: thêm cờ ở đây + một test trong tests/test_model_v5.py (tắt = gốc, bật lúc khởi tạo = gốc nếu được).
µP (AG) CHƯA làm.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, SwiGLU, DynamicGeometricBias
from .model import BilinearActionHead, HLGaussValueHead, WDLHead


@dataclass
class V5Config:
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 512
    num_registers: int = 7
    in_square_dim: int = 19
    in_rule_dim: int = 16
    value_bins: int = 64
    policy_proj: int = 128
    # --- cờ ý (tắt hết = bản gốc)
    gab_mode: str = "dynamic"
    use_gated_attn: bool = False
    use_value_residual: bool = False

    @property
    def total_tokens(self) -> int:
        return 64 + 1 + self.num_registers


PRESETS = {
    "tiny": dict(d_model=64, n_layers=2, n_heads=2, d_ff=128),            # chỉ để test CPU
    "mini": dict(d_model=256, n_layers=8, n_heads=8, d_ff=512),           # ~4M, cỡ ablation Chessformer
    "pro_v2": dict(d_model=512, n_layers=10, n_heads=16, d_ff=1024),      # ~28M
}


def make_config(preset: str = "mini", **flags) -> V5Config:
    return V5Config(**{**PRESETS[preset], **flags})


class V5Block(nn.Module):
    def __init__(self, cfg: V5Config):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        assert d % h == 0
        self.n_heads, self.d_head = h, d // h
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, cfg.d_ff)
        self.gate = None
        if cfg.use_gated_attn:                       # AC: một cổng mỗi head mỗi token
            self.gate = nn.Linear(d, h, bias=False)
            nn.init.zeros_(self.gate.weight)
        self.v_mix = nn.Parameter(torch.ones(1)) if cfg.use_value_residual else None

    def forward(self, x: torch.Tensor, bias: Optional[torch.Tensor], v1: Optional[torch.Tensor]):
        B, T, D = x.shape
        hx = self.norm1(x)
        q, k, v = self.qkv(hx).view(B, T, 3, self.n_heads, self.d_head).unbind(2)
        q, k, v = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        if self.v_mix is not None:
            if v1 is None:
                v1 = v
            else:
                v = self.v_mix * v + (1 - self.v_mix) * v1
        pad = (-self.d_head) % 8
        if pad:
            q, k, v_ = (F.pad(t, (0, pad)) for t in (q, k, v))
        else:
            v_ = v
        o = F.scaled_dot_product_attention(q, k, v_, attn_mask=bias, scale=self.d_head ** -0.5)
        if pad:
            o = o[..., : self.d_head]
        if self.gate is not None:
            o = o * (2 * torch.sigmoid(self.gate(hx))).transpose(1, 2).unsqueeze(-1)
        x = x + self.proj(o.transpose(1, 2).reshape(B, T, D))
        x = x + self.ffn(self.norm2(x))
        return x, v1


class ChessModelV5(nn.Module):
    def __init__(self, cfg: V5Config):
        super().__init__()
        assert cfg.gab_mode in ("dynamic", "static", "none")
        self.cfg = cfg
        d, T = cfg.d_model, cfg.total_tokens
        self.sq_proj = nn.Linear(cfg.in_square_dim, d)
        self.sq_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.rule_proj = nn.Linear(cfg.in_rule_dim, d)
        self.reg = nn.Parameter(torch.randn(1, cfg.num_registers, d) * 0.02)
        self.in_norm = RMSNorm(d)
        self.gab = DynamicGeometricBias(d, cfg.n_heads, T) if cfg.gab_mode != "none" else None
        self.blocks = nn.ModuleList(V5Block(cfg) for _ in range(cfg.n_layers))
        self.out_norm = RMSNorm(d)
        self.policy_head = BilinearActionHead(d, cfg.policy_proj)
        self.wdl_head = WDLHead(d)
        self.value_head = HLGaussValueHead(d, cfg.value_bins)

    def _bias(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        if self.gab is None:
            return None
        if self.cfg.gab_mode == "static":            # bỏ nhánh MLP động
            g = self.gab
            board = torch.einsum("hr,rij->hij", g.static_rel_weights, g.geo_basis.to(g.static_rel_weights.dtype))
            full = g.non_board_bias * g.nb_mask
            full = full.clone()
            full[:, :64, :64] = board
            return full.unsqueeze(0).to(z.dtype)
        return self.gab(z)

    def forward(self, sq_feats: torch.Tensor, rule_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = sq_feats.shape[0]
        z = torch.cat([self.sq_proj(sq_feats) + self.sq_pos,
                       self.rule_proj(rule_feats).unsqueeze(1),
                       self.reg.expand(B, -1, -1)], 1)
        z = self.in_norm(z)
        bias, v1 = self._bias(z), None
        for blk in self.blocks:
            z, v1 = blk(z, bias, v1)
        z = self.out_norm(z)
        return {"policy_logits": self.policy_head(z[:, :64]), "wdl_logits": self.wdl_head(z),
                "value_logits": self.value_head(z)}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)
