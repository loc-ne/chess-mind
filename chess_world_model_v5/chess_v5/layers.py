"""Core building blocks for Chess Mind V5: RMSNorm, Split SwiGLU, GAB [V], Attack Bias [A], Block [AE/AC/AD/AG]."""
from __future__ import annotations
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import unpack_atk_bits_gpu

_HAS_FUSED_RMS = hasattr(F, "rms_norm")

# cuDNN SDPA lập lại kế hoạch (tốn ~2.6 ms CPU mỗi lần gọi) mỗi khi kích thước batch / số nước đổi, mà ở đây đổi gần như mỗi bước
# (nhãn nước rỗng [F], Bellman [C], tầng nước đi [D]). Flash / mem-efficient không có chi phí đó.
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if _HAS_FUSED_RMS:
            with torch.autocast(device_type=x.device.type, enabled=False):
                y = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps)
            return (y * self.weight.float()).to(orig_dtype)
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * norm * self.weight.float()).to(orig_dtype)


class SwiGLU(nn.Module):
    """Split gate & up Linear layers so Muon orthogonalizes each projection independently."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class ZeroInitResidualGate(nn.Module):
    """y = x + tanh(alpha) * proj(delta_normed); at Step 0 alpha=0 => exact identity."""
    def __init__(self, in_dim: int, d_model: int, use_norm: bool = True):
        super().__init__()
        self.norm = RMSNorm(in_dim) if use_norm else nn.Identity()
        self.proj = nn.Linear(in_dim, d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.alpha).to(x.dtype) * self.proj(self.norm(delta)).to(x.dtype)


def build_geometric_basis() -> torch.Tensor:
    """Precompute 18 pure geometric chess relation planes over 64x64 square pairs."""
    basis = torch.zeros(18, 64, 64, dtype=torch.float32)
    for i in range(64):
        ri, fi = divmod(i, 8)
        for j in range(64):
            rj, fj = divmod(j, 8)
            dr, df = rj - ri, fj - fi
            adr, adf = abs(dr), abs(df)
            cheb = max(adr, adf)
            if i == j:
                basis[0, i, j] = 1.0
            else:
                if df == 0 and dr > 0:
                    basis[1, i, j] = 1.0
                elif df == 0 and dr < 0:
                    basis[2, i, j] = 1.0
                elif dr == 0 and df > 0:
                    basis[3, i, j] = 1.0
                elif dr == 0 and df < 0:
                    basis[4, i, j] = 1.0
                elif adr == adf:
                    if dr > 0 and df > 0:
                        basis[5, i, j] = 1.0
                    elif dr > 0 and df < 0:
                        basis[6, i, j] = 1.0
                    elif dr < 0 and df > 0:
                        basis[7, i, j] = 1.0
                    else:
                        basis[8, i, j] = 1.0
                if (adr == 1 and adf == 0) or (adr == 0 and adf == 1):
                    basis[9, i, j] = 1.0
                if adr == 1 and adf == 1:
                    basis[10, i, j] = 1.0
                if (adr == 2 and adf == 1) or (adr == 1 and adf == 2):
                    basis[11, i, j] = 1.0
                if cheb <= 2:
                    basis[12, i, j] = 1.0
                elif cheb <= 4:
                    basis[13, i, j] = 1.0
                else:
                    basis[14, i, j] = 1.0
                if df == 0:
                    basis[15, i, j] = 1.0
                if dr == 0:
                    basis[16, i, j] = 1.0
            basis[17, i, j] = 1.0 / (1.0 + cheb)
    return basis


class ChessformerAttackBias(nn.Module):
    """
    Combined Position-Preserving Chessformer GAB [V] + Exact Attack-Graph Bias [A].
    Supports gab_mode in {"none", "static", "dynamic", "chessformer"} and use_attack_bias.
    At Step 0: learned_basis static weights, dynamic/chessformer MLP output, and W_atk are all zero,
    yielding exact Step-0 identity with static GAB (or zero if static_rel_weights == 0).
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        total_tokens: int = 72,
        gab_mode: str = "chessformer",
        gab_per_layer: bool = False,
        d_gab_sq: int = 32,
        d_gab_basis: int = 32,
        use_attack_bias: bool = True,
        n_atk_channels: int = 7,
    ):
        super().__init__()
        assert gab_mode in ("none", "static", "dynamic", "chessformer")
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.total_tokens = total_tokens
        self.gab_mode = gab_mode
        self.gab_per_layer = gab_per_layer
        self.use_attack_bias = use_attack_bias

        basis = build_geometric_basis()
        self.num_geo = basis.shape[0]
        self.register_buffer("geo_basis", basis, persistent=False)

        nb_mask = torch.ones(1, total_tokens, total_tokens)
        nb_mask[:, :64, :64] = 0.0
        self.register_buffer("nb_mask", nb_mask, persistent=False)
        self.non_board_bias = nn.Parameter(torch.zeros(n_heads, total_tokens, total_tokens))

        if gab_mode != "none":
            self.d_gab_basis = d_gab_basis if gab_mode == "chessformer" else 0
            total_r = self.num_geo + self.d_gab_basis
            self.static_geo_weights = nn.Parameter(torch.zeros(n_heads, self.num_geo))
            if gab_mode == "chessformer":
                self.static_learned_weights = nn.Parameter(torch.zeros(n_heads, d_gab_basis))
                self.learned_basis = nn.Parameter(torch.randn(d_gab_basis, 64, 64) * 0.02)
                self.sq_compress = nn.Linear(d_model, d_gab_sq, bias=False)
                in_mlp = 64 * d_gab_sq + d_model
                out_mlp = (n_layers if gab_per_layer else 1) * n_heads * total_r
                self.dyn_mlp = nn.Sequential(
                    nn.Linear(in_mlp, d_model // 2),
                    nn.SiLU(),
                    nn.Linear(d_model // 2, out_mlp),
                )
                nn.init.zeros_(self.dyn_mlp[-1].weight)
                nn.init.zeros_(self.dyn_mlp[-1].bias)
            elif gab_mode == "dynamic":
                out_mlp = (n_layers if gab_per_layer else 1) * n_heads * self.num_geo
                self.dyn_mlp = nn.Sequential(
                    nn.Linear(2 * d_model, d_model // 2),
                    nn.SiLU(),
                    nn.Linear(d_model // 2, out_mlp),
                )
                nn.init.zeros_(self.dyn_mlp[-1].weight)
                nn.init.zeros_(self.dyn_mlp[-1].bias)

        if use_attack_bias:
            self.W_atk = nn.Parameter(torch.zeros(n_layers, n_heads, n_atk_channels))

    def forward(
        self,
        z_in: torch.Tensor,
        atk_bits: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Returns per-layer bias of shape (L, B, H, T, T) or None if completely disabled."""
        if self.gab_mode == "none" and not self.use_attack_bias:
            return None

        B = z_in.shape[0]
        L = self.n_layers
        H = self.n_heads
        T = self.total_tokens

        if self.gab_mode != "none":
            if self.gab_mode == "chessformer":
                basis_all = torch.cat([self.geo_basis.to(z_in.dtype), self.learned_basis.to(z_in.dtype)], dim=0)
                c = self.sq_compress(z_in[:, :64, :]).reshape(B, -1)
                u = torch.cat([c, z_in[:, 64, :]], dim=-1)
                dyn = self.dyn_mlp(u)
                r_dim = self.num_geo + self.d_gab_basis
            elif self.gab_mode == "dynamic":
                basis_all = self.geo_basis.to(z_in.dtype)
                ctx = torch.cat([z_in[:, :64, :].mean(dim=1), z_in[:, 64, :]], dim=-1)
                dyn = self.dyn_mlp(ctx)
                r_dim = self.num_geo
            else:  # static
                basis_all = self.geo_basis.to(z_in.dtype)
                dyn = None
                r_dim = self.num_geo

            static_w = (
                torch.cat([self.static_geo_weights, self.static_learned_weights], dim=-1)
                if self.gab_mode == "chessformer"
                else self.static_geo_weights
            ).to(z_in.dtype)

            if dyn is not None:
                if self.gab_per_layer:
                    w_v = static_w.view(1, 1, H, r_dim) + dyn.view(B, L, H, r_dim)
                    board_v = torch.einsum("blhr,rij->lbhij", w_v, basis_all)
                else:
                    w_v = static_w.unsqueeze(0) + dyn.view(B, H, r_dim)
                    board_v = torch.einsum("bhr,rij->bhij", w_v, basis_all).unsqueeze(0).expand(L, -1, -1, -1, -1)
            else:
                board_static = torch.einsum("hr,rij->hij", static_w, basis_all)
                board_v = board_static.unsqueeze(0).unsqueeze(0).expand(L, B, -1, -1, -1)
        else:
            board_v = z_in.new_zeros((L, B, H, 64, 64))

        if self.use_attack_bias and atk_bits is not None:
            atk_adj = unpack_atk_bits_gpu(atk_bits, dtype=z_in.dtype)  # (B, 7, 64, 64)
            board_a = torch.einsum("lhr,brij->lbhij", self.W_atk.to(z_in.dtype), atk_adj)
            board_total = board_v + board_a
        else:
            board_total = board_v

        nb = (self.non_board_bias * self.nb_mask).to(z_in.dtype)
        full = nb.view(1, 1, H, T, T).expand(L, B, -1, -1, -1).clone()
        full[:, :, :, :64, :64] = board_total
        return full


class BiasRefresh(nn.Module):
    """Phần cộng thêm (B, H, T, T) vào bản đồ chú ý của MỘT tầng, tính từ token hiện tại. Khuôn (geo + learned) dùng chung với bias_net."""
    def __init__(self, d_model: int, n_heads: int, n_basis: int, d_sq: int = 8, d_hidden: int = 128):
        super().__init__()
        self.n_heads, self.n_basis = n_heads, n_basis
        self.in_norm = RMSNorm(d_model)
        self.sq_compress = nn.Linear(d_model, d_sq, bias=False)
        self.dyn_mlp = nn.Sequential(nn.Linear(64 * d_sq + d_model, d_hidden), nn.SiLU(), nn.Linear(d_hidden, n_heads * n_basis))
        nn.init.normal_(self.sq_compress.weight, std=0.02)
        nn.init.normal_(self.dyn_mlp[0].weight, std=0.02)
        for p in (self.dyn_mlp[0].bias, self.dyn_mlp[2].weight, self.dyn_mlp[2].bias):
            nn.init.zeros_(p)

    def forward(self, z: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        B, T, _ = z.shape
        h = self.in_norm(z)
        w = self.dyn_mlp(torch.cat([self.sq_compress(h[:, :64]).reshape(B, -1), h[:, 64]], dim=-1)).view(B, self.n_heads, self.n_basis)
        bias = torch.matmul(w, basis.to(w.dtype).view(self.n_basis, 4096)).view(B, self.n_heads, 64, 64)
        return F.pad(bias, (0, T - 64, 0, T - 64))


class V5CoreBlock(nn.Module):
    """Square Transformer Block with split Q/K/V/O, QK-Norm, Gated Attn [AC], Value Residual [AD], Depth-uP [AG]."""
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        use_gated_attn: bool = True,
        use_value_residual: bool = True,
        res_scale: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.res_scale = res_scale

        self.norm1 = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.gate = nn.Linear(d_model, n_heads, bias=False) if use_gated_attn else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)

        self.v_mix = nn.Parameter(torch.ones(1, n_heads, 1, 1)) if use_value_residual else None

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor],
        v1: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape
        hx = self.norm1(x)
        q = self.q_norm(self.w_q(hx).view(B, T, self.n_heads, self.d_head)).transpose(1, 2)
        k = self.k_norm(self.w_k(hx).view(B, T, self.n_heads, self.d_head)).transpose(1, 2)
        v = self.w_v(hx).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if v1 is None:
            v1 = v
        elif self.v_mix is not None:
            mix = self.v_mix.to(v.dtype)
            v = mix * v + (1.0 - mix) * v1

        pad = (-self.d_head) % 8
        if pad:
            q_in, k_in, v_in = (F.pad(t, (0, pad)) for t in (q, k, v))
        else:
            q_in, k_in, v_in = q, k, v

        bias_in = attn_bias.to(q_in.dtype) if attn_bias is not None else None
        o = F.scaled_dot_product_attention(
            q_in, k_in, v_in,
            attn_mask=bias_in,
            scale=self.d_head ** -0.5,
        )
        if pad:
            o = o[..., :self.d_head]

        if self.gate is not None:
            g = (2.0 * torch.sigmoid(self.gate(hx))).transpose(1, 2).unsqueeze(-1).to(o.dtype)
            o = o * g

        x = x + self.res_scale * self.w_o(o.transpose(1, 2).reshape(B, T, D))
        x = x + self.res_scale * self.ffn(self.norm2(x))
        return x, v1
