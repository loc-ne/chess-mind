"""
Core building blocks for Chess World Model v3 Final:
  1. RMSNorm
  2. SwiGLU FFN
  3. Channel-Swap Involution (Pi_flip + S): 0-param exact turn-perspective equivariance
  4. Dynamic Geometric Attention Bias (GAB): board-conditioned 64x64 + 8-token attention bias
  5. GABTransformerBlock: Pre-Norm Flash/SDPA Transformer layer
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * norm).to(orig_dtype) * self.weight
        return out


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class PerspectiveInvolution(nn.Module):
    """
    Exact 0-parameter involution (Pi_flip o S) that transforms latent Z from
    side-to-move perspective to opponent perspective while preserving residual paths:
      - Board tokens 0..63: vertically mirror square index (sq -> sq ^ 56) AND swap [me <-> opp] channels.
      - Global tokens 64..71 ([RULE] + 7 [REG]): keep token index AND swap [me <-> opp] channels.
    Partition of d_model: [me (3d/8), opp (3d/8), neutral (2d/8)].
    Verify: ((Pi_flip o S)^2)(Z) == Z identically.
    """
    def __init__(self, d_model: int, total_tokens: int = 72):
        super().__init__()
        assert d_model % 8 == 0, "d_model must be divisible by 8 for exact channel-swap involution"
        self.d_model = d_model
        self.me_dim = (3 * d_model) // 8
        self.opp_dim = (3 * d_model) // 8
        self.neu_dim = d_model - self.me_dim - self.opp_dim

        # Token permutation: 0..63 flipped vertically (sq ^ 56), 64..71 fixed
        tok_perm = [sq ^ 56 for sq in range(64)] + list(range(64, total_tokens))
        self.register_buffer("tok_perm", torch.tensor(tok_perm, dtype=torch.long), persistent=False)

        # Channel permutation: swap [0 : me_dim] <-> [me_dim : me_dim + opp_dim], keep neutral
        ch_perm = (
            list(range(self.me_dim, self.me_dim + self.opp_dim))
            + list(range(0, self.me_dim))
            + list(range(self.me_dim + self.opp_dim, d_model))
        )
        self.register_buffer("ch_perm", torch.tensor(ch_perm, dtype=torch.long), persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, 72, D)
        z_spatial = z.index_select(dim=1, index=self.tok_perm)
        return z_spatial.index_select(dim=2, index=self.ch_perm)


def build_geometric_basis() -> torch.Tensor:
    """
    Precompute 18 geometric chess relation basis planes over 64x64 square pairs:
      0: Same square
      1..4: Orthogonal directions (N, S, E, W)
      5..8: Diagonal directions (NE, NW, SE, SW)
      9: Orthogonal distance 1 (King ortho)
      10: Diagonal distance 1 (King diag)
      11: Knight jump
      12: Close Chebyshev distance (<= 2)
      13: Medium Chebyshev distance (3..4)
      14: Long Chebyshev distance (>= 5)
      15: Same file
      16: Same rank
      17: Inverse normalized distance (1 / (1 + chebyshev_dist))
    Returns: FloatTensor of shape (18, 64, 64).
    """
    R = 18
    basis = torch.zeros(R, 64, 64, dtype=torch.float32)
    for i in range(64):
        ri, fi = divmod(i, 8)
        for j in range(64):
            rj, fj = divmod(j, 8)
            dr = rj - ri
            df = fj - fi
            adr = abs(dr)
            adf = abs(df)
            cheb = max(adr, adf)

            if i == j:
                basis[0, i, j] = 1.0
            else:
                if df == 0 and dr > 0:
                    basis[1, i, j] = 1.0  # North
                elif df == 0 and dr < 0:
                    basis[2, i, j] = 1.0  # South
                elif dr == 0 and df > 0:
                    basis[3, i, j] = 1.0  # East
                elif dr == 0 and df < 0:
                    basis[4, i, j] = 1.0  # West
                elif adr == adf:
                    if dr > 0 and df > 0:
                        basis[5, i, j] = 1.0  # NE
                    elif dr > 0 and df < 0:
                        basis[6, i, j] = 1.0  # NW
                    elif dr < 0 and df > 0:
                        basis[7, i, j] = 1.0  # SE
                    else:
                        basis[8, i, j] = 1.0  # SW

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


class DynamicGeometricBias(nn.Module):
    """
    Dynamic Geometric Attention Bias (GAB) over 72x72 tokens.
    Reads the current pooled board + [RULE] state to dynamically weight 18 chess
    geometric planes per attention head, plus static learnable biases for [RULE]/[REG].
    """
    def __init__(self, d_model: int, n_heads: int, total_tokens: int = 72):
        super().__init__()
        self.n_heads = n_heads
        self.total_tokens = total_tokens
        basis = build_geometric_basis()  # (18, 64, 64)
        self.num_relations = basis.shape[0]
        self.register_buffer("geo_basis", basis, persistent=False)

        # Static base bias per head & relation + dynamic board-conditioned modulation
        self.static_rel_weights = nn.Parameter(torch.zeros(n_heads, self.num_relations))
        self.dynamic_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads * self.num_relations),
        )
        nn.init.zeros_(self.dynamic_mlp[-1].weight)
        nn.init.zeros_(self.dynamic_mlp[-1].bias)

        # Learnable bias for non-board tokens (indices 64..71) interacting with all 72 tokens
        self.non_board_bias = nn.Parameter(torch.zeros(n_heads, total_tokens, total_tokens))
        # Mask to zero out the 64x64 top-left block of non_board_bias (handled by GAB)
        nb_mask = torch.ones(1, total_tokens, total_tokens)
        nb_mask[:, :64, :64] = 0.0
        self.register_buffer("nb_mask", nb_mask, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, 72, D)
        Returns:
            attn_bias: (B, H, 72, 72) in z.dtype
        """
        B = z.shape[0]
        board_mean = z[:, :64, :].mean(dim=1)  # (B, D)
        rule_tok = z[:, 64, :]                 # (B, D)
        ctx = torch.cat([board_mean, rule_tok], dim=-1)  # (B, 2D)

        dyn_w = self.dynamic_mlp(ctx).view(B, self.n_heads, self.num_relations)
        weights = self.static_rel_weights.unsqueeze(0) + dyn_w  # (B, H, R)

        # (B, H, R) x (R, 64, 64) -> (B, H, 64, 64)
        board_bias = torch.einsum("bhr,rij->bhij", weights, self.geo_basis.to(weights.dtype))

        full_bias = (self.non_board_bias * self.nb_mask).unsqueeze(0).expand(B, -1, -1, -1).clone()
        full_bias[:, :, :64, :64] = board_bias
        return full_bias.to(z.dtype)


class GABTransformerBlock(nn.Module):
    """Pre-Norm Transformer block with QK-Norm, SDPA + Dynamic GAB, and SwiGLU FFN."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout_p = dropout

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, d_head)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, T, d_head)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x
