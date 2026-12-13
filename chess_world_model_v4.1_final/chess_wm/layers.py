"""
Core building blocks for Chess World Model v4.1 Final:
  1. RMSNorm
  2. SwiGLU FFN
  3. PerspectiveInvolution (Pi_flip o S): 0-param exact turn-perspective equivariance
  4. DynamicGeometricBias (GAB): board-conditioned 64x64 + 8-token attention bias
  5. GABTransformerBlock: Pre-Norm Flash/SDPA Transformer layer with QK-Norm
  6. ZeroInitResidualGate: Exact Step-0 identity residual gate for Tier 3 ReasoningBrain
  7. scale_gradient: Autograd hook for MuZero-style 0.5x dynamics unroll gradient scaling
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_HAS_FUSED_RMS = hasattr(F, "rms_norm")


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


def scale_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0 or not x.requires_grad:
        return x
    return _GradScaleFn.apply(x, scale)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    native = False  # True: chỉ ở bản sao fp16 dùng lúc chơi (grounded_search.half_copy)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.native:
            return F.rms_norm(x, (x.shape[-1],), eps=self.eps) * self.weight
        orig_dtype = x.dtype
        if _HAS_FUSED_RMS:
            # Cùng công thức (fp32, rồi nhân weight) nhưng 1 kernel: autograd chỉ giữ x_fp32 + rstd thay vì ~5 tensor fp32.
            with torch.autocast(device_type=x.device.type, enabled=False):
                y = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps)
            return y.to(orig_dtype) * self.weight
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * norm).to(orig_dtype) * self.weight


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
    Exact 0-parameter involution (Pi_flip o S) transforming latent Z from
    side-to-move perspective to opponent perspective: ((Pi_flip o S)^2)(Z) == Z.
    """
    def __init__(self, d_model: int, total_tokens: int = 72):
        super().__init__()
        assert d_model % 8 == 0, "d_model must be divisible by 8 for exact channel-swap involution"
        self.d_model = d_model
        self.me_dim = (3 * d_model) // 8
        self.opp_dim = (3 * d_model) // 8

        tok_perm = [sq ^ 56 for sq in range(64)] + list(range(64, total_tokens))
        self.register_buffer("tok_perm", torch.tensor(tok_perm, dtype=torch.long), persistent=False)

        ch_perm = (
            list(range(self.me_dim, self.me_dim + self.opp_dim))
            + list(range(0, self.me_dim))
            + list(range(self.me_dim + self.opp_dim, d_model))
        )
        self.register_buffer("ch_perm", torch.tensor(ch_perm, dtype=torch.long), persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_spatial = z.index_select(dim=1, index=self.tok_perm)
        return z_spatial.index_select(dim=2, index=self.ch_perm)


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


class DynamicGeometricBias(nn.Module):
    def __init__(self, d_model: int, n_heads: int, total_tokens: int = 72):
        super().__init__()
        self.n_heads = n_heads
        self.total_tokens = total_tokens
        basis = build_geometric_basis()
        self.num_relations = basis.shape[0]
        self.register_buffer("geo_basis", basis, persistent=False)

        self.static_rel_weights = nn.Parameter(torch.zeros(n_heads, self.num_relations))
        self.dynamic_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads * self.num_relations),
        )
        nn.init.zeros_(self.dynamic_mlp[-1].weight)
        nn.init.zeros_(self.dynamic_mlp[-1].bias)

        self.non_board_bias = nn.Parameter(torch.zeros(n_heads, total_tokens, total_tokens))
        nb_mask = torch.ones(1, total_tokens, total_tokens)
        nb_mask[:, :64, :64] = 0.0
        self.register_buffer("nb_mask", nb_mask, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        ctx = torch.cat([z[:, :64, :].mean(dim=1), z[:, 64, :]], dim=-1)
        dyn_w = self.dynamic_mlp(ctx).view(B, self.n_heads, self.num_relations)
        weights = self.static_rel_weights.unsqueeze(0) + dyn_w

        board_bias = torch.einsum("bhr,rij->bhij", weights, self.geo_basis.to(weights.dtype))
        full_bias = (self.non_board_bias * self.nb_mask).unsqueeze(0).expand(B, -1, -1, -1).clone()
        full_bias[:, :, :64, :64] = board_bias
        return full_bias.to(z.dtype)


class GABTransformerBlock(nn.Module):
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
        self.grad_checkpointing = False

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            # Chỉ giữ đầu vào block, tính lại phần trong khi backward (~+30% FLOP, activation giảm ~10x).
            return checkpoint(self._forward, x, attn_bias, use_reentrant=False)
        return self._forward(x, attn_bias)

    def _forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        # Kernel attention nhanh (memory-efficient) cần d_head chia hết cho 8; d_head=60 (pro) rơi về đường
        # "math" fp32 rất chậm. Đệm 0 lên bội số của 8 và giữ scale 1/sqrt(d_head): kết quả y hệt (phần đệm
        # không đóng góp vào q·k, cột đệm của đầu ra bị cắt bỏ).
        pad = (-self.d_head) % 8
        if pad:
            q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
            scale=self.d_head ** -0.5,
        )
        if pad:
            attn_out = attn_out[..., : self.d_head]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class ZeroInitResidualGate(nn.Module):
    """
    Zero-Initialized Channel-wise Residual Gate:
      y = x + tanh(alpha) * proj(norm(delta))
    At Step 0: alpha=0 guarantees exact identity y == x while proj != 0 ensures immediate
    non-zero gradient flow into alpha on the very first backward step.
    """
    def __init__(self, d_model: int, zero_init: bool = True):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        if zero_init:
            nn.init.zeros_(self.alpha)
        else:
            nn.init.constant_(self.alpha, 0.5)  # tanh(0.5) ~ 0.46: Brain hoạt động ngay từ bước đầu

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.alpha) * self.proj(self.norm(delta))
