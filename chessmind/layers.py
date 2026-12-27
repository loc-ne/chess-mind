"""Building blocks of the trunk: normalisation, SwiGLU, chess-aware attention bias, and the block with typed FFNs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import unpack_atk_bits_gpu

# cuDNN re-plans its attention kernel (~2.6 ms of CPU time) whenever the batch size or the number of moves
# changes, which
# here is almost every step. The flash and memory-efficient kernels have no such cost.
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps)
        return (y * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    """Gate and up projections are separate matrices so that Muon orthogonalises each of them on its own."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ZeroInitResidualGate(nn.Module):
    """x + tanh(alpha) * proj(norm(delta)), with alpha = 0 at initialisation."""

    def __init__(self, in_dim: int, d_model: int, use_norm: bool = True):
        super().__init__()
        self.norm = RMSNorm(in_dim) if use_norm else nn.Identity()
        self.proj = nn.Linear(in_dim, d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.alpha).to(x.dtype) * self.proj(self.norm(delta)).to(x.dtype)


# ----------------------------------------------------------------------------------------------------------------
# -----
# Attention bias
# ----------------------------------------------------------------------------------------------------------------
# -----


def build_geometric_basis() -> torch.Tensor:
    """(18, 64, 64): how square j relates to square i (same square, 8 directions, king / knight step, distance,
    ...).
    """
    s = torch.arange(64)
    dr, df = (s[None] >> 3) - (s[:, None] >> 3), (s[None] & 7) - (s[:, None] & 7)
    adr, adf = dr.abs(), df.abs()
    cheb = torch.maximum(adr, adf)
    diag, other = (adr == adf) & (cheb > 0), cheb > 0
    # fmt: skip
    planes = [
        cheb == 0,
        (df == 0) & (dr > 0),
        (df == 0) & (dr < 0),
        (dr == 0) & (df > 0),
        (dr == 0) & (df < 0),
        diag & (dr > 0) & (df > 0),
        diag & (dr > 0) & (df < 0),
        diag & (dr < 0) & (df > 0),
        diag & (dr < 0) & (df < 0),
        adr + adf == 1,
        (adr == 1) & (adf == 1),
        (adr * adf) == 2,
        other & (cheb <= 2),
        (cheb > 2) & (cheb <= 4),
        cheb > 4,
        other & (df == 0),
        other & (dr == 0),
    ]
    return torch.stack([p.float() for p in planes] + [1.0 / (1.0 + cheb.float())])


class AttentionBias(nn.Module):
    """Additive attention bias shared by all layers, plus a per-layer weight on the exact attack graph.

    shared   = sum_r w_r(position) * basis_r, where the basis is 18 geometric relations and `n_basis`
    learned 64 x 64
               maps, and the mixture weights are predicted from the whole position (as in
               Chessformer, arXiv 2409.12272)
    per layer = W_attack[layer] @ attack graph (who attacks, defends, pins and x-rays whom)

    Everything position-dependent starts at zero.
    """

    def __init__(
        self, d_model: int, n_heads: int, n_layers: int, total_tokens: int, d_sq: int, n_basis: int, n_channels: int
    ):
        super().__init__()
        self.n_heads, self.total_tokens = n_heads, total_tokens
        basis = build_geometric_basis()
        n_geo = basis.shape[0]
        self.register_buffer("geo_basis", basis, persistent=False)
        off_board = torch.ones(1, total_tokens, total_tokens)
        off_board[:, :64, :64] = 0.0
        self.register_buffer("off_board", off_board, persistent=False)

        self.non_board_bias = nn.Parameter(torch.zeros(n_heads, total_tokens, total_tokens))
        self.static_geo_weights = nn.Parameter(torch.zeros(n_heads, n_geo))
        self.static_learned_weights = nn.Parameter(torch.zeros(n_heads, n_basis))
        self.learned_basis = nn.Parameter(torch.randn(n_basis, 64, 64) * 0.02)
        self.sq_compress = nn.Linear(d_model, d_sq, bias=False)
        self.dyn_mlp = nn.Sequential(
            nn.Linear(64 * d_sq + d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads * (n_geo + n_basis)),
        )
        nn.init.zeros_(self.dyn_mlp[-1].weight)
        nn.init.zeros_(self.dyn_mlp[-1].bias)
        self.W_atk = nn.Parameter(torch.zeros(n_layers, n_heads, n_channels))

    def forward(self, z: torch.Tensor, atk_bits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (shared bias (B, H, T, T), attack graph (B, C, T * T))."""
        B, T, dt = z.shape[0], self.total_tokens, z.dtype

        def rms(t):  # without these two normalisations, training from scratch diverged in 3 runs out of 6
            return F.rms_norm(t.float(), (t.shape[-1],), eps=1e-6).to(t.dtype)

        basis = torch.cat([self.geo_basis.to(dt), self.learned_basis.to(dt)], dim=0)
        squares = self.sq_compress(z[:, :64]).reshape(B, -1)
        h = self.dyn_mlp[1](self.dyn_mlp[0](torch.cat([rms(squares), rms(z[:, 64])], dim=-1)))
        static = torch.cat([self.static_geo_weights, self.static_learned_weights], dim=-1).to(dt)
        weights = static.unsqueeze(0) + self.dyn_mlp[2](rms(h)).view(B, self.n_heads, -1)
        board = torch.einsum("bhr,rij->bhij", weights, basis)
        pad = (0, T - 64, 0, T - 64)
        shared = F.pad(board, pad) + (self.non_board_bias * self.off_board).to(dt)
        return shared, F.pad(unpack_atk_bits_gpu(atk_bits, dtype=dt), pad).flatten(2)

    def layer(
        self, shared: torch.Tensor, attack: torch.Tensor, i: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bias of layer i, left unevaluated so that each block materialises only its own (B, H, T, T) tensor."""
        return shared, attack, self.W_atk[i]


# ----------------------------------------------------------------------------------------------------------------
# -----
# Typed FFNs: every square goes through exactly one FFN, chosen by what stands on it
# ----------------------------------------------------------------------------------------------------------------
# -----

# Piece code (0 empty, 1-6 own PNBRQK, 7-12 opposing) -> group.
# Groups: 0 empty, 1 own pawn, 2 own knight / bishop, 3 own rook / queen, 4 own king, 5-8 the same for the opponent.
# The non-board tokens (rules, registers) form a tenth group.
GROUP_OF_PIECE = (0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8)
N_GROUPS = 9
# Largest number of squares per group on one board, for the fixed-shape path. Legal chess bounds at inference; in
# training
# five minors or majors per side are enough (never exceeded in 360,000 positions).
GROUP_CAPACITY = (62, 8, 12, 11, 1, 8, 12, 11, 1)
GROUP_CAPACITY_TRAIN = (62, 8, 5, 5, 1, 8, 5, 5, 1)


def square_groups(sq_cur: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """(B, 64) group of each square. sq_cur[..., :12] is the one-hot piece."""
    piece = sq_cur[..., :12]
    return table[(piece.argmax(-1) + 1) * (piece.sum(-1) > 0).long()]


def pad_groups(sq_cur: torch.Tensor, table: torch.Tensor, training: bool):
    """Fixed-shape routing: [(square indices (B, n), is it real or padding (B, n))] per group. Works inside
    CUDA graphs.
    """
    group, slots = square_groups(sq_cur, table), []
    for k, n in enumerate(GROUP_CAPACITY_TRAIN if training else GROUP_CAPACITY):
        t = torch.topk((group == k).to(torch.float32), n, dim=1, sorted=False)
        slots.append((t.indices, t.values > 0))
    return slots


def sort_tokens(sq_cur: torch.Tensor, table: torch.Tensor, n_extra: int, sizes=None):
    """Dynamic-shape routing: sort all tokens of the batch by group ONCE for the whole trunk, with no padding at all.

    Returns (group sizes, order, inverse order). Passing `sizes`, counted beforehand on the CPU, avoids a GPU sync.
    """
    group = F.pad(square_groups(sq_cur, table), (0, n_extra), value=N_GROUPS).flatten()
    order = torch.argsort(group, stable=True)
    inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
    if sizes is None:
        sizes = torch.bincount(group, minlength=N_GROUPS + 1).tolist()
    return list(sizes), order, inverse


class Permute(torch.autograd.Function):
    """x[p] for a permutation p with inverse q. The gradient is another permutation, not an accumulation."""

    @staticmethod
    def forward(ctx, x, p, q):
        ctx.save_for_backward(q)
        return x.index_select(0, p)

    @staticmethod
    def backward(ctx, g):
        return g.index_select(0, ctx.saved_tensors[0]), None, None


class BiasedAttention(torch.autograd.Function):
    """softmax(q k^T s + b) v, keeping a single low-precision copy of the probabilities for the backward pass."""

    @staticmethod
    def forward(ctx, q, k, v, b, s):
        p = torch.softmax(torch.matmul(q, k.transpose(-1, -2)).float() * s + b.float(), -1).to(v.dtype)
        ctx.save_for_backward(q, k, v, p)
        ctx.s = s
        return torch.matmul(p, v)

    @staticmethod
    def backward(ctx, g):
        q, k, v, p = ctx.saved_tensors
        gp, pf = torch.matmul(g, v.transpose(-1, -2)).float(), p.float()
        gs = (pf * (gp - (pf * gp).sum(-1, keepdim=True))).to(q.dtype)
        return (
            torch.matmul(gs, k) * ctx.s,
            torch.matmul(gs.transpose(-1, -2), q) * ctx.s,
            torch.matmul(p.transpose(-1, -2), g),
            gs,
            None,
        )


class TransformerBlock(nn.Module):
    """Pre-norm block: QK-norm, gated heads, value residual to the first layer, and one FFN per kind of square.

    Two equivalent execution paths:
      * sorted: tokens stay grouped by square type across layers and return to board order only inside attention. No
        padding, one matmul per group. Used for training and torch.compile.
      * padded: fixed shapes. Used for CUDA graphs in the search.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, value_residual: bool, res_scale: float, typed_ffn: bool):
        super().__init__()
        self.n_heads, self.d_head, self.res_scale = n_heads, d_model // n_heads, res_scale
        self.norm1 = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, n_heads, bias=False)
        nn.init.zeros_(self.gate.weight)
        self.v_mix = nn.Parameter(torch.ones(1, n_heads, 1, 1)) if value_residual else None
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)  # shared FFN, or the one for empty squares when typed
        self.typed_ffn = (
            nn.ModuleList(nn.ModuleDict({"ffn": SwiGLU(d_model, d_ff)}) for _ in range(N_GROUPS)) if typed_ffn else None
        )

    def specialise(self) -> None:
        """All FFNs start as copies of the shared one and then specialise."""
        for m in self.typed_ffn or ():
            m["ffn"].load_state_dict(self.ffn.state_dict())

    @property
    def ffns(self):
        return [self.ffn, *(m["ffn"] for m in self.typed_ffn)]

    def _attend(self, q, k, v, bias):
        """q, k, v (B, H, T, C)."""
        C = self.d_head
        pad = (-C) % 8
        if pad:
            q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
        if isinstance(bias, tuple):
            shared, attack, w = bias
            bias = shared + torch.matmul(w.to(attack.dtype), attack).view_as(shared)
        with torch.autocast(device_type=q.device.type, enabled=False):
            o = BiasedAttention.apply(q, k.to(q.dtype), v.to(q.dtype), bias.to(q.dtype), C**-0.5)
        return o[..., :C] if pad else o

    def forward(self, x, bias, v1: torch.Tensor | None, route=None):
        """`v1` holds the values of the first layer. `route` comes from sort_tokens (tuple) or pad_groups (list)."""
        if isinstance(route, tuple):
            return self._forward_sorted(x, bias, v1, route)
        B, T, D = x.shape
        H, C = self.n_heads, self.d_head
        hx = self.norm1(x)
        q = self.q_norm(self.w_q(hx).view(B, T, H, C)).transpose(1, 2)
        k = self.k_norm(self.w_k(hx).view(B, T, H, C)).transpose(1, 2)
        v = self.w_v(hx).view(B, T, H, C)
        if v1 is None:
            v1 = v
        elif self.v_mix is not None:
            v = torch.lerp(v1, v, self.v_mix.to(v.dtype).view(H, 1))
        o = self._attend(q, k, v.transpose(1, 2), bias)
        o = o * (2.0 * torch.sigmoid(self.gate(hx))).transpose(1, 2).unsqueeze(-1).to(o.dtype)
        x = x + self.res_scale * self.w_o(o.transpose(1, 2).reshape(B, T, D))
        h = self.norm2(x)
        return x + self.res_scale * (self.ffn(h) if self.typed_ffn is None else self._ffn_padded(h, route)), v1

    def _ffn_padded(self, x, slots):
        ffns = self.ffns
        rest = ffns[-1](x[:, 64:])
        y = torch.zeros_like(x[:, :64], dtype=rest.dtype)
        for f, (ix, valid) in zip(ffns, slots):
            i = ix.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            o = f(x.gather(1, i))
            y = y.scatter_add(1, i, o * valid.unsqueeze(-1).to(o.dtype))
        return torch.cat([y, rest], dim=1)

    def _forward_sorted(self, x, bias, v1, route):
        """x (B * T, D) ordered by square type."""
        sizes, order, inverse = route
        D, H, C = x.shape[-1], self.n_heads, self.d_head
        T = (bias[0] if isinstance(bias, tuple) else bias).shape[-1]
        hx = self.norm1(x)
        qkv = F.linear(hx, torch.cat([self.w_q.weight, self.w_k.weight, self.w_v.weight]))
        q, k, v = (Permute.apply(t, inverse, order).view(-1, T, H, C) for t in qkv.split(D, -1))
        if v1 is None:
            v1 = v
        # expanded to columns: the gradient of v_mix is then summed along contiguous memory
        elif self.v_mix is not None:
            mix = self.v_mix.to(v.dtype).view(H, 1).expand(H, C).reshape(D)
            v = torch.lerp(v1.reshape(-1, D), v.reshape(-1, D), mix).view(-1, T, H, C)
        o = self._attend(self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2), bias)
        gate = Permute.apply(self.gate(hx), inverse, order).view(-1, T, H)
        o = o * (2.0 * torch.sigmoid(gate)).transpose(1, 2).unsqueeze(-1).to(o.dtype)
        x = x + self.res_scale * self.w_o(Permute.apply(o.transpose(1, 2).reshape(-1, D), order, inverse))

        def ffn(m, t):  # gate and up in one matmul: half as many kernels
            a, b = F.linear(t, torch.cat([m.w_gate.weight, m.w_up.weight])).chunk(2, -1)
            return m.w_down(F.silu(a) * b)

        f = torch.cat([ffn(m, t) for m, t in zip(self.ffns, self.norm2(x).split(sizes))])
        return x + self.res_scale * f, v1
