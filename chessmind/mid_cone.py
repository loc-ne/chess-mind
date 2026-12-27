"""Look-ahead in the MIDDLE of the trunk.

After layer `mid_cone_layer` the network drafts a policy, runs the A -> B -> C cone on its best candidates, and
writes
the result back onto the from / to squares, so the remaining layers (and the value head) keep thinking with it.
The
write-back is zero-initialised. During training one position in ten skips it, so the trunk also works without a
move list.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cone import Cone
from .heads import BilinearActionHead
from .layers import RMSNorm


class MidTrunkCone(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_move: int,
        n_heads: int,
        feat_dim: int,
        proj: int,
        width: tuple,
        d: int,
        std: float,
        drop: float = 0.1,
        n_counts: int = 0,
        n_effects: int = 0,
    ):
        super().__init__()
        self.drop = drop
        ka, kb, kc = width
        self.norm = RMSNorm(d_model)
        self.scorer = BilinearActionHead(d_model, proj)
        self.in_proj, self.norm_e = nn.Linear(2 * d_model + feat_dim, d_move, bias=False), RMSNorm(d_move)
        self.cone = Cone(d_model, d_move, n_heads, ka=ka, kb=kb, kc=kc, rounds=1, d=d, std=std, n_counts=n_counts)
        self.from_effects = nn.Linear(n_effects, d_move, bias=False) if n_effects else None
        self.norm_r = RMSNorm(d_move)
        self.delta = nn.Linear(d_move, 1)
        self.write_src, self.write_dst, self.write_global = (nn.Linear(d_move, d_model, bias=False) for _ in range(3))
        for lin in (self.in_proj, self.scorer.q_src, self.scorer.k_dst, self.scorer.promo_head):
            nn.init.normal_(lin.weight, 0.0, std)
        for lin in (self.delta, self.write_src, self.write_dst, self.write_global, self.from_effects):
            if lin is not None:
                nn.init.zeros_(lin.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.scorer.promo_head.bias)

    def forward(self, z, sq_cur, move_aid, src, dst, mask, feats, scale: float = 1.0, effects=None, counts=None):
        B, T, D = z.shape
        aid, s, t = move_aid.clamp(0, 1857), src.clamp(0, 63), dst.clamp(0, 63)
        zn, m = self.norm(z), mask[..., None].to(z.dtype)

        def at(i):
            return i[..., None].expand(-1, -1, D)

        # 1. Draft policy and move embeddings
        logits = self.scorer(zn[:, :64], logit_scale=scale)
        e = self.in_proj(torch.cat([zn.gather(1, at(s)), zn.gather(1, at(t)), feats.to(zn.dtype)], -1))
        if self.from_effects is not None:
            e = e + self.from_effects(effects.to(zn.dtype))
        e = self.norm_e(e) * m

        # 2. Look ahead
        e, info = self.cone(
            zn, sq_cur, e, src, dst, mask, feats, move_aid, logits.detach().gather(1, aid), counts=counts
        )
        e = self.norm_r(e) * m
        logits = logits.scatter_add(1, aid, (self.delta(e)[..., 0] * scale * mask.to(e.dtype)).to(logits.dtype))

        # 3. Write back, weighted by how likely each move is
        w = logits.detach().float().gather(1, aid).masked_fill(~mask, -1e4).softmax(-1).sqrt() * mask
        if self.training and self.drop > 0:
            w = w * (torch.rand(B, 1, device=z.device) >= self.drop)
        e = e * w[..., None].to(e.dtype)
        board = torch.zeros(B, 64, D, dtype=e.dtype, device=z.device)
        board = board.scatter_add(1, at(s), self.write_src(e).to(e.dtype)).scatter_add(
            1, at(t), self.write_dst(e).to(e.dtype)
        )
        rest = self.write_global(e.sum(1, keepdim=True)).to(e.dtype).expand(-1, T - 64, -1)
        out = {"mid_logits": logits, **{"mid_" + k: v for k, v in info.items()}}
        return z + torch.cat([board, rest], 1).to(z.dtype), out
