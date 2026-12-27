"""Reply ladder: evaluates  score(a) = min_b [ V + D_a + D_b + D_ab ]  inside the network.

1. Opponent: score every (piece, attacked square) pair and every pawn push on the current board, keep the R strongest.
2. Rungs alternate: replies b look at our moves a (how would we answer?), then moves a look at the replies b.
3. Attention from a to b uses s_ab = D_b + D_ab, where D_ab is a low-rank product plus the geometry between the two
   moves. A reply is struck out when a captures the replying piece or blocks its path.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import unpack_atk_bits_gpu
from .layers import RMSNorm, SwiGLU


def _build_tables():
    r = lambda s: (s >> 3, s & 7)
    reach = torch.zeros(6, 64, 64, dtype=torch.bool)  # own P N B R Q K on an empty board: from s, attacks t
    # between[s, t, x]: x lies strictly between s and t on a line
    between = torch.zeros(64, 64, 64, dtype=torch.bool)
    for s in range(64):
        for t in range(64):
            (a, b), (c, d) = r(s), r(t)
            dy, dx = c - a, d - b
            if s == t:
                continue
            straight, diagonal = dy == 0 or dx == 0, abs(dy) == abs(dx)
            reach[0, s, t] = dy == 1 and abs(dx) == 1
            reach[1, s, t] = {abs(dy), abs(dx)} == {1, 2}
            reach[2, s, t], reach[3, s, t], reach[4, s, t] = diagonal, straight, diagonal or straight
            reach[5, s, t] = max(abs(dy), abs(dx)) == 1
            if straight or diagonal:
                n = max(abs(dy), abs(dx))
                for att_new in range(1, n):
                    between[s, t, (a + dy // n * att_new) * 8 + b + dx // n * att_new] = True
    push = torch.zeros(2, 64, 64, dtype=torch.bool)  # opposing pawns move down one / two squares
    for s in range(8, 56):
        push[0, s, s - 8] = True
        if s >= 48:
            push[1, s, s - 16] = True
    return reach, between, push


REACH, BETWEEN, PUSH = _build_tables()


class ReplyLadder(nn.Module):
    N_GEO = 5

    def __init__(
        self,
        d_model: int,
        d_move: int,
        n_heads: int,
        r: int = 32,
        d_g: int = 64,
        std: float = 0.02,
        res_scale: float = 1.0,
        rounds: int = 1,
    ):
        super().__init__()
        self.rounds = rounds
        self.h, self.dh, self.r, self.res_scale = n_heads, d_move // n_heads, r, res_scale
        self.g_src, self.g_dst = nn.Linear(d_model, d_g, bias=False), nn.Linear(d_model, d_g, bias=False)
        self.sc_g = d_g**-0.5
        self.in_src, self.in_dst = nn.Linear(d_model, d_move, bias=False), nn.Linear(d_model, d_move, bias=False)
        self.kind = nn.Parameter(torch.randn(4, d_move) * 0.02)
        # 'no reply worth mentioning': always available
        self.null = nn.Parameter(torch.randn(1, 1, d_move) * 0.02)
        self.norm_b = RMSNorm(d_move)
        # even: b looks at a | odd: a looks at b
        self.attend = nn.ModuleList([CrossAttention(d_move, n_heads) for _ in range(2 * rounds)])
        self.ffns = (
            nn.ModuleList([PreNormFFN(d_move, 2 * d_move) for _ in range(2 * rounds - 1)]) if rounds > 1 else None
        )
        self.w_hh_bias = nn.Parameter(torch.zeros(self.N_GEO, n_heads))
        self.w_g_bias = nn.Parameter(torch.ones(n_heads))
        for n, b in (("reach", REACH), ("between", BETWEEN), ("push", PUSH), ("flip", torch.arange(64) ^ 56)):
            self.register_buffer(n, b, persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, std)

    def forward(
        self, z, sq_cur, atk_bits, e_a, src, dst, mask, feats, aid=None, raw_score=None, reply_extra=None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, M, D = e_a.shape
        R, H = self.r, self.h
        z64 = z[:, :64]
        occ = sq_cur[..., :12] > 0
        empty = ~occ.any(-1)
        P = occ[..., 6]
        # 0: attacked by us | 1: attacked by them (including squares holding their own pieces)
        attacked = unpack_atk_bits_gpu(atk_bits[:, :2], torch.bool)
        push1 = P[:, :, None] & empty[:, None, :] & self.push[0]
        # the square passed over must be empty as well
        push2 = P[:, :, None] & empty[:, None, :] & self.push[1] & F.pad(empty, (0, 8))[:, None, 8:]
        pairs = attacked[:, 1] | push1 | push2
        g = torch.matmul(self.g_src(z64), self.g_dst(z64).transpose(1, 2)).float() * self.sc_g
        g = g.masked_fill(~pairs, -1e4).flatten(1)
        gb, ib = g.topk(R, dim=1)
        ok_b = gb > -1e3
        bs, bt = ib >> 6, ib & 63
        ps, pt = self.in_src(z64), self.in_dst(z64)
        take = lambda x, i: x.gather(1, i.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        # captures our piece / empty square / guards its own piece
        kind = torch.where(occ[..., :6].any(-1), 0, torch.where(empty, 1, 2)).gather(1, bt)
        kind = torch.where((push1 | push2).flatten(1).gather(1, ib), 3, kind)
        e_b = self.norm_b(take(ps, bs) + take(pt, bt) + self.kind[kind].to(ps.dtype))
        if reply_extra is not None:
            e_b = e_b + reply_extra(bs, bt, ok_b).to(e_b.dtype)
        e_b = torch.cat([e_b, self.null.to(e_b.dtype).expand(B, 1, D)], 1)
        ok_b = F.pad(ok_b, (0, 1), value=True)
        gb = F.pad(gb.clamp(min=-30.0), (0, 1))

        # geometry between a and b: (B, M, R)
        s, t = src.clamp(0, 63), dst.clamp(0, 63)
        piece = feats[..., :6].argmax(-1)
        S, T, BS, BT = s[:, :, None], t[:, :, None], bs[:, None], bt[:, None]
        att_new = self.reach[piece, t]  # (B, M, 64): squares the piece attacks after the move
        iT, iS = BT.expand(-1, M, -1), BS.expand(-1, M, -1)
        att_from = attacked[:, 0].gather(1, s[:, :, None].expand(-1, -1, 64))
        geo = torch.stack([T == BT, S == BT, att_new.gather(2, iT), att_new.gather(2, iS), att_from.gather(2, iT)], -1)
        blocked = self.between[bs, bt].gather(2, t[:, None].expand(-1, R, -1)).transpose(1, 2)
        ok = ok_b[:, None] & F.pad(~((T == BS) | blocked), (0, 1), value=True)
        bias = F.pad(torch.matmul(geo.to(e_a.dtype), self.w_hh_bias.to(e_a.dtype)), (0, 0, 0, 1)).permute(0, 3, 1, 2)

        m_a = mask.unsqueeze(-1).to(e_a.dtype)
        # no legal move at all: keep one column so the softmax stays finite
        attn_ok = mask | F.pad(torch.zeros_like(mask[:, 1:]), (1, 0), value=True)
        prior = self.w_g_bias.view(1, H, 1, 1) * gb[:, None, None]
        for i in range(self.rounds):
            db, _, _ = self.attend[2 * i](e_b, e_a, attn_ok[:, None, None], bias.transpose(2, 3), None)
            e_b = e_b + self.res_scale * db
            if self.ffns is not None:
                e_b = e_b + self.res_scale * self.ffns[2 * i](e_b)
            da, sab, _ = self.attend[2 * i + 1](e_a, e_b, ok[:, None], bias, prior)
            if i + 1 < self.rounds:
                e_a = e_a + self.res_scale * da
                e_a = (e_a + self.res_scale * self.ffns[2 * i + 1](e_a)) * m_a
        e_a, res = (e_a + self.res_scale * da) * m_a, {"ladder_g": g, "ladder_ab": sab[:, 0], "ladder_ib": ib}
        return e_a, res


class PreNormFFN(nn.Module):
    def __init__(self, d: int, dff: int):
        super().__init__()
        self.norm, self.ffn = RMSNorm(d), SwiGLU(d, dff)

    def forward(self, x):
        return self.ffn(self.norm(x))


class CrossAttention(nn.Module):
    """Multi-head cross-attention with an explicit score matrix, so the ladder can add its own terms to it."""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.h, self.dh = h, d // h
        self.norm_q, self.norm_kv = RMSNorm(d), RMSNorm(d)
        self.w_q, self.w_k, self.w_v, self.w_o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.q_norm, self.k_norm = RMSNorm(self.dh), RMSNorm(self.dh)

    def forward(self, x, y, ok, bias, prior):
        B, N, D = x.shape
        # one node asking a handful of nodes: multiply elementwise instead of issuing 100k tiny matmuls
        if N == 1 and prior is None and not torch.is_tensor(bias):
            c = lambda u: u.view(B, -1, self.h, self.dh)
            kv = self.norm_kv(y)
            q, att_new, v = self.q_norm(c(self.w_q(self.norm_q(x)))), self.k_norm(c(self.w_k(kv))), c(self.w_v(kv))
            # (B, L, h)
            s = ((q * att_new).float().sum(-1) * self.dh**-0.5 + bias).masked_fill(~ok[:, 0, 0, :, None], -1e4)
            occ = (s.softmax(1).to(q.dtype)[..., None] * v).sum(1)
            return self.w_o(occ.reshape(B, 1, D)), s, None
        c = lambda u: u.view(B, -1, self.h, self.dh).transpose(1, 2)
        q, kv = self.norm_q(x), self.norm_kv(y)
        s = torch.matmul(self.q_norm(c(self.w_q(q))), self.k_norm(c(self.w_k(kv))).transpose(2, 3)) * self.dh**-0.5
        s = s.float() + bias
        if prior is not None:
            s = s + prior
        s = s.masked_fill(~ok, -1e4)
        occ = torch.matmul(s.softmax(-1).to(q.dtype), c(self.w_v(kv)))
        return self.w_o(occ.transpose(1, 2).reshape(B, N, D)), s, None


def ladder_loss(
    out: dict[str, torch.Tensor],
    nxt: torch.Tensor,
    move_aid: torch.Tensor,
    move_mask: torch.Tensor,
    a_src: torch.Tensor,
    a_dst: torch.Tensor,
):
    """nxt[:, 0] = move played, nxt[:, 1] = actual reply. Learns which replies occur, and which occur after our
    move a.
    """
    b = nxt[:, 1].long()
    i = ((a_src[b.clamp(min=0)] ^ 56) << 6) | (a_dst[b.clamp(min=0)] ^ 56)
    g = out["ladder_g"]
    has = (b >= 0) & (g.gather(1, i[:, None])[:, 0] > -1e3)
    ce = lambda l, y, w: (F.cross_entropy(l.float(), y, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
    l1 = ce(g, i, has.float())
    ha = (move_aid == nxt[:, :1].long()) & move_mask
    hb = out["ladder_ib"] == i[:, None]
    ja, jb = ha.float().argmax(1), hb.float().argmax(1)
    s = out["ladder_ab"][torch.arange(len(b), device=b.device), ja]
    c2 = has & ha.any(1) & hb.any(1) & (s.gather(1, jb[:, None])[:, 0] > -1e3)
    return l1 + ce(s, jb, c2.float()), c2.float().mean()
