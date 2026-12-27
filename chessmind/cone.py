"""Cone: a full A -> B -> C look-ahead inside ONE forward pass. The trunk is never run again.

1. Apply each candidate move A to a compact board summary, generate every LEGAL reply B on that board, keep the
   top kb.
2. Apply B on top of A (order matters), generate the legal follow-ups C of THAT reply, keep the top kc.
   Recaptures,
   opened lines and captured pieces all follow from the rules.
3. Back scores up: soft maximum over C (we choose), soft minimum over B (the opponent chooses), together with
   attention; let the A moves compare notes; push the result down and repeat.

Pieces are indexed by slot (at most 16 per side), so tables are 16 x 64 instead of 64 x 64, and occupancy is
kept in
64-bit integers, so no board is copied per node.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ladder import BETWEEN, REACH, CrossAttention, PreNormFFN
from .layers import RMSNorm

LAT = torch.arange(64) ^ 56


REACH_OPP = REACH[:, LAT][:, :, LAT]


def _pawn_pushes():
    t = torch.zeros(2, 64, 64, dtype=torch.bool)
    for s in range(8, 56):
        t[0, s, s + 8] = t[1, s, s - 8] = True
        if s < 16:
            t[0, s, s + 16] = True
        if s >= 48:
            t[1, s, s - 16] = True
    return t


def clear_lines(blockers0, gt, s, swap):
    """s (B, K, P): squares; swap = [(square (B, K), +-1 / 0 (B, K))]: changes to the blockers. Returns (B, K,
    P, 64): is s -> t clear?
    """
    B, K, P = s.shape
    d = blockers0.gather(1, s.flatten(1)[..., None].expand(-1, -1, 64)).view(B, K, P, 64)
    for x, w in swap:
        d = d + w[..., None, None].float() * gt[s * 64 + x[..., None]]
    return d < 0.5


def legal_reach(clear, reach, push, s, kind, alive, friends, foes):
    """friends, foes (B, K, 64) bool. Returns (B, K, P, 64) bool: pseudo-legal destinations (no castling or en
    passant, checks ignored).
    """
    pawn = (kind == 0)[..., None]
    cap_ok = torch.where(pawn, foes[:, :, None], ~friends[:, :, None])
    return clear & alive[..., None] & ((reach[kind, s] & cap_ok) | (push[s] & pawn & ~(friends | foes)[:, :, None]))


def _bit(b):
    """(..., 64) bool -> int64."""
    return (b.long() << torch.arange(64, device=b.device)).sum(-1)


class Cone(nn.Module):
    NV = 8
    N_B, N_C, N_D = 7, 8, 7

    def __init__(
        self,
        d_model: int,
        d_move: int,
        h: int,
        ka: int = 12,
        kb: int = 4,
        kc: int = 3,
        rounds: int = 2,
        d: int = 128,
        r: int = 64,
        d_gate: int = 32,
        std: float = 0.02,
        n_counts: int = 0,
    ):
        super().__init__()
        self.ka, self.kb, self.kc, self.rounds = ka, kb, kc, rounds
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        ds = lambda f, n=rounds: nn.ModuleList(f() for _ in range(n))
        self.norm_z, self.summary = RMSNorm(d_model), lin(d_model, r)
        # 0: the square A leaves, 1: the square B leaves
        self.arrive, self.vacate = (
            nn.Parameter(torch.randn(2, 64, r) * 0.02),
            nn.Parameter(torch.randn(2, 64, r) * 0.02),
        )
        self.norm_a, self.in_a = RMSNorm(d_move), lin(d_move, d)
        self.gq, self.gk, self.gd = (
            ds(lambda: lin(r, d_gate), 2),
            ds(lambda: lin(r, d_gate), 2),
            ds(lambda: lin(d, d_gate), 2),
        )
        self.from_src, self.from_dst, self.from_parent = (
            ds(lambda: lin(r, d), 2),
            ds(lambda: lin(r, d), 2),
            ds(lambda: lin(d, d), 2),
        )
        self.feat_b, self.feat_c = lin(self.N_B, d), lin(self.N_C, d)
        self.norm_x = ds(lambda: RMSNorm(d), 2)
        self.v_c, self.v_b, self.prior_b = (
            ds(lambda: nn.Linear(d, self.NV)),
            ds(lambda: nn.Linear(d, self.NV)),
            ds(lambda: nn.Linear(d, self.NV)),
        )
        self.up_b, self.up_a = ds(lambda: lin(self.NV, d)), ds(lambda: lin(self.NV, d))
        self.attn_bc, self.attn_ab, self.attn_aa = (
            ds(lambda: CrossAttention(d, h)),
            ds(lambda: CrossAttention(d, h)),
            ds(lambda: CrossAttention(d, h)),
        )
        self.ff_a, self.ff_b = ds(lambda: PreNormFFN(d, 2 * d)), ds(lambda: PreNormFFN(d, 2 * d))
        self.down_b, self.down_c, self.ff_c = (
            ds(lambda: lin(d, d), rounds - 1),
            ds(lambda: lin(d, d), rounds - 1),
            ds(lambda: PreNormFFN(d, 2 * d), rounds - 1),
        )
        self.norm_g, self.value, self.value_out = RMSNorm(d), nn.Linear(d, 1), lin(1, d)
        self.out = lin(d, d_move)
        self.kd, self.kb2, self.kc2 = 0, min(2, kb), min(2, kc)
        g = BETWEEN.view(64, 64, 64)  # [s, t, x]: x lies between s and t
        for n, b in (
            ("between", g),
            ("between_flat", g.permute(0, 2, 1).reshape(4096, 64).float()),
            ("reach", REACH),
            ("reach_opp", REACH_OPP),
            ("push", _pawn_pushes()),
        ):
            self.register_buffer(n, b.contiguous(), persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, std)
        for m in self.summary, *self.from_src, *self.from_dst, self.feat_b, self.feat_c:
            nn.init.normal_(m.weight, 0.0, m.in_features**-0.5)
        self.summary_counts = None
        if n_counts:  # replies and follow-ups read the rule counts on their from / to squares
            with torch.random.fork_rng(devices=[]):
                self.summary_counts = nn.Linear(n_counts, r, bias=False)
            nn.init.zeros_(self.summary_counts.weight)
        for n, b in (
            ("k_between", _bit(self.between)),
            ("k_reach", _bit(REACH)),
            ("k_reach_opp", _bit(REACH_OPP)),
            ("k_push", _bit(_pawn_pushes())),
            ("k_64", torch.arange(64)),
            ("k_one", torch.ones(64, dtype=torch.long) << torch.arange(64)),
        ):
            self.register_buffer(n, b.contiguous(), persistent=False)  # the rules as 64-bit masks

    def rules_b(self, o, s, t, piece):
        """The board after move A, with everything the next two levels need."""
        own, opp = o[..., :6].any(-1), o[..., 6:].any(-1)
        occ = own | opp
        blockers0 = torch.einsum("bx,stx->bst", occ.float(), self.between.float())
        occ_own, sm = own.float().topk(16, 1)
        occ_opp, sd = opp.float().topk(16, 1)
        lm, ld = (
            o[..., :6].to(torch.uint8).argmax(-1).gather(1, sm),
            o[..., 6:].to(torch.uint8).argmax(-1).gather(1, sd),
        )
        hs, ht = F.one_hot(s, 64).bool(), F.one_hot(t, 64).bool()
        m2, d2 = (own[:, None] & ~hs) | ht, opp[:, None] & ~ht
        t_empty = ~occ.gather(1, t)
        swap = [(s, -torch.ones_like(s)), (t, t_empty)]
        K = s.shape[1]
        sd_, ld_ = sd[:, None].expand(-1, K, -1), ld[:, None].expand(-1, K, -1)
        alive = (occ_opp > 0)[:, None] & (sd_ != t[..., None])
        eB = legal_reach(
            clear_lines(blockers0, self.between_flat, sd_, swap), self.reach_opp, self.push[1], sd_, ld_, alive, d2, m2
        )
        is_mover = sm[:, None] == s[..., None]  # (B, K, 16): the piece that just moved
        sm2, lm2 = (
            torch.where(is_mover, t[..., None], sm[:, None]),
            torch.where(is_mover, piece[..., None], lm[:, None]),
        )
        return blockers0, swap, m2, d2, sd_, ld_, eB, sm2, lm2, is_mover, (occ_own > 0)[:, None].expand(-1, K, -1)

    def rules_c(self, blockers0, swap, m2, d2, sm2, lm2, alive, bs, bt):
        """Apply B (bs, bt: (B, K, kb)) on top of A."""
        B, K, kb = bs.shape
        tile = lambda u: u[:, :, None].expand(-1, -1, kb, *u.shape[2:]).flatten(1, 2)
        s, t = bs.flatten(1), bt.flatten(1)
        m, d, sm, lm, sg = map(tile, (m2, d2, sm2, lm2, alive))
        empty = ~(m | d).gather(2, t[..., None])[..., 0]
        swap = [(tile(x), tile(w)) for x, w in swap] + [(s, -torch.ones_like(s)), (t, empty)]
        hs, ht = F.one_hot(s, 64).bool(), F.one_hot(t, 64).bool()
        m, d = m & ~ht, (d & ~hs) | ht
        return (
            legal_reach(
                clear_lines(blockers0, self.between_flat, sm, swap),
                self.reach,
                self.push[0],
                sm,
                lm,
                sg & (sm != t[..., None]),
                m,
                d,
            ),
            sm,
            lm,
            m,
            d,
            swap,
        )

    def rules_d(self, blockers0, swap, m, d, sq, kind, alive, cs, ct):
        """Apply C (cs, ct: (B, L)) on top of A and B."""
        empty = ~(m | d).gather(2, ct[..., None])[..., 0]
        hs, ht = F.one_hot(cs, 64).bool(), F.one_hot(ct, 64).bool()
        swap = swap + [(cs, -torch.ones_like(cs)), (ct, empty)]
        m, d = (m & ~hs) | ht, d & ~ht
        return legal_reach(
            clear_lines(blockers0, self.between_flat, sq, swap),
            self.reach_opp,
            self.push[1],
            sq,
            kind,
            alive & (sq != ct[..., None]),
            d,
            m,
        ), m

    def _destinations(self, reach, push, sq, kind, alive, friends, foes):
        """Pseudo-legal destinations with bitboards: sq, kind, alive (B, K, P); friends, foes (B, K).
        Returns (B, K, P, 64) bool.
        """
        occ = friends | foes
        c = (
            torch.where(
                kind == 0,
                (reach[kind, sq] & foes[..., None]) | (push[sq] & ~occ[..., None]),
                reach[kind, sq] & ~friends[..., None],
            )
            * alive
        )
        return (((c[..., None] >> self.k_64) & 1) != 0) & ((self.k_between[sq] & occ[..., None, None]) == 0)

    def forward(self, z, sq_cur, e_a, src, dst, mask, feats, aid, raw_score, counts=None):
        """Reads the base summary and patches only the changed squares, instead of materialising B x ka x
        kb summaries.
        """
        B, D, e_in, missing = z.shape[0], e_a.shape[-1], e_a, max(0, self.ka - src.shape[1])
        if missing:
            e_a, src, dst, mask, feats, aid, raw_score = (
                F.pad(u, (0, 0, 0, missing) if u.dim() == 3 else (0, missing))
                for u in (e_a, src, dst, mask, feats, aid, raw_score)
            )
        ka, kb, kc, one = self.ka, self.kb, self.kc, self.k_one
        ix = raw_score.float().masked_fill(~mask, -1e4).topk(ka, 1).indices
        take = lambda u: u.gather(1, ix)
        i3 = ix.unsqueeze(-1).expand(-1, -1, D)
        tile = lambda u: u[:, :, None].expand(-1, -1, kb, *u.shape[2:]).flatten(1, 2)
        bit_set = lambda m, i: ((m >> i) & 1) != 0
        with torch.no_grad():
            valid = take(mask)
            s, t = take(src).clamp(0, 63), take(dst).clamp(0, 63)
            piece = take(feats[..., :6].argmax(-1))
            piece = torch.where((piece == 0) & (t >= 56), 4, piece)  # promotion counts as a queen
            o = sq_cur[..., :12] > 0
            own, opp = o[..., :6].any(-1), o[..., 6:].any(-1)
            occ_own, sm = own.float().topk(16, 1)
            occ_opp, sd = opp.float().topk(16, 1)
            lo = o.to(torch.uint8)
            lm, ld = lo[..., :6].argmax(-1).gather(1, sm), lo[..., 6:].argmax(-1).gather(1, sd)
            bS, bT = one[s], one[t]
            mA, dA = (_bit(own)[:, None] & ~bS) | bT, _bit(opp)[:, None] & ~bT  # after A
            sd_, ld_ = sd[:, None].expand(-1, ka, -1), ld[:, None].expand(-1, ka, -1)
            eB = self._destinations(
                self.k_reach_opp, self.k_push[1], sd_, ld_, (occ_opp > 0)[:, None] & (sd_ != t[..., None]), dA, mA
            )
            is_mover = sm[:, None] == s[..., None]
            sm2, lm2, alive = (
                torch.where(is_mover, t[..., None], sm[:, None]),
                torch.where(is_mover, piece[..., None], lm[:, None]),
                (occ_own > 0)[:, None],
            )
        a = self.in_a(self.norm_a(e_a.gather(1, i3)))
        S = self.summary(self.norm_z(z[:, :64]))
        if self.summary_counts is not None:
            S = S + self.summary_counts(counts.to(S.dtype))
        r, dt = S.shape[-1], S.dtype
        vac0, vac1 = self.vacate[0].to(dt), self.vacate[1].to(dt)
        qA = S.gather(1, s[..., None].expand(-1, -1, r)) + self.arrive[0].to(dt)[t]

        def read(i, patch):  # read the board after the moves: changed squares take their new value
            y = S.gather(1, i.flatten(1)[..., None].expand(-1, -1, r)).view(*i.shape, r)
            for x, v in patch:
                y = torch.where((i == x[..., None])[..., None], v[..., None, :], y)
            return y

        def choose(j, patch, parent, sq, edges_, k):
            q = self.gq[j](read(sq, patch)) * (1.0 + self.gd[j](parent))[:, :, None]
            n, d_gate = q.shape[1], q.shape[-1]
            g = torch.matmul(q.flatten(1, 2), self.gk[j](S).transpose(1, 2)).view(B, n, -1, 64).float()
            o64 = self.k_64
            for x, v in patch:
                g = torch.where(
                    o64 == x[..., None, None], (q * self.gk[j](v)[:, :, None]).float().sum(-1, keepdim=True), g
                )
            g = (g * d_gate**-0.5).masked_fill(~edges_, -1e4).flatten(2)
            v, i = g.topk(k, 2)
            p, tt = i >> 6, i & 63
            ss = sq.gather(2, p)
            return (
                g,
                v,
                v > -1e3,
                p,
                ss,
                tt,
                self.from_src[j](read(ss, patch))
                + self.from_dst[j](read(tt, patch))
                + self.from_parent[j](parent)[:, :, None],
            )

        # level B: the opponent's replies
        sA = [(s, vac0[s]), (t, qA)]
        gB, vB, okB, pb, bs, bt, xB = choose(0, sA, a, sd_, eB, kb)
        with torch.no_grad():
            lb = ld_.gather(2, pb)
            feat = torch.stack(
                [
                    bt == t[..., None],
                    bit_set(mA[..., None], bt),
                    bt == s[..., None],
                    bit_set(self.k_between[bs, bt], s[..., None]),
                    bit_set(self.k_reach_opp[lb, bt], t[..., None]),
                    lb == 0,
                    lb == 5,
                ],
                -1,
            ).to(xB.dtype)
            s4, t4, m4, d4 = tile(s), tile(t), tile(mA), tile(dA)
            fs, ft = bs.flatten(1), bt.flatten(1)
            bs_, bt_ = one[fs], one[ft]
            mB, dB = m4 & ~bt_, (d4 & ~bs_) | bt_  # after A, B
            sm3, lm3 = tile(sm2), tile(lm2)
            eC = self._destinations(self.k_reach, self.k_push[0], sm3, lm3, alive & (sm3 != ft[..., None]), mB, dB)
        xB = self.norm_x[0](xB + self.feat_b(feat) + 0.1 * torch.tanh(vB * 0.1).to(xB.dtype)[..., None])

        # level C: A and B are both on the board
        sB = [(s4, tile(sA[0][1])), (t4, tile(qA))]
        qB = read(fs[..., None], sB)[:, :, 0] + self.arrive[1].to(dt)[ft]
        gC, vC, okC, pc, cs, ct, xC = choose(1, sB + [(fs, vac1[fs]), (ft, qB)], xB.flatten(1, 2), sm3, eC, kc)
        with torch.no_grad():
            lc = lm3.gather(2, pc)
            gx = self.k_between[cs, ct]
            feat = torch.stack(
                [
                    tile(is_mover).gather(2, pc),
                    ct == ft[..., None],
                    bit_set(dB[..., None], ct),
                    bit_set(gx, s4[..., None]),
                    bit_set(gx, fs[..., None]),
                    (ct == s4[..., None]) | (ct == fs[..., None]),
                    lc == 0,
                    lc == 5,
                ],
                -1,
            ).to(xC.dtype)
        okC = okC & okB.flatten(1)[..., None]
        xC = self.norm_x[1](xC + self.feat_c(feat) + 0.1 * torch.tanh(vC * 0.1).to(xC.dtype)[..., None])

        C, X = xC.flatten(0, 1), xB.flatten(0, 2)[:, None]
        colC, colB = (
            F.pad(okC.flatten(0, 1), (0, 1), value=True)[:, None, None],
            F.pad(okB.flatten(0, 1), (0, 1), value=True)[:, None, None],
        )
        knight = (valid | F.pad(torch.zeros_like(valid[:, 1:]), (1, 0), value=True))[:, None, None]
        arrive, arriveB, hasB = (
            okC.flatten(0, 1)[..., None],
            okB.flatten(0, 1)[..., None],
            okB.flatten(0, 1).any(1, keepdim=True),
        )
        for i in range(self.rounds):
            u = torch.cat([self.v_c[i](C).float().masked_fill(~arrive, -1e4), self.v_b[i](X).float()], 1)
            vb = torch.logsumexp(u, 1)
            X = (
                X
                + self.attn_bc[i](X, torch.cat([C, X], 1), colC, 0.0, None)[0]
                + self.up_b[i](torch.tanh(vb * 0.25).to(X.dtype))[:, None]
            )
            X = X + self.ff_b[i](X)
            Y = X.view(B * ka, kb, -1)
            w = self.prior_b[i](Y).float().masked_fill(~arriveB, -1e4)
            va = -torch.logsumexp(w - vb.view(B * ka, kb, -1).clamp(-20, 20), 1) + torch.logsumexp(w, 1)
            va = torch.where(hasB, va, 0.0)
            q = a.flatten(0, 1)[:, None]
            a = (
                a
                + self.attn_ab[i](q, torch.cat([Y, q], 1), colB, 0.0, None)[0].view_as(a)
                + self.up_a[i](torch.tanh(va * 0.25).to(a.dtype)).view_as(a)
            )
            a = a + self.attn_aa[i](a, a, knight, 0.0, None)[0]
            a = a + self.ff_a[i](a)
            if i + 1 < self.rounds:
                X = X + self.down_b[i](a)[:, :, None].expand(-1, -1, kb, -1).flatten(0, 2)[:, None]
                C = C + self.down_c[i](X)
                C = C + self.ff_c[i](C)
        # A fixed random readout: it was the output of a value loss that has since been removed, so it is
        # never trained.
        g = self.value(self.norm_g(a))
        y = self.out(a + self.value_out(torch.tanh(g.detach() * 0.25))) * valid[..., None]
        e = e_a.scatter_add(1, i3, y.to(e_a.dtype))
        return (e[:, : e_in.shape[1]] if missing else e), {
            "cone_gb": gB,
            "cone_gc": gC,
            "cone_sd": sd_,
            "cone_sm": sm3,
            "cone_b": (bs << 6) | bt,
            "cone_okb": okB,
            "cone_aid": torch.where(valid, take(aid), -1),
        }


def cone_loss(out: dict[str, torch.Tensor], batch, a_src, a_dst):
    """Learn from the moves actually played: a, b, c. Returns (loss, metrics)."""
    oa, gb, gc, sd, sm, ib = (out[k] for k in ("cone_aid", "cone_gb", "cone_gc", "cone_sd", "cone_sm", "cone_b"))
    n = batch["nxt"].long()
    kb, r = ib.shape[2], torch.arange(len(n), device=n.device)
    h = oa == n[:, :1]
    ja, bit_set = h.float().argmax(1), h.any(1)

    def ce(g, sq, x, y, w):
        p = sq == x[:, None]
        i = p.float().argmax(1) * 64 + y
        w = (w & p.any(1) & (g.gather(1, i[:, None])[:, 0] > -1e3)).float()
        return (F.cross_entropy(g, i, reduction="none") * w).sum() / w.sum().clamp(min=1.0), w

    b, c = n[:, 1].clamp(min=0), n[:, 2].clamp(min=0)
    bs, bt = a_src[b] ^ 56, a_dst[b] ^ 56
    lb, wb = ce(gb[r, ja], sd[r, ja], bs, bt, bit_set & (n[:, 1] >= 0))
    hb = (ib[r, ja] == ((bs << 6) | bt)[:, None]) & out["cone_okb"][r, ja]
    jc = ja * kb + hb.float().argmax(1)
    lc, wc = ce(gc[r, jc], sm[r, jc], a_src[c], a_dst[c], bit_set & hb.any(1) & (n[:, 2] >= 0) & (n[:, 1] >= 0))
    loss, n_counts = 0.10 * (lb + 0.5 * lc), {"cone_b_acc": wb.mean(), "cone_c_acc": wc.mean()}
    return loss, n_counts
