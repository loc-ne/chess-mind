"""Rule features PER MOVE: what changes on the board, and what it is worth."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import unpack_atk_bits_gpu
from ..ladder import BETWEEN, REACH
from ..layers import RMSNorm
from .pawns import pawn_concepts
from .squares import ExchangeCounts
from .tables import PAWN_MASKS, STATS, StaticTables, collinear_table


class MoveFootprint(nn.Module):
    def __init__(self, d_model: int, d_move: int, r: int = 32, n_counts: int = 0):
        super().__init__()
        self.quiet = QuietMoveEffects(d_move)
        self.n_kinds, self.K, self.rank = 3, {1: 4, 2: 7, 3: 11}[3], r
        self.v = nn.Linear(d_model, self.K * r, bias=False)
        self.norm, self.out = RMSNorm(self.K * (r + 1)), nn.Linear(self.K * (r + 1), d_move, bias=False)
        nn.init.normal_(self.v.weight, 0.0, d_model**-0.5)
        nn.init.zeros_(self.out.weight)
        self.v_counts = self.out_counts = None
        # also read the raw counts (BoardCounts) on the changed squares and on the from / to squares
        if n_counts:
            self.v_counts, self.out_counts = (
                nn.Linear(n_counts + 12, self.K * r, bias=False),
                nn.Linear(2 * (n_counts + 12), d_move, bias=False),
            )
            nn.init.normal_(self.v_counts.weight, 0.0, 0.1), nn.init.zeros_(self.out_counts.weight)
        self.inp_reply = self.out_reply = None
        self.inp_reply, self.out_reply = nn.Linear(self.quiet.N + 18, 128), nn.Linear(128, d_move, bias=False)
        nn.init.zeros_(self.out_reply.weight)
        for n, b in (
            ("masks", PAWN_MASKS.clone()),
            ("reach", REACH),
            ("between_lines", BETWEEN.view(4096, 64).float()),
            ("line", collinear_table()),
            ("flip", torch.arange(64) ^ 56),
        ):
            self.register_buffer(n, b, persistent=False)

    def footprint(self, sq, src, dst, feats, blk=None):
        """(B, M, K, 64) bool: the squares whose status is changed by each move."""
        s, t = src.clamp(0, 63), dst.clamp(0, 63)
        o = sq[..., :12] > 0
        piece = feats[..., :6].argmax(-1)
        P, Q = o[..., 0].float(), o[..., 6].float()
        pawn, promo = piece == 0, (piece == 0) & (t >= 56)
        takes_pawn = Q.gather(1, t)[..., None]
        S1, S2, F1, COT = self.masks[2], self.masks[3], self.masks[4], self.masks[6]
        sup1, sup2 = (P @ S1)[:, None], (Q @ S2)[:, None]
        w = pawn[..., None].float()
        # squares that no own pawn will ever be able to defend again
        hole1 = (sup1 > 0.5) & (sup1 - w * S1[s] + w * (~promo)[..., None].float() * S1[t] < 0.5)
        # same for the opponent, when the move captures a pawn
        hole2 = (sup2 > 0.5) & (sup2 - takes_pawn * S2[t] < 0.5)
        front = pawn[..., None] & (F1[t] > 0)
        same_file = (pawn & ((s & 7) != (t & 7)))[..., None] & (COT[s] > 0)
        R = [hole1, hole2, front, same_file]
        if self.n_kinds > 1:
            d0 = self.blockers(sq) if blk is None else blk  # number of pieces standing between two squares
            take = lambda i: d0.gather(1, i[..., None].expand(-1, -1, 64))
            reach_old = self.reach[piece, s] & (take(s) < 0.5)
            # is the vacated square on the line?
            b = self.between_lines.view(64, 64, 64)[t, :].gather(3, s[..., None, None].expand(-1, -1, 64, 1))[..., 0]
            gained = self.reach[torch.where(promo, 4, piece), t] & (take(t) - b < 0.5)
            R += [gained & ~reach_old, reach_old & ~gained, gained & reach_old]
        if self.n_kinds > 2:  # lines of OTHER sliders that open when s is vacated or close when t is occupied
            G = self.between_lines.view(64, 64, 64)
            for sides in (0, 6):
                # (B, a, x): slider on a, aligned with x
                T = sum((o[..., sides + q].float()[..., None] * self.reach[q].float()) for q in (2, 3, 4))
                # exactly one blocker, and it is the piece on s
                clear = torch.einsum("bax,axs->bsx", T * ((d0 - 1).abs() < 0.5), G) > 0.5
                ch = torch.einsum("bax,axs->bsx", T * (d0 < 0.5), G) > 0.5
                take2 = lambda m, i: m.gather(1, i[..., None].expand(-1, -1, 64))
                e = torch.arange(64, device=s.device)
                # (B, M, 64): squares on the s-t line stay blocked by the moving piece itself
                on_line = self.line[s, t]
                R += [take2(clear, s) & ~on_line & (e != t[..., None]), take2(ch, t) & ~on_line & (e != s[..., None])]
        return torch.stack(R, 2)

    def blockers(self, sq):
        """(B, 64, 64): number of pieces between two squares."""
        return ((sq[..., :12] > 0).any(-1).float() @ self.between_lines.t()).view(-1, 64, 64)

    def compute_rules(self, sq, src, dst, mask, feats, atk_bits=None, hist=None):
        """Everything the rules say about our candidate moves. Runs once before the trunk and is shared by
        the mid-trunk cone and the output head. Returns (changed squares, effects, hidden features).
        """
        with torch.no_grad():
            blk = self.blockers(sq) if self.n_kinds > 1 else None
            m = self.footprint(sq, src, dst, feats, blk) & mask[..., None, None]
            x = (
                None
                if self.quiet is None
                else self.quiet.standardize(self.quiet.compute(sq, atk_bits, src, dst, feats, m, hist, blk=blk))
            )
        return m, x, None if x is None else self.quiet.hidden(x.to(feats.dtype), feats)

    def reply_effects(self, sq, atk_bits, bs, bt, ok):
        """Effects of each opposing REPLY (bs -> bt on the current board): flip the board and reuse exactly
        the same code as for our own moves. Pseudo-replies that are not playable yet (guarding a
        friendly piece, pawn capture onto an empty square) stay zero.
        """
        with torch.no_grad():
            L = self.flip
            f = sq[:, L]
            f = torch.cat([f[..., 6:12], f[..., :6], f[..., 12:13], f[..., 15:17], f[..., 13:15], f[..., 17:19]], -1)

            a = unpack_atk_bits_gpu(atk_bits[:, :2], torch.float32).flip(1)[:, :, L][:, :, :, L]
            s, t = bs ^ 56, bt ^ 56
            blk = self.blockers(f)
            o = f[..., :12] > 0
            take = lambda X: X.gather(1, t)
            piece = o[..., :6].to(torch.uint8).argmax(-1).gather(1, s)
            own, theirs = take(o[..., :6].any(-1)), take(o[..., 6:].any(-1))
            can_go = ok & ~own & ((piece != 0) | theirs | ((s & 7) == (t & 7)))
            captured = o[..., 6:].to(torch.uint8).argmax(-1).gather(1, t)
            z = torch.zeros_like(s, dtype=torch.float32)
            fe = torch.cat(
                [
                    F.one_hot(piece, 6).float(),
                    (~theirs).float()[..., None],
                    F.one_hot(captured, 6).float() * theirs[..., None],
                    ((piece == 0) & (t >= 56)).float()[..., None],
                ]
                + [z[..., None]] * 17,
                -1,
            )
            m = self.footprint(f, s, t, fe, blk) & can_go[..., None, None]
            v = o[..., 11].to(torch.uint8).argmax(1)[:, None, None].expand(-1, s.shape[1], 1)
            fe[..., 17] = (m[:, :, 4] | m[:, :, 6] | m[:, :, 7]).gather(2, v)[..., 0].float()
            x = self.quiet.standardize(self.quiet.compute(f, None, s, t, fe, m, None, a=a, blk=blk))
        return torch.cat([x, fe[..., :18]], -1) * can_go[..., None], can_go

    def reply_encoder(self, sq, atk_bits):
        """Callback handed to ReplyLadder, which first has to choose the replies."""

        def f(bs, bt, ok):
            x, _ = self.reply_effects(sq, atk_bits, bs, bt, ok)
            return self.out_reply(F.silu(self.inp_reply(x)))

        return f

    def forward(
        self, z, sq, src, dst, mask, feats, counts=None, atk_bits=None, hist=None, return_effects=False, rules=None
    ):
        m, quiet, captured = self.compute_rules(sq, src, dst, mask, feats, atk_bits, hist) if rules is None else rules
        v = self.v(z[:, :64])
        if self.v_counts is not None:
            counts = torch.cat([counts, (sq[..., :12] > 0).to(counts.dtype)], -1)
            v = v + self.v_counts(counts)
        v = v.view(z.shape[0], 64, self.K, self.rank).transpose(1, 2)  # (B, K, 64, r)
        m = m.transpose(1, 2).to(v.dtype)  # (B, K, M, 64)
        n = m.sum(-1, keepdim=True)
        y = torch.cat([torch.matmul(m, v) * (1.0 + n) ** -0.5, n * 0.125], -1).transpose(1, 2).flatten(2)
        y = self.out(self.norm(y))
        if self.v_counts is not None:
            take = lambda i: counts.gather(1, i.clamp(0, 63)[..., None].expand(-1, -1, counts.shape[-1]))
            y = y + self.out_counts(torch.cat([take(src), take(dst)], -1))
        if quiet is not None:
            y = y + self.quiet.out(captured)
        y = y * mask[..., None]
        # the effects double as targets for PracticeHead (training only)
        return (y, quiet) if return_effects else y


class QuietMoveEffects(nn.Module):
    """EFFECTS of each move, scored with exact exchanges and aimed at quiet moves. No forward pass and no new
    board: only the squares changed by the move are added or subtracted.
    0 new threats | 1 the largest | 2 pressure released | 3 own pieces newly defended | 4 own pieces
      abandoned
    5 what this piece is losing on its old square | 6 on its new square | 7 own material hanging after the
      move | 8 total threats after it
    9-10 reachable / unattacked squares from the new square | 11-12 from the old one | 13 share of our
         pieces less mobile than this one
    14-15 hits on their king zone, new / old | 16-17 cover of our king zone, new / old
    18-19 safe landing squares taken from / given to the opponent | 20-22 approach to their king, our king,
          the centre
    """

    N = 23

    def __init__(self, d_move: int, d: int = 128):
        super().__init__()
        self.patterns = MovePatterns()
        self.structure = StructureEffects()
        self.king_hunt = KingHuntEffects()
        self.exchanges = ExchangeCounts()
        self.squeeze = SqueezeEffects()
        self.plans = PlanEffects()
        self.N = (
            QuietMoveEffects.N
            + PlanEffects.N
            + SqueezeEffects.N
            + KingHuntEffects.N
            + StructureEffects.N
            + MovePatterns.N
        )
        s = torch.arange(64)
        r, c = s >> 3, s & 7
        self.register_buffer(
            "king_dist",
            torch.maximum((r[None] - r[:, None]).abs(), (c[None] - c[:, None]).abs()).float(),
            persistent=False,
        )
        self.register_buffer(
            "center", torch.maximum((2 * r - 7).abs(), (2 * c - 7).abs()).float() * 0.5, persistent=False
        )
        self.register_buffer("between_flat", BETWEEN.view(4096, 64).float(), persistent=False)
        self.register_buffer("masks", PAWN_MASKS.clone(), persistent=False)
        T = STATS["move"]
        for n, v in (
            ("keep", torch.tensor(T["keep"])),
            ("mean", torch.tensor(T["mean"])),
            ("std", torch.tensor(T["std"])),
        ):
            self.register_buffer(n, v, persistent=False)
        self.N = len(T["keep"])
        self.norm, self.inp, self.out = nn.Identity(), nn.Linear(self.N + 31, d), nn.Linear(d, d_move, bias=False)
        nn.init.zeros_(self.out.weight)

    def compute(self, sq, atk_bits, src, dst, feats, m, hist=None, a=None, blk=None):

        o = sq[..., :12] > 0
        a = unpack_atk_bits_gpu(atk_bits[:, :2], torch.float32) if a is None else a
        A, D = o[..., :6].float(), o[..., 6:].float()
        cA, cD = A.sum(-1), D.sum(-1)
        blk = ((cA + cD) @ self.between_flat.t()).view(-1, 64, 64) if blk is None else blk
        # computed once, shared by every group
        cache = (blk, (blk < 0.5).float(), pawn_concepts(o, self.masks).float())
        cnt1, cnt2 = a[:, 0].transpose(1, 2) @ A, a[:, 1].transpose(1, 2) @ D
        worth = self.exchanges.worth
        # the king has no value here (checks are already in the move features)
        g1, g2 = (A[..., :5] @ worth[:5], D[..., :5] @ worth[:5])
        swap = self.exchanges.exchange
        I = torch.eye(6, device=sq.device)
        # (B, 6, 64, 6): add / remove one own piece of type q
        plus, minus = (cnt1[:, None] + I[:, None], (cnt1[:, None] - I[:, None]).clamp(min=0))
        ex1, ex2 = lambda u: u[:, None].expand(-1, 6, -1), lambda u: u[:, None].expand(-1, 6, -1, -1)
        W0, L0 = swap(g2, cnt1, cnt2), swap(g1, cnt2, cnt1)  # what we can win now / what we are losing now
        G, W = swap(ex1(g2), plus, ex2(cnt2)) - W0[:, None], W0[:, None] - swap(ex1(g2), minus, ex2(cnt2))
        S, L = L0[:, None] - swap(ex1(g1), ex2(cnt2), plus), swap(ex1(g1), ex2(cnt2), minus) - L0[:, None]
        s, t = src.clamp(0, 63), dst.clamp(0, 63)
        piece = feats[..., :6].argmax(-1)
        q2 = torch.where((piece == 0) & (t >= 56), 4, piece)
        take = lambda X, q: X.gather(1, q[..., None].expand(-1, -1, 64))
        m = m.float()
        gained, lost, kept = m[:, :, 4], m[:, :, 5], m[:, :, 6]
        opposite = 1 - F.one_hot(s, 64).float()  # the vacated square no longer holds a piece
        not_t = 1 - F.one_hot(t, 64).float()
        threat_gain, released = gained * take(G, q2), lost * take(W, piece) * not_t
        guarded, forgotten = gained * take(S, q2) * opposite, lost * take(L, piece)
        gq = worth[q2] * (q2 < 5)
        at_s = L0.gather(1, s)
        nt1, nt2 = cnt1.gather(1, t[..., None].expand(-1, -1, 6)), cnt2.gather(1, t[..., None].expand(-1, -1, 6))
        at_t = swap(gq, nt2, (nt1 - F.one_hot(piece, 6)).clamp(min=0))
        hanging = L0.sum(1, keepdim=True) - at_s - guarded.sum(-1) + forgotten.sum(-1) + at_t
        threat = W0.sum(1, keepdim=True) - W0.gather(1, t) + threat_gain.sum(-1) - released.sum(-1)
        can_go = (1 - cA)[:, None]
        quiet = can_go * (cnt2.sum(-1) == 0)[:, None]
        reach_new, reach_old = gained + kept, lost + kept
        # squares not attacked by the enemy, per own piece
        mobility = (a[:, 0] @ (quiet[:, 0])[..., None])[..., 0]
        heavy = A[..., 1:5].sum(-1)
        better = ((mobility[:, None] < mobility.gather(1, s)[..., None]).float() * heavy[:, None]).sum(-1) / heavy.sum(
            1, keepdim=True
        ).clamp(min=1)
        king1, king2 = A[..., 5].argmax(1), D[..., 5].argmax(1)
        z1, z2 = (self.king_dist[king1] <= 1).float()[:, None], (self.king_dist[king2] <= 1).float()[:, None]
        # the opponent can land there and we do not guard it
        landing = ((cnt2[..., 1:5].sum(-1) > 0) & (cnt1.sum(-1) == 0) & (cD == 0)).float()[:, None]
        # a single own guard: if it leaves, the opponent can land there
        landing2 = ((cnt2[..., 1:5].sum(-1) > 0) & (cnt1.sum(-1) == 1) & (cD == 0)).float()[:, None]
        k1, k2 = self.king_dist[king1], self.king_dist[king2]
        x = [
            threat_gain.sum(-1) / 5,
            threat_gain.amax(-1) / 5,
            released.sum(-1) / 5,
            guarded.sum(-1) / 5,
            forgotten.sum(-1) / 5,
            at_s / 5,
            at_t / 5,
            hanging / 5,
            threat / 5,
            (reach_new * can_go).sum(-1) / 8,
            (reach_new * quiet).sum(-1) / 8,
            (reach_old * can_go).sum(-1) / 8,
            (reach_old * quiet).sum(-1) / 8,
            better,
            (reach_new * z2).sum(-1) / 3,
            (reach_old * z2).sum(-1) / 3,
            (reach_new * z1).sum(-1) / 3,
            (reach_old * z1).sum(-1) / 3,
            (gained * landing).sum(-1) / 4,
            (lost * landing2).sum(-1) / 4,
            (k2.gather(1, s) - k2.gather(1, t)) / 3,
            (k1.gather(1, s) - k1.gather(1, t)) / 3,
            (self.center[s] - self.center[t]) / 3,
        ]
        x = torch.stack(x, -1)
        if self.plans is not None:
            x = torch.cat([x, self.plans(self, o, a, A, D, cnt1, cnt2, g1, g2, s, t, piece, q2, m, cache)], -1)
        if self.squeeze is not None:
            x = torch.cat([x, self.squeeze(a, A, D, cnt1, cnt2, s, t, m)], -1)
        if self.king_hunt is not None:
            x = torch.cat([x, self.king_hunt(self, o, a, A, D, cnt1, cnt2, g1, g2, s, t, piece, q2, m, cache)], -1)
        if self.structure is not None:
            x = torch.cat([x, self.structure(self, a, A, D, cnt1, cnt2, s, t, piece, q2, m, cache)], -1)
        if self.patterns is not None:
            x = torch.cat([x, self.patterns(self, sq, hist, a, A, D, cnt1, cnt2, s, t, piece, q2, m, feats, cache)], -1)
        return x

    def standardize(self, x):
        return ((x[..., self.keep] - self.mean) / self.std).clamp(-5.0, 5.0)

    def hidden(self, x, feats):
        return F.silu(self.inp(self.norm(torch.cat([x, feats], -1))))

    def forward(self, x, feats):
        return self.out(self.hidden(x, feats))


class PlanEffects(nn.Module):
    """PLAN behind a quiet move, 26 numbers per move:
    0-1    control of the centre gained / lost (4 central squares count 1, the ring around them 0.5)
    2-3    pawn shield of our / their king weakened or strengthened
    4-5    squares around our king / in the centre that no own pawn can ever defend again
    6-9    our sliders towards their king zone: opened | closed; theirs towards ours: opened | closed
    10-11  from the new square, the best threat the NEXT move could make from a safe square, and how many such squares
    12     same from the old square (does the piece make progress?)
    13-14  prophylaxis: largest / total opposing threat this move prevents
    15     opposing threat exposed when the piece leaves
    16-17  minor piece leaves the back rank | castling, or a king / rook move that gives it up
    18-19  minor piece on a pawn-protected outpost | outposts it attacks from there
    20-21  rook or queen: how open the new / old file is (1 open, 0.5 half-open)
    22-23  pawn: storms their king zone | advances our king's shield
    24-25  current danger of our / their king
    """

    N = 26

    def __init__(self):
        super().__init__()
        s = torch.arange(64)
        r, c = s >> 3, s & 7
        center = torch.where(
            (r >= 3) & (r <= 4) & (c >= 3) & (c <= 4),
            1.0,
            torch.where((r >= 2) & (r <= 5) & (c >= 2) & (c <= 5), 0.5, 0.0),
        )
        # [side][king square, pawn square]
        shield = torch.stack(
            [
                ((c[None] - c[:, None]).abs() <= 1)
                & (d * (r[None] - r[:, None]) >= 1)
                & (d * (r[None] - r[:, None]) <= 2)
                for d in (1, -1)
            ]
        ).float()
        for n, b in (
            ("center_ring", center),
            ("shield", shield),
            ("file", (c[None] == c[:, None]).float()),
            ("heavy", torch.tensor([0.0, 2.0, 2.0, 3.0, 5.0, 0.0])),
            ("rank", r),
            ("reach", REACH.clone()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
        ):
            self.register_buffer(n, b, persistent=False)

    def best_next_threat(self, y, g, atks, defs, guarded, total_def, clear):
        """(B, 6, 64): if a piece of type q of the attacking side lands on x safely, the most its next move
        can win.
        """
        I = torch.eye(6, device=g.device)
        G = (
            y.exchanges.exchange(
                g[:, None].expand(-1, 6, -1), atks[:, None] + I[:, None], defs[:, None].expand(-1, 6, -1, -1)
            )
            - y.exchanges.exchange(g, atks, defs)[:, None]
        )
        at_king = ((total_def == 0) & (guarded == 0)).float()
        reach_new = [torch.zeros_like(g)]
        for q in range(1, 5):
            reach_new.append((self.reach[q] * clear * G[:, q, None]).amax(-1) * at_king)
        return torch.stack(reach_new + [torch.zeros_like(g)], 1)

    def forward(self, y, o, a, A, D, cnt1, cnt2, g1, g2, s, t, piece, q2, m, cache):
        cA, cD = A.sum(-1), D.sum(-1)
        T1, T2 = cnt1.sum(-1), cnt2.sum(-1)
        clear = cache[1]
        king1, king2 = A[..., 5].argmax(1), D[..., 5].argmax(1)
        z1, z2 = (y.king_dist[king1] <= 1).float()[:, None], (y.king_dist[king2] <= 1).float()[:, None]
        hole, gained, lost, kept, clear1, chk1, clear2, chk2 = (
            m[:, :, 0],
            m[:, :, 4],
            m[:, :, 5],
            m[:, :, 6],
            m[:, :, 7],
            m[:, :, 8],
            m[:, :, 9],
            m[:, :, 10],
        )
        take = lambda X, i: X.gather(1, i)
        c1, c2 = self.shield[0][king1], self.shield[1][king2]  # (B, 64) squares of the king's pawn shield
        pawn, takes_pawn = (piece == 0).float(), take(D[..., 0], t)
        promo = (t >= 56).float()
        P, Q = A[..., 0], D[..., 0]
        king_moved = (piece == 5).float()
        # king moves: the shield in front of the new square
        shield_new = (self.shield[0][t] * P[:, None]).sum(-1)
        shield1 = torch.where(
            piece == 5, shield_new - (c1 * P).sum(1, keepdim=True), pawn * (take(c1, t) * (1 - promo) - take(c1, s))
        )
        shield2 = -takes_pawn * take(c2, t)
        D1, D2 = (
            self.best_next_threat(y, g2, cnt1, cnt2, cA, T2, clear),
            self.best_next_threat(y, g1, cnt2, cnt1, cD, T1, clear),
        )
        threat_from = lambda q: D1.gather(1, q[..., None].expand(-1, -1, 64))
        plans_new, plans_old = (gained + kept) * threat_from(q2), (lost + kept) * threat_from(piece)
        lurking = D2 * (cnt2.transpose(1, 2) > 0)  # squares the opponent can already reach next move
        lurking = lurking.amax(1)[:, None]
        lurking2 = (
            self.best_next_threat(y, g1, cnt2, cnt1, cD, (T1 - 1).clamp(min=0), clear) * (cnt2.transpose(1, 2) > 0)
        ).amax(1)[:, None]
        minor = ((piece == 1) | (piece == 2)).float()
        pawns1, pawns2 = y.exchanges.pawn_att[0], y.exchanges.pawn_att[1]
        # squares an opposing pawn attacks now or later (opposing pawns move down)
        chase = torch.flip(torch.cummax(torch.flip(((Q @ pawns2) > 0).float().view(-1, 8, 8), [1]), 1).values, [1])
        push = ((P @ pawns1) > 0).float() * (1 - chase.flatten(1)) * (self.rank >= 3)  # outposts
        P2 = P[:, None] * (1 - F.one_hot(s, 64)) + 0.0
        same_file = lambda i: (
            1
            - 0.5
            * (((self.file[i] * P[:, None]).sum(-1) > 0).float() + ((self.file[i] * Q[:, None]).sum(-1) > 0).float())
        )
        file_t = 1 - 0.5 * (
            ((self.file[t] * P2).sum(-1) > 0).float() + (((self.file[t] * Q[:, None]).sum(-1) - takes_pawn) > 0).float()
        )
        heavy = ((piece == 3) | (piece == 4)).float()
        own_row = (self.rank[s] == 0).float()
        danger = lambda n, z: ((n * z[:, 0, :, None]).sum(1) @ self.heavy)[:, None].expand(-1, s.shape[1])
        nh = king_moved * ((s & 7) - (t & 7)).abs().eq(2).float()
        x = [
            (gained * self.center_ring).sum(-1) / 2,
            (lost * self.center_ring).sum(-1) / 2,
            shield1 / 2,
            shield2,
            (hole * z1).sum(-1) / 2,
            (hole * self.center_ring).sum(-1) / 2,
            (clear1 * z2).sum(-1) / 2,
            (chk1 * z2).sum(-1) / 2,
            (clear2 * z1).sum(-1) / 2,
            (chk2 * z1).sum(-1) / 2,
            plans_new.amax(-1) / 5,
            (plans_new > 0).float().sum(-1) / 3,
            plans_old.amax(-1) / 5,
            (gained * lurking).amax(-1) / 5,
            (gained * lurking).sum(-1) / 10,
            (lost * (T1 == 1)[:, None] * lurking2).amax(-1) / 5,
            minor * own_row * (self.rank[t] > 0),
            nh - 0.5 * (king_moved + (piece == 3).float()) * own_row * (1 - nh),
            minor * take(push, t),
            minor * (gained * push[:, None]).sum(-1) / 2,
            heavy * file_t,
            heavy * same_file(s),
            pawn * take(y.king_dist[king2] <= 2, t).float(),
            pawn * take(c1, s),
            danger(cnt2[..., :], z1) / 15,
            danger(cnt1[..., :], z2) / 15,
        ]
        return torch.stack([u.float() for u in x], -1)


class SqueezeEffects(nn.Module):
    """SQUEEZE: how much the opponent can still breathe after this move. A 'safe' square of an opposing piece
    is one it can reach that we do not attack, counted per piece and updated only on the squares the move
    adds or removes.
    0 safe squares of their pieces after the move | 1 how many were taken away | 2 pieces with none left | 3
      newly boxed in | 4 squares left to the most restricted piece
    5-6 their king: squares left, taken | 7-8 their pawns: safe pushes left, newly blocked | 9 waiting moves
        left | 10 close to zugzwang (<= 3) | 11 our own spare pawn moves
    """

    N = 12

    def __init__(self):
        super().__init__()

    def forward(self, a, A, D, cnt1, cnt2, s, t, m):
        cA, cD = A.sum(-1), D.sum(-1)
        T1 = cnt1.sum(-1)
        clear_, one_between = (T1 == 0).float(), (T1 == 1).float()
        arriving_max = a[:, 1] * (1 - cD)[:, None]  # (B, opposing piece y, square x)
        gained, lost = m[:, :, 4], m[:, :, 5]
        captured = (arriving_max * clear_[:, None]).sum(-1)  # (B, 64): safe squares of each opposing piece
        # (B, M, 64): squares lost by piece y
        lay_ = torch.matmul(gained * clear_[:, None], arriving_max.transpose(1, 2))
        ret = torch.matmul(lost * one_between[:, None], arriving_max.transpose(1, 2))
        rest = captured[:, None] - lay_ + ret
        alive = 1 - F.one_hot(t, 64).to(a.dtype)  # a piece that was just captured does not count
        heavy, kings = D[..., 1:5].sum(-1)[:, None], D[..., 5][:, None]
        k0 = heavy * (captured == 0).float()[:, None]
        k1 = heavy * alive * (rest <= 0).float()
        total = (heavy * alive * rest).sum(-1)
        smothered = torch.where((heavy * alive > 0) & (rest > 0), rest, 27.0).amin(-1)
        vc = (kings * rest).sum(-1)
        empty = 1 - cA - cD
        P, Q = A[..., 0], D[..., 0]
        # the square in front of an opposing / own pawn
        qx, px = (F.pad(Q, (0, 8))[:, 8:] * empty, F.pad(P, (8, 0))[:, :64] * empty)
        q_cap, p_cap = qx * (cnt1[..., 0] == 0), px * (cnt2[..., 0] == 0)  # not attacked by an enemy pawn
        blocked = q_cap.gather(1, t)
        tq = q_cap.sum(1, keepdim=True) - blocked
        cho = total + vc + tq
        x = [
            total / 20,
            ((heavy * captured[:, None]).sum(-1) - total) / 5,
            k1.sum(-1) / 2,
            k1.sum(-1) - (k0 * alive).sum(-1),
            smothered / 5,
            vc / 4,
            ((kings * captured[:, None]).sum(-1) - vc) / 2,
            tq / 4,
            blocked,
            cho / 20,
            (cho <= 3).to(a.dtype),
            p_cap.sum(1, keepdim=True).expand_as(total) / 4,
        ]
        return torch.stack([u.float() for u in x], -1)


class KingHuntEffects(nn.Module):
    """MATING ATTACK and piece coordination, 21 numbers per move:
    0-1    from the new / old square, the next move has a safe check that leaves the king no flight square
           (1: contact check or knight, 0.5: distant check that can be blocked)
    2-4    does the opponent threaten the same against us | does this move stop it | is it still there
           afterwards
    5-8    attackers of their king zone after the move, defenders, the difference, does the move bring one
           more
    9-10   squares next to their king not guarded by a pawn, newly attacked | the same around our king
    11-12  territory: squares in their half (not attacked by pawns) gained / given up
    13-14  undefended own pieces after the move, change
    15-16  batteries of rook, queen, bishop on one line: new / old square
    17-18  blockades a passed pawn | pushes our own
    19-20  offers a trade of equal pieces, and does so when ahead
    """

    N = 21

    def __init__(self):
        super().__init__()
        s = torch.arange(64)
        for n, b in (
            ("masks", PAWN_MASKS.clone()),
            ("reach", REACH.clone()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
            ("far_half", ((s >> 3) >= 4).float()),
        ):
            self.register_buffer(n, b, persistent=False)

    def mating_squares(self, dist, kings, atk_has, def_has, T_atk, T_def, clear):
        """(B, 6, 64): put a piece of type q on x: it gives check and the king has no flight square."""
        flee = (dist[kings] == 1).float() * (1 - def_has) * (T_atk == 0)  # (B, 64): flight squares of the king
        at_king = (T_def == 0).float() * (1 - atk_has)
        near = dist[kings] <= 1
        reach_new = [torch.zeros_like(at_king)]
        for q in range(1, 5):
            K = self.reach[q] * clear  # (B, x, y)
            checks = K.gather(2, kings[:, None, None].expand(-1, 64, 1))[..., 0]
            rest = flee.sum(1, keepdim=True) - torch.matmul(K, flee[..., None])[..., 0]
            reach_new.append(at_king * checks * (rest < 0.5) * (1.0 if q == 1 else torch.where(near, 1.0, 0.5)))
        return torch.stack(reach_new + [torch.zeros_like(at_king)], 1)

    def forward(self, y, o, a, A, D, cnt1, cnt2, g1, g2, s, t, piece, q2, m, cache):
        cA, cD = A.sum(-1), D.sum(-1)
        T1, T2 = cnt1.sum(-1), cnt2.sum(-1)
        clear = cache[1]
        king1, king2 = A[..., 5].argmax(1), D[..., 5].argmax(1)
        z1, z2 = (y.king_dist[king1] <= 1).float(), (y.king_dist[king2] <= 1).float()
        gained, lost, kept = m[:, :, 4], m[:, :, 5], m[:, :, 6]
        reach_new, reach_old = gained + kept, lost + kept
        take = lambda X, i: X.gather(1, i)
        H1 = self.mating_squares(y.king_dist, king2, cA, cD, T1, T2, clear)
        H2 = (self.mating_squares(y.king_dist, king1, cD, cA, T2, T1, clear) * (cnt2.transpose(1, 2) > 0)).amax(1)
        h1 = lambda q: H1.gather(1, q[..., None].expand(-1, -1, 64))
        at_t = F.one_hot(t, 64).to(a.dtype)
        bit = torch.maximum(gained, at_t) * H2[:, None]
        nang1, nang2 = A[..., 1:5].sum(-1), D[..., 1:5].sum(-1)
        # which own pieces hit their king zone
        landing = ((a[:, 0] @ z2[..., None])[..., 0] > 0).to(a.dtype) * nang1
        defs = (((a[:, 1] @ z2[..., None])[..., 0] > 0).to(a.dtype) * nang2).sum(1, keepdim=True)
        is_heavy = ((q2 >= 1) & (q2 <= 4)).to(a.dtype)
        depth_or_after = ((reach_new * z2[:, None]).sum(-1) > 0).to(a.dtype) * is_heavy
        atks = landing.sum(1, keepdim=True) - take(landing, s) + depth_or_after
        weak2, weak1 = z2 * (cnt2[..., 0] == 0), z1 * (cnt1[..., 0] == 0)
        land = self.far_half * (cnt2[..., 0] == 0)
        le = nang1 * (T1 == 0)  # undefended
        not_s = 1 - F.one_hot(s, 64).to(a.dtype)
        iso_t = is_heavy * (
            (
                take(T1, t)
                - take(a[:, 0].gather(1, s[..., None].expand(-1, -1, 64)).flatten(0, 1), t.reshape(-1, 1)).view_as(t)
            )
            <= 0
        )
        iso0 = le.sum(1, keepdim=True)
        iso1 = (
            iso0
            - (le[:, None] * (1 - (1 - gained) * not_s)).sum(-1)
            + (lost * (nang1 * (T1 == 1))[:, None]).sum(-1)
            + iso_t
        )
        passed, cross = (A[..., 3] + A[..., 4])[:, None] * not_s, (A[..., 2] + A[..., 4])[:, None] * not_s
        doubled = lambda R, q: torch.where(
            (q == 3) | (q == 4), (R * passed).sum(-1), torch.where(q == 2, (R * cross).sum(-1), 0.0)
        ).clamp(max=1.0)
        k = cache[2]
        # the square in front of an opposing passed pawn (it moves down)
        blocked = F.pad(k[..., 11].float(), (0, 8))[:, 8:]
        same_color = D.transpose(1, 2).gather(1, q2[..., None].expand(-1, -1, 64)) * (q2 != 5)[..., None]
        new_swap = (gained * same_color).sum(-1).clamp(max=1.0) * (1 - take(cD, t))
        better = ((g1 - g2).sum(1, keepdim=True) / 3).clamp(-1, 1)
        x = [
            (reach_new * h1(q2)).amax(-1),
            (reach_old * h1(piece)).amax(-1),
            H2.amax(1, keepdim=True).expand_as(atks),
            bit.amax(-1),
            (H2[:, None] - bit).amax(-1),
            atks / 4,
            defs.expand_as(atks) / 4,
            (atks - defs) / 4,
            depth_or_after - take(landing, s),
            (gained * weak2[:, None]).sum(-1) / 3,
            weak1.sum(1, keepdim=True).expand_as(atks) / 9,
            (gained * land[:, None]).sum(-1) / 4,
            (lost * land[:, None]).sum(-1) / 4,
            iso1 / 3,
            (iso1 - iso0) / 2,
            doubled(reach_new, q2),
            doubled(reach_old, piece),
            take(blocked, t) * (piece != 0),
            take(k[..., 10].float(), s) * (piece == 0),
            new_swap,
            new_swap * better,
        ]
        return torch.stack([u.float() for u in x], -1)


class StructureEffects(nn.Module):
    """STRUCTURE and geometry, 29 numbers per move:
    0-1    pins an enemy piece to the king (1) / queen (0.5): from the new square | from the old one
    2      skewer: large piece in front, smaller one behind (value of the rear piece)
    3-4    our piece is pinned to the king: on the new square | on the old one
    5-6    one enemy pawn push would CHASE the piece: new | old square
    7-8    ROUTE: safe squares reachable in two moves from the new | old square
    9      king trade offer (queens off)
    10-11  king approaches our | their passed pawn
    12-13  rook or queen BEHIND our | their passed pawn with a clear path
    14-16  pawn tension: pushed past | pawn takes pawn | new contact
    17-21  pawn structure after the move: change in own doubled, isolated, passed | their isolated, passed
    22-23  additional attack on a weak enemy pawn | additional defence of our own
    24     pawn placed on the colour of our only bishop
    25-26  hits | captures the ONLY defender of an attacked enemy piece
    27-28  opens luft for our back-rank king | closes the last luft of theirs
    """

    N = 29

    def __init__(self):
        super().__init__()
        r = torch.arange(64) >> 3
        c = torch.arange(64) & 7
        for n, b in (
            ("masks", PAWN_MASKS.clone()),
            ("reach", REACH.clone().float()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
            ("g3", BETWEEN.view(64, 64, 64).float()),
            ("rank", r),
            ("c", c),
            ("gv", torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0, 10.0])),
        ):
            self.register_buffer(n, b, persistent=False)

    def pawn_att(self, P, Q):
        """(B, M, 64) own pawns, opposing pawns -> (B, M, 5): own doubled, isolated, passed | their
        isolated, passed
        """
        f = lambda X: X.view(*X.shape[:2], 8, 8).sum(2)
        le = lambda F_: (F_ * ((F.pad(F_, (1, 0))[..., :8] + F.pad(F_, (0, 1))[..., 1:]) == 0)).sum(-1)
        F1, F2 = f(P), f(Q)
        return torch.stack(
            [
                (F1 - 1).clamp(min=0).sum(-1),
                le(F1),
                (P * ((Q @ (self.masks[3] + self.masks[5])) == 0)).sum(-1),
                le(F2),
                (Q * ((P @ (self.masks[2] + self.masks[4])) == 0)).sum(-1),
            ],
            -1,
        )

    def forward(self, y, a, A, D, cnt1, cnt2, s, t, piece, q2, m, cache):
        B, M = s.shape
        cA, cD, T1, T2 = A.sum(-1), D.sum(-1), cnt1.sum(-1), cnt2.sum(-1)
        gained, lost, kept = m[:, :, 4], m[:, :, 5], m[:, :, 6]
        take, rows = lambda X, i: X.gather(1, i), lambda X, i: X.gather(1, i[..., None].expand(-1, -1, 64))
        counts = lambda X: (X @ self.between_flat.t()).view(-1, 64, 64)
        hv = D @ self.gv
        blk, cd, vd = cache[0], counts(cD), counts(hv)
        king1, king2 = A[..., 5].argmax(1), D[..., 5].argmax(1)
        at_s, at_t = F.one_hot(s, 64).to(A.dtype), F.one_hot(t, 64).to(A.dtype)
        pawn, kings, slides = (piece == 0).to(A.dtype), (piece == 5).to(A.dtype), ((q2 >= 2) & (q2 <= 4)).to(A.dtype)
        # pins, skewers
        st = self.g3[t, :, s]  # is the old square between the new square and y?
        kt, ks = self.reach[q2, t] * slides[..., None], self.reach[piece, s] * ((piece >= 2) & (piece <= 4))[..., None]
        h = hv[:, None]
        n_t = rows(blk, t) - st
        mot_t, mot_s = (n_t == 1) & (rows(cd, t) == 1), (rows(blk, s) == 1) & (rows(cd, s) == 1)
        to = torch.where(h == 10, 1.0, torch.where(h == 9, 0.5, 0.0))
        vt, vs = rows(vd, t), rows(vd, s)
        g_t, g_s = (kt * mot_t * (h > vt) * to).amax(-1), (ks * mot_s * (h > vs) * to).amax(-1)
        skewer = (kt * mot_t * (vt > h) * (h >= 3) * h).amax(-1) / 9
        # own pieces pinned to the king
        S = sum(D[..., q] * self.reach[q][:, king1].t() for q in (2, 3, 4))  # (B, u)
        reach_old = blk.gather(2, king1[:, None, None].expand(-1, 64, 1))[..., 0]
        bt = self.g3.transpose(0, 1)[king1].transpose(1, 2)  # (B, x, u): x lies between u and our king
        bs, bT = rows(bt, s), rows(bt, t)
        gm_s = (S[:, None] * (reach_old[:, None] == 1) * bs).amax(-1) * (1 - kings)
        gm_t = (S[:, None] * bT * ((reach_old[:, None] - bs - take(cA + cD, t)[..., None] * bT) == 0)).amax(-1) * (
            1 - kings
        )
        # chased by an enemy pawn
        empty = 1 - cA - cD
        bwd = lambda X: F.pad(X, (0, 8))[:, 8:]
        q1 = bwd(D[..., 0]) * empty
        chase = (((q1 + bwd(q1 * (self.rank == 5)) * empty) @ self.masks[1]) > 0).to(A.dtype)
        heavy = ((piece >= 1) & (piece <= 4)).to(A.dtype)
        # two-move routes
        at_king = ((T2 == 0) & (cA == 0)).to(A.dtype)
        clear = cache[1]
        r1, r2 = (gained + kept) * at_king[:, None], (lost + kept) * at_king[:, None]
        k1 = k2 = 0.0
        for q in range(1, 5):
            K = self.reach[q] * clear
            k1, k2 = k1 + (q2 == q)[..., None] * (r1 @ K), k2 + (piece == q)[..., None] * (r2 @ K)
        two = lambda r_, k_: (((k_ * at_king[:, None] + r_) > 0).to(A.dtype)).sum(-1) / 20 * heavy
        # king in the endgame
        k = cache[2]
        passed1, passed2 = k[..., 10], k[..., 11]
        dr, occ = (self.rank[t] - self.rank[king2][:, None]).abs(), (self.c[t] - self.c[king2][:, None]).abs()
        king_trade = (
            kings
            * (((dr == 2) & (occ == 0)) | ((dr == 0) & (occ == 2)))
            * ((A[..., 4] + D[..., 4]).sum(1, keepdim=True) == 0)
        )

        def near(T_):
            d = (y.king_dist[None] + 99 * (1 - T_[:, None])).amin(-1)  # (B, x): nearest passed pawn
            return kings * (take(d, s) - take(d, t))

        xh = ((piece == 3) | (piece == 4)).to(A.dtype)
        after1, after2 = (
            ((self.masks[4][t] * passed1[:, None] * (n_t == 0)).amax(-1) * xh),
            ((self.masks[5][t] * passed2[:, None] * (n_t == 0)).amax(-1) * xh),
        )
        # pawns
        Q0 = D[..., 0]
        takes_pawn = take(Q0, t)
        touch = lambda i: (self.masks[0][i] * Q0[:, None]).sum(-1)
        cross = (self.c[s] != self.c[t]).to(A.dtype)
        P, Q = (
            A[:, None, :, 0] - at_s * pawn[..., None] + at_t * (pawn * (t < 56))[..., None],
            Q0[:, None] - at_t * takes_pawn[..., None],
        )
        ct_ = (self.pawn_att(P, Q) - self.pawn_att(A[:, None, :, 0], Q0[:, None])) / 2
        weak1, weak2 = (k[..., 12] + k[..., 18]).clamp(max=1), (k[..., 13] + k[..., 19]).clamp(max=1)
        color = ((self.rank + self.c) & 1).to(A.dtype)
        our_bishops = A[..., 2]
        same_color = lambda i: (color[i] == (our_bishops * color).sum(1, keepdim=True)).to(A.dtype)
        bishops = pawn * (our_bishops.sum(1, keepdim=True) == 1) * (t < 56) * (same_color(t) - same_color(s))
        # only defender
        neighbour = cD * (a[:, 1] @ (cD * (T2 == 1) * (T1 > 0))[..., None])[..., 0]
        # back-rank escape hole
        z1, z2 = (y.king_dist[king1] <= 1) * (self.rank == 1), (y.king_dist[king2] <= 1) * (self.rank == 6)
        hole1, hole2 = z1 * at_king, z2 * (cD == 0) * (T1 == 0)
        boxed = (self.rank[king1] == 0) & (hole1.sum(1) == 0)
        opens_luft = boxed[:, None] * take((z1 * (T2 == 0)).to(A.dtype), s) * (1 - kings)
        bit = ((self.rank[king2] == 7) & (hole2.sum(1) > 0))[:, None] * ((hole2[:, None] * (1 - gained)).sum(-1) == 0)
        x = [
            g_t,
            g_s,
            skewer,
            gm_t,
            gm_s,
            take(chase, t) * heavy,
            take(chase, s) * heavy,
            two(r1, k1),
            two(r2, k2),
            king_trade,
            near(passed1),
            near(passed2),
            after1,
            after2,
            pawn * (1 - cross) * touch(s) / 2,
            pawn * takes_pawn,
            pawn * touch(t) / 2,
            *ct_.unbind(-1),
            (gained * weak2[:, None]).sum(-1) / 2,
            ((gained - lost) * weak1[:, None]).sum(-1) / 2,
            bishops,
            (gained * neighbour[:, None]).sum(-1) / 2,
            take(neighbour, t) / 2,
            opens_luft,
            bit,
        ]
        return torch.stack([u.float() for u in x], -1)


class MovePatterns(StaticTables):
    """The long tail: many small motifs PER MOVE, one number each.."""

    TEN = (
        "discovers_own uncovers_opp check_and_hit fork xray_new xray_old range_new range_old minor_chases_new minor_chases_old next_push_hits traps_piece shield_sacrifice check_squares_new check_squares_old pin_pressure seventh_rank only_rook_on_file connects_rooks loses_castling opp_loses_castling stops_castling clears_castling "
        "own_outpost opp_outpost majority candidate_pawn phalanx pawn_guarded own_square_rule opp_square_rule blocks_pawn blocks_piece opens_file_for_rook opens_file_for_opp knight_hole chain_base weak_color passer_path blocks_passer knight_near_king knight_advance wing_switch king_file king_ray king_crowd king_center king_to_pawns "
        "trade breaks_bishop_pair gives_bishop_pair just_moved returns recapture evades hits_arrival repetition"
    ).split()
    N = len(TEN)

    def forward(self, y, sq, hist, a, A, D, cnt1, cnt2, s, t, piece, q2, m, feats, cache):
        ft = A.dtype
        f = lambda u: u.to(ft)
        take, rows = lambda X, i: X.gather(1, i), lambda X, i: X.gather(1, i[..., None].expand(-1, -1, 64))
        cA, cD, T1, T2 = A.sum(-1), D.sum(-1), cnt1.sum(-1), cnt2.sum(-1)
        gained, lost, kept = m[:, :, 4], m[:, :, 5], m[:, :, 6]
        reach_new, reach_old = gained + kept, lost + kept
        P, Q = A[..., 0], D[..., 0]
        h1, h2 = A @ self.gv, D @ self.gv
        nang2 = f(h2 >= 3)
        blk, clear, k = cache
        ctP = self.count(P + Q)
        king2 = D[..., 5].argmax(1)
        pawn, kings, knight, heavy = f(piece == 0), f(piece == 5), f(piece == 1), f((piece >= 1) & (piece <= 4))
        big2, big1 = f((q2 == 3) | (q2 == 4)), f((piece == 3) | (piece == 4))
        pushable = pawn * f(t < 56)
        empty = 1 - cA - cD
        up = lambda X: F.pad(X, (0, 8))[:, 8:]  # value on the square in front
        passed1, passed2 = k[..., 10], k[..., 11]
        at_s, at_t = f(F.one_hot(s, 64)), f(F.one_hot(t, 64))
        R = {}
        # --- outposts ---
        R["discovers_own"], R["uncovers_opp"] = (
            (m[:, :, 7] * h2[:, None]).amax(-1) / 9,
            (m[:, :, 9] * h1[:, None]).amax(-1) / 9,
        )
        R["check_and_hit"] = feats[..., 17] * (gained * nang2[:, None]).sum(-1) / 2
        gq = torch.where(q2 == 5, 99.0, self.gv[q2])[..., None]
        R["fork"] = (gained * cD[:, None] * ((h2[:, None] > gq) | ((T2 == 0) | (D[..., 5] > 0))[:, None])).sum(-1) / 2
        kt, ks = (
            self.reach[q2, t] * ((q2 >= 2) & (q2 <= 4))[..., None],
            self.reach[piece, s] * ((piece >= 2) & (piece <= 4))[..., None],
        )
        big_targets = (D[..., 5] + 0.5 * D[..., 4])[:, None]
        R["xray_new"], R["xray_old"] = (kt * big_targets).amax(-1), (ks * big_targets).amax(-1)
        cPs = self.g3[t, :, s] * pawn[..., None]  # promotion: the pawn itself no longer blocks
        R["range_new"], R["range_old"] = (
            (kt * (rows(ctP, t) - cPs < 0.5)).sum(-1) / 14,
            (ks * (rows(ctP, s) < 0.5)).sum(-1) / 14,
        )
        free = f((T1 == 0) & (cD == 0))
        dn = f(
            (
                ((f(cnt2[..., 1] > 0) * free) @ self.reach[1])
                + ((f(cnt2[..., 2] > 0) * free)[:, None] @ (self.reach[2] * clear))[:, 0]
            )
            > 0
        )
        R["minor_chases_new"], R["minor_chases_old"] = take(dn, t) * big2 * big1, take(dn, s) * big1
        W = cD - Q
        # one more push would hit a piece
        R["next_push_hits"] = pushable * take(up(empty * (W @ self.masks[1])), t) / 2
        mobility2 = (a[:, 1] @ ((1 - cD) * (T1 == 0))[..., None])[..., 0]
        R["traps_piece"] = (gained * (nang2 * (mobility2 == 0))[:, None]).sum(-1) / 2
        R["shield_sacrifice"] = (1 - pawn) * take(Q * (self.king_dist[king2] <= 2), t)
        at_king = f((T2 == 0) & (cA == 0))
        C = (
            torch.stack(
                [
                    (self.reach[q] * clear).gather(2, king2[:, None, None].expand(-1, 64, 1))[..., 0]
                    * (1.0 if 1 <= q <= 4 else 0.0)
                    for q in range(6)
                ],
                1,
            )
            * at_king[:, None]
        )
        R["check_squares_new"], R["check_squares_old"] = (
            (reach_new * rows(C, q2)).sum(-1) / 3,
            (reach_old * rows(C, piece)).sum(-1) / 3,
        )
        S = sum(A[..., q] * self.reach[q][:, king2].t() for q in (2, 3, 4)) * (
            blk.gather(2, king2[:, None, None].expand(-1, 64, 1))[..., 0] == 1
        )
        pin2 = (S[:, None] @ self.g3.transpose(0, 1)[king2])[:, 0].clamp(max=1) * cD
        R["pin_pressure"] = (gained * pin2[:, None]).sum(-1) / 2
        # --- pieces ---
        R["seventh_rank"] = big2 * (self.rank[t] == 6) * ((self.rank[king2] == 7) | (Q[:, 48:56].sum(1) > 0))[:, None]
        fileT = lambda X, i: take(X @ self.same_file, i)
        clean_ = fileT(P + Q, t) - take(Q, t) - pawn * (self.c[s] == self.c[t])
        R["only_rook_on_file"] = big2 * (clean_ < 0.5) * (take(cnt2[..., 3] + cnt2[..., 4], t) == 0)
        R["connects_rooks"] = (
            m[:, :, 7] * A[..., 3][:, None] * (self.rank[None, None] == self.rank[s][..., None])
        ).amax(-1)
        q_ = sq[:, 0, 13:17].to(ft)
        qK, qQ, dK, dQ = (q_[:, i : i + 1] for i in range(4))
        R["loses_castling"] = (
            (kings * (qK + qQ) + f(piece == 3) * ((s == 7) * qK + (s == 0) * qQ)) * (1 - feats[..., 19]) / 2
        )
        R["opp_loses_castling"] = (t == 63) * dK + (t == 56) * dQ
        R["stops_castling"] = (gained[..., 61] + gained[..., 62]) * dK / 2 + (
            gained[..., 58] + gained[..., 59]
        ) * dQ / 2
        l1, l2 = (lambda i: (i == 5) | (i == 6)), (lambda i: (i >= 1) & (i <= 3))
        R["clears_castling"] = heavy * (l1(s) * (~l1(t)) * qK + l2(s) * (~l2(t)) * qQ)
        # --- pawns ---
        P_, Q_ = (
            P[:, None] - at_s * pawn[..., None] + at_t * pushable[..., None],
            Q[:, None] - at_t * take(Q, t)[..., None],
        )

        def outpost(X):
            c = f(X.reshape(X.shape[0], X.shape[1], 8, 8).sum(2) > 0)
            return (c * (1 - F.pad(c, (1, 0))[..., :8])).sum(-1)

        R["own_outpost"], R["opp_outpost"] = outpost(P_) - outpost(P[:, None]), outpost(Q_) - outpost(Q[:, None])
        R["majority"] = pawn * take((P - Q) @ self.same_wing, t) / 3
        # enemy pawns ahead: adjacent files, same file
        neighbour2, file2 = ((Q_ * self.masks[2][t]).sum(-1), (Q_ * self.masks[4][t]).sum(-1))
        weak_guard = (P[:, None] * (1 - at_s) * self.behind_adjacent[t]).sum(-1)
        R["candidate_pawn"] = pushable * (file2 == 0) * (neighbour2 > 0) * (weak_guard >= neighbour2)
        R["phalanx"] = pushable * ((P[:, None] * (1 - at_s) * self.same_rank[t]).sum(-1) > 0)
        R["pawn_guarded"] = (take(P @ self.masks[0], t) - pawn * self.masks[0][s, t]) > 0
        ex2_all, ex1_all = f(D[..., 1:5].sum((1, 2)) == 0)[:, None], f(A[..., 1:5].sum((1, 2)) == 0)[:, None]
        R["own_square_rule"] = (
            pushable
            * (file2 + neighbour2 == 0)
            * ex2_all
            * (self.king_dist[self.c[t] + 56, king2[:, None]] > 8 - self.rank[t])
        )
        U = passed2 @ self.square_rule.t()
        R["opp_square_rule"] = kings * ex1_all * (take(U, s) - take(U, t))
        R["blocks_pawn"], R["blocks_piece"] = pushable * take(up(Q), t), pushable * take(up(cA + cD - Q), t)
        leaving = pawn * (self.c[s] != self.c[t]) * (fileT(P, s) - 1 < 0.5)
        R["opens_file_for_rook"], R["opens_file_for_opp"] = (
            leaving * (fileT(A[..., 3] + A[..., 4], s) > 0),
            leaving * (fileT(D[..., 3] + D[..., 4], s) > 0),
        )
        R["knight_hole"] = (m[:, :, 0] * (cnt2[..., 1] > 0)[:, None]).sum(-1) / 2
        base2 = Q * ((Q @ self.masks[0]) > 0) * (1 - k[..., 17])
        R["chain_base"] = (gained * base2[:, None]).sum(-1)
        # --- squares and passed pawns ---
        mb = (D[..., 2] * self.color).sum(1, keepdim=True), (D[..., 2] * (1 - self.color)).sum(1, keepdim=True)
        ym = torch.where(self.color > 0, f(mb[0] == 0), f(mb[1] == 0)) * (self.rank >= 4)
        R["weak_color"] = (gained * ym[:, None]).sum(-1) / 4
        R["passer_path"], R["blocks_passer"] = (
            ((gained - lost) * f((passed1 @ self.masks[4]) > 0)[:, None]).sum(-1) / 3,
            ((gained - lost) * f((passed2 @ self.masks[5]) > 0)[:, None]).sum(-1) / 3,
        )
        near = lambda X, i, B_: (B_[i] + 99 * (1 - X[:, None])).amin(-1)
        R["knight_near_king"] = knight * (self.nd[s, king2[:, None]] - self.nd[t, king2[:, None]]) / 3
        push = k[..., 23] * (self.rank >= 3)
        R["knight_advance"] = knight * (near(push, s, self.nd) - near(push, t, self.nd)) / 3
        sides = lambda i: f((self.c[i] >= 4) == (self.c[king2] >= 4)[:, None])
        R["wing_switch"] = heavy * (sides(t) - sides(s))
        # --- king ---
        cp = f(P.view(-1, 8, 8).sum(1) == 0)
        weak_guard3 = cp + F.pad(cp, (1, 0))[:, :8] + F.pad(cp, (0, 1))[:, 1:]
        R["king_file"] = kings * (take(weak_guard3, s & 7) - take(weak_guard3, t & 7)) / 2
        ray2 = sum(D[..., q] @ self.reach[q] for q in (2, 3, 4))
        R["king_ray"] = kings * (take(ray2, s) - take(ray2, t)) / 2
        dg = D[..., 1:5].sum(-1) @ f(self.king_dist <= 3)
        R["king_crowd"] = kings * (take(dg, s) - take(dg, t)) / 3
        tan = f((A[..., 4] + D[..., 4]).sum(1, keepdim=True) == 0)
        R["king_center"] = kings * tan * (y.center[s] - y.center[t]) / 3
        R["king_to_pawns"] = kings * (near(Q, s, self.king_dist) - near(Q, t, self.king_dist))
        # --- exchanges ---
        better = ((h1.sum(1) - h2.sum(1)) / 3).clamp(-1, 1)[:, None]
        R["trade"] = (feats[..., 7:12] * F.one_hot(piece, 6)[..., :5]).sum(-1) * better
        R["breaks_bishop_pair"] = take(D[..., 2], t) * (D[..., 2].sum(1, keepdim=True) >= 2)
        R["gives_bishop_pair"] = (
            f(piece == 2) * take(D[..., 1], t) * (A[..., 2].sum(1, keepdim=True) >= 2) * (take(T2, t) > 0)
        )
        # --- their last move, our last move ---
        if hist is None:
            for n in ("just_moved", "returns", "recapture", "evades", "hits_arrival", "repetition"):
                R[n] = torch.zeros_like(pawn)
        else:
            here = torch.cat([A, D], -1)
            here = torch.where(cA + cD > 0, here.argmax(-1) + 1, 0)
            H = hist[..., :84].reshape(hist.shape[0], 64, 7, 12)
            has = H.sum((1, 3)) > 0  # (B, 7): is real history available?
            H = torch.where(H.sum(-1) > 0, H.argmax(-1) + 1, 0)  # (B, 64, 7)
            c0, c1 = has[:, 0:1], has[:, 1:2]
            can_go = (take(H[..., 1], s) != take(here, s)) & c1
            R["just_moved"], R["returns"] = can_go, can_go & (take(H[..., 1], t) == take(here, s))
            arrive = f((H[..., 0] != here) & (cD > 0) & c0)  # the piece the opponent just moved
            R["recapture"] = take(arrive, t)
            R["evades"] = take((arrive[:, None] @ a[:, 1])[:, 0], s)
            R["hits_arrival"] = (gained * arrive[:, None]).sum(-1)
            depth_or_after = (
                here[:, None] * (1 - F.one_hot(s, 64)) * (1 - F.one_hot(t, 64)) + F.one_hot(t, 64) * (q2 + 1)[..., None]
            )
            g = torch.zeros_like(pawn, dtype=torch.bool)
            for i in (2, 4, 6):
                g = g | ((depth_or_after == H[:, None, :, i]).all(-1) & has[:, i : i + 1])
            R["repetition"] = g & (feats[..., 19] + feats[..., 20] == 0)
        return torch.stack([R[n].float() for n in self.TEN], -1)
