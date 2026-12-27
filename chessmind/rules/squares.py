"""Rule features PER SQUARE: counts, exchanges, rays and a whole-board summary."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import unpack_atk_bits_gpu
from ..ladder import BETWEEN, REACH
from ..layers import RMSNorm, SwiGLU
from .pawns import pawn_concepts
from .tables import PAWN_MASKS, STATS, StaticTables


class BoardCounts(nn.Module):
    """Counts that a softmax struggles to produce: how often each square is attacked by each piece type of both
    sides, what hangs and how much it costs, how many safe squares each piece has, how often each king zone
    is hit. Injected at the input and again inside the trunk.
    """

    N = 32

    def __init__(self, d_model: int, d: int = 128, n_reinject: int = 0):
        super().__init__()
        self.N = 32 + 25 * True + ExchangeCounts.N * True + SquarePatterns.N * True
        self.squares = SquarePatterns()
        T = STATS["square"]
        self.register_buffer("keep", torch.tensor(T["keep"]), persistent=False)
        self.register_buffer("std", torch.tensor(T["std"]), persistent=False)
        self.N = len(T["keep"])
        self.tactics = TacticCounts()
        self.exchanges = ExchangeCounts()
        s = torch.arange(64)
        dy, dx = ((s[None] >> 3) - (s[:, None] >> 3)).abs(), ((s[None] & 7) - (s[:, None] & 7)).abs()
        for n, b in (
            ("zone", (torch.maximum(dy, dx) <= 1).float()),
            ("worth", torch.tensor([1.0, 3.0, 3.2, 5.0, 9.0, 12.0])),
        ):
            self.register_buffer(n, b, persistent=False)
        self.inp, self.out = nn.Linear(self.N, d), nn.Linear(d, d_model, bias=False)
        nn.init.zeros_(self.out.weight)
        # re-inject the counts inside the trunk
        self.reinject = nn.ModuleList(nn.Linear(d, d_model, bias=False) for _ in range(n_reinject))
        for m in self.reinject:
            nn.init.zeros_(m.weight)

    def count(self, sq, atk_bits):

        o = (sq[..., :12] > 0).float()
        a = unpack_atk_bits_gpu(atk_bits, torch.float32)  # (B, 7, 64, 64) from -> to
        M, D = o[..., :6], o[..., 6:]
        occ_own, occ_opp = M.sum(-1), D.sum(-1)
        # (B, 64, 6): attackers of each square by piece type
        cnt1, cnt2 = (a[:, 0].transpose(1, 2) @ M, a[:, 1].transpose(1, 2) @ D)
        cheapest = lambda n: torch.where(n > 0, self.worth, 99.0).amin(-1)  # cheapest attacker
        sup1, sup2, r1, r2 = cnt1.sum(-1), cnt2.sum(-1), cheapest(cnt1), cheapest(cnt2)
        g1, g2 = M @ self.worth.clamp(max=9.0) * (1 - M[..., 5]), D @ self.worth.clamp(max=9.0) * (1 - D[..., 5])
        lost = lambda g, r, kept: torch.where((r < 50) & (g > 0), torch.where(kept > 0, (g - r).clamp(min=0), g), 0.0)
        t1, t2 = lost(g1, r2, sup1), lost(g2, r1, sup2)  # material lost if the piece is captured right now
        king1, king2 = M[..., 5] @ self.zone, D[..., 5] @ self.zone  # zones around our king / their king
        can_go = a[:, 0] * (1 - occ_own)[:, None] + a[:, 1] * (1 - occ_opp)[:, None]
        safe = (
            a[:, 0] * ((1 - occ_own) * (cnt2[..., 0] == 0))[:, None]
            + a[:, 1] * ((1 - occ_opp) * (cnt1[..., 0] == 0))[:, None]
        )
        unattacked = a[:, 0] * ((1 - occ_own) * (sup2 == 0))[:, None] + a[:, 1] * ((1 - occ_opp) * (sup1 == 0))[:, None]
        landing = a[:, 0] * king2[:, None] + a[:, 1] * king1[:, None]
        k1, k2 = M[..., 5] * (king1 * sup2).sum(-1, keepdim=True), D[..., 5] * (king2 * sup1).sum(-1, keepdim=True)
        h1, h2 = (
            M[..., 5] * (king1 * (sup2 > 0) * (sup1 <= 1)).sum(-1, keepdim=True),
            D[..., 5] * (king2 * (sup1 > 0) * (sup2 <= 1)).sum(-1, keepdim=True),
        )
        plus = [
            sup1 / 3,
            sup2 / 3,
            (sup1 - sup2) / 3,
            t1 / 5,
            t2 / 5,
            (t1 > 0).float(),
            (t2 > 0).float(),
            can_go.sum(-1) / 8,
            safe.sum(-1) / 8,
            unattacked.sum(-1) / 8,
            landing.sum(-1) / 3,
            a[:, 4].sum(-1) / 3,
            a[:, 4].sum(-2) / 3,
            a[:, 5].sum(-1),
            k1 / 5,
            k2 / 5,
            h1 / 3,
            h2 / 3,
            torch.where(r1 < 50, r1, 0.0) / 9,
            torch.where(r2 < 50, r2, 0.0) / 9,
        ]
        return torch.cat([cnt1, cnt2, torch.stack(plus, -1)], -1)

    def forward(self, sq, atk_bits):
        with torch.no_grad():
            base = x = (
                self.count(sq, atk_bits)
                if self.tactics is None
                else torch.cat(
                    [self.count(sq, atk_bits), self.tactics(sq, atk_bits)]
                    + ([] if self.exchanges is None else [self.exchanges(sq, atk_bits)])
                    + ([] if self.squares is None else [self.squares(sq)]),
                    -1,
                )
            )
        if self.squares is not None:
            base = x = (x[..., self.keep] / self.std).clamp(-6.0, 6.0)
        x = F.silu(self.inp(x))
        return self.out(x), [m(x) for m in self.reinject], base


class RayMessagePassing(nn.Module):
    """Sum (not softmax-average) the contents of squares joined by REAL attack / defence / x-ray / pin lines,
    in both directions. The trunk's attention only sees these lines as a bias before the softmax, which
    loses multiplicity.
    """

    def __init__(self, d_model: int, r: int = 32, C: int = 6):
        super().__init__()
        self.C, self.rank = C, r
        self.norm, self.v = RMSNorm(d_model), nn.Linear(d_model, 2 * C * r, bias=False)
        self.mix = SwiGLU(2 * C * r, 2 * C * r)
        self.out = nn.Linear(2 * C * r, d_model, bias=False)
        nn.init.normal_(self.v.weight, 0.0, d_model**-0.5)
        nn.init.zeros_(self.out.weight)

    def forward(self, z, a):
        """z (B, T, D) in board order; a (B, C, 64, 64) from -> to."""
        B, T, D = z.shape
        v = self.v(self.norm(z)[:, :64]).view(B, 64, 2 * self.C, self.rank).transpose(1, 2)
        a = torch.cat([a, a.transpose(2, 3)], 1).to(v.dtype)
        y = (torch.matmul(a, v) * 0.5).transpose(1, 2).flatten(2)  # a sum, not a mean
        y = self.out(y + self.mix(y))
        return torch.cat([z[:, :64] + y.to(z.dtype), z[:, 64:]], 1)


class BoardSummary(nn.Module):
    """One vector for the WHOLE board: counts and pawn concepts pooled over own pieces, opposing pieces, all
    squares and both king zones, plus piece counts and the distance between the kings. Added to every token.
    """

    def __init__(self, d_model: int, n_counts: int = 32, d: int = 128):
        super().__init__()
        self.N = 5 * n_counts + 2 * 29 + 12 + 8
        self.norm, self.inp, self.out = RMSNorm(self.N), nn.Linear(self.N, d), nn.Linear(d, d_model, bias=False)
        nn.init.zeros_(self.out.weight)
        s = torch.arange(64)
        dist = torch.maximum(((s[None] >> 3) - (s[:, None] >> 3)).abs(), ((s[None] & 7) - (s[:, None] & 7)).abs())
        for n, b in (("king_dist", dist), ("zone", (dist <= 1).float()), ("masks", PAWN_MASKS.clone())):
            self.register_buffer(n, b, persistent=False)

    def summarize(self, sq, counts):
        o = (sq[..., :12] > 0).float()
        has = [
            o[..., :6].sum(-1),
            o[..., 6:].sum(-1),
            torch.ones_like(o[..., 0]),
            o[..., 5] @ self.zone,
            o[..., 11] @ self.zone,
        ]
        x = [(counts * c[..., None]).sum(1) * 0.25 for c in has]
        k = pawn_concepts(sq, self.masks).float()
        x += [(k * c[..., None]).sum(1) * 0.25 for c in has[:2]]
        d = self.king_dist[o[..., 5].argmax(1), o[..., 11].argmax(1)]
        return torch.cat(x + [o.sum(1) * 0.5, F.one_hot(d, 8).float()], -1)

    def forward(self, sq, counts):
        with torch.no_grad():
            x = self.summarize(sq, counts)
        return self.out(F.silu(self.inp(self.norm(x))))[:, None]


class TwoStepReach(nn.Module):
    """(B, 64, 64) bool: the piece on s (pawns excluded) reaches x in EXACTLY two moves, both landing on
    squares the opponent does not attack. Used as an extra line type by RayMessagePassing.
    """

    def __init__(self):
        super().__init__()
        for n, b in (("reach", REACH.clone()), ("between_flat", BETWEEN.view(4096, 64).float())):
            self.register_buffer(n, b, persistent=False)

    def forward(self, sq, a):
        o = sq[..., :12] > 0
        M, D = o[..., :6].any(-1), o[..., 6:].any(-1)
        att1, att2 = a[:, 0].bool(), a[:, 1].bool()
        cnt1, cnt2 = att1.any(1), att2.any(1)  # squares attacked by us / by them
        own_row = M[:, :, None]  # rows that belong to own pieces
        # squares the owner of the piece on s may land on
        arrive = torch.where(own_row, (~M & ~cnt2)[:, None], (~D & ~cnt1)[:, None])
        step1 = (att1 | att2) & arrive
        clear = ((M | D).float() @ self.between_flat.t()).view(-1, 64, 64) < 0.5
        R = torch.zeros_like(step1)
        kinds = o[..., :6] | o[..., 6:]
        for q in range(1, 6):
            R |= kinds[..., q][:, :, None] & (
                torch.matmul((step1 & kinds[..., q][:, :, None]).float(), (self.reach[q] & clear).float()) > 0.5
            )
        return R & arrive & ~(att1 | att2) & ~torch.eye(64, dtype=torch.bool, device=sq.device)


class TacticCounts(nn.Module):
    """(B, 64, 25) tactical counts per square, no learned parameters:
    0-3 / 4-7     our / their knight, bishop, rook, queen can reach x safely and give CHECK from there
    8             this piece is the ONLY defender of how many attacked pieces (overload)
    9-12 / 13-16  same as 0-7, counting worthwhile targets hit from x (two or more = fork)
    17-22         passed pawns only: steps to go, distance of both kings to the promotion square, can the enemy king
                  catch it, blockers on the path, friendly rook or queen behind it
    23-24         distance to our king / their king
    """

    def __init__(self):
        super().__init__()
        s = torch.arange(64)
        dist = torch.maximum(((s[None] >> 3) - (s[:, None] >> 3)).abs(), ((s[None] & 7) - (s[:, None] & 7)).abs())
        for n, b in (
            ("masks", PAWN_MASKS.clone()),
            ("reach", REACH.clone()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
            ("king_dist", dist),
            ("worth", torch.tensor([1.0, 3.0, 3.2, 5.0, 9.0, 99.0])),
            ("sq_idx", s),
        ):
            self.register_buffer(n, b, persistent=False)

    def forward(self, sq, atk_bits):

        o = sq[..., :12] > 0
        a = unpack_atk_bits_gpu(atk_bits[:, :2], torch.float32)
        sides = (o[..., :6].float(), o[..., 6:].float())
        has = [b.sum(-1) for b in sides]
        n = [a[:, i].transpose(1, 2) @ sides[i] for i in (0, 1)]  # attackers of each square by piece type
        total = [x.sum(-1) for x in n]
        clear = ((has[0] + has[1]) @ self.between_flat.t()).view(-1, 64, 64) < 0.5
        kings = [b[..., 5].argmax(1) for b in sides]
        checks, swap = [], []
        for i in (0, 1):
            j = 1 - i
            # a piece of type q of side i can land on x safely
            inp = (n[i][..., 1:5] > 0) & ((total[j] == 0) & (has[i] == 0))[..., None]
            g = sides[j] @ self.worth
            for q in range(1, 5):
                K = self.reach[q] & clear  # (B, x, y)
                ch = K.gather(2, kings[j][:, None, None].expand(-1, 64, 1))[..., 0]
                targets = has[j] * ((g > self.worth[q]) | (total[j] == 0)).float()
                checks.append((inp[..., q - 1] & ch).float())
                swap.append(inp[..., q - 1].float() * (K.float() @ targets[..., None])[..., 0] * 0.5)
        overload = (
            sum((a[:, i] @ (has[i] * (total[1 - i] > 0) * (total[i] == 1))[..., None])[..., 0] for i in (0, 1)) * 0.5
        )
        k = pawn_concepts(sq, self.masks)
        t1, t2 = k[..., 10].float(), k[..., 11].float()  # our / their passed pawns
        r, c = self.sq_idx >> 3, self.sq_idx & 7
        promo_sq1, promo_sq2 = 56 + c, c
        dist = lambda v, d: self.king_dist[v][:, d].float()
        steps_left = t1 * (7 - r) + t2 * r
        ours, theirs = (
            t1 * dist(kings[0], promo_sq1) + t2 * dist(kings[1], promo_sq2),
            t1 * dist(kings[1], promo_sq1) + t2 * dist(kings[0], promo_sq2),
        )
        # we are to move
        in_time = t1 * (dist(kings[1], promo_sq1) <= (7 - r) + 0) + t2 * (dist(kings[0], promo_sq2) <= r + 1)
        occ = has[0] + has[1]
        G = self.between_flat.view(64, 64, 64)
        blocked = t1 * (occ @ (G[self.sq_idx, promo_sq1] + F.one_hot(promo_sq1, 64) * (r < 7)[:, None]).t()) + t2 * (
            occ @ (G[self.sq_idx, promo_sq2] + F.one_hot(promo_sq2, 64) * (r > 0)[:, None]).t()
        )
        same_file = (c[:, None] == c[None]).float()
        depth_or_after = lambda b, on_line: (
            (b[..., 3] + b[..., 4])[:, None]
            * (clear.float() * same_file * (r[None] < r[:, None] if on_line else r[None] > r[:, None]))
        ).amax(-1)
        rook_behind = t1 * depth_or_after(sides[0], True) + t2 * depth_or_after(sides[1], False)
        x = (
            checks
            + [overload]
            + swap
            + [
                steps_left / 7,
                ours / 7,
                theirs / 7,
                in_time,
                blocked / 3,
                rook_behind,
                self.king_dist[kings[0]].float() / 7,
                self.king_dist[kings[1]].float() / 7,
            ]
        )
        return torch.stack([y.float() for y in x], -1)


class ExchangeCounts(nn.Module):
    """(B, 64, 24) counts that need a full exchange or a line of sight:
    0-1         static exchange on this square: what we / they lose
    2-5 / 6-9   our / their knight, bishop, rook, queen can land here without losing the exchange
    10-11       bishops only: own / opposing pawns on the bishop's colour (good and bad bishops)
    12-13       a one-step / two-step pawn push that touches an enemy pawn (pawn break)
    14          rook or queen on the seventh rank
    15-16       this piece masks a slider aimed at a piece worth >= 3 or at the king (discovered attack)
    17-18       number of flight squares of our / their king
    19-21       whole board: we have the bishop pair, they have it, opposite-coloured bishops
    22-23       space: squares behind the pawn chain that no enemy pawn attacks
    """

    N = 24

    def __init__(self):
        super().__init__()
        s = torch.arange(64)
        r, c = s >> 3, s & 7
        dist = torch.maximum((r[None] - r[:, None]).abs(), (c[None] - c[:, None]).abs())
        # own / opposing pawn on s attacks x
        pawn = torch.stack([(r[None] == r[:, None] + d) & ((c[None] - c[:, None]).abs() == 1) for d in (1, -1)]).float()
        between = (c >= 2) & (c <= 5)
        for n, b in (
            ("worth", torch.tensor([1.0, 3.0, 3.2, 5.0, 9.0, 99.0, 0.0])),
            ("tri", torch.ones(6, 6).triu()),
            ("reach", REACH.clone()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
            ("zone", (dist == 1).float()),
            ("pawn_att", pawn),
            ("color", ((r + c) & 1).float()),
            ("camp", torch.stack([between & (r >= 1) & (r <= 3), between & (r >= 4) & (r <= 6)]).float()),
            ("rank", r),
        ):
            self.register_buffer(n, b, persistent=False)

    def exchange(self, g, atks, defs, depth_or_after: int = 4):
        """Static exchange evaluation, batched. g (...,): value of the piece standing there; atk, defs
        (..., 6): attackers and defenders by type. Returns what the attacking side wins (>= 0).
        """
        n = torch.stack(
            [
                atks.expand(torch.broadcast_shapes(atks.shape, defs.shape)),
                defs.expand(torch.broadcast_shapes(atks.shape, defs.shape)),
            ]
        )
        # cumulative counts by type, both sides at once (cumsum over a dimension of 6 is very slow on GPU)
        cum = torch.matmul(n, self.tri)
        k = torch.arange(depth_or_after, device=n.device, dtype=n.dtype).view(-1, *(1,) * n.dim())
        d = (cum[None] <= k).sum(-1)  # (depth, 2, ...): type of the k-th cheapest piece; 6 = none left
        kinds_seq, worths = (
            [x for u in d.unbind(0) for x in u.unbind(0)],
            [x for u in self.worth[d].unbind(0) for x in u.unbind(0)],
        )
        worth = [g] + worths
        y = torch.zeros_like(g)
        for m in range(len(kinds_seq) - 1, -1, -1):
            y = torch.where(kinds_seq[m] < 6, (worth[m] - y).clamp(min=0), 0.0)
        return y

    def forward(self, sq, atk_bits):

        o = sq[..., :12] > 0
        a = unpack_atk_bits_gpu(atk_bits[:, :2], torch.float32)
        sides = (o[..., :6].float(), o[..., 6:].float())
        has = [b.sum(-1) for b in sides]
        n = [a[:, i].transpose(1, 2) @ sides[i] for i in (0, 1)]
        g = [b @ self.worth[:6] for b in sides]
        x = [self.exchange(g[i], n[1 - i], n[i]) * has[i] * (1 - sides[i][..., 5]) / 5 for i in (0, 1)]
        for i in (0, 1):
            j = 1 - i
            for q in range(1, 5):
                rest = n[i].clone()
                rest[..., q] -= 1
                lost = self.exchange(self.worth[q].expand_as(has[0]), n[j], rest.clamp(min=0))
                x.append(((n[i][..., q] > 0) & (has[i] == 0) & (sides[j][..., 5] == 0) & (g[j] - lost >= 0)).float())
        bishops = sides[0][..., 2] + sides[1][..., 2]
        same_color = lambda b: torch.where(
            self.color > 0,
            (b[..., 0] * self.color).sum(1, keepdim=True),
            (b[..., 0] * (1 - self.color)).sum(1, keepdim=True),
        )
        d1, d2 = same_color(sides[0]), same_color(sides[1])
        ours, theirs = torch.where(sides[0][..., 2] > 0, d1, d2), torch.where(sides[0][..., 2] > 0, d2, d1)
        x += [bishops * ours / 4, bishops * theirs / 4]
        empty = 1 - has[0] - has[1]
        P, Q = sides[0][..., 0], sides[1][..., 0]
        # a pawn standing here would touch an enemy pawn
        touch1, touch2 = (((Q @ self.pawn_att[0].t()) > 0).float(), ((P @ self.pawn_att[1].t()) > 0).float())
        fwd, bwd = lambda u, k: F.pad(u, (0, 8 * k))[:, 8 * k :], lambda u, k: F.pad(u, (8 * k, 0))[:, :64]
        x.append(P * fwd(empty * touch1, 1) + Q * bwd(empty * touch2, 1))
        x.append(
            P * (self.rank == 1) * fwd(empty, 1) * fwd(empty * touch1, 2)
            + Q * (self.rank == 6) * bwd(empty, 1) * bwd(empty * touch2, 2)
        )
        x.append(
            (sides[0][..., 3] + sides[0][..., 4]) * (self.rank == 6)
            + (sides[1][..., 3] + sides[1][..., 4]) * (self.rank == 1)
        )
        # exactly one piece between the two squares
        one_between = ((((has[0] + has[1]) @ self.between_flat.t()).view(-1, 64, 64) - 1).abs() < 0.5).float()
        G = self.between_flat.view(64, 64, 64)
        for i in (0, 1):
            targets = has[1 - i] * (g[1 - i] >= 3)
            T = (
                sum(sides[i][..., q][:, :, None] * self.reach[q].float() for q in (2, 3, 4))
                * one_between
                * targets[:, None]
            )
            x.append((T.flatten(1) @ G.flatten(0, 1) > 0).float() * has[i])
        for i in (0, 1):
            flee = ((sides[i][..., 5] @ self.zone) * (has[i] == 0) * (n[1 - i].sum(-1) == 0)).sum(1, keepdim=True)
            x.append(sides[i][..., 5] * flee / 4)
        light, dark = (
            [(b[..., 2] * self.color).sum(1) for b in sides],
            [(b[..., 2] * (1 - self.color)).sum(1) for b in sides],
        )
        pair = [((light[i] > 0) & (dark[i] > 0)).float() for i in (0, 1)]
        opposite = ((light[0] + dark[0] == 1) & (light[1] + dark[1] == 1) & (light[0] != light[1])).float()
        x += [u[:, None].expand(-1, 64) for u in (*pair, opposite)]
        x += [
            self.camp[0] * (1 - P) * ((Q @ self.pawn_att[1]) == 0),
            self.camp[1] * (1 - Q) * ((P @ self.pawn_att[0]) == 0),
        ]
        return torch.stack([u.float() for u in x], -1)


class SquarePatterns(StaticTables):
    """(B, 64, 25) the long tail PER SQUARE; 1 = own, 2 = opponent."""

    TEN = "range1 range2 knight1 knight2 candidate1 candidate2 chain_base1 chain_base2 color1 color2 path1 path2 chased1 chased2 back_rank1 back_rank2 majority xray1 xray2 locked center_locked opposite_castling wing fence1 fence2".split()
    N = len(TEN)

    def forward(self, sq):
        o = (sq[..., :12] > 0).float()
        A, D = o[..., :6], o[..., 6:]
        P, Q = A[..., 0], D[..., 0]
        cA, cD = A.sum(-1), D.sum(-1)
        empty = 1 - cA - cD
        changed = (self.count(P + Q) < 0.5).float()
        k = pawn_concepts(o, self.masks).float()
        # shift the whole board up / down by one rank
        fwd, bwd = (lambda X: F.pad(X, (8, 0))[:, :64], lambda X: F.pad(X, (0, 8))[:, 8:])
        king1, king2 = A[..., 5].argmax(1), D[..., 5].argmax(1)
        R = {}
        for i, X, to in (("1", A, D[..., 5] + 0.5 * D[..., 4]), ("2", D, A[..., 5] + 0.5 * A[..., 4])):
            tr = sum(X[..., q][..., None] * self.reach[q] for q in (2, 3, 4))
            R["range" + i] = (tr * changed).sum(1) / 3
            R["xray" + i] = (tr @ to[..., None])[..., 0]
            R["knight" + i] = (self.nd + 99 * (1 - X[..., 1][:, None])).amin(-1).clamp(max=5) / 5
        t1, t2 = Q @ self.masks[3], P @ self.masks[2]  # opposing pawns ahead, adjacent files
        R["candidate1"], R["candidate2"] = (
            P * ((Q @ self.masks[5]) == 0) * (t1 > 0) * (P @ self.front_adjacent >= t1),
            Q * ((P @ self.masks[4]) == 0) * (t2 > 0) * (Q @ self.behind_adjacent >= t2),
        )
        R["chain_base1"], R["chain_base2"] = (
            P * ((P @ self.masks[1]) > 0) * (1 - k[..., 16]),
            Q * ((Q @ self.masks[0]) > 0) * (1 - k[..., 17]),
        )
        for i, X in (("1", A), ("2", D)):
            R["color" + i] = torch.where(
                self.color > 0,
                (X[..., 2] * self.color).sum(1, keepdim=True) == 0,
                (X[..., 2] * (1 - self.color)).sum(1, keepdim=True) == 0,
            )
        R["path1"], R["path2"] = (k[..., 10] @ self.masks[4]) > 0, (k[..., 11] @ self.masks[5]) > 0
        p1, q1 = fwd(P) * empty, bwd(Q) * empty
        R["chased1"], R["chased2"] = (
            ((p1 + fwd(p1 * (self.rank == 2)) * empty) @ self.masks[0]) > 0,
            ((q1 + bwd(q1 * (self.rank == 5)) * empty) @ self.masks[1]) > 0,
        )
        R["back_rank1"] = (
            A[..., 5]
            * (self.rank == 0)
            * ((((self.king_dist[king1] <= 1) & (self.rank == 1)) * (1 - cA)).sum(1, keepdim=True) == 0)
        )
        R["back_rank2"] = (
            D[..., 5]
            * (self.rank == 7)
            * ((((self.king_dist[king2] <= 1) & (self.rank == 6)) * (1 - cD)).sum(1, keepdim=True) == 0)
        )
        R["majority"] = ((P - Q) @ self.same_wing) / 3
        R["wing"] = ((A[..., 1:5] - D[..., 1:5]).sum(-1) @ self.same_wing) / 3
        plans = P * bwd(Q) + Q * fwd(P)
        R["locked"], R["center_locked"] = (
            plans,
            (plans * ((self.c >= 2) & (self.c <= 5))).sum(1, keepdim=True).expand_as(P) / 4,
        )
        R["opposite_castling"] = (((self.c[king1] >= 4) != (self.c[king2] >= 4)).float())[:, None].expand_as(P)
        R["fence1"] = (
            A[..., 5]
            * (
                P
                * self.file3[king1]
                * (self.rank > self.rank[king1][:, None])
                * (self.rank <= self.rank[king1][:, None] + 2)
            ).sum(1, keepdim=True)
            / 3
        )
        R["fence2"] = (
            D[..., 5]
            * (
                Q
                * self.file3[king2]
                * (self.rank < self.rank[king2][:, None])
                * (self.rank >= self.rank[king2][:, None] - 2)
            ).sum(1, keepdim=True)
            / 3
        )
        return torch.stack([R[n].float() for n in self.TEN], -1)
