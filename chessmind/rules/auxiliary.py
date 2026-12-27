"""Training-only heads that make the trunk itself think about plans, not just the move head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ladder import BETWEEN, REACH
from .pawns import pawn_concepts
from .tables import PAWN_MASKS


class SqueezeHead(nn.Module):
    """TRAINING-ONLY head. From the current position, predict the squeeze 8 / 16 / 32 plies later IN THE ACTUAL
    GAME: safe squares of both sides, hits on each king, territory, boxed-in pieces. Unlike the future-board
    head it predicts a pressure level, not where pieces stand.
    """

    N_STATS = 10

    def __init__(self, d_model: int):
        super().__init__()
        self.score, self.mlp = (
            nn.Linear(d_model, 1, bias=False),
            nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 3 * self.N_STATS)),
        )

    def forward(self, z):
        w = F.softmax(self.score(z), 1)
        return self.mlp(torch.cat([(z * w).sum(1), z[:, 64]], -1)).view(-1, 3, self.N_STATS)


class SqueezeTargets(nn.Module):
    """Targets for SqueezeHead, computed from the future boards. No parameters; lives in the loss suite."""

    N_STATS = 10

    def __init__(self):
        super().__init__()
        s = torch.arange(64)
        r, c = s >> 3, s & 7
        dist = torch.maximum((r[None] - r[:, None]).abs(), (c[None] - c[:, None]).abs())
        pawn = torch.stack([(r[None] == r[:, None] + d) & ((c[None] - c[:, None]).abs() == 1) for d in (1, -1)]).float()
        for n, b in (
            ("reach", REACH.float()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
            ("king_dist", dist),
            ("pawn_att", pawn),
            ("masks", PAWN_MASKS.clone()),
            ("far_half", torch.stack([r >= 4, r <= 3]).float()),
        ):
            self.register_buffer(n, b, persistent=False)

    @torch.no_grad()
    def measure(self, board):
        """board (N, 64) with piece codes 0..12 -> (N, 10): [own, opponent] x (safe squares, hits on the
        other king zone, king flight squares, territory, boxed-in pieces).
        """
        with torch.autocast(board.device.type, enabled=False):
            O = F.one_hot(board.long(), 13)[..., 1:].float()
            sides = (O[..., :6], O[..., 6:])
            has = [b.sum(-1) for b in sides]
            clear = (((has[0] + has[1]) @ self.between_flat.t()).view(-1, 64, 64) < 0.5).float()
            a = [
                b[..., 0][..., None] * self.pawn_att[i]
                + sum(b[..., q][..., None] * self.reach[q] for q in range(1, 6)) * clear
                for i, b in enumerate(sides)
            ]
            T, P = [u.sum(1) for u in a], [(b[..., 0] @ self.pawn_att[i]) for i, b in enumerate(sides)]
            reach_new = []
            for i in (0, 1):
                j = 1 - i
                captured = (a[i] * ((1 - has[i]) * (T[j] == 0))[:, None]).sum(-1)
                heavy = sides[i][..., 1:5].sum(-1)
                z = (self.king_dist[sides[j][..., 5].argmax(1)] <= 1).float()
                reach_new.append(
                    torch.stack(
                        [
                            (heavy * captured).sum(1) / 25,
                            (T[i] * z).sum(1) / 10,
                            (sides[i][..., 5] * captured).sum(1) / 4,
                            ((T[i] > 0) * (P[j] == 0) * self.far_half[i]).sum(1) / 16,
                            (heavy * (captured == 0)).sum(1) / 3,
                        ],
                        -1,
                    )
                )
            return torch.cat(reach_new, -1)

    def loss(self, y, fut_board, fmask):
        t = self.measure(fut_board.flatten(0, 1)).view(-1, 3, self.N_STATS)
        w = fmask.float() * torch.tensor([1.0, 0.7, 0.5], device=y.device)
        return (F.smooth_l1_loss(y.float(), t, reduction="none", beta=0.25).mean(-1) * w).sum() / w.sum().clamp(
            min=1e-6
        )


def practice_targets(geometry, board):
    """board (N, 64) -> (who controls each square: 0 opponent, 1 equal, 2 own), (N, 10): [own, opponent] x
    (passed, isolated, doubled, far advanced), material lead, queens left
    """
    with torch.no_grad(), torch.autocast(board.device.type, enabled=False):
        O = F.one_hot(board.long(), 13)[..., 1:].float()
        T = []
        clear = ((O.sum(-1) @ geometry.between_flat.t()).view(-1, 64, 64) < 0.5).float()
        for i in (0, 1):
            b = O[..., 6 * i : 6 * i + 6]
            T.append(
                b[..., 0] @ geometry.pawn_att[i]
                + sum((b[..., q][:, None] @ (geometry.reach[q] * clear))[:, 0] for q in range(1, 6))
            )
        k = pawn_concepts(O, geometry.masks).float().sum(1)
        g = torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0], device=board.device)
        better = (O[..., :5].sum(1) - O[..., 6:11].sum(1)) @ g
        x = (
            torch.stack(
                [
                    k[:, 10],
                    k[:, 12],
                    k[:, 14],
                    k[:, 18],
                    k[:, 11],
                    k[:, 13],
                    k[:, 15],
                    k[:, 19],
                    better / 3,
                    (O[..., 4] + O[..., 10]).sum(1),
                ],
                -1,
            )
            / 2
        )
        return (T[0] > T[1]).long() - (T[0] < T[1]).long() + 1, x.clamp(-3, 3)


def practice_loss(geometry, out, batch):
    fb, w = batch["fut_board"], batch["fmask"].float() * torch.tensor([1.0, 0.7, 0.5], device=batch["fmask"].device)
    who, x = practice_targets(geometry, fb.flatten(0, 1))
    n = w.sum().clamp(min=1e-6)
    l_o = (
        F.cross_entropy(
            out["practice_square"].float().permute(0, 3, 1, 2), who.view(-1, 3, 64).transpose(1, 2), reduction="none"
        ).mean(1)
        * w
    ).sum() / n
    l_c = (
        F.smooth_l1_loss(out["practice_structure"].float(), x.view(-1, 3, 10), reduction="none", beta=0.25).mean(-1) * w
    ).sum() / n
    stand = (batch["move_aid"] == batch["aids"][:, :1]) & batch["move_mask"]
    has, i = stand.any(1).float(), stand.to(torch.uint8).argmax(1)
    opp = (
        out["practice_targets"]
        .float()
        .gather(1, i[:, None, None].expand(-1, 1, out["practice_targets"].shape[-1]))[:, 0]
        .clamp(-3, 3)
    )
    l_n = (
        F.smooth_l1_loss(out["practice_move"].float(), opp, reduction="none", beta=0.25).mean(-1) * has
    ).sum() / has.sum().clamp(min=1.0)
    return l_n, l_o, l_c


class PracticeHead(nn.Module):
    """Three TRAINING-ONLY exercises:
    1. from the position alone, predict the effects of the best move (the numbers of QuietMoveEffects), so
       that the trunk has to think about plans instead of leaving everything to the move head
    2. per square: who controls it 8 / 16 / 32 plies later
    3. pawn structure and remaining material 8 / 16 / 32 plies later
    """

    N_STATS = 10

    def __init__(self, d_model: int, n: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1, bias=False)
        self.mlp, self.move, self.structure, self.square = (
            nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU()),
            nn.Linear(d_model, n),
            nn.Linear(d_model, 3 * self.N_STATS),
            nn.Linear(d_model, 9),
        )

    def forward(self, z):
        h = self.mlp(torch.cat([(z * F.softmax(self.score(z), 1)).sum(1), z[:, 64]], -1))
        return {
            "practice_move": self.move(h),
            "practice_structure": self.structure(h).view(-1, 3, self.N_STATS),
            "practice_square": self.square(z[:, :64]).view(-1, 64, 3, 3),
        }
