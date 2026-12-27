"""Constant tables behind the rule features."""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

from ..ladder import BETWEEN, REACH

# per-feature standard deviations, measured on 494,258 moves / 1,048,576 squares of the validation set
STATS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_stats.json")))


def _build_pawn_masks():
    s = torch.arange(64)
    dy, dx = (s[None] >> 3) - (s[:, None] >> 3), (s[None] & 7) - (s[:, None] & 7)  # [from, to]
    neighbour = dx.abs() == 1
    return torch.stack(
        [
            (dy == 1) & neighbour,
            (dy == -1) & neighbour,
            (dy >= 1) & neighbour,
            (dy <= -1) & neighbour,
            (dy >= 1) & (dx == 0),
            (dy <= -1) & (dx == 0),
            (dx == 0) & (dy != 0),
            neighbour,
        ]
    ).float()


PAWN_MASKS = _build_pawn_masks()  # A1 A2 S1 S2 F1 F2 COT KE


def collinear_table():
    """(64, 64, 64) bool: square x lies on the rank, file or diagonal through s and t."""
    e = torch.arange(64)
    r, c = e >> 3, e & 7
    dr, occ = r[None] - r[:, None], c[None] - c[:, None]
    ok = (dr == 0) | (occ == 0) | (dr.abs() == occ.abs())
    cross = dr[:, :, None] * occ[:, None, :] - occ[:, :, None] * dr[:, None, :]
    return (cross == 0) & ok[:, :, None] & (dr.abs() + occ.abs() > 0)[:, :, None]


def knight_distance():
    """(64, 64): knight distance on an empty board."""
    K = REACH[1].float()
    d = torch.full((64, 64), 9.0)
    arriving_max = torch.eye(64)
    for n in range(7):
        d = torch.where((arriving_max > 0) & (d > n), float(n), d)
        arriving_max = ((arriving_max @ K) > 0).float()
    return d


class StaticTables(nn.Module):
    """Constant tables shared by MovePatterns and SquarePatterns."""

    def __init__(self):
        super().__init__()
        s = torch.arange(64)
        r, c = s >> 3, s & 7
        dy, dx = r[None] - r[:, None], c[None] - c[:, None]
        dist = torch.maximum(dy.abs(), dx.abs())
        wing = torch.where(c <= 2, 0, torch.where(c <= 4, 1, 2))
        # [our king on x, enemy passed pawn on p]: too late to catch it
        for n, b in (
            ("masks", PAWN_MASKS.clone()),
            ("reach", REACH.clone().float()),
            ("between_flat", BETWEEN.view(4096, 64).float()),
            ("g3", BETWEEN.view(64, 64, 64).float()),
            ("rank", r),
            ("c", c),
            ("king_dist", dist),
            ("nd", knight_distance()),
            ("gv", torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0, 0.0])),
            ("color", ((r + c) & 1).float()),
            ("behind_adjacent", ((dy <= 0) & (dx.abs() == 1)).float()),
            ("front_adjacent", ((dy >= 0) & (dx.abs() == 1)).float()),
            ("same_rank", ((dy == 0) & (dx.abs() == 1)).float()),
            ("same_wing", (wing[None] == wing[:, None]).float()),
            ("same_file", (dx == 0).float()),
            ("file3", (dx.abs() <= 1).float()),
            ("square_rule", (dist[:, s & 7] > r[None]).float()),
        ):
            self.register_buffer(n, b, persistent=False)

    def count(self, X):
        return (X @ self.between_flat.t()).view(-1, 64, 64)
