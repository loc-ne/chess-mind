"""Exact chess rules, computed on the GPU and fed to the network as features.

Attention is good at finding *which* squares matter and bad at *counting* on them (a softmax normalises counts
away). Everything in this file is a closed-form tensor program over the bitboards: no learned parameters, no extra
forward pass, no board copy per move. The learned part is only a small zero-initialised projection per group, so a
freshly initialised network is identical to one without these features.

Conventions: suffix 1 = side to move ("own"), suffix 2 = opponent. Boards are oriented so that own pawns move up (+8).
"""

from .auxiliary import PracticeHead, SqueezeHead, SqueezeTargets, practice_loss, practice_targets
from .moves import MoveFootprint
from .pawns import PawnStream, pawn_concepts
from .squares import BoardCounts, BoardSummary, RayMessagePassing, TwoStepReach

__all__ = [
    "BoardCounts",
    "BoardSummary",
    "MoveFootprint",
    "PawnStream",
    "PracticeHead",
    "RayMessagePassing",
    "SqueezeHead",
    "SqueezeTargets",
    "TwoStepReach",
    "pawn_concepts",
    "practice_loss",
    "practice_targets",
]
