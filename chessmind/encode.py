"""python-chess boards -> network inputs."""

from __future__ import annotations

import chess
import numpy as np
import torch

from .action_space import MOVE_TO_ACTION_ID
from .chess_ops import extract_all_batch
from .features import build_features
from .pipeline import MOVE_KEYS

_PROMOTION = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}


def _pieces(board: chess.Board, side: bool) -> np.ndarray:
    """64 piece codes seen from `side`: 1-6 its own P N B R Q K, 7-12 the opponent's."""
    out = np.zeros(64, np.uint8)
    for sq, p in board.piece_map().items():
        out[sq if side == chess.WHITE else sq ^ 56] = p.piece_type + (0 if p.color == side else 6)
    return out


def encode_board(board: chess.Board) -> dict:
    """The position, its last seven predecessors, castling, en passant and repetitions, from the side to move."""
    side = board.turn
    castling = np.array(
        [
            f(c)
            for c in (side, not side)
            for f in (board.has_kingside_castling_rights, board.has_queenside_castling_rights)
        ],
        np.uint8,
    )
    hist, rep = np.zeros((7, 64), np.uint8), np.zeros(8, np.float32)
    n = min(len(board.move_stack), 7)
    rep[0], past = board.is_repetition(2), board.copy(stack=min(len(board.move_stack), 60))
    for k in range(n):
        past.pop()
        hist[k], rep[k + 1] = _pieces(past, side), past.is_repetition(2)
    check = int(board.is_check())
    return {
        "board": _pieces(board, side),
        "castling": castling,
        "flags": np.uint8(castling @ (1, 2, 4, 8) + 16 * check),
        "ep": np.uint8(chess.square_file(board.ep_square) if board.has_legal_en_passant() else 8),
        "check": np.uint8(check),
        "hist_boards": hist,
        "rep_bits": rep,
        "nhist": np.uint8(n),
    }


def action_ids(board: chess.Board, moves: list[chess.Move]) -> np.ndarray:
    """Index of each move in the network's 1858-way policy."""
    flip = 0 if board.turn == chess.WHITE else 56
    return np.array(
        [MOVE_TO_ACTION_ID[(m.from_square ^ flip, m.to_square ^ flip, _PROMOTION[m.promotion])] for m in moves],
        np.int64,
    )


def collate(encoded: list[dict], device) -> dict:
    """Keyword arguments for ChessMindNet.forward."""
    b = {k: torch.from_numpy(np.stack([e[k] for e in encoded])) for k in encoded[0]}
    x = extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False, device=device)
    b = {k: v.to(device) for k, v in b.items()}
    sq_cur, sq_hist, rule = build_features(
        b["board"],
        b["castling"],
        b["ep"],
        b["check"],
        hist_boards=b["hist_boards"],
        rep_bits=b["rep_bits"],
        nhist=b["nhist"].long(),
        history_dropout=0.0,
        training=False,
    )
    return {
        "sq_cur": sq_cur,
        "rule_feats": rule,
        "sq_hist": sq_hist,
        "atk_bits": x["atk_bits"],
        **{k: x[k] for k in MOVE_KEYS},
    }
