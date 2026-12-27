import chess
import numpy as np
import pytest
import torch

from chessmind import ChessMindNet, make_config
from chessmind.action_space import MOVE_TO_ACTION_ID
from chessmind.encode import encode_board
from chessmind.t80 import HORIZONS, REC, TOP, pack_nibble_boards

torch.set_num_threads(4)


def random_boards(n: int, seed: int = 0, max_plies: int = 90) -> list[chess.Board]:
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(0, max_plies))):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(moves[int(rng.integers(len(moves)))])
        if any(b.legal_moves):
            out.append(b)
    return out


def _record_from(board: chess.Board, future: list[chess.Move], rng) -> np.void:
    """A training record for a random game: uniform policy over the legal moves, random value."""
    r, e, flip = np.zeros((), REC), encode_board(board), 0 if board.turn else 56
    promo = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}
    aid = lambda m, x: MOVE_TO_ACTION_ID[(m.from_square ^ x, m.to_square ^ x, promo[m.promotion])]
    ids = [aid(m, flip) for m in board.legal_moves][:TOP]
    r["board"], r["flags"], r["ep"], r["nhist"] = pack_nibble_boards(e["board"]), e["flags"], e["ep"], e["nhist"]
    r["hist"], r["rep"] = pack_nibble_boards(e["hist_boards"]), int(e["rep_bits"] @ (1 << np.arange(8)))
    r["aids"], r["nxt"] = -1, -1
    r["aids"][: len(ids)], r["probs"][: len(ids)], r["n"] = ids, 65535 // len(ids), len(ids)
    r["q"], r["d"] = rng.uniform(-0.5, 0.5), 0.3
    r["zq"], r["zd"] = r["q"], r["d"]
    b = board.copy()
    for ply, m in enumerate(future[: HORIZONS[-1]]):
        if ply < 4:
            r["nxt"][ply] = aid(m, 0 if b.turn else 56)
        b.push(m)
        if ply + 1 in HORIZONS:
            k = HORIZONS.index(ply + 1)
            r["fut"][k], r["fmask"] = pack_nibble_boards(encode_board(b)["board"]), r["fmask"] | (1 << k)
    r["plies_left"] = len(future)
    return r


@pytest.fixture(scope="session")
def records() -> np.ndarray:
    """256 positions from random games."""
    rng, out = np.random.default_rng(3), []
    while len(out) < 256:
        b = chess.Board()
        while any(b.legal_moves) and len(b.move_stack) < 120:
            moves = list(b.legal_moves)
            b.push(moves[int(rng.integers(len(moves)))])
        line, at = b.move_stack, chess.Board()
        for i, m in enumerate(line):
            if i % 7 == 3:
                out.append(_record_from(at, line[i:], rng))
            at.push(m)
    return np.array(out[:256], REC)


@pytest.fixture(scope="session")
def raw(records) -> torch.Tensor:
    return torch.from_numpy(records.view(np.uint8).reshape(len(records), -1).copy())


@pytest.fixture(scope="session")
def tiny() -> ChessMindNet:
    torch.manual_seed(0)
    return ChessMindNet(make_config("tiny"))
