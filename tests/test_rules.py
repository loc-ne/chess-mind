"""The Rust rules and the encoder against python-chess."""

import chess
import numpy as np
import torch

from chessmind.chess_ops import extract_all_batch, step_batch_positions
from chessmind.encode import action_ids, encode_board
from chessmind.features import unpack_atk_bits_gpu
from tests.conftest import random_boards

BOARDS = random_boards(300, seed=1)


def _extract(boards):
    e = [encode_board(b) for b in boards]
    s = lambda k: np.stack([x[k] for x in e])
    return e, extract_all_batch(s("board"), s("flags"), s("ep"), max_moves=256, with_concepts=False)


def test_legal_moves_match():
    _, x = _extract(BOARDS)
    for i, b in enumerate(BOARDS):
        ours = x["move_aid"][i][x["move_mask"][i]].tolist()
        assert sorted(ours) == sorted(action_ids(b, list(b.legal_moves)).tolist()), b.fen()


def test_attack_graph_matches():
    _, x = _extract(BOARDS)
    maps = unpack_atk_bits_gpu(x["atk_bits"][:, :2], torch.bool)
    for i, b in enumerate(BOARDS):
        flip = 0 if b.turn else 56
        for channel, side in enumerate((b.turn, not b.turn)):
            for sq in chess.SquareSet(b.occupied_co[side]):
                ours = {t ^ flip for t in maps[i, channel, sq ^ flip].nonzero().flatten().tolist()}
                assert ours == set(b.attacks(sq)), (b.fen(), chess.square_name(sq))


def test_playing_a_move_matches():
    rng = np.random.default_rng(0)
    moves = [(lambda m: m[int(rng.integers(len(m)))])(list(b.legal_moves)) for b in BOARDS]
    e, _ = _extract(BOARDS)
    s = lambda k: np.stack([x[k] for x in e])
    rep = (s("rep_bits") @ (1 << np.arange(8))).astype(np.uint8)
    ids = np.array([action_ids(b, [m])[0] for b, m in zip(BOARDS, moves)])
    out = step_batch_positions(s("board"), s("flags"), s("ep"), s("hist_boards"), rep, s("nhist"), ids)
    for i, (b, m) in enumerate(zip(BOARDS, moves)):
        after = b.copy()
        after.push(m)
        assert (out["board"][i].numpy() == encode_board(after)["board"]).all(), (b.fen(), m.uci())
