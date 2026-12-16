"""Canonical 1,858-action chess move space and exact mirror / perspective lookup tables."""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np


def _build_action_tables():
    src_list = []
    dst_list = []
    promo_list = []
    move_to_id: Dict[Tuple[int, int, int], int] = {}

    def add(s: int, d: int, p: int):
        idx = len(src_list)
        src_list.append(s)
        dst_list.append(d)
        promo_list.append(p)
        move_to_id[(s, d, p)] = idx

    directions = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]
    for s in range(64):
        r, f = divmod(s, 8)
        for dr, df in directions:
            nr, nf = r + dr, f + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                add(s, nr * 8 + nf, 0)
                nr += dr
                nf += df

    knight_deltas = [
        (2, 1), (2, -1), (-2, 1), (-2, -1),
        (1, 2), (1, -2), (-1, 2), (-1, -2),
    ]
    for s in range(64):
        r, f = divmod(s, 8)
        for dr, df in knight_deltas:
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                add(s, nr * 8 + nf, 0)

    for f in range(8):
        s = 6 * 8 + f
        for df in (-1, 0, 1):
            nf = f + df
            if 0 <= nf < 8:
                d = 7 * 8 + nf
                for promo_code in (1, 2, 3):  # 1=N, 2=B, 3=R
                    add(s, d, promo_code)

    assert len(src_list) == 1858, f"Expected 1858 actions, got {len(src_list)}"
    return (
        np.array(src_list, dtype=np.int64),
        np.array(dst_list, dtype=np.int64),
        np.array(promo_list, dtype=np.int64),
        move_to_id,
    )


ACTION_SRC, ACTION_DST, ACTION_PROMO, MOVE_TO_ACTION_ID = _build_action_tables()
NUM_ACTIONS: int = len(ACTION_SRC)  # 1858

SQ_MIRROR = np.array([sq ^ 7 for sq in range(64)], dtype=np.int64)
SQ_FLIP_RANK = np.array([sq ^ 56 for sq in range(64)], dtype=np.int64)
ACTION_MIRROR = np.array(
    [
        MOVE_TO_ACTION_ID[(int(ACTION_SRC[i]) ^ 7, int(ACTION_DST[i]) ^ 7, int(ACTION_PROMO[i]))]
        for i in range(NUM_ACTIONS)
    ],
    dtype=np.int64,
)
BIT_REV_256 = np.array([int(f"{b:08b}"[::-1], 2) for b in range(256)], dtype=np.uint8)

_PROMO_CHAR_TO_CODE = {"": 0, "q": 0, "n": 1, "b": 2, "r": 3}
_CODE_TO_PROMO_CHAR = {0: "", 1: "n", 2: "b", 3: "r"}


def flip_square(sq: int) -> int:
    return sq ^ 56


def mirror_square(sq: int) -> int:
    return sq ^ 7


def sq_name_to_idx(name: str) -> int:
    f = ord(name[0]) - ord("a")
    r = int(name[1]) - 1
    return r * 8 + f


def idx_to_sq_name(idx: int) -> str:
    r, f = divmod(idx, 8)
    return f"{chr(ord('a') + f)}{r + 1}"


def uci_to_action_id(uci: str, is_black_turn: bool = False) -> int:
    u = sq_name_to_idx(uci[0:2])
    v = sq_name_to_idx(uci[2:4])
    if is_black_turn:
        u = flip_square(u)
        v = flip_square(v)
    p_char = uci[4].lower() if len(uci) >= 5 else ""
    promo = _PROMO_CHAR_TO_CODE.get(p_char, 0)
    return MOVE_TO_ACTION_ID[(u, v, promo)]


def action_id_to_uci(
    action_id: int,
    is_black_turn: bool = False,
    is_pawn_promotion: bool = False,
) -> str:
    u = int(ACTION_SRC[action_id])
    v = int(ACTION_DST[action_id])
    p = int(ACTION_PROMO[action_id])
    if is_black_turn:
        u = flip_square(u)
        v = flip_square(v)
    suffix = _CODE_TO_PROMO_CHAR[p]
    if p == 0 and is_pawn_promotion:
        suffix = "q"
    return f"{idx_to_sq_name(u)}{idx_to_sq_name(v)}{suffix}"
