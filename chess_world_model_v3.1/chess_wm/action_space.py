"""
Exact canonical 1,858-action chess move space.
Deterministic ordering shared 1-to-1 with `rust_loader/src/action_space.rs`.

Canonical perspective:
- Side-to-move is ALWAYS oriented as White (moving from rank 0 -> rank 7).
- If Black is to move, squares are vertically mirrored: sq' = sq ^ 56.
- IDs 0..1791: All legal-geometry (src, dst) pairs (Queen rays + Knight jumps).
  Normal moves AND Queen promotions map to these base IDs (promo_code = 0).
- IDs 1792..1857: 66 underpromotions (22 pawn moves from rank 6 -> rank 7 x 3 pieces: N=1, B=2, R=3).
Total = 1,792 + 66 = 1,858 exact actions.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

NUM_ACTIONS = 1858
LEGAL_MASK_BYTES = (NUM_ACTIONS + 7) // 8  # 233 bytes bitpacked

# Promotion codes: 0 = none or queen, 1 = knight, 2 = bishop, 3 = rook
PROMO_STR_TO_CODE = {"": 0, "q": 0, "n": 1, "b": 2, "r": 3}
PROMO_CODE_TO_STR = {0: "", 1: "n", 2: "b", 3: "r"}


def _build_action_tables() -> Tuple[
    List[Tuple[int, int, int]],
    Dict[Tuple[int, int, int], int],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    id_to_tuple: List[Tuple[int, int, int]] = []
    tuple_to_id: Dict[Tuple[int, int, int], int] = {}

    # 1. Base moves (Queen rays + Knight jumps): 1,792 moves
    for src in range(64):
        sr, sf = divmod(src, 8)
        for dst in range(64):
            if src == dst:
                continue
            dr, df = divmod(dst, 8)
            rd = abs(dr - sr)
            fd = abs(df - sf)
            is_queen = (sr == dr) or (sf == df) or (rd == fd)
            is_knight = (rd == 2 and fd == 1) or (rd == 1 and fd == 2)
            if is_queen or is_knight:
                aid = len(id_to_tuple)
                key = (src, dst, 0)
                id_to_tuple.append(key)
                tuple_to_id[key] = aid

    assert len(id_to_tuple) == 1792, f"Expected 1792 base moves, got {len(id_to_tuple)}"

    # 2. Underpromotions (rank 6 -> rank 7, |df| <= 1, promo in {1:N, 2:B, 3:R}): 66 moves
    for sf in range(8):
        src = 6 * 8 + sf  # rank 7 (0-indexed rank 6)
        for df in (sf - 1, sf, sf + 1):
            if 0 <= df < 8:
                dst = 7 * 8 + df  # rank 8 (0-indexed rank 7)
                for pcode in (1, 2, 3):
                    aid = len(id_to_tuple)
                    key = (src, dst, pcode)
                    id_to_tuple.append(key)
                    tuple_to_id[key] = aid

    assert len(id_to_tuple) == NUM_ACTIONS, f"Expected {NUM_ACTIONS}, got {len(id_to_tuple)}"

    src_arr = np.array([x[0] for x in id_to_tuple], dtype=np.int64)
    dst_arr = np.array([x[1] for x in id_to_tuple], dtype=np.int64)
    promo_arr = np.array([x[2] for x in id_to_tuple], dtype=np.int64)
    return id_to_tuple, tuple_to_id, src_arr, dst_arr, promo_arr


ID_TO_TUPLE, TUPLE_TO_ID, ACTION_SRC, ACTION_DST, ACTION_PROMO = _build_action_tables()


def flip_square(sq: int) -> int:
    return sq ^ 56


def sq_from_str(s: str) -> int:
    file_idx = ord(s[0]) - ord("a")
    rank_idx = ord(s[1]) - ord("1")
    return rank_idx * 8 + file_idx


def str_from_sq(sq: int) -> str:
    r, f = divmod(sq, 8)
    return chr(ord("a") + f) + chr(ord("1") + r)


def uci_to_action_id(uci: str, is_black_turn: bool) -> int:
    """Convert standard UCI string (e.g. 'e2e4', 'a7a8q', 'e7e8n') to canonical Action ID."""
    src = sq_from_str(uci[0:2])
    dst = sq_from_str(uci[2:4])
    promo_ch = uci[4].lower() if len(uci) == 5 else ""
    if is_black_turn:
        src = flip_square(src)
        dst = flip_square(dst)
    pcode = PROMO_STR_TO_CODE[promo_ch]
    return TUPLE_TO_ID[(src, dst, pcode)]


def action_id_to_uci(action_id: int, is_black_turn: bool, is_pawn_on_src: bool = False) -> str:
    """Convert canonical Action ID back to standard UCI string."""
    src, dst, pcode = ID_TO_TUPLE[action_id]
    promo_str = PROMO_CODE_TO_STR[pcode]
    if pcode == 0 and is_pawn_on_src and (src // 8 == 6) and (dst // 8 == 7):
        promo_str = "q"
    if is_black_turn:
        src = flip_square(src)
        dst = flip_square(dst)
    return str_from_sq(src) + str_from_sq(dst) + promo_str


def unpack_legal_mask(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 array of shape (..., 233) into float32/bool array of shape (..., 1858)."""
    bits = np.unpackbits(packed, axis=-1, bitorder="little")
    return bits[..., :NUM_ACTIONS]
