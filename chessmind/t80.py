"""The 474-byte training record: a position from a Leela self-play game with its search result and context."""

from __future__ import annotations

import numpy as np
import torch

TOP = 24  # moves kept from the search policy
HORIZONS = (8, 16, 32)  # plies ahead for the future-board targets

# Boards are 64 nibbles, always seen from the side to move (its back rank first):
# 0 empty, 1-6 own P N B R Q K, 7-12 opposing P N B R Q K.
REC = np.dtype(
    [
        ("board", "u1", 32),
        ("aids", "<i2", TOP),  # action ids sorted by probability, -1 = unused
        ("probs", "<u2", TOP),  # search policy x 65535
        ("flags", "u1"),  # castling (own K, own Q, opposing K, opposing Q), in check
        ("ep", "u1"),  # en passant file, 8 = none
        ("r50", "u1"),
        ("n", "u1"),
        ("q", "<f2"),  # search value and draw probability
        ("d", "<f2"),
        ("zq", "<f2"),  # game result, corrected for later blunders
        ("zd", "<f2"),
        ("hist", "u1", (7, 32)),  # previous boards, most recent first
        ("fut", "u1", (len(HORIZONS), 32)),  # boards 8 / 16 / 32 plies later in the game
        ("nxt", "<i2", 4),  # the next four moves actually played
        ("nhist", "u1"),
        ("fmask", "u1"),  # which future boards exist
        ("rep", "u1"),  # repetition bit for the current and the previous boards
        ("pad", "u1"),
        ("plies_left", "<f2"),
    ]
)
assert REC.itemsize == 474
_OFFSET = {k: REC.fields[k][1] for k in REC.names}


def pack_nibble_boards(boards: np.ndarray) -> np.ndarray:
    """(..., 64) uint8 -> (..., 32)"""
    return boards[..., 0::2] | (boards[..., 1::2] << 4)


def _unpack_nibble_boards(packed: torch.Tensor) -> torch.Tensor:
    """(..., 32) uint8 -> (..., 64)"""
    return torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2)


def unpack_ctx(raw: torch.Tensor, q_mix: float = 0.7) -> dict[str, torch.Tensor]:
    """Unpack (B, 474) uint8 records on any device. Value target: q_mix * search + (1 - q_mix) * game result."""
    B, width = raw.shape
    if width != REC.itemsize:
        raise ValueError(f"expected records of {REC.itemsize} bytes, got {width}")

    def column(name: str, dtype: torch.dtype, n_bytes: int) -> torch.Tensor:
        return raw[:, _OFFSET[name] : _OFFSET[name] + n_bytes].contiguous().view(dtype)

    flags, rep, fmask = raw[:, _OFFSET["flags"]], raw[:, _OFFSET["rep"]], raw[:, _OFFSET["fmask"]]
    pi = (column("probs", torch.int16, 2 * TOP).int() & 0xFFFF).float()
    v = column("q", torch.float16, 8).float()  # q, d, zq, zd
    q = q_mix * v[:, 0] + (1.0 - q_mix) * v[:, 2]
    d = q_mix * v[:, 1] + (1.0 - q_mix) * v[:, 3]
    wdl = torch.stack([(1.0 + q - d) * 0.5, d, (1.0 - q - d) * 0.5], dim=-1).clamp(min=0.0)
    wdl = wdl / wdl.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return {
        "board": _unpack_nibble_boards(raw[:, :32]),
        "flags": flags,
        "castling": torch.stack([(flags >> i) & 1 for i in range(4)], dim=-1),
        "ep": raw[:, _OFFSET["ep"]],
        "check": (flags >> 4) & 1,
        "aids": column("aids", torch.int16, 2 * TOP).long(),
        "pi": pi / pi.sum(dim=-1, keepdim=True).clamp(min=1.0),
        "wdl": wdl,
        "win_prob": wdl[:, 0] + 0.5 * wdl[:, 1],
        "hist_boards": _unpack_nibble_boards(raw[:, _OFFSET["hist"] :][:, : 7 * 32].view(B, 7, 32)),
        "fut_board": _unpack_nibble_boards(raw[:, _OFFSET["fut"] :][:, : 3 * 32].view(B, 3, 32)),
        "nxt": column("nxt", torch.int16, 8).long(),
        "nhist": raw[:, _OFFSET["nhist"]],
        "fmask": torch.stack([((fmask >> k) & 1).bool() for k in range(3)], dim=-1),
        "rep_byte": rep,
        "rep_bits": torch.stack([((rep >> k) & 1).float() for k in range(8)], dim=-1),
        "plies_left": column("plies_left", torch.float16, 2).float().squeeze(-1),
    }
