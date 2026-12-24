"""Binary shard formats REC (140B) & REC_CTX (474B) and GPU unpackers compatible with v4.1."""
from __future__ import annotations
from typing import Dict

import numpy as np
import torch

TOP = 24
FUT = (8, 16, 32)

REC = np.dtype([
    ("board", "u1", 32),
    ("aids", "<i2", TOP),
    ("probs", "<u2", TOP),
    ("flags", "u1"),
    ("ep", "u1"),
    ("r50", "u1"),
    ("n", "u1"),
    ("q", "<f2"),
    ("d", "<f2"),
    ("zq", "<f2"),
    ("zd", "<f2"),
])
assert REC.itemsize == 140

REC_CTX = np.dtype(REC.descr + [
    ("hist", "u1", (7, 32)),
    ("fut", "u1", (3, 32)),
    ("nxt", "<i2", 4),
    ("nhist", "u1"),
    ("fmask", "u1"),
    ("rep", "u1"),
    ("pad", "u1"),
    ("plies_left", "<f2"),
])
assert REC_CTX.itemsize == 474

_REC_OFF = {k: REC.fields[k][1] for k in REC.names}
_CTX_OFF = {k: REC_CTX.fields[k][1] for k in REC_CTX.names}


def _unpack_nibble_boards(packed: torch.Tensor) -> torch.Tensor:
    """packed: (..., 32) uint8 -> (..., 64) uint8 values 0..12."""
    return torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2)


def pack_nibble_boards(board: np.ndarray) -> np.ndarray:
    """board: (..., 64) uint8 -> (..., 32) uint8."""
    return (board[..., ::2] | (board[..., 1::2] << 4)).astype(np.uint8)


def unpack_ctx(raw: torch.Tensor, q_mix: float = 0.7) -> Dict[str, torch.Tensor]:
    """Unpack (B, 140) or (B, 474) uint8 tensor on CPU or GPU."""
    B, W = raw.shape
    if W not in (REC.itemsize, REC_CTX.itemsize):
        raise ValueError(f"Expected row width 140 or 474, got {W}")

    dev = raw.device
    col = lambda off, dt, n: raw[:, off:off + n].contiguous().view(dt)

    board = _unpack_nibble_boards(raw[:, :32])
    f = raw[:, _REC_OFF["flags"]]
    aids = col(_REC_OFF["aids"], torch.int16, 2 * TOP).long()
    pi = (col(_REC_OFF["probs"], torch.int16, 2 * TOP).int() & 0xFFFF).float()
    v = col(_REC_OFF["q"], torch.float16, 8).float()  # q, d, zq, zd
    q = q_mix * v[:, 0] + (1.0 - q_mix) * v[:, 2]
    d = q_mix * v[:, 1] + (1.0 - q_mix) * v[:, 3]
    w = torch.stack([(1.0 + q - d) * 0.5, d, (1.0 - q - d) * 0.5], dim=-1).clamp(min=0.0)
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    out: Dict[str, torch.Tensor] = {
        "board": board,
        "flags": f,
        "castling": torch.stack([(f >> i) & 1 for i in range(4)], dim=-1),
        "ep": raw[:, _REC_OFF["ep"]],
        "check": (f >> 4) & 1,
        "aids": aids,
        "pi": pi / pi.sum(dim=-1, keepdim=True).clamp(min=1.0),
        "wdl": w,
        "win_prob": w[:, 0] + 0.5 * w[:, 1],
    }

    if W == REC_CTX.itemsize:
        hist_packed = raw[:, _CTX_OFF["hist"]:_CTX_OFF["hist"] + 7 * 32].view(B, 7, 32)
        fut_packed = raw[:, _CTX_OFF["fut"]:_CTX_OFF["fut"] + 3 * 32].view(B, 3, 32)
        nxt = col(_CTX_OFF["nxt"], torch.int16, 8).long()
        nhist = raw[:, _CTX_OFF["nhist"]]
        fmask_byte = raw[:, _CTX_OFF["fmask"]]
        rep_byte = raw[:, _CTX_OFF["rep"]]
        fmask = torch.stack([((fmask_byte >> k) & 1).bool() for k in range(3)], dim=-1)
        rep_bits = torch.stack([((rep_byte >> k) & 1).float() for k in range(8)], dim=-1)

        out["hist_boards"] = _unpack_nibble_boards(hist_packed)
        out["fut_board"] = _unpack_nibble_boards(fut_packed)
        out["nxt"] = nxt
        out["nhist"] = nhist
        out["fmask"] = fmask
        out["rep_byte"] = rep_byte
        out["rep_bits"] = rep_bits
        # pad = điểm ngắn hạn (chess_wm/t80.py: st_code). 0 = shard cũ, không có nhãn
        c = raw[:, _CTX_OFF["pad"]].float() - 128.0
        out["has_st"] = c > -128.0
        out["q_st"] = (v[:, 0] + 2.0 * c.sign() * (c / 127.0).square()).clamp(-1.0, 1.0)
        out["plies_left"] = col(_CTX_OFF["plies_left"], torch.float16, 2).float().squeeze(-1)
    else:
        out["hist_boards"] = torch.zeros((B, 7, 64), dtype=torch.uint8, device=dev)
        out["fut_board"] = torch.zeros((B, 3, 64), dtype=torch.uint8, device=dev)
        out["nxt"] = torch.full((B, 4), -1, dtype=torch.long, device=dev)
        out["nhist"] = torch.zeros(B, dtype=torch.uint8, device=dev)
        out["fmask"] = torch.zeros((B, 3), dtype=torch.bool, device=dev)
        out["rep_byte"] = torch.zeros(B, dtype=torch.uint8, device=dev)
        out["rep_bits"] = torch.zeros((B, 8), dtype=torch.float32, device=dev)

    return out
