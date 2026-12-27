"""Python wrappers around the Rust extension (`rust/`)."""

from __future__ import annotations

import numpy as np
import torch

from . import _chess


def _to_u8_np(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        arr = t.detach().cpu().numpy()
    else:
        arr = t
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _to_i64_np(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        arr = t.detach().cpu().numpy()
    else:
        arr = t
    return np.ascontiguousarray(arr, dtype=np.int64)


def extract_all_batch(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    max_moves: int = 256,
    with_concepts: bool = True,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Run Rust parallel extraction of attack bitmasks [A], legal moves + SEE [D], and concepts [Z]."""
    raw = _chess.extract_all_batch(
        _to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep), max_moves=int(max_moves), with_concepts=bool(with_concepts)
    )
    out = {k: torch.from_numpy(v) for k, v in raw.items()}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def extract_attack_bitmasks(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    device: torch.device | None = None,
) -> torch.Tensor:
    arr = _chess.extract_attack_bitmasks(_to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep))
    t = torch.from_numpy(arr)
    return t.to(device, non_blocking=True) if device is not None else t


def extract_legal_move_feats(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    max_moves: int = 256,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    raw = _chess.extract_legal_move_feats(_to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep), max_moves=int(max_moves))
    out = {k: torch.from_numpy(v) for k, v in raw.items()}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def extract_concepts(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    raw = _chess.extract_concepts(_to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep))
    out = {k: torch.from_numpy(v) for k, v in raw.items()}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def step_batch_positions(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    hist: torch.Tensor | np.ndarray,
    rep: torch.Tensor | np.ndarray,
    nhist: torch.Tensor | np.ndarray,
    action_ids: torch.Tensor | np.ndarray,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    raw = _chess.step_batch_positions(
        _to_u8_np(board),
        _to_u8_np(flags),
        _to_u8_np(ep),
        _to_u8_np(hist),
        _to_u8_np(rep),
        _to_u8_np(nhist),
        _to_i64_np(action_ids),
    )
    out = {k: torch.from_numpy(v) for k, v in raw.items()}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out
