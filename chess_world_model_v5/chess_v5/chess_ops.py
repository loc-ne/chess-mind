"""Python wrappers around Rust extension `chess_v5_rust`."""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import torch

import chess_v5_rust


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
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Run Rust parallel extraction of attack bitmasks [A], legal moves + SEE [D], and concepts [Z]."""
    raw = chess_v5_rust.extract_all_batch(
        _to_u8_np(board),
        _to_u8_np(flags),
        _to_u8_np(ep),
        max_moves=int(max_moves),
        with_concepts=bool(with_concepts),
    )
    out = {k: torch.from_numpy(v) for k, v in raw.items()}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def extract_attack_bitmasks(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    arr = chess_v5_rust.extract_attack_bitmasks(_to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep))
    t = torch.from_numpy(arr)
    return t.to(device, non_blocking=True) if device is not None else t


def extract_legal_move_feats(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    max_moves: int = 256,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    raw = chess_v5_rust.extract_legal_move_feats(
        _to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep), max_moves=int(max_moves)
    )
    out = {k: torch.from_numpy(v) for k, v in raw.items()}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def extract_concepts(
    board: torch.Tensor | np.ndarray,
    flags: torch.Tensor | np.ndarray,
    ep: torch.Tensor | np.ndarray,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    raw = chess_v5_rust.extract_concepts(_to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep))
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
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    raw = chess_v5_rust.step_batch_positions(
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


def probe_syzygy_batch(
    syzygy_dir: str,
    board: np.ndarray,
    flags: np.ndarray,
    ep: np.ndarray,
) -> Dict[str, np.ndarray]:
    return chess_v5_rust.probe_syzygy_batch(
        syzygy_dir, _to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep)
    )


def mutate_minimal_pairs(
    board: np.ndarray,
    flags: np.ndarray,
    ep: np.ndarray,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    return chess_v5_rust.mutate_minimal_pairs(
        _to_u8_np(board), _to_u8_np(flags), _to_u8_np(ep), int(seed)
    )
