"""Dựng đầu vào Encoder (19 kênh ô + 16 kênh luật) ngay trên GPU từ trạng thái gọn của bàn cờ.

Dùng ở hai nơi: lá của search Rust (PuctPool) và các thế sâu của PV/Off-PV lúc train G3 — cùng một công thức với
dataset.encode_board_v4 (kiểm bằng tests/test_g3.py).
"""
from __future__ import annotations
from typing import Tuple

import torch

# Lớp ô: 0 = trống, 1..6 = quân mình P N B R Q K, 7..12 = quân đối thủ
_VAL = (1.0, 3.0, 3.25, 5.0, 9.0, 0.0)
_OWN_MINUS_OPP = (0.0,) + _VAL + tuple(-v for v in _VAL)
_NON_PAWN = (0.0,) + 2 * (0.0, 3.0, 3.25, 5.0, 9.0, 0.0)
_SF_MATERIAL = (0.0,) + 2 * (1.0, 3.0, 3.0, 5.0, 9.0, 0.0)  # thang quân của mô hình WDL Stockfish


def _lookup(table, board: torch.Tensor) -> torch.Tensor:
    return torch.tensor(table, device=board.device, dtype=torch.float32)[board].sum(-1)


def build_features(board: torch.Tensor, castling: torch.Tensor, ep: torch.Tensor,
                   check: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """board (B,64) lớp ô góc nhìn bên đi; castling (B,4); ep (B,) cột 0..7 hoặc 8 = không; check (B,).
    Trả sq_feats (B,64,19), rule_feats (B,16)."""
    board, ep = board.long(), ep.long()
    castling, check = castling.float(), check.float()
    B = board.shape[0]
    onehot = torch.nn.functional.one_hot(board, 13).float()
    sq = board.new_zeros((B, 64, 19), dtype=torch.float32)
    sq[:, :, :12] = onehot[:, :, 1:]
    sq[:, :, 12] = onehot[:, :, 0]
    sq[:, :, 13:17] = castling[:, None, :]
    ep_oh = torch.nn.functional.one_hot(ep, 9).float()
    sq[:, 40:48, 17] = ep_oh[:, :8]  # ô bắt tốt qua đường luôn ở hàng 6 của bên đi
    sq[:, :, 18] = check[:, None]
    rule = torch.cat([
        castling, ep_oh, check[:, None],
        (_lookup(_OWN_MINUS_OPP, board) / 39.0).clamp(-1.0, 1.0)[:, None],
        (_lookup(_NON_PAWN, board) / 62.0).clamp(0.0, 1.0)[:, None],
    ], -1)
    return sq, rule


def wdl_target(cp: torch.Tensor, is_mate: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    """(B,3) xác suất [thắng, hòa, thua] của bên đi theo mô hình WDL của Stockfish 19 (src/uci.cpp win_rate_params).
    cp đã chuẩn hóa kiểu Stockfish (100 = 50% thắng), góc nhìn bên đi."""
    m = _lookup(_SF_MATERIAL, board.long()).clamp(17.0, 78.0) / 58.0
    a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212
    b = ((5.93832785 * m + 15.61267078) * m - 30.57816876) * m + 69.63866711
    x = cp.float() / 100.0
    win = torch.sigmoid((x - 1.0) * a / b)
    loss = torch.sigmoid((-x - 1.0) * a / b)
    t = torch.stack([win, (1.0 - win - loss).clamp(min=0.0), loss], -1)
    up = (cp >= 0).float()
    mate = torch.stack([up, torch.zeros_like(up), 1.0 - up], -1)
    return torch.where(is_mate.bool()[:, None], mate, t)
