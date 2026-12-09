from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

try:
    import chess
except ImportError:
    chess = None

from chess_wm import ChessWorldModelV3, get_config
from chess_wm.config import WorldModelConfig
from chess_wm.action_space import (
    NUM_ACTIONS,
    flip_square,
    uci_to_action_id,
    action_id_to_uci,
    unpack_legal_mask,
)
from chess_wm.dataset import extract_board_state_py


# ==============================================================================
# 1. Checkpoint Loader (Exact Match to train_phase1.py schema)
# ==============================================================================
def load_phase1_checkpoint(
    ckpt_path: str,
    device: torch.device,
    preset_override: Optional[str] = None,
) -> Tuple[ChessWorldModelV3, WorldModelConfig, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
        base_cfg = get_config(preset_override or "compact")
        for k, v in ckpt["cfg"].items():
            if hasattr(base_cfg, k):
                setattr(base_cfg, k, v)
        cfg = base_cfg
    else:
        cfg = get_config(preset_override or "compact")

    model = ChessWorldModelV3(cfg).to(device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model, cfg, ckpt


# ==============================================================================
# 2. HL-Gauss Utilities (Mean, Predictive Variance, Entropy, Soft Targets)
# ==============================================================================
def hl_gauss_targets(
    win_probs: torch.Tensor,
    num_bins: int = 64,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    device = win_probs.device
    bin_width = 1.0 / num_bins
    sigma = sigma_ratio * bin_width
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=device, dtype=torch.float32)
    mu = win_probs.float().clamp(0.0, 1.0).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - mu) / (sigma * math.sqrt(2.0))))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


def hl_gauss_stats(
    value_logits: torch.Tensor,
    bin_centers: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = F.softmax(value_logits.float(), dim=-1)
    centers = bin_centers.to(probs.device, dtype=probs.dtype)
    mean = (probs * centers).sum(dim=-1)
    var = (probs * (centers - mean.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=1e-6)
    entropy = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1)
    return mean, var, entropy


def cp_to_win_prob(cp: float, is_mate: bool = False) -> float:
    if is_mate:
        return 1.0 if cp > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-0.00368208 * max(-4000.0, min(4000.0, cp))))


def win_prob_to_cp(p: float) -> float:
    p_clamped = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p_clamped / (1.0 - p_clamped)) / 0.00368208


# ==============================================================================
# 3. Canonical Action Codec (Delegates directly to chess_wm.action_space)
# ==============================================================================
class ActionCodec:
    """
    100% synced with chess_wm.action_space (`uci_to_action_id` & `action_id_to_uci`).
    """
    def move_to_action_id(self, move: "chess.Move", turn_is_white: bool) -> int:
        return uci_to_action_id(move.uci(), is_black_turn=(not turn_is_white))

    def action_id_to_move(self, action_id: int, board: "chess.Board") -> "chess.Move":
        if chess is None:
            raise ImportError("python-chess is required for action_id_to_move.")
        is_black = (board.turn == chess.BLACK)
        # Check whether source square holds a pawn (for queen promotion suffix 'q')
        uci_no_q = action_id_to_uci(action_id, is_black_turn=is_black, is_pawn_on_src=False)
        src_sq = chess.parse_square(uci_no_q[:2])
        piece = board.piece_at(src_sq)
        is_pawn = (piece is not None and piece.piece_type == chess.PAWN)
        uci = action_id_to_uci(action_id, is_black_turn=is_black, is_pawn_on_src=is_pawn)
        return chess.Move.from_uci(uci)

    def legal_action_ids(self, board: "chess.Board") -> List[int]:
        is_black = (board.turn == chess.BLACK)
        return [uci_to_action_id(mv.uci(), is_black_turn=is_black) for mv in board.legal_moves]


# ==============================================================================
# 4. Board <-> Encoder Feature Builder (EXACT 1-to-1 Parity with dataset.py / Rust)
# ==============================================================================
class BoardFeatureEncoder:
    """
    EXACT channel layout matching `chess_wm/dataset.py` (`extract_board_state_py`)
    and `rust_loader/src/features.rs`:

    square_targets (13 classes):
      0       = empty
      1..6    = own P, N, B, R, Q, K
      7..12   = opp p, n, b, r, q, k

    sq_feats (64, 18):
      0..5    = own P, N, B, R, Q, K  (one-hot; all zeros if empty)
      6..11   = opp p, n, b, r, q, k
      12..15  = castling [own_K, own_Q, opp_K, opp_Q] (broadcast)
      16      = ep_sq_canon (1.0 on canonical EP square on rank 5 [40..47], else 0.0)
      17      = in_check (broadcast)

    rule_feats (16,):
      0..3    = castling [own_K, own_Q, opp_K, opp_Q]
      4..12   = ep_file_class one-hot (0..7 = files a..h, 8 = none)
      13      = halfmove_clock / 100.0  (0.0 during pure latent snap)
      14      = in_check
      15      = piece_count / 32.0
    """
    def __init__(self, in_square_dim: int = 18, in_rule_dim: int = 16):
        self.in_square_dim = in_square_dim
        self.in_rule_dim = in_rule_dim

    def encode_python_board(self, board: "chess.Board") -> Tuple[torch.Tensor, torch.Tensor]:
        """Delegates directly to Phase 1 `extract_board_state_py` for guaranteed 100% parity."""
        st = extract_board_state_py(board)
        return torch.from_numpy(st["sq_feats"]), torch.from_numpy(st["rule_feats"])

    def preds_to_encoder_inputs(
        self,
        preds: Dict[str, torch.Tensor],
        halfmove_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        GPU-native Snap-to-Manifold decoder (zero CPU round-trip).
        Reconstructs exact (sq_feats[B, 64, 18], rule_feats[B, 16]) from Phase 1 grounding heads.
        """
        sq_logits = preds["square_logits"]         # (B, 64, 13): 0=empty, 1..6=own, 7..12=opp
        castling_logits = preds["castling_logits"] # (B, 4)
        ep_logits = preds["ep_logits"]             # (B, 9): 0..7=file, 8=none
        check_logits = preds["check_logits"]       # (B,)

        B = sq_logits.shape[0]
        device = sq_logits.device
        dtype = sq_logits.dtype

        sq_cls = sq_logits.argmax(dim=-1)  # (B, 64) in 0..12
        # One-hot over 13 classes, drop class 0 (empty) -> exact channels 0..11!
        sq_oh_12 = F.one_hot(sq_cls, num_classes=13)[..., 1:].to(dtype=dtype)  # (B, 64, 12)

        castling = (castling_logits > 0.0).to(dtype=dtype)         # (B, 4)
        ep_cls = ep_logits.argmax(dim=-1)                          # (B,) in 0..8
        ep_oh = F.one_hot(ep_cls, num_classes=9).to(dtype=dtype)   # (B, 9)
        in_check = (check_logits > 0.0).to(dtype=dtype)            # (B,)
        piece_ratio = (sq_cls != 0).to(dtype=dtype).sum(dim=-1) / 32.0  # (B,)

        sq_feats = torch.zeros((B, 64, self.in_square_dim), device=device, dtype=dtype)
        sq_feats[:, :, 0:12] = sq_oh_12
        sq_feats[:, :, 12:16] = castling.unsqueeze(1).expand(B, 64, 4)

        # Canonical EP target square is ALWAYS on rank 6 (0-indexed rank 5 -> squares 40..47)
        has_ep = (ep_cls < 8)
        if has_ep.any():
            b_idx = torch.where(has_ep)[0]
            ep_sq = 40 + ep_cls[b_idx]
            sq_feats[b_idx, ep_sq, 16] = 1.0

        sq_feats[:, :, 17] = in_check.unsqueeze(1).expand(B, 64)

        rule_feats = torch.zeros((B, self.in_rule_dim), device=device, dtype=dtype)
        rule_feats[:, 0:4] = castling
        rule_feats[:, 4:13] = ep_oh
        if halfmove_norm is not None:
            rule_feats[:, 13] = halfmove_norm.to(device=device, dtype=dtype)
        rule_feats[:, 14] = in_check
        rule_feats[:, 15] = piece_ratio

        return sq_feats, rule_feats


# ==============================================================================
# 5. GPU-Native History-Aware Zobrist Hasher (for Transposition DAG)
# ==============================================================================
class GPUZobristHasher(torch.nn.Module):
    def __init__(self, seed: int = 20261209):
        super().__init__()
        rng = np.random.default_rng(seed)
        sq_keys = rng.integers(0, (1 << 62) - 1, size=(64, 13), dtype=np.int64)
        cast_keys = rng.integers(0, (1 << 62) - 1, size=(4,), dtype=np.int64)
        ep_keys = rng.integers(0, (1 << 62) - 1, size=(9,), dtype=np.int64)
        turn_key = rng.integers(0, (1 << 62) - 1, size=(2,), dtype=np.int64)

        self.register_buffer("sq_keys", torch.from_numpy(sq_keys), persistent=False)
        self.register_buffer("cast_keys", torch.from_numpy(cast_keys), persistent=False)
        self.register_buffer("ep_keys", torch.from_numpy(ep_keys), persistent=False)
        self.register_buffer("turn_key", torch.from_numpy(turn_key), persistent=False)

    @torch.no_grad()
    def hash_from_preds(
        self,
        preds: Dict[str, torch.Tensor],
        turn_parity: torch.Tensor,
    ) -> torch.Tensor:
        sq_cls = preds["square_logits"].argmax(dim=-1)  # (B, 64) in 0..12
        B = sq_cls.shape[0]
        sq_idx = torch.arange(64, device=sq_cls.device).unsqueeze(0).expand(B, 64)
        k_board = self.sq_keys[sq_idx, sq_cls]  # (B, 64)

        h = k_board[:, :32] ^ k_board[:, 32:]
        h = h[:, :16] ^ h[:, 16:]
        h = h[:, :8] ^ h[:, 8:]
        h = h[:, :4] ^ h[:, 4:]
        h = h[:, :2] ^ h[:, 2:]
        h = h[:, 0] ^ h[:, 1]

        cast_bits = (preds["castling_logits"] > 0.0).long()
        for c in range(4):
            h = h ^ (cast_bits[:, c] * self.cast_keys[c])

        ep_cls = preds["ep_logits"].argmax(dim=-1)
        h = h ^ self.ep_keys[ep_cls]
        h = h ^ self.turn_key[turn_parity.long() & 1]
        return h
