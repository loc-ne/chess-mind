"""GPU feature construction, bitmask unpacking, and exact mirror augmentation [W, B]."""
from __future__ import annotations
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .action_space import ACTION_MIRROR, BIT_REV_256, SQ_MIRROR

_VAL = (1.0, 3.0, 3.25, 5.0, 9.0, 0.0)
_OWN_MINUS_OPP = (0.0,) + _VAL + tuple(-v for v in _VAL)
_NON_PAWN = (0.0,) + 2 * (0.0, 3.0, 3.25, 5.0, 9.0, 0.0)
_SF_MATERIAL = (0.0,) + 2 * (1.0, 3.0, 3.0, 5.0, 9.0, 0.0)

_CACHE: Dict[Tuple[str, torch.device], torch.Tensor] = {}


def _dev_tensor(name: str, data, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (name, device)
    t = _CACHE.get(key)
    if t is None:
        t = torch.as_tensor(data, dtype=dtype, device=device)
        _CACHE[key] = t
    return t


def _lookup_sum(name: str, table: tuple, board: torch.Tensor) -> torch.Tensor:
    t = _dev_tensor(name, table, torch.float32, board.device)
    return t[board].sum(dim=-1)


def unpack_atk_bits_gpu(atk_bits: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Unpack (B, 7, 64) int64 or pre-viewed (B, 7, 64, 8) uint8 attack bitmasks -> (B, 7, 64, 64)."""
    if atk_bits.dim() == 4 and atk_bits.shape[-1] == 8 and atk_bits.dtype == torch.uint8:
        B, C, S, _ = atk_bits.shape
        bytes_view = atk_bits
    else:
        B, C, S = atk_bits.shape
        bytes_view = atk_bits.contiguous().view(torch.uint8).view(B, C, S, 8)
    shifts = _dev_tensor("bit_shifts_8", tuple(range(8)), torch.uint8, atk_bits.device)
    bits = (bytes_view.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(B, C, S, 64).to(dtype)


def mirror_atk_bits_gpu(atk_bits: torch.Tensor) -> torch.Tensor:
    """Exact GPU mirror (a <-> h) of (B, 7, 64) int64 attack bitmasks without Rust re-run."""
    B, C, S = atk_bits.shape
    sq_m = _dev_tensor("sq_mirror", SQ_MIRROR, torch.long, atk_bits.device)
    bit_rev = _dev_tensor("bit_rev_256", BIT_REV_256, torch.uint8, atk_bits.device)
    permuted = atk_bits.index_select(dim=2, index=sq_m).contiguous()
    bytes_view = permuted.view(torch.uint8).view(B, C, S, 8)
    rev_bytes = bit_rev[bytes_view.long()]
    return rev_bytes.contiguous().view(torch.int64).view(B, C, S)


def build_features(
    board: torch.Tensor,
    castling: torch.Tensor,
    ep: torch.Tensor,
    check: torch.Tensor,
    hist_boards: Optional[torch.Tensor] = None,
    rep_bits: Optional[torch.Tensor] = None,
    nhist: Optional[torch.Tensor] = None,
    history_dropout: float = 0.0,
    training: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build model inputs:
      sq_cur:     (B, 64, 19)
      sq_hist:    (B, 64, 92)
      rule_feats: (B, 18)
    """
    dev = board.device
    B = board.shape[0]
    board_l = board.long()
    ep_l = ep.long().clamp(0, 8)
    cast_f = castling.float()
    chk_f = check.float()

    onehot = F.one_hot(board_l, 13).float()
    sq_cur = board.new_zeros((B, 64, 19), dtype=torch.float32)
    sq_cur[:, :, :12] = onehot[:, :, 1:]
    sq_cur[:, :, 12] = onehot[:, :, 0]
    sq_cur[:, :, 13:17] = cast_f[:, None, :]
    ep_oh = F.one_hot(ep_l, 9).float()
    sq_cur[:, 40:48, 17] = ep_oh[:, :8]
    sq_cur[:, :, 18] = chk_f[:, None]

    if nhist is None:
        nhist_eff = torch.zeros(B, dtype=torch.long, device=dev)
    else:
        nhist_eff = nhist.long().clamp(0, 7)

    if hist_boards is not None:
        hist_oh = F.one_hot(hist_boards.long(), 13)[..., 1:].float()  # (B, 7, 64, 12)
        hist_oh = hist_oh.permute(0, 2, 1, 3).reshape(B, 64, 84)
        if rep_bits is None:
            rep_f = torch.zeros((B, 64, 8), dtype=torch.float32, device=dev)
        else:
            rep_f = rep_bits.float().unsqueeze(1).expand(B, 64, 8)
        sq_hist = torch.cat([hist_oh, rep_f], dim=-1)  # (B, 64, 92)
    else:
        sq_hist = torch.zeros((B, 64, 92), dtype=torch.float32, device=dev)
        nhist_eff = torch.zeros(B, dtype=torch.long, device=dev)

    if training and history_dropout > 0.0:
        drop = (nhist_eff > 0) & (torch.rand(B, device=dev) < history_dropout)
        keep_f = (~drop).float()
        sq_hist = sq_hist * keep_f[:, None, None]
        nhist_eff = nhist_eff * (~drop).long()

    rule = torch.cat([
        cast_f,
        ep_oh,
        chk_f[:, None],
        (_lookup_sum("own_minus_opp", _OWN_MINUS_OPP, board_l) / 39.0).clamp(-1.0, 1.0)[:, None],
        (_lookup_sum("non_pawn", _NON_PAWN, board_l) / 62.0).clamp(0.0, 1.0)[:, None],
        (nhist_eff.float() / 7.0)[:, None],
        (nhist_eff > 0).float()[:, None],
    ], dim=-1)

    return sq_cur, sq_hist, rule


def mirror_batch_gpu(
    batch: Dict[str, torch.Tensor],
    flip_mask: Optional[torch.Tensor] = None,
    prob: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Synchronously mirror (a <-> h) all spatial, move, and auxiliary tensors in `batch`
    exclusively on positions with castling == 0.
    Returns (mirrored_batch, actual_flip_mask).
    """
    castling = batch["castling"]
    dev = castling.device
    can_flip = castling.sum(dim=-1) == 0
    if flip_mask is None:
        m = can_flip & (torch.rand(len(can_flip), device=dev) < prob)
    else:
        m = can_flip & flip_mask.bool()

    out = dict(batch)
    if not m.any():
        return out, m

    sq_m = _dev_tensor("sq_mirror", SQ_MIRROR, torch.long, dev)
    act_m = _dev_tensor("action_mirror", ACTION_MIRROR, torch.long, dev)

    def _mirror_actions(t: torch.Tensor) -> torch.Tensor:
        valid = t >= 0
        safe = t.clamp(min=0)
        mapped = act_m[safe]
        return torch.where(valid, mapped, t)

    b_flip = batch["board"][m][:, sq_m]
    board_new = batch["board"].clone()
    board_new[m] = b_flip
    out["board"] = board_new

    if "hist_boards" in batch:
        hb = batch["hist_boards"].clone()
        hb[m] = batch["hist_boards"][m][:, :, sq_m]
        out["hist_boards"] = hb

    if "ep" in batch:
        ep = batch["ep"].clone()
        ep_m = ep[m]
        ep[m] = torch.where(ep_m < 8, 7 - ep_m, ep_m)
        out["ep"] = ep

    if "aids" in batch:
        aids = batch["aids"].clone()
        aids[m] = _mirror_actions(batch["aids"][m])
        out["aids"] = aids

    if "soft_q_actions" in batch:
        sqa = batch["soft_q_actions"].clone()
        sqa[m] = _mirror_actions(batch["soft_q_actions"][m])
        out["soft_q_actions"] = sqa

    if "pv1" in batch:
        pv1 = batch["pv1"].clone()
        pv1[m] = _mirror_actions(batch["pv1"][m])
        out["pv1"] = pv1

    if "nxt" in batch:
        nxt = batch["nxt"].clone()
        nxt[m] = _mirror_actions(batch["nxt"][m])
        out["nxt"] = nxt

    if "move_aid" in batch:
        maid = batch["move_aid"].clone()
        maid[m] = _mirror_actions(batch["move_aid"][m])
        out["move_aid"] = maid

    if "move_src" in batch:
        ms = batch["move_src"].clone()
        ms[m] = batch["move_src"][m] ^ 7
        out["move_src"] = ms

    if "move_dst" in batch:
        md = batch["move_dst"].clone()
        md[m] = batch["move_dst"][m] ^ 7
        out["move_dst"] = md

    if "atk_bits" in batch:
        atk = batch["atk_bits"].clone()
        atk[m] = mirror_atk_bits_gpu(batch["atk_bits"][m])
        out["atk_bits"] = atk

    if "fut_board" in batch:
        fb = batch["fut_board"].clone()
        fb[m] = batch["fut_board"][m][:, :, sq_m]
        out["fut_board"] = fb

    if "concepts_spatial" in batch:
        cs = batch["concepts_spatial"].clone()
        cs[m] = batch["concepts_spatial"][m][:, sq_m, :]
        out["concepts_spatial"] = cs

    return out, m


WIN_PROB_K = 0.00368208


def cp_to_win_prob(eval_cp: torch.Tensor, is_mate: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(eval_cp.float() * WIN_PROB_K)
    mate_pos = (eval_cp >= 0).float() * 0.995 + (eval_cp < 0).float() * 0.005
    return torch.where(is_mate.bool(), mate_pos, p)


def wdl_target(cp: torch.Tensor, is_mate: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    """Stockfish 19 WDL curve from (cp, is_mate, board). Supports cp/is_mate of shape (B,) or (B, M)."""
    m = _lookup_sum("sf_material", _SF_MATERIAL, board.long()).clamp(17.0, 78.0) / 58.0
    a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212
    b = ((5.93832785 * m + 15.61267078) * m - 30.57816876) * m + 69.63866711
    ab = a / b
    while ab.ndim < cp.ndim:
        ab = ab.unsqueeze(-1)
    x = cp.float() / 100.0
    win = torch.sigmoid((x - 1.0) * ab)
    loss = torch.sigmoid((-x - 1.0) * ab)
    t = torch.stack([win, (1.0 - win - loss).clamp(min=0.0), loss], dim=-1)
    up = (cp >= 0).float()
    mate = torch.stack([up, torch.zeros_like(up), 1.0 - up], dim=-1)
    return torch.where(is_mate.bool().unsqueeze(-1), mate, t)


def win_prob_to_wdl_target(win_prob: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    """Convert Stockfish win_prob in [0, 1] of shape (B,) or (B, M) to calibrated 3-class [W, D, L]."""
    v_c = win_prob.float().clamp(1e-4, 1.0 - 1e-4)
    cp = torch.logit(v_c) / WIN_PROB_K
    is_mate = (win_prob >= 0.994) | (win_prob <= 0.006)
    return wdl_target(cp, is_mate, board)


def hl_gauss_target(y: torch.Tensor, num_bins: int = 64, sigma: float = 0.025) -> torch.Tensor:
    import math
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=y.device, dtype=torch.float32)
    y_exp = y.float().clamp(1e-4, 1.0 - 1e-4).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_exp) / (math.sqrt(2.0) * sigma)))
    probs = cdf[:, 1:] - cdf[:, :-1]
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
