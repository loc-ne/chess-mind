"""
Phase 1 Pretraining Loss Suite for Chess World Model v3 Final.
Includes:
  - Policy Cross-Entropy across t=0..K-1
  - HL-Gauss Distributional Value Cross-Entropy with perspective flipping & mate-step decay
  - Exact 13-class Square-State Grounding CE across t=1..K
  - Explicit Tactical-Graph Supervision (SmoothL1 for atk/def counts, BCE for pin/hanging)
  - Global [RULE] & Termination Loss (Castling, En Passant, Check, Termination)
  - Bitpacked 1,858-bit Legal Mask BCE
  - Sampled EMA Latent Consistency (1 random step t* in 1..K per batch, ~5x faster)
  - Off-PV Counterfactual Branch Loss (Grounding + Tactical + Rule + Legal, NO Policy/Value)
"""
from __future__ import annotations
from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig


def cp_to_win_prob(eval_cp: torch.Tensor, is_mate: torch.Tensor) -> torch.Tensor:
    """
    Convert canonical centipawn eval (already oriented to side-to-move) to win probability in [0, 1].
    Standard Lichess/Stockfish logistic curve: p = sigmoid(eval_cp / 400.0).
    Mate positions are pushed close to 0.005 or 0.995.
    """
    p = torch.sigmoid(eval_cp.float() / 400.0)
    mate_pos = (eval_cp >= 0).float() * 0.995 + (eval_cp < 0).float() * 0.005
    return torch.where(is_mate.bool(), mate_pos, p)


def hl_gauss_target(
    y: torch.Tensor,
    num_bins: int = 64,
    sigma: float = 0.025,
) -> torch.Tensor:
    """
    Compute HL-Gauss soft histogram target distribution over [0, 1] using exact Gaussian CDF.
    Args:
        y: (B,) scalar win probabilities in [0, 1]
    Returns:
        probs: (B, num_bins)
    """
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=y.device, dtype=torch.float32)
    y_exp = y.float().clamp(1e-4, 1.0 - 1e-4).unsqueeze(-1)  # (B, 1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_exp) / (math.sqrt(2.0) * sigma)))
    probs = cdf[:, 1:] - cdf[:, :-1]
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return probs


def unpack_legal_mask_torch(packed: torch.Tensor, num_actions: int = 1858) -> torch.Tensor:
    """
    Fast GPU bit-unpacking of uint8 packed legal mask (..., 233) -> float32 (..., 1858).
    Bit order: little-endian (LSB first, matching Rust & np.packbits(..., bitorder='little')).
    """
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    return bits[..., :num_actions].float()


class Phase1Loss(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg

    def _aux_losses(
        self,
        pred: Dict[str, torch.Tensor],
        sq_target: torch.Tensor,
        tac_target: torch.Tensor,
        castling_target: torch.Tensor,
        ep_target: torch.Tensor,
        check_target: torch.Tensor,
        term_target: torch.Tensor,
        legal_packed: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # 1. Exact 13-class Square-State Grounding
        l_sq = F.cross_entropy(pred["square_logits"].transpose(1, 2), sq_target.long())

        # 2. Explicit Tactical-Graph Supervision: ch0..1 SmoothL1 (counts), ch2..3 BCE (pin/hanging)
        tac_pred = pred["tactical_preds"]
        l_tac_cnt = F.smooth_l1_loss(tac_pred[..., :2], tac_target[..., :2].float())
        l_tac_bin = F.binary_cross_entropy_with_logits(tac_pred[..., 2:], tac_target[..., 2:].float())
        l_tac = l_tac_cnt + l_tac_bin

        # 3. Global [RULE] + Termination
        l_castle = F.binary_cross_entropy_with_logits(pred["castling_logits"], castling_target.float())
        l_ep = F.cross_entropy(pred["ep_logits"], ep_target.long())
        l_chk = F.binary_cross_entropy_with_logits(pred["check_logits"], check_target.float())
        l_term = F.cross_entropy(pred["term_logits"], term_target.long())
        l_rule = l_castle + 0.5 * l_ep + 0.5 * l_chk + l_term

        # 4. Legal Mask BCE (1,858 actions; weighted lightly for positive recall)
        legal_target = unpack_legal_mask_torch(legal_packed, self.cfg.num_actions)
        pos_weight = torch.tensor(8.0, device=legal_target.device, dtype=pred["legal_logits"].dtype)
        l_legal = F.binary_cross_entropy_with_logits(
            pred["legal_logits"], legal_target, pos_weight=pos_weight
        )

        return {
            "square": l_sq,
            "tactical": l_tac,
            "rule": l_rule,
            "legal": l_legal,
        }

    def forward(
        self,
        out: Dict[str, object],
        batch: Dict[str, torch.Tensor],
        ema_z_target: Optional[torch.Tensor] = None,
        ema_step_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        preds = out["preds"]
        latents = out["latents"]
        K = self.cfg.rollout_k

        # Root win probability in canonical perspective
        p0 = cp_to_win_prob(batch["eval_cp"], batch["is_mate"])

        l_policy_sum = 0.0
        l_value_sum = 0.0
        l_sq_sum = 0.0
        l_tac_sum = 0.0
        l_rule_sum = 0.0
        l_legal_sum = 0.0

        for t in range(K + 1):
            pred_t = preds[t]

            # Policy & Value for t = 0..K-1
            if t < K:
                l_policy_sum = l_policy_sum + F.cross_entropy(
                    pred_t["policy_logits"], batch["pv_actions"][:, t].long()
                )
                # Alternate win probability perspective at each half-move along PV
                p_t = p0 if (t % 2 == 0) else (1.0 - p0)
                v_tgt = hl_gauss_target(p_t, self.cfg.num_value_bins, self.cfg.hl_gauss_sigma)
                v_log_probs = F.log_softmax(pred_t["value_logits"].float(), dim=-1)
                l_value_sum = l_value_sum + -(v_tgt * v_log_probs).sum(dim=-1).mean()

            # Auxiliary grounding losses (t=0 trains encoder; t=1..K trains dynamics)
            aux = self._aux_losses(
                pred_t,
                batch["square_targets"][:, t],
                batch["tactical_maps"][:, t],
                batch["castling_targets"][:, t],
                batch["ep_targets"][:, t],
                batch["check_targets"][:, t],
                batch["term_targets"][:, t],
                batch["legal_masks_packed"][:, t],
            )
            # Weight dynamics steps (t>=1) slightly higher for square grounding
            sq_w = 0.25 if t == 0 else 1.0
            l_sq_sum = l_sq_sum + sq_w * aux["square"]
            l_tac_sum = l_tac_sum + aux["tactical"]
            l_rule_sum = l_rule_sum + aux["rule"]
            l_legal_sum = l_legal_sum + aux["legal"]

        l_policy = l_policy_sum / K
        l_value = l_value_sum / K
        l_square = l_sq_sum / (K + 0.25)
        l_tactical = l_tac_sum / (K + 1)
        l_rule = l_rule_sum / (K + 1)
        l_legal = l_legal_sum / (K + 1)

        # Sampled EMA Latent Consistency (1 random step t* in 1..K)
        if ema_z_target is not None and ema_step_idx is not None:
            z_hat = F.normalize(latents[ema_step_idx].float(), dim=-1)
            z_tgt = F.normalize(ema_z_target.detach().float(), dim=-1)
            l_ema = (1.0 - (z_hat * z_tgt).sum(dim=-1)).mean()
        else:
            l_ema = torch.zeros((), device=p0.device)

        # Off-PV Counterfactual Branch Loss (NO Policy/Value loss!)
        if out.get("off_pv_pred") is not None and "off_square_target" in batch:
            off_aux = self._aux_losses(
                out["off_pv_pred"],
                batch["off_square_target"],
                batch["off_tactical_map"],
                batch["off_castling_target"],
                batch["off_ep_target"],
                batch["off_check_target"],
                batch["off_term_target"],
                batch["off_legal_mask_packed"],
            )
            l_off_pv = (
                1.5 * off_aux["square"]
                + 0.5 * off_aux["tactical"]
                + 0.5 * off_aux["rule"]
                + 0.5 * off_aux["legal"]
            )
        else:
            l_off_pv = torch.zeros((), device=p0.device)

        total = (
            self.cfg.w_policy * l_policy
            + self.cfg.w_value * l_value
            + self.cfg.w_square * l_square
            + self.cfg.w_tactical * l_tactical
            + self.cfg.w_rule * l_rule
            + self.cfg.w_legal * l_legal
            + self.cfg.w_ema_latent * l_ema
            + self.cfg.w_off_pv * l_off_pv
        )

        return {
            "total": total,
            "policy": l_policy.detach(),
            "value": l_value.detach(),
            "square": l_square.detach(),
            "tactical": l_tactical.detach(),
            "rule": l_rule.detach(),
            "legal": l_legal.detach(),
            "ema": l_ema.detach(),
            "off_pv": l_off_pv.detach(),
        }
