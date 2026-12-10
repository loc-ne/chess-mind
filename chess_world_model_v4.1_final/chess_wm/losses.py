"""
Phase 1 Pretraining Loss Suite for Chess World Model v4.1 Final.
Key features:
  1. Dynamic `pv_len` masking across t=0..K: preserves short Mate-in-1..5 positions cleanly
     without losing tactical mating patterns.
  2. Multi-PV Soft-Q Policy Distillation at root (t=0):
       - Converts known Stockfish Multi-PV (+ mined 1-ply human blunder) win probabilities
         into a temperature-scaled soft distribution q(a_i) = softmax(V_i / tau).
       - Reduces identically to One-Hot Cross-Entropy when only Single-PV is present (m=1).
       - Shares probability fairly among co-optimal moves while pushing blunders to 0.
  3. Full Multi-PV / Mined-Blunder Off-PV Refutation Loss (m=1..K_off):
       - NEVER trains root Policy to imitate the suboptimal move off_pv_actions[:, 0].
       - Supervises refutation/defense Policy (line[1..]), Value, and Grounding masked by `off_pv_len`.
  4. Counterfactual Regret Loss (Delta V) with trap upweighting (Delta V >= 0.15).
  5. VoC Volatility Loss (u_vol) supervised on |V_PV1 - V_PV2|.
  6. Per-sample masked EMA Latent Consistency + Cosine-decayed Tactical-Graph scaffolding.
"""
from __future__ import annotations
from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig


# Thang xác suất thắng của Lichess: p = sigmoid(0.00368208 * cp). PHẢI trùng với chess_wm_builder
# (delta_v, cliff_delta_v, soft_q_winp trong dataset đều tính theo thang này).
WIN_PROB_K = 0.00368208


def cp_to_win_prob(eval_cp: torch.Tensor, is_mate: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(eval_cp.float() * WIN_PROB_K)
    mate_pos = (eval_cp >= 0).float() * 0.995 + (eval_cp < 0).float() * 0.005
    return torch.where(is_mate.bool(), mate_pos, p)


def hl_gauss_target(
    y: torch.Tensor,
    num_bins: int = 64,
    sigma: float = 0.025,
) -> torch.Tensor:
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=y.device, dtype=torch.float32)
    y_exp = y.float().clamp(1e-4, 1.0 - 1e-4).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_exp) / (math.sqrt(2.0) * sigma)))
    probs = cdf[:, 1:] - cdf[:, :-1]
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def unpack_legal_mask_torch(packed: torch.Tensor, num_actions: int = 1858) -> torch.Tensor:
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    return bits[..., :num_actions].float()


def regret_target(batch: Dict[str, torch.Tensor], p0: torch.Tensor, p_off: torch.Tensor) -> torch.Tensor:
    """ΔV thật. Ưu tiên cột delta_v (tính trong CÙNG cây Multi-PV của builder); thiếu thì lùi về p0 - p_off."""
    fallback = (p0 - p_off).clamp(min=0.0, max=1.0)
    if "delta_v" not in batch:
        return fallback
    dv = batch["delta_v"].float()
    return torch.where(dv >= 0.0, dv.clamp(0.0, 1.0), fallback)


def _any(mask: torch.Tensor) -> torch.Tensor:
    """mask.any() dạng tensor 0/1 trên GPU — không ép CPU chờ GPU như `if mask.any():`."""
    return mask.any().float()


def sample_brain_picks(batch: Dict[str, torch.Tensor], rollout_k: int, offpv_k: int):
    """Chọn cho MỖI mẫu 1 trạng thái PV sâu (t ∈ 2..min(pv_len, K)) và 1 trạng thái Off-PV sâu
    (m ∈ 1..min(off_len, K_off)-1), đều nhau trong các trạng thái hợp lệ. Trả (pv_idx, off_idx) với t = 2 + pv_idx,
    m = 1 + off_idx — đưa vào model.forward_phase1(brain_picks=...)."""
    pv_len = batch["pv_len"].long()
    off_len = batch["off_pv_len"].long()
    n_pv = (pv_len.clamp(max=rollout_k) - 1).clamp(min=1)
    n_off = (off_len.clamp(max=offpv_k) - 1).clamp(min=1)
    pv_idx = (torch.rand(pv_len.shape, device=pv_len.device) * n_pv).long().clamp(0, max(rollout_k - 2, 0))
    off_idx = (torch.rand(off_len.shape, device=off_len.device) * n_off).long().clamp(0, max(offpv_k - 2, 0))
    return pv_idx, off_idx


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.float().sum().clamp(min=1.0)
    return (values * mask.float()).sum() / denom


class Phase1LossV4(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        bin_centers = torch.linspace(0.5 / cfg.num_value_bins, 1.0 - 0.5 / cfg.num_value_bins, cfg.num_value_bins)
        self.register_buffer("bin_centers", bin_centers, persistent=False)

    def _expected_win_prob(self, value_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(value_logits.float(), dim=-1)
        return (probs * self.bin_centers.to(probs.device)).sum(dim=-1)

    def _root_soft_q_policy_loss(
        self,
        policy_logits: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Multi-PV Soft-Q Policy Distillation over up to M evaluated candidate moves
        (Stockfish pvs[0..4] + optional 1-ply mined human blunder).
        Identical to standard One-Hot CE when soft_q_mask has only 1 active entry.
        """
        if "soft_q_actions" not in batch or "soft_q_win_probs" not in batch:
            return F.cross_entropy(policy_logits, batch["pv_actions"][:, 0].long())

        sq_acts = batch["soft_q_actions"].long()         # (B, M)
        sq_v = batch["soft_q_win_probs"].float()         # (B, M) in [0, 1]
        sq_mask = batch["soft_q_mask"].bool()            # (B, M)

        # Temperature-scaled Soft-Q target over valid evaluated moves
        tau = max(self.cfg.soft_q_temperature, 1e-3)
        scaled = (sq_v / tau).masked_fill(~sq_mask, -1e9)
        q_target = F.softmax(scaled, dim=-1) * sq_mask.float()  # (B, M)
        q_target = q_target / q_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        log_probs_all = F.log_softmax(policy_logits.float(), dim=-1)  # (B, 1858)
        gathered_logp = log_probs_all.gather(dim=-1, index=sq_acts.clamp(0, self.cfg.num_actions - 1))
        return -(q_target * gathered_logp).sum(dim=-1).mean()

    def _aux_losses_per_sample(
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
        l_sq = F.cross_entropy(
            pred["square_logits"].transpose(1, 2),
            sq_target.long(),
            reduction="none",
        ).mean(dim=-1)

        tac_pred = pred["tactical_preds"]
        l_tac_cnt = F.smooth_l1_loss(tac_pred[..., :2], tac_target[..., :2].float(), reduction="none").mean(dim=(-1, -2))
        l_tac_bin = F.binary_cross_entropy_with_logits(
            tac_pred[..., 2:], tac_target[..., 2:].float(), reduction="none"
        ).mean(dim=(-1, -2))
        l_tac = l_tac_cnt + l_tac_bin

        l_castle = F.binary_cross_entropy_with_logits(
            pred["castling_logits"], castling_target.float(), reduction="none"
        ).mean(dim=-1)
        l_ep = F.cross_entropy(pred["ep_logits"], ep_target.long(), reduction="none")
        l_chk = F.binary_cross_entropy_with_logits(pred["check_logits"], check_target.float(), reduction="none")
        l_term = F.cross_entropy(pred["term_logits"], term_target.long(), reduction="none")
        l_rule = l_castle + 0.5 * l_ep + 0.5 * l_chk + l_term

        legal_target = unpack_legal_mask_torch(legal_packed, self.cfg.num_actions)
        pos_weight = torch.tensor(8.0, device=legal_target.device, dtype=pred["legal_logits"].dtype)
        l_legal = F.binary_cross_entropy_with_logits(
            pred["legal_logits"], legal_target, pos_weight=pos_weight, reduction="none"
        ).mean(dim=-1)

        return {"square": l_sq, "tactical": l_tac, "rule": l_rule, "legal": l_legal}

    def forward(
        self,
        out: Dict[str, object],
        batch: Dict[str, torch.Tensor],
        ema_z_target: Optional[torch.Tensor] = None,
        ema_step_idx: Optional[int] = None,
        tactical_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        preds = out["preds"]
        latents = out["latents"]
        K = self.cfg.rollout_k
        device = batch["eval_cp"].device
        B = batch["eval_cp"].shape[0]

        p0 = cp_to_win_prob(batch["eval_cp"], batch["is_mate"])
        pv_len = batch["pv_len"].long() if "pv_len" in batch else torch.full((B,), K, dtype=torch.long, device=device)

        l_policy_sum = torch.zeros((), device=device)
        l_value_sum = torch.zeros((), device=device)
        l_sq_sum = torch.zeros((), device=device)
        l_tac_sum = torch.zeros((), device=device)
        l_rule_sum = torch.zeros((), device=device)
        l_legal_sum = torch.zeros((), device=device)

        # Bộ đếm là tensor: bước có mặt nạ rỗng đóng góp 0 và không được đếm (giống hệt bản `if mask.any()` cũ)
        pol_steps = torch.zeros((), device=device)
        val_steps = torch.zeros((), device=device)
        sq_weight_sum = torch.zeros((), device=device)
        aux_steps = torch.zeros((), device=device)

        # ---- 1. PV1 Trajectory (t = 0..K) with dynamic pv_len masking (keeps Mate-in-1..5!) ----
        for t in range(K + 1):
            state_mask = (pv_len >= t)  # state s_t is valid iff pv_len >= t (t=0 always valid)
            has_state = _any(state_mask)
            pred_t = preds[t]

            strategic = "value_logits" in pred_t  # False: trạng thái sâu không chạy Brain (ước lượng ở dưới)
            # Policy at t=0 uses Multi-PV Soft-Q Distillation; t=1..K-1 uses masked PV1 CE
            if t == 0:
                l_policy_sum = l_policy_sum + self._root_soft_q_policy_loss(pred_t["policy_logits"], batch)
                pol_steps += 1.0
            elif t < K:
                act_mask = (pv_len > t)  # action a_t exists iff pv_len > t
                if strategic:
                    ce_t = F.cross_entropy(
                        pred_t["policy_logits"],
                        batch["pv_actions"][:, t].long(),
                        reduction="none",
                    )
                    l_policy_sum = l_policy_sum + masked_mean(ce_t, act_mask)
                pol_steps = pol_steps + _any(act_mask)  # mẫu số giữ như bản đủ 13 trạng thái

            # Alternating HL-Gauss Value along PV1
            if strategic:
                p_t = p0 if (t % 2 == 0) else (1.0 - p0)
                v_tgt = hl_gauss_target(p_t, self.cfg.num_value_bins, self.cfg.hl_gauss_sigma)
                v_ce = -(v_tgt * F.log_softmax(pred_t["value_logits"].float(), dim=-1)).sum(dim=-1)
                l_value_sum = l_value_sum + masked_mean(v_ce, state_mask)
            val_steps = val_steps + has_state

            # Auxiliary physical grounding losses (masked by state_mask)
            aux = self._aux_losses_per_sample(
                pred_t,
                batch["square_targets"][:, t],
                batch["tactical_maps"][:, t],
                batch["castling_targets"][:, t],
                batch["ep_targets"][:, t],
                batch["check_targets"][:, t],
                batch["term_targets"][:, t],
                batch["legal_masks_packed"][:, t],
            )
            sq_w = 0.25 if t == 0 else 1.0
            l_sq_sum = l_sq_sum + sq_w * masked_mean(aux["square"], state_mask)
            l_tac_sum = l_tac_sum + masked_mean(aux["tactical"], state_mask)
            l_rule_sum = l_rule_sum + masked_mean(aux["rule"], state_mask)
            l_legal_sum = l_legal_sum + masked_mean(aux["legal"], state_mask)
            sq_weight_sum = sq_weight_sum + sq_w * has_state
            aux_steps = aux_steps + has_state

        # Ước lượng importance cho trạng thái PV sâu được chọn: E[n · L(t_r)] = Σ_{t=2..min(pv_len,K)} L(t)
        if "pv_deep_pred" in out:
            d = out["pv_deep_pred"]
            t_r = out["brain_picks"][0].long() + 2
            n_pv = (pv_len.clamp(max=K) - 1).clamp(min=0).float()
            valid = (pv_len >= t_r) & (n_pv > 0)
            denom = (n_pv > 0).float().sum().clamp(min=1.0)
            p_r = torch.where(t_r % 2 == 0, p0, 1.0 - p0)
            v_tgt = hl_gauss_target(p_r, self.cfg.num_value_bins, self.cfg.hl_gauss_sigma)
            v_ce = -(v_tgt * F.log_softmax(d["value_logits"].float(), dim=-1)).sum(dim=-1)
            l_value_sum = l_value_sum + (n_pv * v_ce * valid.float()).sum() / denom
            a_mask = valid & (t_r < K) & (pv_len > t_r)
            a_tgt = batch["pv_actions"].long().gather(1, t_r.clamp(max=K - 1).unsqueeze(1)).squeeze(1)
            ce = F.cross_entropy(d["policy_logits"], a_tgt, reduction="none")
            l_policy_sum = l_policy_sum + (n_pv * ce * a_mask.float()).sum() / denom

        l_policy = l_policy_sum / pol_steps.clamp(min=1.0)
        l_value = l_value_sum / val_steps.clamp(min=1.0)
        l_square = l_sq_sum / sq_weight_sum.clamp(min=1.0)
        l_tactical = l_tac_sum / aux_steps.clamp(min=1.0)
        l_rule = l_rule_sum / aux_steps.clamp(min=1.0)
        l_legal = l_legal_sum / aux_steps.clamp(min=1.0)

        # ---- 2. Sampled EMA Latent Consistency (masked by pv_len >= ema_step_idx) ----
        if ema_z_target is not None and ema_step_idx is not None:
            ema_mask = (pv_len >= ema_step_idx)
            z_hat = F.normalize(latents[ema_step_idx].float(), dim=-1)
            z_tgt = F.normalize(ema_z_target.detach().float(), dim=-1)
            cos_err = (1.0 - (z_hat * z_tgt).sum(dim=-1)).mean(dim=-1)  # (B,)
            l_ema = masked_mean(cos_err, ema_mask)
        else:
            l_ema = torch.zeros((), device=device)

        # ---- 3. Full Multi-PV / Mined-Blunder Off-PV Refutation & Counterfactual Regret ----
        off_preds = out.get("off_pv_preds", [])
        l_off_pv = torch.zeros((), device=device)
        l_regret = torch.zeros((), device=device)

        if len(off_preds) > 0 and "off_square_targets" in batch:
            K_off = len(off_preds)
            off_len = batch["off_pv_len"].long()
            has_eval = batch["has_offpv_eval"].bool()
            p_off = cp_to_win_prob(batch["off_eval_cp"], batch["off_is_mate"])

            off_total_steps = torch.zeros((), device=device)
            for m in range(K_off):
                step_mask = (off_len >= (m + 1))
                has_step = _any(step_mask)

                pred_m = off_preds[m]
                aux_m = self._aux_losses_per_sample(
                    pred_m,
                    batch["off_square_targets"][:, m],
                    batch["off_tactical_maps"][:, m],
                    batch["off_castling_targets"][:, m],
                    batch["off_ep_targets"][:, m],
                    batch["off_check_targets"][:, m],
                    batch["off_term_targets"][:, m],
                    batch["off_legal_masks_packed"][:, m],
                )
                l_aux_m = (
                    1.2 * masked_mean(aux_m["square"], step_mask)
                    + 0.4 * tactical_scale * masked_mean(aux_m["tactical"], step_mask)
                    + 0.5 * masked_mean(aux_m["rule"], step_mask)
                    + 0.5 * masked_mean(aux_m["legal"], step_mask)
                )

                eval_mask = step_mask & has_eval
                strategic_m = "value_logits" in pred_m
                if strategic_m:
                    p_m = (1.0 - p_off) if (m % 2 == 0) else p_off
                    v_tgt_m = hl_gauss_target(p_m, self.cfg.num_value_bins, self.cfg.hl_gauss_sigma)
                    v_ce_m = -(v_tgt_m * F.log_softmax(pred_m["value_logits"].float(), dim=-1)).sum(dim=-1)
                    l_val_m = masked_mean(v_ce_m, eval_mask)
                else:
                    l_val_m = torch.zeros((), device=device)

                pol_mask = (off_len >= (m + 2)) & has_eval
                if (m + 1) < K_off and strategic_m:
                    p_ce_m = F.cross_entropy(
                        pred_m["policy_logits"],
                        batch["off_pv_actions"][:, m + 1].long(),
                        reduction="none",
                    )
                    l_pol_m = masked_mean(p_ce_m, pol_mask)
                else:
                    l_pol_m = torch.zeros((), device=device)

                l_off_pv = l_off_pv + (l_aux_m + 0.8 * l_val_m + 0.8 * l_pol_m) * has_step
                off_total_steps = off_total_steps + has_step

            # Ước lượng importance cho trạng thái Off-PV sâu được chọn (m = 1 + off_idx)
            if "off_deep_pred" in out:
                d = out["off_deep_pred"]
                m_r = out["brain_picks"][1].long() + 1
                n_off = (off_len.clamp(max=K_off) - 1).clamp(min=0).float()
                denom = (n_off > 0).float().sum().clamp(min=1.0)
                ev = (off_len >= m_r + 1) & has_eval & (n_off > 0)
                p_r = torch.where(m_r % 2 == 0, 1.0 - p_off, p_off)
                v_tgt = hl_gauss_target(p_r, self.cfg.num_value_bins, self.cfg.hl_gauss_sigma)
                v_ce = -(v_tgt * F.log_softmax(d["value_logits"].float(), dim=-1)).sum(dim=-1)
                val_est = (n_off * v_ce * ev.float()).sum() / denom
                a_mask = ev & (m_r + 1 < K_off) & (off_len >= m_r + 2)
                a_tgt = batch["off_pv_actions"].long().gather(1, (m_r + 1).clamp(max=K_off - 1).unsqueeze(1)).squeeze(1)
                ce = F.cross_entropy(d["policy_logits"], a_tgt, reduction="none")
                pol_est = (n_off * ce * a_mask.float()).sum() / denom
                l_off_pv = l_off_pv + 0.8 * (val_est + pol_est)

            l_off_pv = l_off_pv / off_total_steps.clamp(min=1.0)

            # Counterfactual Regret Loss Delta V = V(z_0) - (1 - V(z_off_1))  (has_eval rỗng -> masked_mean = 0)
            if True:
                v_hat_0 = self._expected_win_prob(preds[0]["value_logits"])
                v_hat_off_opp = self._expected_win_prob(off_preds[0]["value_logits"])
                regret_pred = v_hat_0 - (1.0 - v_hat_off_opp)
                regret_true = regret_target(batch, p0, p_off)

                is_trap = regret_true >= self.cfg.regret_trap_threshold
                sample_w = torch.where(
                    is_trap,
                    torch.full_like(regret_true, self.cfg.regret_trap_weight),
                    torch.ones_like(regret_true),
                )
                regret_err = F.smooth_l1_loss(regret_pred, regret_true, reduction="none", beta=0.05)
                l_regret = masked_mean(regret_err * sample_w, has_eval)

        # ---- 4. VoC Volatility Loss (predicting cliff risk |V_PV1 - V_PV2| at root Z_0) ----
        l_voc = torch.zeros((), device=device)
        if "voc_vol_logit" in preds[0] and "cliff_delta_v" in batch:
            vol_mask = batch["has_offpv_eval"].bool()
            if "cliff_mask" in batch:
                vol_mask = vol_mask & batch["cliff_mask"].bool()
            if True:  # vol_mask rỗng -> masked_mean = 0, không cần đồng bộ GPU
                u_target = batch["cliff_delta_v"].float().clamp(0.0, 1.0)
                u_pred = torch.sigmoid(preds[0]["voc_vol_logit"].float())
                l_voc = masked_mean(F.smooth_l1_loss(u_pred, u_target, reduction="none", beta=0.05), vol_mask)

        total = (
            self.cfg.w_policy * l_policy
            + self.cfg.w_value * l_value
            + self.cfg.w_square * l_square
            + (self.cfg.w_tactical * tactical_scale) * l_tactical
            + self.cfg.w_rule * l_rule
            + self.cfg.w_legal * l_legal
            + self.cfg.w_ema_latent * l_ema
            + self.cfg.w_off_pv * l_off_pv
            + self.cfg.w_regret * l_regret
            + self.cfg.w_volatility * l_voc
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
            "regret": l_regret.detach(),
            "voc": l_voc.detach(),
        }
