"""
G3 — loss trên bàn cờ THẬT, đúng đường tính mà search dùng: Encoder -> Brain (R vòng) -> policy / value / WDL.

Phase 1 chỉ cho Encoder thấy thế gốc; các thế sâu hơn đi qua Dynamics, còn search (puct) thì mã hóa lại bàn cờ thật ở mọi
lá. Ở đây mỗi mẫu cho thêm 2 thế thật: một thế trên PV1 và một thế trên biến phản đòn (sau nước kém) — loại thế mà lá của
search hay gặp. Nhãn: value theo điểm Stockfish của biến (đảo theo lượt), policy theo nước kế tiếp của biến.
Giám sát sâu: mọi vòng Brain học cùng nhãn, vòng sau trọng số lớn hơn.
"""
from __future__ import annotations
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .config import WorldModelConfig
from .features import build_features, wdl_target
from .losses import cp_to_win_prob, hl_gauss_target

ROUND_W = {1: (1.0,), 2: (0.7, 1.0), 3: (0.7, 0.85, 1.0)}
W_DEEP = 0.5   # trọng số thế trên biến so với thế gốc (nhãn value của chúng suy từ điểm của cả biến)
W_WDL = 0.25


def play_positions(batch: Dict[str, torch.Tensor], cfg: WorldModelConfig, g=None) -> Dict[str, torch.Tensor]:
    """Ghép [gốc, 1 thế PV, 1 thế Off-PV] của mỗi mẫu thành batch 3B thế thật kèm nhãn và mặt nạ."""
    B, K, Ko = batch["pv_actions"].shape[0], cfg.rollout_k, cfg.offpv_k
    dev = batch["pv_actions"].device
    ar = torch.arange(B, device=dev)
    pv_len, off_len = batch["pv_len"].long(), batch["off_pv_len"].long()
    u = torch.rand(3, B, device=dev, generator=g)
    t = (1 + (u[0] * pv_len.clamp(1, K)).long()).clamp(1, K)                     # 1..min(pv_len, K)
    m_any = (u[1] * off_len.clamp(1, Ko)).long().clamp(0, Ko - 1)                # thế sau m+1 nước của biến phản đòn
    m = torch.where(u[2] < 0.5, torch.zeros_like(m_any), m_any)                  # một nửa: ngay sau nước kém
    has_off = batch["has_offpv_eval"].bool() & (off_len > m)

    def col(name, idx):
        return batch[name][ar, idx]

    z = torch.zeros(B, dtype=torch.long, device=dev)
    board = torch.cat([batch["square_targets"][:, 0], col("square_targets", t), col("off_square_targets", m)])
    sq, rule = build_features(
        board,
        torch.cat([batch["castling_targets"][:, 0], col("castling_targets", t), col("off_castling_targets", m)]),
        torch.cat([batch["ep_targets"][:, 0], col("ep_targets", t), col("off_ep_targets", m)]),
        torch.cat([batch["check_targets"][:, 0], col("check_targets", t), col("off_check_targets", m)]),
    )
    cp0, cpo = batch["eval_cp"].float(), batch["off_eval_cp"].float()
    # Điểm của bên đi tại từng thế. eval_cp / off_eval_cp: góc nhìn bên đi ở GỐC
    s_pv = torch.where(t % 2 == 0, 1.0, -1.0)
    s_off = torch.where(m % 2 == 0, -1.0, 1.0)
    cp = torch.cat([cp0, s_pv * cp0, s_off * cpo])
    mate = torch.cat([batch["is_mate"], batch["is_mate"], batch["off_is_mate"]]).bool()
    p0, po = cp_to_win_prob(cp0, batch["is_mate"]), cp_to_win_prob(cpo, batch["off_is_mate"])
    p = torch.cat([p0, torch.where(t % 2 == 0, p0, 1.0 - p0), torch.where(m % 2 == 0, 1.0 - po, po)])
    live = torch.cat([z == 0, (pv_len >= t) & (col("term_targets", t) == 0), has_off & (col("off_term_targets", m) == 0)])
    act = torch.cat([z, batch["pv_actions"][ar, t.clamp(max=K - 1)], batch["off_pv_actions"][ar, (m + 1).clamp(max=Ko - 1)]])
    has_act = torch.cat([z == 1, (t < K) & (pv_len > t), (m + 1 < Ko) & (off_len > m + 1) & has_off]) & live
    w = torch.cat([torch.ones(B, device=dev), torch.full((2 * B,), W_DEEP, device=dev)])
    return {"sq": sq, "rule": rule, "p": p, "wdl": wdl_target(cp, mate, board), "live": live, "act": act.long(),
            "has_act": has_act, "w": w}


def soft_q(batch: Dict[str, torch.Tensor], tau: float) -> torch.Tensor:
    mask = batch["soft_q_mask"].bool()
    q = F.softmax((batch["soft_q_win_probs"].float() / max(tau, 1e-3)).masked_fill(~mask, -1e9), -1) * mask
    return q / q.sum(-1, keepdim=True).clamp(min=1e-8)


def play_loss(out: Dict[str, torch.Tensor], pos: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
              cfg: WorldModelConfig, w_wdl: float = W_WDL) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """out: forward_play (R, 3B, ...). Trả (loss, số đo để log)."""
    R = out["policy_logits"].shape[0]
    B = batch["pv_actions"].shape[0]
    q = soft_q(batch, cfg.soft_q_temperature)
    v_tgt = hl_gauss_target(pos["p"], cfg.num_value_bins, cfg.hl_gauss_sigma)
    wl = pos["w"] * pos["live"]
    wa = pos["w"] * pos["has_act"]
    rw = ROUND_W[R]
    total, log = 0.0, {}
    for r in range(R):
        logp = F.log_softmax(out["policy_logits"][r].float(), -1)
        pol_root = -(q * logp[:B].gather(1, batch["soft_q_actions"].long())).sum(-1)
        pol_deep = -logp[B:].gather(1, pos["act"][B:, None]).squeeze(1) * wa[B:]
        pol = (pol_root.sum() + pol_deep.sum()) / (B + wa[B:].sum())
        ce_v = -(v_tgt * F.log_softmax(out["value_logits"][r].float(), -1)).sum(-1)
        val = (ce_v * wl).sum() / wl.sum()
        ce_w = -(pos["wdl"] * F.log_softmax(out["wdl_logits"][r].float(), -1)).sum(-1)
        wdl = (ce_w * wl).sum() / wl.sum()
        total = total + rw[r] / sum(rw) * (pol + val + w_wdl * wdl)
        log.update({f"pol{r + 1}": pol_root.mean().detach(), f"val{r + 1}": val.detach(), f"wdl{r + 1}": wdl.detach()})
    return total, log
