"""Loss suite & training signals for Chess Mind V5 (Parts 2 & 3)."""
from __future__ import annotations
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .t80 import TOP

from .action_space import ACTION_DST, ACTION_MIRROR, ACTION_SRC
from .chess_ops import extract_attack_bitmasks, step_batch_positions
from .features import build_features, hl_gauss_target


def prune_leela_policy(
    pi: torch.Tensor,
    p_min: float = 0.015,
    tau_pi: float = 0.90,
    keep_top_k: int = 3,
) -> torch.Tensor:
    """
    [AM] Soft-prune exploration noise in Leela visit distributions while strictly preserving
    at least Top-K moves [AK] (assuming `pi` is sorted descending as in REC["probs"], or general).
    """
    if p_min <= 0.0 and tau_pi == 1.0:
        return pi
    # Sort descending so Top-K preservation holds even for unsorted inputs
    vals, idx = torch.sort(pi, dim=-1, descending=True)
    ranks = torch.arange(pi.shape[-1], device=pi.device).unsqueeze(0)
    keep = (ranks < keep_top_k) | (vals >= p_min)
    pruned_vals = torch.where(keep, vals, torch.zeros_like(vals))
    if tau_pi != 1.0:
        pruned_vals = pruned_vals.clamp(min=0.0).pow(1.0 / tau_pi)
    pruned_vals = pruned_vals / pruned_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    out = torch.zeros_like(pi)
    out.scatter_(dim=-1, index=idx, src=pruned_vals)
    return out


def future_board_loss(
    out: Dict[str, torch.Tensor],
    fut_board: torch.Tensor,
    fmask: torch.Tensor,
) -> torch.Tensor:
    """
    [E] Multi-horizon future board loss at t + {8, 16, 32}:
      1. 13-class square CE with decaying weights [1.0, 0.40, 0.15]
      2. 4-channel King & Pawn stability BCE with weights [0.8, 1.0, 1.0]
      3. 12-piece survival SmoothL1 with weights [0.5, 1.0, 1.0]
    Returns 0 cleanly when fmask has no valid future steps.
    """
    dev = fut_board.device
    m = fmask.float()  # (B, 3)
    if m.sum() == 0:
        return out["fut_sq_logits"].sum() * 0.0

    # 1. Square 13-class CE
    sq_logits = out["fut_sq_logits"].float()  # (B, 3, 64, 13)
    ce_sq = F.cross_entropy(
        sq_logits.permute(0, 3, 1, 2),
        fut_board.long(),
        reduction="none",
    ).mean(dim=-1)  # (B, 3)
    w_sq = torch.tensor([1.0, 0.40, 0.15], device=dev).unsqueeze(0) * m
    l_sq = (ce_sq * w_sq).sum() / w_sq.sum().clamp(min=1e-6)

    # 2. King & Pawn (4 channels: own P=1, opp P=7, own K=6, opp K=12)
    fb = fut_board.long()
    kp_tgt = torch.stack([fb == 1, fb == 7, fb == 6, fb == 12], dim=-1).float()  # (B, 3, 64, 4)
    bce_kp = F.binary_cross_entropy_with_logits(
        out["fut_kp_logits"].float(), kp_tgt, reduction="none"
    ).mean(dim=(-1, -2))  # (B, 3)
    w_kp = torch.tensor([0.8, 1.0, 1.0], device=dev).unsqueeze(0) * m
    l_kp = (bce_kp * w_kp).sum() / w_kp.sum().clamp(min=1e-6)

    # 3. Piece survival (12 piece types normalized by starting count)
    max_counts = torch.tensor([8, 2, 2, 2, 1, 1, 8, 2, 2, 2, 1, 1], dtype=torch.float32, device=dev)
    oh = F.one_hot(fb, 13)[..., 1:].float()  # (B, 3, 64, 12)
    surv_tgt = oh.sum(dim=2) / max_counts.view(1, 1, 12)
    sl1 = F.smooth_l1_loss(out["fut_surv_preds"].float(), surv_tgt, reduction="none").mean(dim=-1)  # (B, 3)
    w_surv = torch.tensor([0.5, 1.0, 1.0], device=dev).unsqueeze(0) * m
    l_surv = (sl1 * w_surv).sum() / w_surv.sum().clamp(min=1e-6)

    return l_sq + 0.5 * l_kp + 0.5 * l_surv


def multimove_loss(
    mm_logits: torch.Tensor,
    nxt: torch.Tensor,
    weights: Tuple[float, float, float] = (0.50, 0.30, 0.15),
) -> torch.Tensor:
    """[Q] Multi-move loss for nxt[:, 1..3] masked by valid >= 0."""
    total = mm_logits.sum() * 0.0
    w_sum = 0.0
    for k in range(3):
        tgt = nxt[:, k + 1].long()
        valid = tgt >= 0
        if valid.any():
            ce = F.cross_entropy(mm_logits[:, k, :].float(), tgt.clamp(min=0), reduction="none")
            l_k = (ce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
            total = total + weights[k] * l_k
            w_sum += weights[k]
    return total / w_sum if w_sum > 0 else total


def concepts_loss(
    out: Dict[str, torch.Tensor],
    concepts_global: torch.Tensor,
    concepts_spatial: torch.Tensor,
) -> torch.Tensor:
    """[Z] Chess Concepts auxiliary loss (16 global SmoothL1 + 64x6 spatial BCE)."""
    l_g = F.smooth_l1_loss(out["concepts_global"].float(), concepts_global.float())
    l_s = F.binary_cross_entropy_with_logits(out["concepts_spatial"].float(), concepts_spatial.float())
    return l_g + l_s


def prophylaxis_loss(
    threat_src_logits: torch.Tensor,
    threat_dst_logits: torch.Tensor,
    target_pi_opp: torch.Tensor,
    check_mask: torch.Tensor,
) -> torch.Tensor:
    """
    [F] Prophylaxis threat map loss on positions where check == 0.
    Target marginal distributions over 64 src and 64 dst squares are aggregated from `target_pi_opp (B, 1858)`.
    """
    valid = (check_mask == 0).float()
    if valid.sum() == 0:
        return threat_src_logits.sum() * 0.0

    # target_pi_opp is in opponent's canonical STM frame (rank-flipped relative to own STM frame),
    # whereas threat_src_logits / threat_dst_logits are indexed in own STM frame -> flip ranks (^ 56).
    dev = threat_src_logits.device
    src_idx = torch.as_tensor(ACTION_SRC ^ 56, dtype=torch.long, device=dev)
    dst_idx = torch.as_tensor(ACTION_DST ^ 56, dtype=torch.long, device=dev)

    p_src = torch.zeros((target_pi_opp.shape[0], 64), dtype=torch.float32, device=dev)
    p_dst = torch.zeros((target_pi_opp.shape[0], 64), dtype=torch.float32, device=dev)
    p_src.scatter_add_(1, src_idx.unsqueeze(0).expand_as(target_pi_opp), target_pi_opp.float())
    p_dst.scatter_add_(1, dst_idx.unsqueeze(0).expand_as(target_pi_opp), target_pi_opp.float())
    p_src = p_src / p_src.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    p_dst = p_dst / p_dst.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    ce_src = -(p_src * F.log_softmax(threat_src_logits.float(), dim=-1)).sum(dim=-1)
    ce_dst = -(p_dst * F.log_softmax(threat_dst_logits.float(), dim=-1)).sum(dim=-1)
    return ((ce_src + ce_dst) * valid).sum() / valid.sum().clamp(min=1.0)


def sibling_ranking_loss(
    q_wdl: torch.Tensor,
    target_winp: torch.Tensor,
    eval_mask: torch.Tensor,
    delta_min: float = 0.02,
    beta: float = 6.0,
) -> torch.Tensor:
    """
    [AL] Pairwise margin-weighted logistic ranking loss over evaluated sibling moves:
      q_hat(s, m) = P_win(m) + 0.5 * P_draw(m).
    """
    probs = F.softmax(q_wdl.float(), dim=-1)
    q_hat = probs[..., 0] + 0.5 * probs[..., 1]  # (B, K)

    diff_t = target_winp.unsqueeze(-1) - target_winp.unsqueeze(-2)  # (B, K, K)
    diff_q = q_hat.unsqueeze(-1) - q_hat.unsqueeze(-2)
    pair_valid = eval_mask.unsqueeze(-1) & eval_mask.unsqueeze(-2) & (diff_t > delta_min)
    if not pair_valid.any():
        return q_wdl.sum() * 0.0

    w = (diff_t * pair_valid.float()).clamp(min=0.0)
    loss_ij = F.softplus(-beta * diff_q)
    return (w * loss_ij).sum() / w.sum().clamp(min=1e-6)


def blunder_tail_loss(
    move_logits: torch.Tensor,
    move_mask: torch.Tensor,
    eval_idx_mask: torch.Tensor,
    target_winp: torch.Tensor,
    lambda_tail: float = 10.0,
) -> torch.Tensor:
    """
    [AJ] Expected Tail Regret Penalty on legal moves:
      L_AJ = sum_m p_theta(m) * (r_m + lambda_tail * max(0, r_m - 0.05)^2).
    Legal moves WITHOUT an evaluation get the regret of the worst evaluated move (a lower bound, same
    convention as eval_v5.py). Giving them 0 would make the loss push probability onto unevaluated
    (usually worse) moves: minimising sum p * penalty just moves mass to where penalty is missing.
    """
    legal_logits = move_logits.float().masked_fill(~move_mask, -1e9)
    p_theta = F.softmax(legal_logits, dim=-1) * move_mask.float()

    ev = eval_idx_mask & move_mask
    # Best evaluated win_prob per sample
    v_masked = target_winp.float().masked_fill(~ev, -1e9)
    v_star = v_masked.max(dim=-1, keepdim=True).values.clamp(min=0.0)
    r_eval = (v_star - target_winp.float()).clamp(min=0.0) * ev.float()
    r_floor = r_eval.masked_fill(~ev, 0.0).max(dim=-1, keepdim=True).values      # worst evaluated regret
    regret = torch.where(ev, r_eval, r_floor.expand_as(r_eval) * move_mask.float())
    penalty = regret + lambda_tail * (regret - 0.05).clamp(min=0.0).pow(2)
    has_eval = ev.any(dim=-1).float()
    per_sample = (p_theta * penalty).sum(dim=-1) * has_eval
    return per_sample.sum() / has_eval.sum().clamp(min=1.0)


def bellman_schedule_weight(step: int, total_steps: int, w_max: float = 0.40) -> float:
    """[C] Warmup schedule: 0 for first 15%, linear ramp 15%->25%, constant w_max after."""
    if total_steps <= 0:
        return w_max
    frac = step / float(total_steps)
    if frac < 0.15:
        return 0.0
    if frac < 0.25:
        return w_max * (frac - 0.15) / 0.10
    return w_max


@torch.no_grad()
def compute_bellman_topk_targets(
    ema_model: nn.Module,
    batch: Dict[str, torch.Tensor],
    sub_indices: torch.Tensor,
    topk_pos: torch.Tensor,
    use_history: bool = True,
    use_attack_bias: bool = True,
    cast=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    [C] Expand Top-K candidate moves for `sub_indices` via Rust `step_batch_positions`,
    evaluate live children with `ema_model(..., value_only=True)`, apply exact terminal
    override (checkmate -> [1,0,0], draw -> [0,1,0]), and flip perspective back to root.
    Returns (q_target (B_sub, K, 3), valid_mask (B_sub, K)).
    """
    dev = batch["board"].device
    B_sub, K = topk_pos.shape
    aids_sub = batch["move_aid"][sub_indices].gather(1, topk_pos)  # (B_sub, K)
    mask_sub = batch["move_mask"][sub_indices].gather(1, topk_pos)  # (B_sub, K)

    rep_idx = sub_indices.unsqueeze(1).expand(B_sub, K).reshape(-1)
    flat_aids = aids_sub.reshape(-1)

    child = step_batch_positions(
        batch["board"][rep_idx],
        batch["flags"][rep_idx],
        batch["ep"][rep_idx],
        batch["hist_boards"][rep_idx],
        batch["rep_byte"][rep_idx],
        batch["nhist"][rep_idx],
        flat_aids,
        device=dev,
    )

    term = child["term_flag"]  # 0=live, 1=checkmate(parent won), 2=draw, 255=invalid
    live = (term == 0) & mask_sub.reshape(-1)
    q_tgt = torch.zeros((B_sub * K, 3), dtype=torch.float32, device=dev)

    if live.any():
        live_idx = torch.nonzero(live, as_tuple=False).squeeze(-1)
        b_live = child["board"][live_idx]
        f_live = child["flags"][live_idx]
        e_live = child["ep"][live_idx]
        cast_live = torch.stack([(f_live >> i) & 1 for i in range(4)], dim=-1)
        chk_live = (f_live >> 4) & 1
        rep_live = torch.stack([((child["rep"][live_idx] >> i) & 1).float() for i in range(8)], dim=-1)

        sq_cur, sq_hist, rule = build_features(
            b_live,
            cast_live,
            e_live,
            chk_live,
            hist_boards=child["hist"][live_idx] if use_history else None,
            rep_bits=rep_live if use_history else None,
            nhist=child["nhist"][live_idx] if use_history else None,
            training=False,
        )
        atk_live = extract_attack_bitmasks(b_live, f_live, e_live, device=dev) if use_attack_bias else None
        if cast is not None:
            with cast():
                out_ema = ema_model(
                    sq_cur=sq_cur,
                    rule_feats=rule,
                    sq_hist=sq_hist if use_history else None,
                    atk_bits=atk_live,
                    value_only=True,
                )
        else:
            out_ema = ema_model(
                sq_cur=sq_cur,
                rule_feats=rule,
                sq_hist=sq_hist if use_history else None,
                atk_bits=atk_live,
                value_only=True,
            )
        wdl_child = F.softmax(out_ema["wdl_logits"].float(), dim=-1)
        # Flip child [W, D, L] -> parent [L, D, W]
        q_tgt[live_idx] = wdl_child[:, [2, 1, 0]]

    # Terminal exact overrides
    is_mate = (term == 1) & mask_sub.reshape(-1)
    is_draw = (term == 2) & mask_sub.reshape(-1)
    if is_mate.any():
        q_tgt[is_mate] = torch.tensor([1.0, 0.0, 0.0], device=dev)
    if is_draw.any():
        q_tgt[is_draw] = torch.tensor([0.0, 1.0, 0.0], device=dev)

    valid_out = mask_sub & (term.view(B_sub, K) != 255)
    return q_tgt.view(B_sub, K, 3), valid_out


def surprise_weights(
    policy_loss_per_sample: torch.Tensor,
    wdl_loss_per_sample: torch.Tensor,
    step: int,
    total_steps: int,
    w_min: float = 0.5,
    w_max: float = 2.5,
) -> torch.Tensor:
    """
    [X] Online Clipped Policy Surprise Weighting: 0ms/0-RAM priority sampling within batch.
    Returns detached weights with mean == 1.0.
    """
    B = policy_loss_per_sample.shape[0]
    if total_steps > 0 and step < int(0.05 * total_steps):
        return torch.ones(B, dtype=torch.float32, device=policy_loss_per_sample.device)

    with torch.no_grad():
        s = policy_loss_per_sample.detach().float() + 0.5 * wdl_loss_per_sample.detach().float()
        raw = (0.5 + 0.5 * (s / (s.mean() + 1e-6))).clamp(min=w_min, max=w_max)
        return raw / raw.mean().clamp(min=1e-6)


def mirror_cons_schedule_weight(step: int, total_steps: int, w_max: float = 0.08) -> float:
    """[B] Warmup schedule for Mirror Consistency: 0 for first 5%, linear ramp 5%->10%, w_max after."""
    if total_steps <= 0:
        return w_max
    frac = step / float(total_steps)
    if frac < 0.05:
        return 0.0
    if frac < 0.10:
        return w_max * (frac - 0.05) / 0.05
    return w_max


def mirror_consistency_loss(
    logits_orig: torch.Tensor,
    wdl_orig: torch.Tensor,
    logits_flip: torch.Tensor,
    wdl_flip: torch.Tensor,
    max_kl: float = 5.0,
) -> torch.Tensor:
    """[B] Step 2: Symmetric stop-grad KL (clipped per-sample for outlier stability) between orig and flipped."""
    dev = logits_orig.device
    act_m = torch.as_tensor(ACTION_MIRROR, dtype=torch.long, device=dev)

    p_orig = F.softmax(logits_orig.float(), dim=-1).clamp(min=1e-8)
    log_p_orig = F.log_softmax(logits_orig.float(), dim=-1)
    # Un-mirror logits_flip back to original coordinates
    logits_unflip = logits_flip.float()[:, act_m]
    p_unflip = F.softmax(logits_unflip, dim=-1).clamp(min=1e-8)
    log_p_unflip = F.log_softmax(logits_unflip, dim=-1)

    kl_p = 0.5 * (
        (p_orig.detach() * (p_orig.detach().log() - log_p_unflip)).sum(dim=-1)
        + (p_unflip.detach() * (p_unflip.detach().log() - log_p_orig)).sum(dim=-1)
    ).clamp(min=0.0, max=max_kl)

    w_orig = F.softmax(wdl_orig.float(), dim=-1).clamp(min=1e-8)
    log_w_orig = F.log_softmax(wdl_orig.float(), dim=-1)
    w_flip = F.softmax(wdl_flip.float(), dim=-1).clamp(min=1e-8)
    log_w_flip = F.log_softmax(wdl_flip.float(), dim=-1)

    kl_w = 0.5 * (
        (w_orig.detach() * (w_orig.detach().log() - log_w_flip)).sum(dim=-1)
        + (w_flip.detach() * (w_flip.detach().log() - log_w_orig)).sum(dim=-1)
    ).clamp(min=0.0, max=max_kl)
    return (kl_p + kl_w).mean()


def minimal_pairs_delta_loss(
    wdl_logits_1: torch.Tensor,
    wdl_logits_2: torch.Tensor,
    target_v1: torch.Tensor,
    target_v2: torch.Tensor,
    val_logits_1: Optional[torch.Tensor] = None,
    val_logits_2: Optional[torch.Tensor] = None,
    bin_centers: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[J] Causal Delta Loss on minimal counterfactual pairs (s1, s2)."""
    w1 = F.softmax(wdl_logits_1.float(), dim=-1)
    w2 = F.softmax(wdl_logits_2.float(), dim=-1)
    v1_hat = w1[:, 0] + 0.5 * w1[:, 1]
    v2_hat = w2[:, 0] + 0.5 * w2[:, 1]
    loss = F.smooth_l1_loss(v1_hat - v2_hat, target_v1.float() - target_v2.float())
    if val_logits_1 is not None and val_logits_2 is not None and bin_centers is not None:
        p1 = (F.softmax(val_logits_1.float(), dim=-1) * bin_centers).sum(dim=-1)
        p2 = (F.softmax(val_logits_2.float(), dim=-1) * bin_centers).sum(dim=-1)
        loss = loss + F.smooth_l1_loss(p1 - p2, target_v1.float() - target_v2.float())
    return loss


class V5LossSuite(nn.Module):
    """Unified multi-task loss suite enforcing the V5 gradient budget (<=28% aux)."""
    def __init__(
        self,
        p_min_am: float = 0.015,
        tau_pi_am: float = 0.90,
        w_wdl: float = 1.0,
        w_val: float = 1.0,
        w_q_r: float = 0.5,
        w_c_max: float = 0.40,
        w_al: float = 0.10,
        w_aj: float = 0.50,
        w_e: float = 0.15,
        w_q_nxt: float = 0.20,
        w_z: float = 0.10,
        w_f: float = 0.15,
        w_mlh: float = 0.10,
        w_soft: float = 8.0,       # T=4, trọng số 8: đúng số của Leela (arXiv 2409.12272, phụ lục B) và KataGo
        tau_soft: float = 4.0,
        w_intent: float = 0.15,
        use_surprise: bool = True,
    ):
        super().__init__()
        self.p_min_am = p_min_am
        self.tau_pi_am = tau_pi_am
        self.w_wdl = w_wdl
        self.w_val = w_val
        self.w_q_r = w_q_r
        self.w_c_max = w_c_max
        self.w_al = w_al
        self.w_aj = w_aj
        self.w_e = w_e
        self.w_q_nxt = w_q_nxt
        self.w_z = w_z
        self.w_f = w_f
        self.w_mlh = w_mlh
        self.w_soft = w_soft
        self.w_intent = w_intent
        self.tau_soft = tau_soft
        self.use_surprise = use_surprise

    def compute_leela_loss(
        self,
        out: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        step: int,
        total_steps: int,
        ema_model: Optional[nn.Module] = None,
        use_history: bool = True,
        use_attack_bias: bool = True,
        bellman_sub_frac: float = 0.125,
        bellman_k: int = 3,
        opp_pi_targets: Optional[torch.Tensor] = None,
        opp_sub_idx: Optional[torch.Tensor] = None,
        cast=None,
        subtle_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = batch["board"].shape[0]
        dev = batch["board"].device

        # 1. Policy CE with [AM] soft pruning
        pi_clean = prune_leela_policy(batch["pi"], p_min=self.p_min_am, tau_pi=self.tau_pi_am)
        logp_all = F.log_softmax(out["policy_logits"].float(), dim=-1)
        safe_aids = batch["aids"].clamp(min=0)
        valid_a = (batch["aids"] >= 0).float()
        gathered_logp = logp_all.gather(1, safe_aids) * valid_a
        pol_per_sample = -(pi_clean * gathered_logp).sum(dim=-1)

        # 2. WDL CE
        logw = F.log_softmax(out["wdl_logits"].float(), dim=-1)
        wdl_per_sample = -(batch["wdl"].float() * logw).sum(dim=-1)

        # 3. HL-Gauss Value CE
        val_per_sample = None
        if "value_logits" in out and "win_prob" in batch:
            n_bins = out["value_logits"].shape[-1]
            val_tgt = hl_gauss_target(batch["win_prob"], n_bins)
            val_per_sample = -(val_tgt * F.log_softmax(out["value_logits"].float(), dim=-1)).sum(dim=-1)

        # [X] Online Clipped Policy Surprise Weighting using exact KL = CE - H(target)
        # so high-entropy positions already learned accurately receive low weight instead of false high weight
        if self.use_surprise:
            with torch.no_grad():
                h_pi = -(pi_clean * pi_clean.clamp(min=1e-8).log() * valid_a).sum(dim=-1)
                w_tgt = batch["wdl"].float()
                h_wdl = -(w_tgt * w_tgt.clamp(min=1e-8).log()).sum(dim=-1)
                kl_pol = (pol_per_sample.detach().float() - h_pi).clamp(min=0.0)
                kl_wdl = (wdl_per_sample.detach().float() - h_wdl).clamp(min=0.0)
            w_surp = surprise_weights(kl_pol, kl_wdl, step, total_steps)
        else:
            w_surp = torch.ones(B, dtype=torch.float32, device=dev)

        l_pol = (pol_per_sample * w_surp).mean()
        if subtle_mask is not None and subtle_mask.any():
            # Avoid Trap 2 (Value distribution shift): subtle-mined rows teach Policy only, not WDL/Value
            keep_v = (~subtle_mask).float()
            val_w = keep_v * w_surp
            denom = val_w.sum()
            if float(denom.detach()) > 0.0:
                l_wdl = (wdl_per_sample * val_w).sum() / denom
            else:
                l_wdl = wdl_per_sample.sum() * 0.0
        else:
            val_w = w_surp
            denom = None
            l_wdl = (wdl_per_sample * w_surp).mean()

        loss = l_pol + self.w_wdl * l_wdl
        if denom is not None:
            kv_sum = float(keep_v.sum().detach())
            wdl_log = float((wdl_per_sample * keep_v).sum().detach()) / kv_sum if kv_sum > 0.0 else 0.0
        else:
            kv_sum = float(B)
            wdl_log = float(wdl_per_sample.mean().detach())
        logs: Dict[str, float] = {
            "pol": float(pol_per_sample.mean().detach()),
            "wdl": wdl_log,
        }
        if val_per_sample is not None:
            if denom is not None:
                l_val = (val_per_sample * val_w).sum() / denom if float(denom.detach()) > 0.0 else val_per_sample.sum() * 0.0
                val_log = float((val_per_sample * keep_v).sum().detach()) / kv_sum if kv_sum > 0.0 else 0.0
            else:
                l_val = (val_per_sample * w_surp).mean()
                val_log = float(val_per_sample.mean().detach())
            loss = loss + self.w_val * l_val
            logs["val"] = val_log

        # Top-1 agreement metric
        pred_top1 = out["policy_logits"].argmax(dim=-1)
        tgt_top1 = batch["aids"][:, 0]
        logs["top1"] = float((pred_top1 == tgt_top1).float().mean().detach())

        # Policy mềm: KL với pi^(1/tau) CHƯA cắt tỉa (policy chính bỏ nước < 1.5% và làm nhọn, mất chênh lệch nhỏ giữa các nước)
        if "soft_policy_logits" in out:
            t = batch["pi"].float().clamp(min=0.0) * valid_a
            t = torch.where(t > 0, t.clamp(min=1e-12).pow(1.0 / self.tau_soft), torch.zeros_like(t))
            t = t / t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            lp = F.log_softmax(out["soft_policy_logits"].float(), dim=-1).gather(1, safe_aids)
            # Nhãn chỉ lưu TOP nước. Thế kín cả TOP ô thì có nước bị cắt mất: chỉ so giữa các nước có nhãn, đừng dạy nước bị cắt = 0
            full = (valid_a * (batch["pi"] > 0)).sum(dim=-1, keepdim=True) >= TOP
            lp = torch.where(full, lp - torch.logsumexp(lp.masked_fill(valid_a == 0, -1e9), dim=-1, keepdim=True), lp)
            l_soft = (t * (t.clamp(min=1e-12).log() - lp)).sum(dim=-1).mean()
            # Train tiếp từ model cũ: head này mới, lỗi ban đầu lớn => tăng dần trong 5% đầu để không kéo lệch thân mạng
            loss = loss + self.w_soft * min(1.0, max(0.02, step / max(1.0, 0.05 * total_steps))) * l_soft
            logs["soft"] = float(l_soft.detach())

        # Optimistic policy (KataGo): cùng nhãn với policy chính, trọng số sigmoid(3 (z - 1.5)), z = (điểm ngắn hạn - dự đoán) / độ lệch dự đoán
        if "opt_policy_logits" in out and "st_q" in out and "has_st" in batch:
            has = batch["has_st"].float()
            n_st = has.sum().clamp(min=1.0)
            err = torch.where(batch["has_st"], batch["q_st"].float() - out["st_q"], torch.zeros_like(out["st_q"]))
            lv = out["st_logvar"]
            l_st = (err.square() * has).sum() / n_st
            l_var = 0.5 * ((lv + err.detach().square() * torch.exp(-lv)) * has).sum() / n_st
            with torch.no_grad():
                w_opt = torch.sigmoid(3.0 * (err * torch.exp(-0.5 * lv) - 1.5)) * has
            ce = -(pi_clean * F.log_softmax(out["opt_policy_logits"].float(), dim=-1).gather(1, safe_aids) * valid_a).sum(dim=-1)
            l_opt = (w_opt * ce).sum() / n_st
            loss = loss + l_opt + l_st + 0.1 * l_var
            logs["opt"] = float((w_opt * ce.detach()).sum() / w_opt.sum().clamp(min=1e-6))
            logs["opt_nen"] = float((w_opt * pol_per_sample.detach()).sum() / w_opt.sum().clamp(min=1e-6))     # policy chính trên CÙNG các thế
            logs["opt_w"] = float(w_opt.sum() / n_st)
            logs["st"] = float(l_st.detach())
            logs["st_co"] = float(has.mean())

        # Moves-left: Huber trên log1p(số nửa nước còn lại)
        if "moves_left" in out and "plies_left" in batch:
            pl = batch["plies_left"].float()
            ok = (torch.isfinite(pl) & (pl >= 0)).float()
            tgt = torch.log1p(torch.nan_to_num(pl, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 400.0))
            l_mlh = (F.smooth_l1_loss(out["moves_left"].float(), tgt, beta=0.5, reduction="none") * ok).sum() / ok.sum().clamp(min=1.0)
            loss = loss + self.w_mlh * l_mlh
            logs["mlh"] = float(l_mlh.detach())

        # [E] Future Board
        if "fut_sq_logits" in out and "fut_board" in batch:
            l_e = future_board_loss(out, batch["fut_board"], batch["fmask"])
            loss = loss + self.w_e * l_e
            logs["e"] = float(l_e.detach())

        # [Q] Multi-Move
        if "multimove_logits" in out and "nxt" in batch:
            l_q_nxt = multimove_loss(out["multimove_logits"], batch["nxt"])
            loss = loss + self.w_q_nxt * l_q_nxt
            logs["q_nxt"] = float(l_q_nxt.detach())

        # Đồ thị ý định: nháp giữa thân học đúng nước đi thật (mình: nhãn policy; địch: nước đáp kế tiếp)
        if "intent_me" in out:
            l_i = -(pi_clean * F.log_softmax(out["intent_me"].float(), dim=-1).gather(1, safe_aids) * valid_a).sum(dim=-1).mean()
            if "nxt" in batch:
                t1 = batch["nxt"][:, 1].long()
                ok = (t1 >= 0).float()
                ce = F.cross_entropy(out["intent_opp"].float(), t1.clamp(min=0), reduction="none")
                l_i = l_i + 0.5 * (ce * ok).sum() / ok.sum().clamp(min=1.0)
            loss = loss + self.w_intent * min(1.0, max(0.02, step / max(1.0, 0.1 * total_steps))) * l_i
            logs["intent"] = float(l_i.detach())

        # [Z] Chess Concepts
        if "concepts_global" in out and "concepts_global" in batch:
            l_z = concepts_loss(out, batch["concepts_global"], batch["concepts_spatial"])
            loss = loss + self.w_z * l_z
            logs["z"] = float(l_z.detach())

        # [F] Prophylaxis Threat Map
        if "threat_src_logits" in out and opp_pi_targets is not None and opp_sub_idx is not None:
            l_f = prophylaxis_loss(
                out["threat_src_logits"][opp_sub_idx],
                out["threat_dst_logits"][opp_sub_idx],
                opp_pi_targets,
                batch["check"][opp_sub_idx],
            )
            loss = loss + self.w_f * l_f
            logs["f"] = float(l_f.detach())

        # [C] + [AL] + [AJ] Top-K Bellman on Move Token Q_wdl
        w_c = bellman_schedule_weight(step, total_steps, self.w_c_max)
        if w_c > 0.0 and ema_model is not None and "q_wdl" in out and "move_aid" in batch:
            B_sub = max(1, int(B * bellman_sub_frac))
            sub_idx = torch.arange(min(B, B_sub), device=dev)

            # Map batch aids/pi into dense (B_sub, 1858) score to select Top-K legal moves (scatter_add_ preserves aid=0)
            prior_1858 = torch.zeros((len(sub_idx), 1858), dtype=torch.float32, device=dev)
            sa = batch["aids"][sub_idx].clamp(min=0)
            va = (batch["aids"][sub_idx] >= 0).float()
            prior_1858.scatter_add_(1, sa, batch["pi"][sub_idx] * va)
            legal_scores = prior_1858.gather(1, batch["move_aid"][sub_idx].clamp(0, 1857))
            legal_scores = legal_scores.masked_fill(~batch["move_mask"][sub_idx], -1e9)
            K_eff = min(bellman_k, legal_scores.shape[1])
            _, topk_pos = torch.topk(legal_scores, k=K_eff, dim=-1)

            q_tgt, k_valid = compute_bellman_topk_targets(
                ema_model=ema_model,
                batch=batch,
                sub_indices=sub_idx,
                topk_pos=topk_pos,
                use_history=use_history,
                use_attack_bias=use_attack_bias,
                cast=cast,
            )
            q_pred_k = out["q_wdl"][sub_idx].gather(1, topk_pos.unsqueeze(-1).expand(-1, -1, 3))
            if k_valid.any():
                ramp = w_c / max(self.w_c_max, 1e-6)
                ce_c = -(q_tgt * F.log_softmax(q_pred_k.float(), dim=-1)).sum(dim=-1)
                l_c = (ce_c * k_valid.float()).sum() / k_valid.float().sum().clamp(min=1.0)
                loss = loss + w_c * l_c
                logs["c"] = float(l_c.detach())

                v_k = q_tgt[..., 0] + 0.5 * q_tgt[..., 1]
                l_al = sibling_ranking_loss(q_pred_k, v_k, k_valid, delta_min=0.04)
                loss = loss + (self.w_al * ramp) * l_al
                logs["al"] = float(l_al.detach())

                # Blunder tail penalty mapped back onto full legal move array
                full_v = torch.zeros_like(out["move_logits"][sub_idx], dtype=torch.float32)
                full_mask = torch.zeros_like(batch["move_mask"][sub_idx])
                full_v.scatter_(1, topk_pos, v_k)
                full_mask.scatter_(1, topk_pos, k_valid)
                l_aj = blunder_tail_loss(
                    out["move_logits"][sub_idx], batch["move_mask"][sub_idx], full_mask, full_v
                )
                loss = loss + (self.w_aj * ramp) * l_aj
                logs["aj"] = float(l_aj.detach())

        return loss, logs
