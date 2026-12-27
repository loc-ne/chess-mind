"""Loss suite & training signals for ChessMind ."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .action_space import ACTION_DST, ACTION_MIRROR, ACTION_SRC
from .cone import cone_loss
from .features import hl_gauss_target
from .ladder import ladder_loss
from .rules import SqueezeTargets, practice_loss
from .t80 import TOP

_HS: dict = {}


def _hs(name_, tao, dev):
    k = (name_, str(dev))
    if k not in _HS:
        _HS[k] = tao().to(dev)
    return _HS[k]


def prune_leela_policy(
    pi: torch.Tensor, p_min: float = 0.015, tau_pi: float = 0.90, keep_top_k: int = 3
) -> torch.Tensor:
    """
    Soft-prune exploration noise in Leela visit distributions while strictly preserving
    at least Top-K moves (assuming `pi` is sorted descending as in REC["probs"], or general).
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


def future_board_loss(out: dict[str, torch.Tensor], fut_board: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
    """
    Multi-horizon future board loss at t + {8, 16, 32}:
      1. 13-class square CE with decaying weights [1.0, 0.40, 0.15]
      2. 4-channel King & Pawn stability BCE with weights [0.8, 1.0, 1.0]
      3. 12-piece survival SmoothL1 with weights [0.5, 1.0, 1.0]
    Returns 0 cleanly when fmask has no valid future steps.
    """
    dev = fut_board.device
    m = fmask.float()  # (B, 3)

    # 1. Square 13-class CE
    sq_logits = out["fut_sq_logits"].float()  # (B, 3, 64, 13)
    # (B, 3)
    ce_sq = F.cross_entropy(sq_logits.permute(0, 3, 1, 2), fut_board.long(), reduction="none").mean(dim=-1)
    w_sq = _hs("h1", lambda: torch.tensor([1.0, 0.40, 0.15]), dev).unsqueeze(0) * m
    l_sq = (ce_sq * w_sq).sum() / w_sq.sum().clamp(min=1e-6)

    # 2. King & Pawn (4 channels: own P=1, opp P=7, own K=6, opp K=12)
    fb = fut_board.long()
    kp_tgt = torch.stack([fb == 1, fb == 7, fb == 6, fb == 12], dim=-1).float()  # (B, 3, 64, 4)
    # (B, 3)
    bce_kp = F.binary_cross_entropy_with_logits(out["fut_kp_logits"].float(), kp_tgt, reduction="none").mean(
        dim=(-1, -2)
    )
    w_kp = _hs("h2", lambda: torch.tensor([0.8, 1.0, 1.0]), dev).unsqueeze(0) * m
    l_kp = (bce_kp * w_kp).sum() / w_kp.sum().clamp(min=1e-6)

    # 3. Piece survival (12 piece types normalized by starting count)
    max_counts = _hs("h3", lambda: torch.tensor([8, 2, 2, 2, 1, 1, 8, 2, 2, 2, 1, 1], dtype=torch.float32), dev)
    oh = F.one_hot(fb, 13)[..., 1:].float()  # (B, 3, 64, 12)
    surv_tgt = oh.sum(dim=2) / max_counts.view(1, 1, 12)
    sl1 = F.smooth_l1_loss(out["fut_surv_preds"].float(), surv_tgt, reduction="none").mean(dim=-1)  # (B, 3)
    w_surv = _hs("h4", lambda: torch.tensor([0.5, 1.0, 1.0]), dev).unsqueeze(0) * m
    l_surv = (sl1 * w_surv).sum() / w_surv.sum().clamp(min=1e-6)

    return l_sq + 0.5 * l_kp + 0.5 * l_surv


_ACTION_SQUARES: dict = {}


def _horizon_index(dev, k):
    if (dev, k) not in _ACTION_SQUARES:
        from .action_space import ACTION_DST, ACTION_SRC

        _ACTION_SQUARES[dev, k] = torch.as_tensor((ACTION_SRC, ACTION_DST)[k].astype("int64"), device=dev)
    return _ACTION_SQUARES[dev, k]


def multimove_loss(
    mm_logits: torch.Tensor, nxt: torch.Tensor, weights: tuple[float, float, float] = (0.50, 0.30, 0.15)
) -> torch.Tensor:
    """Multi-move loss for nxt[:, 1..3] masked by valid >= 0."""
    total = mm_logits.sum() * 0.0
    w_sum = 0.0
    for k in range(3):
        tgt = nxt[:, k + 1].long()
        valid = tgt >= 0
        ce = F.cross_entropy(mm_logits[:, k, :].float(), tgt.clamp(min=0), reduction="none")
        l_k = (ce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
        total = total + weights[k] * l_k
        w_sum += weights[k]
    return total / w_sum if w_sum > 0 else total


def concepts_loss(
    out: dict[str, torch.Tensor], concepts_global: torch.Tensor, concepts_spatial: torch.Tensor
) -> torch.Tensor:
    """Chess Concepts auxiliary loss (16 global SmoothL1 + 64x6 spatial BCE)."""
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
    Prophylaxis threat map loss on positions where check == 0.
    Target marginal distributions over 64 src and 64 dst squares are aggregated from `target_pi_opp (B, 1858)`.
    """
    valid = (check_mask == 0).float()

    # target_pi_opp is in opponent's canonical STM frame (rank-flipped relative to own STM frame),
    # whereas threat_src_logits / threat_dst_logits are indexed in own STM frame -> flip ranks (^ 56).
    dev = threat_src_logits.device
    src_idx = _hs("h7", lambda: torch.as_tensor(ACTION_SRC ^ 56, dtype=torch.long), dev)
    dst_idx = _hs("h8", lambda: torch.as_tensor(ACTION_DST ^ 56, dtype=torch.long), dev)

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
    q_wdl: torch.Tensor, target_winp: torch.Tensor, eval_mask: torch.Tensor, delta_min: float = 0.02, beta: float = 6.0
) -> torch.Tensor:
    """
    Pairwise margin-weighted logistic ranking loss over evaluated sibling moves:
      q_hat(s, m) = P_win(m) + 0.5 * P_draw(m).
    """
    probs = F.softmax(q_wdl.float(), dim=-1)
    q_hat = probs[..., 0] + 0.5 * probs[..., 1]  # (B, K)

    diff_t = target_winp.unsqueeze(-1) - target_winp.unsqueeze(-2)  # (B, K, K)
    diff_q = q_hat.unsqueeze(-1) - q_hat.unsqueeze(-2)
    pair_valid = eval_mask.unsqueeze(-1) & eval_mask.unsqueeze(-2) & (diff_t > delta_min)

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
    Expected Tail Regret Penalty on legal moves:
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
    r_floor = r_eval.masked_fill(~ev, 0.0).max(dim=-1, keepdim=True).values  # worst evaluated regret
    regret = torch.where(ev, r_eval, r_floor.expand_as(r_eval) * move_mask.float())
    penalty = regret + lambda_tail * (regret - 0.05).clamp(min=0.0).pow(2)
    has_eval = ev.any(dim=-1).float()
    per_sample = (p_theta * penalty).sum(dim=-1) * has_eval
    return per_sample.sum() / has_eval.sum().clamp(min=1.0)


def bellman_schedule_weight(step: int, total_steps: int, w_max: float = 0.40, start: float = 0.15) -> float:
    """Warmup schedule: 0 for first 15% (`start`), linear ramp over the next 10%, constant w_max after. start >
    1: never on.
    """
    if total_steps <= 0:
        return w_max
    frac = step / float(total_steps)
    if frac < start:
        return 0.0
    if frac < start + 0.10:
        return w_max * (frac - start) / 0.10
    return w_max


@torch.no_grad()
def surprise_weights(
    policy_loss_per_sample: torch.Tensor,
    wdl_loss_per_sample: torch.Tensor,
    step: int,
    total_steps: int,
    w_min: float = 0.5,
    w_max: float = 2.5,
) -> torch.Tensor:
    """
    Online Clipped Policy Surprise Weighting: 0ms/0-RAM priority sampling within batch.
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
    """Warmup schedule for Mirror Consistency: 0 for first 5%, linear ramp 5%->10%, w_max after."""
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
    """Step 2: Symmetric stop-grad KL (clipped per-sample for outlier stability) between orig and flipped."""
    dev = logits_orig.device
    act_m = _hs("h9", lambda: torch.as_tensor(ACTION_MIRROR, dtype=torch.long), dev)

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


class LossSuite(nn.Module):
    """Policy + WDL + value, plus auxiliary objectives. Everything after the first three terms is training-only
    signal.
    """

    # T = 4, weight 8: the values used by Leela (arXiv 2409.12272, appendix B) and KataGo
    def __init__(
        self,
        prune_below: float = 0.0,  # drop labelled moves below this probability (0 keeps the raw search policy)
        prune_temperature: float = 1.0,
        w_wdl: float = 1.0,
        w_value: float = 1.0,
        w_bellman: float = 0.40,
        w_ranking: float = 0.10,
        w_blunder: float = 0.50,
        w_future: float = 0.15,
        w_next_moves: float = 0.20,
        w_concepts: float = 0.10,
        w_threat: float = 0.15,
        w_moves_left: float = 0.10,
        w_soft: float = 8.0,
        soft_temperature: float = 4.0,
        prioritise_hard: bool = False,
        bellman_start: float = 0.15,
    ):
        super().__init__()
        self.prune_below, self.prune_temperature = prune_below, prune_temperature
        self.w_wdl, self.w_value, self.w_bellman, self.w_ranking, self.w_blunder = (
            w_wdl,
            w_value,
            w_bellman,
            w_ranking,
            w_blunder,
        )
        self.w_future, self.w_next_moves, self.w_concepts, self.w_threat = w_future, w_next_moves, w_concepts, w_threat
        self.w_moves_left, self.w_soft, self.soft_temperature = w_moves_left, w_soft, soft_temperature
        self.prioritise_hard, self.bellman_start = prioritise_hard, bellman_start
        self.squeeze = SqueezeTargets()
        self.policy_scale = 1.0  # raised by the trainer while the learning rate decays
        self.aux_scale = 1.0  # auxiliary passes that run every k steps are scaled by k

    def forward(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        step: int,
        total_steps: int,
        null_policy: torch.Tensor | None = None,
        null_idx: torch.Tensor | None = None,
        bellman_batch: tuple | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Returns (loss, logs); the logs are detached tensors so that nothing here waits for the GPU."""
        logs: dict[str, torch.Tensor] = {}
        total = []

        def add(name: str, value: torch.Tensor, weight: float) -> None:
            logs[name] = value.detach()
            total.append(weight * value)

        aids, valid = batch["aids"].clamp(min=0), (batch["aids"] >= 0).float()
        pi = prune_leela_policy(batch["pi"], p_min=self.prune_below, tau_pi=self.prune_temperature)

        def policy_ce(logits):
            return -(pi * F.log_softmax(logits.float(), dim=-1).gather(1, aids) * valid).sum(-1)

        # Main objectives
        policy = policy_ce(out["policy_logits"])
        wdl = -(batch["wdl"].float() * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(-1)
        value_target = hl_gauss_target(batch["win_prob"], out["value_logits"].shape[-1])
        value = -(value_target * F.log_softmax(out["value_logits"].float(), dim=-1)).sum(-1)
        weight = 1.0
        # weight by KL = CE - entropy, so positions that are merely ambiguous are not favoured
        if self.prioritise_hard:
            with torch.no_grad():
                h_policy = -(pi * pi.clamp(min=1e-8).log() * valid).sum(-1)
                h_wdl = -(batch["wdl"].float() * batch["wdl"].float().clamp(min=1e-8).log()).sum(-1)
                weight = surprise_weights(
                    (policy.float() - h_policy).clamp(min=0.0), (wdl.float() - h_wdl).clamp(min=0.0), step, total_steps
                )
        logs["policy"], logs["wdl"], logs["value"] = policy.mean().detach(), wdl.mean().detach(), value.mean().detach()
        total += [
            self.policy_scale * (policy * weight).mean(),
            self.w_wdl * (wdl * weight).mean(),
            self.w_value * (value * weight).mean(),
        ]
        logs["top1"] = (out["policy_logits"].argmax(-1) == batch["aids"][:, 0]).float().mean().detach()

        # Soft policy: KL to pi^(1/T) from the unpruned target, so small differences between moves survive
        t = batch["pi"].float().clamp(min=0.0) * valid
        t = torch.where(t > 0, t.clamp(min=1e-12).pow(1.0 / self.soft_temperature), torch.zeros_like(t))
        t = t / t.sum(-1, keepdim=True).clamp(min=1e-8)
        lp = F.log_softmax(out["soft_policy_logits"].float(), dim=-1).gather(1, aids)
        # Labels keep only the TOP moves. If every slot is used, some were cut off: compare labelled moves with each
        # other instead of teaching the missing ones to be zero.
        full = (valid * (batch["pi"] > 0)).sum(-1, keepdim=True) >= TOP
        lp = torch.where(full, lp - torch.logsumexp(lp.masked_fill(valid == 0, -1e9), dim=-1, keepdim=True), lp)
        warmup = min(1.0, max(0.02, step / max(1.0, 0.05 * total_steps)))
        add("soft", (t * (t.clamp(min=1e-12).log() - lp)).sum(-1).mean(), self.w_soft * warmup)

        # Moves left: Huber on log1p(plies)
        plies = batch["plies_left"].float()
        known = (torch.isfinite(plies) & (plies >= 0)).float()
        target = torch.log1p(torch.nan_to_num(plies, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 400.0))
        huber = F.smooth_l1_loss(out["moves_left"].float(), target, beta=0.5, reduction="none")
        add("moves_left", (huber * known).sum() / known.sum().clamp(min=1.0), self.w_moves_left)

        # What happens next in the actual game
        add("future", future_board_loss(out, batch["fut_board"], batch["fmask"]), self.w_future)
        add("next_moves", multimove_loss(out["multimove_logits"], batch["nxt"]), self.w_next_moves)
        if "squeeze" in out:
            add("squeeze", self.squeeze.loss(out["squeeze"], batch["fut_board"], batch["fmask"]), 0.25)
            l_move, l_square, l_structure = practice_loss(self.squeeze, out, batch)
            add("practice_move", l_move, 0.25)
            add("practice_square", l_square, 0.05)
            add("practice_structure", l_structure, 0.10)

        # Look-ahead modules learn from the moves actually played
        h0, h1 = (_horizon_index(aids.device, k) for k in (0, 1))
        if "ladder_g" in out:
            l_ladder, logs["ladder_acc"] = ladder_loss(out, batch["nxt"], batch["move_aid"], batch["move_mask"], h0, h1)
            add("ladder", l_ladder, 0.10)
        if "cone_gb" in out:
            l_cone, metrics = cone_loss(out, batch, h0, h1)
            add("cone", l_cone, 1.0)
            logs.update({k: v.detach() for k, v in metrics.items()})
        if "mid_logits" in out:
            add("mid_policy", policy_ce(out["mid_logits"]).mean(), 0.3)
            logs["mid_top1"] = (out["mid_logits"].argmax(-1) == batch["aids"][:, 0]).float().mean().detach()
            add(
                "mid_cone", cone_loss({k[4:]: v for k, v in out.items() if k.startswith("mid_")}, batch, h0, h1)[0], 1.0
            )

        # Hand-written chess concepts
        add("concepts", concepts_loss(out, batch["concepts_global"], batch["concepts_spatial"]), self.w_concepts)

        # Opponent threats: what would they play if we passed?
        if null_policy is not None:
            l_threat = prophylaxis_loss(
                out["threat_src_logits"][null_idx],
                out["threat_dst_logits"][null_idx],
                null_policy,
                batch["check"][null_idx],
            )
            add("threat", self.aux_scale * l_threat, self.w_threat)

        # Per-move values: match the EMA network's evaluation of the child, order siblings, punish
        # probability on blunders
        w = bellman_schedule_weight(step, total_steps, self.w_bellman, self.bellman_start)
        if w > 0.0 and bellman_batch is not None:
            pos, q_target, ok = bellman_batch
            n, ramp = len(pos), w / max(self.w_bellman, 1e-6)
            q = out["q_wdl"][:n].gather(1, pos.unsqueeze(-1).expand(-1, -1, 3))
            ce = -(q_target * F.log_softmax(q.float(), dim=-1)).sum(-1)
            add("bellman", self.aux_scale * (ce * ok.float()).sum() / ok.float().sum().clamp(min=1.0), w)
            v = q_target[..., 0] + 0.5 * q_target[..., 1]
            add("ranking", sibling_ranking_loss(q, v, ok, delta_min=0.04), self.w_ranking * ramp)
            v_all = torch.zeros_like(out["move_logits"][:n], dtype=torch.float32).scatter_(1, pos, v)
            known = torch.zeros_like(batch["move_mask"][:n]).scatter_(1, pos, ok)
            add(
                "blunder",
                blunder_tail_loss(out["move_logits"][:n], batch["move_mask"][:n], known, v_all),
                self.w_blunder * ramp,
            )
        return sum(total), logs
