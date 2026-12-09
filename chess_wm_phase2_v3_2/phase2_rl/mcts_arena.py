from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import math
import torch
import torch.nn.functional as F

from chess_wm import ChessWorldModelV3
from chess_wm.action_space import NUM_ACTIONS
from .config import Phase2Config
from .utils import BoardFeatureEncoder, GPUZobristHasher, hl_gauss_stats


@dataclass
class MCTSOutput:
    pi_mcts: torch.Tensor            # (B, 1858) improved policy distribution
    v_mcts: torch.Tensor             # (B,) root search win probability in [0, 1]
    v_phase1: torch.Tensor           # (B,) raw root win probability before search
    p_phase1: torch.Tensor           # (B, 1858) raw root legal softmax prior
    root_var: torch.Tensor           # (B,) HL-Gauss predictive variance at root
    root_entropy: torch.Tensor       # (B,) HL-Gauss entropy at root
    pv_actions: torch.Tensor         # (B, 6) principal variation action IDs (padded with -1)
    pv_horizon_tokens: torch.Tensor  # (B, 16, D) compressed [RULE]+7[REG] at PV t=4 & t=6
    trap_mask: torch.Tensor          # (B,) bool: Illusion Trap detected
    trap_action: torch.Tensor        # (B,) long: tempting blunder action ID
    trap_refute_tokens: torch.Tensor # (B, 8, D) compressed [RULE]+7[REG] of trap refutation state
    trap_val_drop: torch.Tensor      # (B,) float: v_trap - v_phase1 (negative = bad blunder)
    quiet_move_preserved: float      # Diagnostic metric: fraction of top quiet moves kept in search


class StaticTensorGumbelMCTS:
    """
    GPU-Native Static Tensor Gumbel Latent MCTS (v3.2 Parity-Verified).
    """
    def __init__(
        self,
        model: ChessWorldModelV3,
        cfg: Phase2Config,
        feature_encoder: BoardFeatureEncoder,
        zobrist: GPUZobristHasher,
    ):
        self.model = model
        self.cfg = cfg
        self.feature_encoder = feature_encoder
        self.zobrist = zobrist

    def _sigma_q(self, q_vals: torch.Tensor, max_visit: torch.Tensor) -> torch.Tensor:
        return (self.cfg.c_visit + max_visit.unsqueeze(-1)) * self.cfg.c_scale * q_vals

    @torch.no_grad()
    def _snap_to_manifold(self, z: torch.Tensor, preds: Dict[str, torch.Tensor]) -> torch.Tensor:
        sq_feats, rule_feats = self.feature_encoder.preds_to_encoder_inputs(preds)
        return self.model.encode(sq_feats, rule_feats)

    @torch.no_grad()
    def search(
        self,
        z_root: torch.Tensor,
        root_legal_mask_override: Optional[torch.Tensor] = None,
        add_gumbel_noise: bool = True,
    ) -> MCTSOutput:
        B, T, D = z_root.shape
        device = z_root.device
        bin_centers = self.model.heads.value_head.bin_centers

        # 1. Root evaluation
        root_preds = self.model.predict(z_root, include_policy_value=True, include_aux=True)
        root_v, root_var, root_ent = hl_gauss_stats(root_preds["value_logits"], bin_centers)

        if root_legal_mask_override is not None:
            legal_mask = root_legal_mask_override.bool()
        else:
            legal_mask = (root_preds["legal_logits"] > self.cfg.legal_logit_thresh)
            no_legal = ~legal_mask.any(dim=-1)
            if no_legal.any():
                top1 = root_preds["policy_logits"][no_legal].argmax(dim=-1)
                legal_mask[no_legal, top1] = True

        masked_logits = root_preds["policy_logits"].float().masked_fill(~legal_mask, -1e9)
        p_phase1 = F.softmax(masked_logits, dim=-1)

        # 2. Gumbel-Top-k candidate selection at root
        k = min(self.cfg.gumbel_top_k, NUM_ACTIONS)
        if add_gumbel_noise:
            u_rand = torch.rand_like(masked_logits).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u_rand))
        else:
            gumbel = torch.zeros_like(masked_logits)

        scores = (masked_logits + gumbel).masked_fill(~legal_mask, -1e9)
        _, cand_actions = torch.topk(scores, k=k, dim=-1)
        cand_valid = legal_mask.gather(1, cand_actions)
        cand_logits = masked_logits.gather(1, cand_actions)
        cand_gumbel = gumbel.gather(1, cand_actions)

        # 3. Expand all top-k root children in ONE batched dynamics call
        z_root_rep = z_root.unsqueeze(1).expand(B, k, T, D).reshape(B * k, T, D)
        z_child1 = self.model.step(z_root_rep, cand_actions.reshape(B * k), add_jitter=False)
        child1_preds = self.model.predict(z_child1, include_policy_value=True, include_aux=True)

        c1_v_opp, c1_var, _ = hl_gauss_stats(child1_preds["value_logits"], bin_centers)
        c1_v_root = (1.0 - c1_v_opp).reshape(B, k)
        c1_var = c1_var.reshape(B, k)

        c1_term = child1_preds["term_logits"].argmax(dim=-1).reshape(B, k)
        c1_v_root = torch.where(c1_term == 1, torch.ones_like(c1_v_root), c1_v_root)
        c1_v_root = torch.where((c1_term == 2) | (c1_term == 3), torch.full_like(c1_v_root, 0.5), c1_v_root)

        # 4. Soft Tactical-Graph Delta Bias (v3.1+: Never Hard-Prune!)
        root_tac = root_preds["tactical_preds"].float().unsqueeze(1).expand(B, k, 64, 4)
        c1_tac = child1_preds["tactical_preds"].float().reshape(B, k, 64, 4)
        delta_tac = (c1_tac - root_tac).abs().mean(dim=(2, 3))
        tac_bias = self.cfg.tactical_bias_weight * torch.tanh(delta_tac)
        quiet_mask = (delta_tac < delta_tac.median(dim=-1, keepdim=True).values)
        quiet_preserved = float((quiet_mask & cand_valid).float().mean().item())

        w_inv = 1.0 / (c1_var + self.cfg.uncertainty_backup_eps)
        N_root = cand_valid.float()
        W_root = c1_v_root * w_inv * N_root
        W_sum = w_inv * N_root

        z_child1_grid = z_child1.reshape(B, k, T, D)
        root_hash = self.zobrist.hash_from_preds(root_preds, torch.zeros(B, device=device, dtype=torch.long))
        c1_hash = self.zobrist.hash_from_preds(
            child1_preds, torch.ones(B * k, device=device, dtype=torch.long)
        ).reshape(B, k)

        # 5. Sequential Halving + Multi-Ply Latent Rollouts
        num_phases = max(1, int(math.ceil(math.log2(max(2, k)))))
        sims_per_phase = max(1, self.cfg.num_simulations // num_phases)
        active_k = k
        active_idx = torch.arange(k, device=device).unsqueeze(0).expand(B, k).clone()

        pv_actions = torch.full((B, 6), -1, device=device, dtype=torch.long)
        pv_horizon_t4 = z_root[:, 64:72, :].clone()
        pv_horizon_t6 = z_root[:, 64:72, :].clone()

        for _phase in range(num_phases):
            n_roll = min(sims_per_phase, max(1, self.cfg.max_depth // 2))
            for _ in range(n_roll):
                q_curr = W_root / W_sum.clamp(min=1e-6)
                max_n = N_root.max(dim=-1).values
                gumbel_score = cand_gumbel + cand_logits + tac_bias + self._sigma_q(q_curr, max_n)
                active_mask = torch.zeros((B, k), device=device, dtype=torch.bool)
                active_mask.scatter_(1, active_idx[:, :active_k], True)
                active_mask = active_mask & cand_valid
                sel_slot = gumbel_score.masked_fill(~active_mask, -1e9).argmax(dim=-1)

                b_idx = torch.arange(B, device=device)
                z_curr = z_child1_grid[b_idx, sel_slot]
                path_hashes = [root_hash, c1_hash[b_idx, sel_slot]]

                rollout_depth = min(6, self.cfg.max_depth - 1)
                leaf_val_root = None
                leaf_var = None

                for d in range(1, rollout_depth + 1):
                    p_d = self.model.predict(z_curr, include_policy_value=True, include_aux=True)
                    v_d, var_d, _ = hl_gauss_stats(p_d["value_logits"], bin_centers)
                    term_d = p_d["term_logits"].argmax(dim=-1)

                    v_root_d = (1.0 - v_d) if (d % 2 == 1) else v_d
                    is_mate = (term_d == 1)
                    is_draw = (term_d == 2) | (term_d == 3)
                    mate_val = torch.ones_like(v_root_d) if (d % 2 == 1) else torch.zeros_like(v_root_d)
                    v_root_d = torch.where(is_mate, mate_val, v_root_d)
                    v_root_d = torch.where(is_draw, torch.full_like(v_root_d, 0.5), v_root_d)

                    # History-Aware Repetition Guard (v3.1)
                    h_d = self.zobrist.hash_from_preds(
                        p_d, torch.full((B,), d & 1, device=device, dtype=torch.long)
                    )
                    rep_count = sum((h_d == prev_h).long() for prev_h in path_hashes)
                    v_root_d = torch.where(rep_count >= 2, torch.full_like(v_root_d, 0.5), v_root_d)
                    path_hashes.append(h_d)

                    # Periodic Snap-to-Manifold at multiples of K=6
                    if self.cfg.enable_snap_to_manifold and (d % self.cfg.snap_interval == 0):
                        z_curr = self._snap_to_manifold(z_curr, p_d)

                    if d == rollout_depth:
                        leaf_val_root = v_root_d
                        leaf_var = var_d
                        break

                    leg_d = (p_d["legal_logits"] > self.cfg.legal_logit_thresh)
                    no_leg_d = ~leg_d.any(dim=-1)
                    if no_leg_d.any():
                        leg_d[no_leg_d, p_d["policy_logits"][no_leg_d].argmax(dim=-1)] = True

                    temp = (0.5 + self.cfg.var_puct_scale * torch.sqrt(var_d)).clamp(0.5, 2.0).unsqueeze(-1)
                    logits_d = p_d["policy_logits"].float().masked_fill(~leg_d, -1e9)
                    if add_gumbel_noise:
                        probs_d = F.softmax(logits_d / temp, dim=-1)
                        act_d = torch.multinomial(probs_d, num_samples=1).squeeze(-1)
                    else:
                        act_d = logits_d.argmax(dim=-1)

                    z_curr = self.model.step(z_curr, act_d, add_jitter=False)

                w_leaf = 1.0 / (leaf_var + self.cfg.uncertainty_backup_eps)
                N_root[b_idx, sel_slot] += 1.0
                W_root[b_idx, sel_slot] += leaf_val_root * w_leaf
                W_sum[b_idx, sel_slot] += w_leaf

            if active_k > 1:
                q_curr = W_root / W_sum.clamp(min=1e-6)
                max_n = N_root.max(dim=-1).values
                rank_score = cand_gumbel + cand_logits + self._sigma_q(q_curr, max_n)
                active_mask = torch.zeros((B, k), device=device, dtype=torch.bool)
                active_mask.scatter_(1, active_idx[:, :active_k], True)
                active_mask = active_mask & cand_valid
                new_k = max(1, active_k // 2)
                _, top_slots = torch.topk(rank_score.masked_fill(~active_mask, -1e9), k=new_k, dim=-1)
                active_idx[:, :new_k] = top_slots
                active_k = new_k

        # 6. Completed Q-values & Improved Policy Target
        q_final = W_root / W_sum.clamp(min=1e-6)
        v_mix = (root_v + (N_root * q_final).sum(dim=-1)) / (1.0 + N_root.sum(dim=-1))
        completed_q = torch.where(N_root > 0, q_final, v_mix.unsqueeze(-1))

        max_n = N_root.max(dim=-1).values
        improved_logits_k = (cand_logits + self._sigma_q(completed_q, max_n)).masked_fill(~cand_valid, -1e9)
        pi_k = F.softmax(improved_logits_k, dim=-1)

        pi_mcts = torch.zeros((B, NUM_ACTIONS), device=device, dtype=torch.float32)
        pi_mcts.scatter_(1, cand_actions, pi_k)

        best_slot = improved_logits_k.argmax(dim=-1)
        b_idx = torch.arange(B, device=device)
        v_mcts = completed_q[b_idx, best_slot].clamp(0.0, 1.0)

        # 7. Extract 6-ply PV & Horizon Tokens (t=4, t=6)
        pv_actions[:, 0] = cand_actions[b_idx, best_slot]
        z_pv = z_child1_grid[b_idx, best_slot]
        for step_i in range(1, 6):
            p_pv = self.model.predict(z_pv, include_policy_value=True, include_aux=True)
            leg_pv = (p_pv["legal_logits"] > self.cfg.legal_logit_thresh)
            no_leg = ~leg_pv.any(dim=-1)
            if no_leg.any():
                leg_pv[no_leg, p_pv["policy_logits"][no_leg].argmax(dim=-1)] = True
            act_pv = p_pv["policy_logits"].float().masked_fill(~leg_pv, -1e9).argmax(dim=-1)
            pv_actions[:, step_i] = act_pv
            z_pv = self.model.step(z_pv, act_pv, add_jitter=False)
            if step_i == 3:
                pv_horizon_t4 = z_pv[:, 64:72, :]
            elif step_i == 5:
                pv_horizon_t6 = z_pv[:, 64:72, :]
        pv_horizon_tokens = torch.cat([pv_horizon_t4, pv_horizon_t6], dim=1)

        # 8. Adversarial Blunder-Trap Mining (Illusion Traps)
        cand_p1_prob = p_phase1.gather(1, cand_actions)
        val_drop = completed_q - root_v.unsqueeze(-1)
        is_illusion = (
            cand_valid
            & (cand_p1_prob >= self.cfg.trap_p1_prob_thresh)
            & (val_drop <= -self.cfg.trap_val_drop_thresh)
        )
        trap_score = torch.where(is_illusion, -val_drop, torch.full_like(val_drop, -1e9))
        trap_slot = trap_score.argmax(dim=-1)
        trap_mask = is_illusion.any(dim=-1)
        trap_action = cand_actions[b_idx, trap_slot]
        trap_val_drop = val_drop[b_idx, trap_slot]
        trap_refute_tokens = z_child1_grid[b_idx, trap_slot, 64:72, :]

        return MCTSOutput(
            pi_mcts=pi_mcts,
            v_mcts=v_mcts,
            v_phase1=root_v,
            p_phase1=p_phase1,
            root_var=root_var,
            root_entropy=root_ent,
            pv_actions=pv_actions,
            pv_horizon_tokens=pv_horizon_tokens,
            trap_mask=trap_mask,
            trap_action=trap_action,
            trap_refute_tokens=trap_refute_tokens,
            trap_val_drop=trap_val_drop,
            quiet_move_preserved=quiet_preserved,
        )
