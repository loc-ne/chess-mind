"""
Latent Space Monte Carlo Tree Search for Chess World Model v4.1 Final:
  - `BatchedLatentMCTS`: Runs B independent MCTS trees (e.g. 32-64 parallel self-play games)
    in lockstep, batching all root encodings and every simulation's leaf expansion into a
    single `[B, 72, D]` GPU forward pass (15-40x faster than batch-1 loops!).
  - `LatentMCTS`: Convenience single-position wrapper delegating to `BatchedLatentMCTS`.
  - Terminal-aware expansion: checks predicted `term_logits` on latent leaves so checkmates
    and draws receive exact terminal leaf values (0.005 / 0.5) instead of phantom expansion.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MCTSNode:
    prior: float
    latent: Optional[torch.Tensor] = None  # (72, D) unbatched latent tensor
    visit_count: int = 0
    value_sum: float = 0.0
    children: Dict[int, "MCTSNode"] = field(default_factory=dict)
    is_expanded: bool = False
    is_terminal: bool = False
    terminal_value: float = 0.5

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.5
        return self.value_sum / self.visit_count


class BatchedLatentMCTS:
    def __init__(
        self,
        model,
        num_simulations: int = 32,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        top_k_expand: int = 24,
        amp: bool = True,
    ):
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.top_k_expand = top_k_expand
        self.amp = amp  # bf16 trên CUDA: nhanh ~2x, chỉ ảnh hưởng làm tròn của value/prior
    @torch.no_grad()
    def search_batch(
        self,
        sq_feats: torch.Tensor,
        rule_feats: torch.Tensor,
        legal_masks: torch.Tensor,
        history_feats: Optional[torch.Tensor] = None,
        add_noise: bool = False,
        temperatures: Optional[List[float]] = None,
    ) -> Tuple[List[int], np.ndarray, np.ndarray]:
        """
        Run Latent MCTS simultaneously across B positions in parallel on GPU.
        Args:
            sq_feats:      (B, 64, 19)
            rule_feats:    (B, 16)
            legal_masks:   (B, 1858) bool tensor of exact legal root actions
            history_feats: optional (B, 3) [hmc/100, rep1, rep2] for Tier 3 ReasoningBrain
        Returns:
            (selected_actions [B], pi_targets [B, 1858], root_q_values [B])
        """
        device = sq_feats.device
        use_amp = self.amp and device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            return self._search_batch(sq_feats, rule_feats, legal_masks, history_feats, add_noise, temperatures)

    def _search_batch(self, sq_feats, rule_feats, legal_masks, history_feats, add_noise, temperatures):
        was_training = self.model.training
        self.model.eval()
        B = sq_feats.shape[0]
        device = sq_feats.device
        if temperatures is None:
            temperatures = [0.0] * B

        # 1. Single batched root Encode + Predict on GPU
        z_0 = self.model.encode(sq_feats, rule_feats)  # (B, 72, D)
        pred_0 = self.model.predict(
            z_0,
            history_feats=history_feats,
            include_policy_value=True,
            include_voc=False,
            include_aux=False,
        )
        root_vals = self.model.heads.value_head.expected_win_prob(pred_0["value_logits"]).cpu().numpy()
        legal_bool = legal_masks.bool()
        logits_0 = pred_0["policy_logits"].float().masked_fill(~legal_bool, -1e9)
        probs_0 = F.softmax(logits_0, dim=-1).cpu().numpy()
        legal_np = legal_bool.cpu().numpy()  # 1 lần chuyển thay vì B lần

        roots: List[MCTSNode] = []
        legal_ids_list: List[List[int]] = []

        for b in range(B):
            l_ids = np.flatnonzero(legal_np[b]).tolist()
            legal_ids_list.append(l_ids)
            node = MCTSNode(prior=1.0, latent=z_0[b], is_expanded=True)
            if len(l_ids) > 0:
                priors = np.array([probs_0[b, a] for a in l_ids], dtype=np.float64)
                priors = priors / max(priors.sum(), 1e-8)
                if add_noise and len(l_ids) > 1:
                    noise = np.random.dirichlet([self.dirichlet_alpha] * len(l_ids))
                    priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise
                for a, p in zip(l_ids, priors):
                    node.children[a] = MCTSNode(prior=float(p))
            else:
                node.is_terminal = True
                node.terminal_value = float(root_vals[b])
            roots.append(node)

        # 2. Lockstep GPU-Batched Simulations
        for _ in range(self.num_simulations):
            expand_indices: List[int] = []
            expand_paths: List[List[MCTSNode]] = []
            parent_latents: List[torch.Tensor] = []
            expand_actions: List[int] = []

            for b in range(B):
                node = roots[b]
                if node.is_terminal or len(node.children) == 0:
                    continue
                path: List[MCTSNode] = [node]
                last_act = -1

                c_puct = self.c_puct
                while node.is_expanded and (not node.is_terminal) and len(node.children) > 0:
                    c_sqrt = c_puct * math.sqrt(max(1, node.visit_count))
                    best_score = -1e9
                    best_act = -1
                    best_child = None
                    for act, child in node.children.items():
                        vc = child.visit_count
                        s_ = ((1.0 - child.value_sum / vc) if vc > 0 else 0.5) + c_sqrt * child.prior / (1.0 + vc)
                        if s_ > best_score:
                            best_score = s_
                            best_act = act
                            best_child = child
                    last_act = best_act
                    node = best_child
                    path.append(node)

                if node.is_terminal:
                    # Backprop cached terminal value immediately without GPU call
                    v = node.terminal_value
                    for n in reversed(path):
                        n.visit_count += 1
                        n.value_sum += v
                        v = 1.0 - v
                else:
                    expand_indices.append(b)
                    expand_paths.append(path)
                    parent_latents.append(path[-2].latent)
                    expand_actions.append(last_act)

            if len(expand_indices) == 0:
                continue

            # Single batched GPU Dynamics + Prediction across all active trees!
            z_parent_batch = torch.stack(parent_latents, dim=0)
            act_batch = torch.tensor(expand_actions, dtype=torch.long, device=device)
            z_next_batch = self.model.step(z_parent_batch, act_batch, add_jitter=False)
            pred_next = self.model.predict(
                z_next_batch,
                include_policy_value=True,
                include_voc=False,
                include_aux=True,
            )
            # Mở rộng mọi lá trong MỘT lượt GPU + MỘT lần chuyển về CPU (trước đây ~6 lần đồng bộ mỗi lá)
            leaf_vals_t = self.model.heads.value_head.expected_win_prob(pred_next["value_logits"])
            term_t = pred_next["term_logits"].argmax(dim=-1)
            p_leg = pred_next["legal_logits"] > 0.0
            n_leg = p_leg.sum(dim=-1)
            has_leg = n_leg > 0
            pl = pred_next["policy_logits"].float()
            pl = torch.where(has_leg.unsqueeze(-1), pl.masked_fill(~p_leg, -1e9), pl)
            k_max = min(self.top_k_expand, pl.shape[-1])
            k_exp = torch.where(has_leg, n_leg.clamp(max=k_max), torch.full_like(n_leg, k_max)).clamp(min=1)
            top_v, top_i = pl.topk(k=k_max, dim=-1)
            keep = torch.arange(k_max, device=device).unsqueeze(0) < k_exp.unsqueeze(1)
            top_p = F.softmax(top_v.masked_fill(~keep, float("-inf")), dim=-1)
            leaf_vals, term_cls, top_i_l, top_p_l, k_l = (
                t.cpu().tolist() for t in (leaf_vals_t.float(), term_t, top_i, top_p, k_exp)
            )

            for idx_in_batch, path in enumerate(expand_paths):
                leaf = path[-1]
                leaf.latent = z_next_batch[idx_in_batch]
                leaf.is_expanded = True

                tc = term_cls[idx_in_batch]
                if tc == 1:  # side-to-move checkmated
                    leaf.is_terminal = True
                    leaf.terminal_value = 0.005
                    v = 0.005
                elif tc in (2, 3):  # stalemate / draw
                    leaf.is_terminal = True
                    leaf.terminal_value = 0.5
                    v = 0.5
                else:
                    v = float(leaf_vals[idx_in_batch])
                    k = k_l[idx_in_batch]
                    for a_id, p_val in zip(top_i_l[idx_in_batch][:k], top_p_l[idx_in_batch][:k]):
                        leaf.children[int(a_id)] = MCTSNode(prior=float(p_val))

                # Backprop alternating perspective
                for n in reversed(path):
                    n.visit_count += 1
                    n.value_sum += v
                    v = 1.0 - v

        # 3. Extract visit-count policies & selected actions
        selected_actions: List[int] = []
        pi_targets = np.zeros((B, self.model.cfg.num_actions), dtype=np.float32)
        q_out = np.zeros((B,), dtype=np.float32)

        for b in range(B):
            l_ids = legal_ids_list[b]
            root = roots[b]
            q_out[b] = root.q_value if root.visit_count > 0 else float(root_vals[b])
            if len(l_ids) == 0:
                selected_actions.append(0)
                continue
            visits = np.array([root.children[a].visit_count for a in l_ids], dtype=np.float64)
            if visits.sum() <= 0:
                visits = np.ones_like(visits)
            temp = temperatures[b]
            if temp <= 1e-4:
                sel = l_ids[int(np.argmax(visits))]
                pi_targets[b, l_ids] = (visits / visits.sum()).astype(np.float32)
            else:
                v_pow = np.power(visits, 1.0 / temp)
                v_probs = v_pow / max(v_pow.sum(), 1e-8)
                sel = int(np.random.choice(l_ids, p=v_probs))
                pi_targets[b, l_ids] = v_probs.astype(np.float32)
            selected_actions.append(sel)

        if was_training:
            self.model.train()
        return selected_actions, pi_targets, q_out


class LatentMCTS(BatchedLatentMCTS):
    """Single-position convenience wrapper around BatchedLatentMCTS."""
    @torch.no_grad()
    def search(
        self,
        sq_feats: torch.Tensor,
        rule_feats: torch.Tensor,
        legal_mask: torch.Tensor,
        history_feats: Optional[torch.Tensor] = None,
        add_noise: bool = False,
        temperature: float = 0.0,
    ) -> Tuple[int, np.ndarray, float]:
        acts, pis, qs = self.search_batch(
            sq_feats,
            rule_feats,
            legal_mask,
            history_feats=history_feats,
            add_noise=add_noise,
            temperatures=[temperature],
        )
        return acts[0], pis[0], float(qs[0])
