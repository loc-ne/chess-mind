from __future__ import annotations
from typing import Dict, List
import numpy as np
import torch


class PrioritizedSurpriseReplayBuffer:
    def __init__(
        self,
        capacity: int = 100000,
        in_square_dim: int = 18,
        in_rule_dim: int = 16,
        num_actions: int = 1858,
        sf_mix_alpha: float = 0.5,
    ):
        self.capacity = capacity
        self.sf_mix_alpha = sf_mix_alpha
        self.size = 0
        self.ptr = 0
        self.sf_updates_applied = 0

        self.sq_feats = np.zeros((capacity, 64, in_square_dim), dtype=np.float16)
        self.rule_feats = np.zeros((capacity, in_rule_dim), dtype=np.float16)
        self.pi_mcts = np.zeros((capacity, num_actions), dtype=np.float16)
        self.v_mcts = np.zeros((capacity,), dtype=np.float32)
        self.v_target = np.zeros((capacity,), dtype=np.float32)
        self.root_var = np.zeros((capacity,), dtype=np.float32)
        self.surprise_w = np.ones((capacity,), dtype=np.float32)
        self.is_trap = np.zeros((capacity,), dtype=np.bool_)
        self.sf_grounded = np.zeros((capacity,), dtype=np.bool_)
        self.pv_action0 = np.zeros((capacity,), dtype=np.int64)

    def add_batch(
        self,
        sq_feats: torch.Tensor,
        rule_feats: torch.Tensor,
        pi_mcts: torch.Tensor,
        v_mcts: torch.Tensor,
        root_var: torch.Tensor,
        surprise_w: torch.Tensor,
        is_trap: torch.Tensor,
        pv_action0: torch.Tensor,
    ) -> List[int]:
        B = sq_feats.shape[0]
        sq_np = sq_feats.detach().cpu().numpy().astype(np.float16)
        ru_np = rule_feats.detach().cpu().numpy().astype(np.float16)
        pi_np = pi_mcts.detach().cpu().numpy().astype(np.float16)
        vm_np = v_mcts.detach().cpu().numpy().astype(np.float32)
        vr_np = root_var.detach().cpu().numpy().astype(np.float32)
        sw_np = surprise_w.detach().cpu().numpy().astype(np.float32)
        tr_np = is_trap.detach().cpu().numpy().astype(np.bool_)
        pa_np = pv_action0.detach().cpu().numpy().astype(np.int64)

        slot_ids = []
        for i in range(B):
            idx = self.ptr
            self.sq_feats[idx] = sq_np[i]
            self.rule_feats[idx] = ru_np[i]
            self.pi_mcts[idx] = pi_np[i]
            self.v_mcts[idx] = vm_np[i]
            self.v_target[idx] = vm_np[i]
            self.root_var[idx] = vr_np[i]
            self.surprise_w[idx] = sw_np[i]
            self.is_trap[idx] = tr_np[i]
            self.sf_grounded[idx] = False
            self.pv_action0[idx] = pa_np[i]
            slot_ids.append(idx)

            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
        return slot_ids

    def apply_stockfish_update(self, slot_id: int, w_sf: float) -> None:
        if 0 <= slot_id < self.size:
            vm = float(self.v_mcts[slot_id])
            self.v_target[slot_id] = (1.0 - self.sf_mix_alpha) * vm + self.sf_mix_alpha * float(w_sf)
            self.sf_grounded[slot_id] = True
            self.sf_updates_applied += 1
            disagreement = abs(float(w_sf) - vm)
            if disagreement > 0.25:
                self.surprise_w[slot_id] = min(5.0, float(self.surprise_w[slot_id]) + 2.0 * disagreement)

    def sample(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        weights = self.surprise_w[:self.size].copy()
        weights[self.is_trap[:self.size]] *= 2.0
        probs = weights / max(1e-8, weights.sum())
        idxs = np.random.choice(self.size, size=batch_size, replace=(self.size < batch_size), p=probs)

        return {
            "sq_feats": torch.from_numpy(self.sq_feats[idxs]).to(device=device, dtype=torch.float32),
            "rule_feats": torch.from_numpy(self.rule_feats[idxs]).to(device=device, dtype=torch.float32),
            "pi_mcts": torch.from_numpy(self.pi_mcts[idxs]).to(device=device, dtype=torch.float32),
            "v_target": torch.from_numpy(self.v_target[idxs]).to(device=device, dtype=torch.float32),
            "root_var": torch.from_numpy(self.root_var[idxs]).to(device=device, dtype=torch.float32),
            "surprise_w": torch.from_numpy(self.surprise_w[idxs]).to(device=device, dtype=torch.float32),
            "is_trap": torch.from_numpy(self.is_trap[idxs]).to(device=device),
            "pv_action0": torch.from_numpy(self.pv_action0[idxs]).to(device=device, dtype=torch.long),
        }
