from __future__ import annotations
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_wm.layers import RMSNorm, GABTransformerBlock, DynamicGeometricBias


REG_CONCEPT_NAMES = [
    "king_safety",
    "material_initiative",
    "tactical_tension",
    "center_control",
    "pawn_structure",
    "piece_coordination",
    "search_horizon",
]


class LatentPonderingModule(nn.Module):
    """
    Breakthrough #6: Test-Time Latent Pondering into 7 [REG] Tokens.
    Initialized near-identity (gate bias = -2.0) so Phase 1 performance is never disrupted at step 0.
    """
    def __init__(self, d_model: int, n_heads: int = 8, d_ff: int = 1024, total_tokens: int = 72):
        super().__init__()
        self.d_model = d_model
        self.gab = DynamicGeometricBias(d_model, n_heads, total_tokens)
        self.block = GABTransformerBlock(d_model, n_heads, d_ff, dropout=0.0)
        self.step_gate = nn.Linear(d_model, d_model)
        self.out_norm = RMSNorm(d_model)
        nn.init.constant_(self.step_gate.bias, -2.0)

    def forward(self, z0: torch.Tensor, ponder_steps: int = 2) -> torch.Tensor:
        if ponder_steps <= 0:
            return z0
        z = z0
        attn_bias = self.gab(z0)
        for _ in range(ponder_steps):
            delta = self.block(z, attn_bias) - z
            gate = torch.sigmoid(self.step_gate(z))
            z = self.out_norm(z + gate * delta)
        return z


class ConceptBottleneckProbes(nn.Module):
    """
    Breakthrough #11 + v3.1 Fix: Concept-Bottleneck Disentanglement & Mandatory Linear Probing
    on the 7 [REG] tokens (indices 65..71).
    Exact square class indexing synced with `dataset.py`:
      0 = empty, 1..6 = own P,N,B,R,Q,K, 7..12 = opp p,n,b,r,q,k.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.probes = nn.ModuleDict({
            name: nn.Linear(d_model, 1) for name in REG_CONCEPT_NAMES
        })

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        regs = z[:, 65:72, :]  # (B, 7, D)
        return {name: self.probes[name](regs[:, i, :]).squeeze(-1) for i, name in enumerate(REG_CONCEPT_NAMES)}

    @staticmethod
    def orthogonality_loss(z: torch.Tensor) -> torch.Tensor:
        regs = F.normalize(z[:, 65:72, :].float(), dim=-1)
        gram = torch.matmul(regs, regs.transpose(-1, -2))
        eye = torch.eye(7, device=z.device, dtype=gram.dtype).unsqueeze(0)
        return (gram - eye).pow(2).mean()

    @staticmethod
    @torch.no_grad()
    def extract_concept_targets(
        preds_root: Dict[str, torch.Tensor],
        v_mcts: torch.Tensor,
        root_var: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        sq_cls = preds_root["square_logits"].argmax(dim=-1)  # (B, 64): 0=empty, 1..6=own, 7..12=opp
        tac = preds_root["tactical_preds"].float()           # (B, 64, 4): own_atk, opp_atk, pin, hanging
        device = sq_cls.device

        # Exact material weights for classes 0..12
        mat_w = torch.tensor(
            [0.0, 1.0, 3.0, 3.2, 5.0, 9.0, 0.0, -1.0, -3.0, -3.2, -5.0, -9.0, 0.0],
            device=device,
        )
        material = mat_w[sq_cls].sum(dim=-1).clamp(-15.0, 15.0) / 15.0

        # Own king is class 6
        is_own_king = (sq_cls == 6).float()
        opp_atk_on_king = (tac[:, :, 1].clamp(0.0, 1.0) * is_own_king).sum(dim=-1)
        in_check_prob = torch.sigmoid(preds_root["check_logits"].float())
        king_safety = (1.0 - 0.5 * in_check_prob - 0.5 * opp_atk_on_king).clamp(0.0, 1.0)

        # Tactical tension: pins & hanging pieces (channels 2, 3)
        tactical_tension = torch.sigmoid(tac[:, :, 2:4]).mean(dim=(1, 2))

        # Center control: d4(27), e4(28), d5(35), e5(36)
        center_idx = torch.tensor([27, 28, 35, 36], device=device)
        center_diff = (tac[:, center_idx, 0] - tac[:, center_idx, 1]).mean(dim=-1).clamp(-1.0, 1.0)

        # Pawn structure: own pawns (1) - opp pawns (7)
        own_pawns = (sq_cls == 1).float().sum(dim=-1)
        opp_pawns = (sq_cls == 7).float().sum(dim=-1)
        pawn_structure = ((own_pawns - opp_pawns) / 8.0).clamp(-1.0, 1.0)

        # Piece coordination: own attack coverage over own pieces (1..6)
        own_pieces = ((sq_cls >= 1) & (sq_cls <= 6)).float()
        piece_coordination = (tac[:, :, 0].clamp(0.0, 1.0) * own_pieces).sum(dim=-1) / own_pieces.sum(dim=-1).clamp(min=1.0)

        # Search horizon: MCTS expected win prob adjusted by uncertainty
        search_horizon = (2.0 * v_mcts.float() - 1.0) * (1.0 - root_var.float().clamp(0.0, 0.5))

        return {
            "king_safety": king_safety,
            "material_initiative": material,
            "tactical_tension": tactical_tension,
            "center_control": center_diff,
            "pawn_structure": pawn_structure,
            "piece_coordination": piece_coordination.clamp(0.0, 1.0),
            "search_horizon": search_horizon.clamp(-1.0, 1.0),
        }
