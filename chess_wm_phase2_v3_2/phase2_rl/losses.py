from __future__ import annotations
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_wm import ChessWorldModelV3
from .config import Phase2Config
from .pondering import ConceptBottleneckProbes, LatentPonderingModule
from .utils import hl_gauss_targets, hl_gauss_stats


def apply_asymmetric_physics_freeze(model: ChessWorldModelV3, cfg: Phase2Config) -> Dict[str, int]:
    if cfg.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False

    if cfg.freeze_dynamics:
        for p in model.dynamics.parameters():
            p.requires_grad = False
        if cfg.unfreeze_last_dyn_layers > 0:
            for blk in model.dynamics.blocks[-cfg.unfreeze_last_dyn_layers:]:
                for p in blk.parameters():
                    p.requires_grad = True

    if cfg.freeze_aux_heads:
        for m in [
            model.heads.legal_head,
            model.heads.square_head,
            model.heads.tactical_head,
            model.heads.castling_head,
            model.heads.ep_head,
            model.heads.check_head,
            model.heads.term_head,
        ]:
            for p in m.parameters():
                p.requires_grad = False

    for p in model.heads.policy_head.parameters():
        p.requires_grad = True
    for p in model.heads.value_head.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {"trainable": trainable, "frozen": frozen}


class Phase2Loss(nn.Module):
    def __init__(self, cfg: Phase2Config):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        model: ChessWorldModelV3,
        ref_model: ChessWorldModelV3,
        batch: Dict[str, torch.Tensor],
        ponder_mod: Optional[LatentPonderingModule] = None,
        concept_probes: Optional[ConceptBottleneckProbes] = None,
    ) -> Dict[str, torch.Tensor]:
        sq_feats = batch["sq_feats"]
        rule_feats = batch["rule_feats"]
        pi_mcts = batch["pi_mcts"]
        v_target = batch["v_target"]
        root_var = batch["root_var"]
        surprise_w = batch["surprise_w"]
        pv_action0 = batch["pv_action0"]

        with torch.set_grad_enabled(not self.cfg.freeze_encoder):
            z0 = model.encode(sq_feats, rule_feats)

        z_think = ponder_mod(z0, self.cfg.ponder_steps) if (ponder_mod is not None and self.cfg.enable_pondering) else z0

        preds = model.predict(z_think, include_policy_value=True, include_aux=True)
        pol_logits = preds["policy_logits"].float()
        val_logits = preds["value_logits"].float()

        log_p = F.log_softmax(pol_logits, dim=-1)
        per_sample_pol = -(pi_mcts.float() * log_p).sum(dim=-1)
        w_norm = surprise_w.float() / surprise_w.float().mean().clamp(min=1e-6)
        loss_pol = (per_sample_pol * w_norm).mean()

        v_soft = hl_gauss_targets(v_target, self.cfg.num_value_bins, self.cfg.hl_gauss_sigma_ratio)
        per_sample_val = -(v_soft * F.log_softmax(val_logits, dim=-1)).sum(dim=-1)
        loss_val = (per_sample_val * w_norm).mean()

        with torch.no_grad():
            z0_ref = ref_model.encode(sq_feats, rule_feats)
            ref_preds = ref_model.predict(z0_ref, include_policy_value=True, include_aux=False)
            ref_log_p = F.log_softmax(ref_preds["policy_logits"].float(), dim=-1)
        p_curr = F.softmax(pol_logits, dim=-1)
        loss_kl = (p_curr * (log_p - ref_log_p)).sum(dim=-1).mean()

        z1 = model.step(z_think, pv_action0, add_jitter=False)
        preds_1 = model.predict(z1, include_policy_value=True, include_aux=False)
        bin_centers = model.heads.value_head.bin_centers
        v0_exp, _, _ = hl_gauss_stats(val_logits, bin_centers)
        v1_exp, _, _ = hl_gauss_stats(preds_1["value_logits"], bin_centers)
        loss_symp = (v0_exp + v1_exp - 1.0).pow(2).mean()

        loss_concept = torch.zeros((), device=sq_feats.device)
        loss_ortho = torch.zeros((), device=sq_feats.device)
        if concept_probes is not None:
            c_preds = concept_probes(z_think)
            c_targets = ConceptBottleneckProbes.extract_concept_targets(preds, v_target, root_var)
            for name, tgt in c_targets.items():
                loss_concept = loss_concept + F.smooth_l1_loss(c_preds[name].float(), tgt.float())
            loss_concept = loss_concept / len(c_targets)
            loss_ortho = ConceptBottleneckProbes.orthogonality_loss(z_think)

        total = (
            loss_pol
            + loss_val
            + self.cfg.kl_beta * loss_kl
            + self.cfg.symplectic_weight * loss_symp
            + self.cfg.reg_concept_weight * loss_concept
            + self.cfg.reg_ortho_weight * loss_ortho
        )

        return {
            "total": total,
            "policy": loss_pol.detach(),
            "value": loss_val.detach(),
            "kl": loss_kl.detach(),
            "symplectic": loss_symp.detach(),
            "concept": loss_concept.detach(),
            "ortho": loss_ortho.detach(),
        }
