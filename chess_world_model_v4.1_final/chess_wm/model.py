"""
Chess World Model v4.1 Final (3-Tier Spatial-Token Latent World Model).
Upgrades over v3 and initial v4 draft:
  - Clean 19-ch square & 16-ch [RULE] Encoder (zero dead channels from Lichess 4-field FENs).
  - Tier 3 ReasoningBrain (~29-30% params, Zero-Init Residual + optional Phase 2 Zero-Init
    3-dim draw-history gate for 50-move & 3-fold repetition).
  - Terminal-aware VoC Inference (`infer_voc`):
      * Checks `term_logits` (checkmate / stalemate / draw) at every latent unroll step and
        freezes terminal beams immediately at exact terminal value (0.995 / 0.005 / 0.5).
      * Uses final leaf value (instead of diluted path average) so traps revealed at ply 4-6
        are never masked by optimistic ply 1-2 evaluations.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig
from .action_space import ACTION_SRC, ACTION_DST, ACTION_PROMO, NUM_ACTIONS
from .layers import (
    RMSNorm,
    DynamicGeometricBias,
    GABTransformerBlock,
    PerspectiveInvolution,
    scale_gradient,
)
from .reasoning import ReasoningBrain


class RepresentationEncoder(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        self.sq_proj = nn.Linear(cfg.in_square_dim, cfg.d_model)
        self.sq_pos_emb = nn.Parameter(torch.randn(1, cfg.num_squares, cfg.d_model) * 0.02)
        self.sq_scale = nn.Parameter(torch.ones(1, cfg.num_squares, cfg.d_model))

        self.rule_proj = nn.Linear(cfg.in_rule_dim, cfg.d_model)
        self.rule_base = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.reg_tokens = nn.Parameter(torch.randn(1, cfg.num_registers, cfg.d_model) * 0.02)

        self.in_norm = RMSNorm(cfg.d_model)
        self.gab = DynamicGeometricBias(cfg.d_model, cfg.n_heads, cfg.total_tokens)
        self.blocks = nn.ModuleList([
            GABTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_enc_layers)
        ])
        self.out_norm = RMSNorm(cfg.d_model)

    def forward(self, square_feats: torch.Tensor, rule_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            square_feats: (B, 64, 19)
            rule_feats:   (B, 16)
        Returns:
            z0: (B, 72, d_model)
        """
        B = square_feats.shape[0]
        sq_tok = self.sq_proj(square_feats) * self.sq_scale + self.sq_pos_emb
        rule_tok = self.rule_proj(rule_feats).unsqueeze(1) + self.rule_base
        reg_tok = self.reg_tokens.expand(B, -1, -1)

        z = torch.cat([sq_tok, rule_tok, reg_tok], dim=1)
        z = self.in_norm(z)
        attn_bias = self.gab(z)
        for blk in self.blocks:
            z = blk(z, attn_bias)
        return self.out_norm(z)


class ActionLocalizedDynamics(nn.Module):
    """Pure (u, v, promo) latent transition with Asymmetric GLU, Jitter, and Exact Involution."""
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        self.register_buffer("action_src", torch.from_numpy(ACTION_SRC), persistent=False)
        self.register_buffer("action_dst", torch.from_numpy(ACTION_DST), persistent=False)
        self.register_buffer("action_promo", torch.from_numpy(ACTION_PROMO), persistent=False)

        self.action_emb = nn.Embedding(NUM_ACTIONS, D)
        self.promo_emb = nn.Embedding(4, D)
        self.role_src = nn.Parameter(torch.randn(D) * 0.02)
        self.role_dst = nn.Parameter(torch.randn(D) * 0.02)
        self.copy_src_to_dst = nn.Linear(D, D, bias=False)

        self.w_h = nn.Linear(D, D, bias=False)
        self.w_g = nn.Linear(D, D, bias=True)
        self.fuse_norm = RMSNorm(D)

        self.gab = DynamicGeometricBias(D, cfg.n_heads, cfg.total_tokens)
        self.blocks = nn.ModuleList([
            GABTransformerBlock(D, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_dyn_layers)
        ])
        self.out_norm = RMSNorm(D)
        self.involution = PerspectiveInvolution(D, cfg.total_tokens)

    def forward(
        self,
        z_t: torch.Tensor,
        action_id: torch.Tensor,
        add_jitter: Optional[bool] = None,
    ) -> torch.Tensor:
        B, T, D = z_t.shape
        use_jitter = self.training if add_jitter is None else add_jitter
        if use_jitter and self.cfg.jitter_sigma > 0.0:
            noise = (torch.rand_like(z_t) * 2.0 - 1.0) * self.cfg.jitter_sigma
            z_in = z_t + noise
        else:
            z_in = z_t

        u = self.action_src[action_id]
        v = self.action_dst[action_id]
        p = self.action_promo[action_id]

        a_ctx = self.action_emb(action_id).unsqueeze(1).expand(B, T, D).clone()
        p_vec = self.promo_emb(p)

        batch_idx = torch.arange(B, device=z_t.device)
        z_u = z_in[batch_idx, u, :]

        a_ctx[batch_idx, u, :] = a_ctx[batch_idx, u, :] + self.role_src + p_vec
        a_ctx[batch_idx, v, :] = (
            a_ctx[batch_idx, v, :] + self.role_dst + p_vec + self.copy_src_to_dst(z_u)
        )

        h = self.fuse_norm(self.w_h(z_in) * torch.sigmoid(self.w_g(a_ctx)))
        attn_bias = self.gab(h)
        for blk in self.blocks:
            h = blk(h, attn_bias)

        z_same_persp = self.out_norm(z_in + h)
        return self.involution(z_same_persp)


class BilinearActionHead(nn.Module):
    """Spatial Bilinear-to-1858 Gather Head with underpromotion additive bias."""
    def __init__(self, d_model: int, d_proj: int = 128):
        super().__init__()
        self.d_proj = d_proj
        self.scale = 1.0 / math.sqrt(d_proj)
        self.q_src = nn.Linear(d_model, d_proj, bias=False)
        self.k_dst = nn.Linear(d_model, d_proj, bias=False)
        self.promo_head = nn.Linear(d_model, 4, bias=True)

        self.register_buffer("action_src", torch.from_numpy(ACTION_SRC), persistent=False)
        self.register_buffer("action_dst", torch.from_numpy(ACTION_DST), persistent=False)
        self.register_buffer("action_promo", torch.from_numpy(ACTION_PROMO), persistent=False)
        self.register_buffer("is_underpromo", (torch.from_numpy(ACTION_PROMO) > 0).float(), persistent=False)

    def forward(self, z_board: torch.Tensor) -> torch.Tensor:
        q = self.q_src(z_board)
        k = self.k_dst(z_board)
        scores_64x64 = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        base_logits = scores_64x64[:, self.action_src, self.action_dst]
        promo_all = self.promo_head(z_board)
        promo_bias = promo_all[:, self.action_src, self.action_promo] * self.is_underpromo
        return base_logits + promo_bias


class HLGaussValueHead(nn.Module):
    """Attention-pooled HL-Gauss Distributional Value Head over Win Probability [0, 1]."""
    def __init__(self, d_model: int, num_bins: int = 64):
        super().__init__()
        self.num_bins = num_bins
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_bins),
        )
        bin_centers = torch.linspace(0.5 / num_bins, 1.0 - 0.5 / num_bins, num_bins)
        self.register_buffer("bin_centers", bin_centers, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.attn_score(z), dim=1)
        pooled = (z * weights).sum(dim=1)
        rule_tok = z[:, 64, :]
        return self.mlp(torch.cat([pooled, rule_tok], dim=-1))

    def expected_win_prob(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.bin_centers.to(probs.device)
        return (probs * centers).sum(dim=-1)

    def value_stats(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.bin_centers.to(probs.device)
        mean = (probs * centers).sum(dim=-1)
        var = (probs * (centers.unsqueeze(0) - mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
        return mean, torch.sqrt(var.clamp(min=1e-8))


class WDLHead(nn.Module):
    """G3 (spec §6.4): logit [thắng, hòa, thua] của bên đi. Phân biệt 'hòa chắc' với 'căng hai bên' ở cùng p = 0.5."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        pooled = (z * F.softmax(self.attn_score(z), dim=1)).sum(dim=1)
        return self.mlp(torch.cat([pooled, z[:, 64, :]], dim=-1))

    @staticmethod
    def expected_score(logits: torch.Tensor) -> torch.Tensor:
        p = F.softmax(logits.float(), dim=-1)
        return p[..., 0] + 0.5 * p[..., 1]


class VoCVolatilityHead(nn.Module):
    """Learned VoC Risk/Cliff Predictor supervised purely by Multi-PV |V_PV1 - V_PV2|."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, z_reason: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.attn_score(z_reason), dim=1)
        pooled = (z_reason * weights).sum(dim=1)
        reg_mean = z_reason[:, 65:, :].mean(dim=1)
        return self.mlp(torch.cat([pooled, reg_mean], dim=-1)).squeeze(-1)


class PredictionHeads(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        D = cfg.d_model
        # Strategic Heads (fed by Tier 3 ReasoningBrain)
        self.policy_head = BilinearActionHead(D, d_proj=128)
        self.value_head = HLGaussValueHead(D, cfg.num_value_bins)
        self.voc_head = VoCVolatilityHead(D)
        if cfg.use_wdl:
            self.wdl_head = WDLHead(D)

        # Physical Grounding Heads (fed directly by Tier 1/2 physical latent Z)
        self.legal_head = BilinearActionHead(D, d_proj=64)
        self.square_head = nn.Linear(D, cfg.num_square_classes)
        self.tactical_head = nn.Linear(D, 4)
        self.castling_head = nn.Linear(D, 4)
        self.ep_head = nn.Linear(D, 9)
        self.check_head = nn.Linear(D, 1)
        self.term_head = nn.Linear(D, 4)  # 0=ongoing, 1=checkmate(side mated), 2=stalemate, 3=draw

    def forward(
        self,
        z_phys: torch.Tensor,
        z_reason: Optional[torch.Tensor] = None,
        include_policy_value: bool = True,
        include_voc: bool = False,
        include_aux: bool = True,
        include_wdl: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}

        if include_policy_value or include_voc:
            zr = z_phys if z_reason is None else z_reason
            if include_policy_value:
                out["policy_logits"] = self.policy_head(zr[:, :64, :])
                out["value_logits"] = self.value_head(zr)
            if include_wdl:
                out["wdl_logits"] = self.wdl_head(zr)
            if include_voc:
                out["voc_vol_logit"] = self.voc_head(zr)

        if include_aux:
            z_board = z_phys[:, :64, :]
            z_rule = z_phys[:, 64, :]
            out["legal_logits"] = self.legal_head(z_board)
            out["square_logits"] = self.square_head(z_board)
            out["tactical_preds"] = self.tactical_head(z_board)
            out["castling_logits"] = self.castling_head(z_rule)
            out["ep_logits"] = self.ep_head(z_rule)
            out["check_logits"] = self.check_head(z_rule).squeeze(-1)
            out["term_logits"] = self.term_head(z_rule)

        return out


class ChessWorldModelV4(nn.Module):
    """
    3-Tier Chess World Model v4.1 Final:
      1. self.encoder   (Tier 1 Perception — 19ch sq / 16ch rule)
      2. self.dynamics  (Tier 2 Physics — pure action transition)
      3. self.reasoning (Tier 3 Reasoning Brain — ~29-30% params, Zero-Init Residual)
      4. self.heads     (Strategic + Grounding + VoC Heads)
    """
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = RepresentationEncoder(cfg)
        self.dynamics = ActionLocalizedDynamics(cfg)
        self.reasoning = ReasoningBrain(cfg)
        self.heads = PredictionHeads(cfg)

    def set_grad_checkpointing(self, enabled=True) -> int:
        """enabled: True/'all' = mọi block; 'brain' = chỉ ReasoningBrain; 'dyn_brain' = Dynamics + Brain; False/'none' = tắt."""
        scope = {True: "all", False: "none"}.get(enabled, enabled)
        parts = {"all": (self.encoder, self.dynamics, self.reasoning), "dyn_brain": (self.dynamics, self.reasoning),
                 "brain": (self.reasoning,), "none": ()}[scope]
        for m in self.modules():
            if isinstance(m, GABTransformerBlock):
                m.grad_checkpointing = False
        n = 0
        for part in parts:
            for m in part.modules():
                if isinstance(m, GABTransformerBlock):
                    m.grad_checkpointing = True
                    n += 1
        return n

    def encode(self, square_feats: torch.Tensor, rule_feats: torch.Tensor) -> torch.Tensor:
        return self.encoder(square_feats, rule_feats)

    def step(
        self,
        z_t: torch.Tensor,
        action_id: torch.Tensor,
        add_jitter: Optional[bool] = None,
    ) -> torch.Tensor:
        return self.dynamics(z_t, action_id, add_jitter=add_jitter)

    def reason(
        self,
        z_phys: torch.Tensor,
        history_feats: Optional[torch.Tensor] = None,
        rounds: int = 1,
    ) -> torch.Tensor:
        return self.reasoning(z_phys, history_feats=history_feats, rounds=rounds)

    def predict(
        self,
        z_phys: torch.Tensor,
        history_feats: Optional[torch.Tensor] = None,
        include_policy_value: bool = True,
        include_voc: bool = False,
        include_aux: bool = True,
        rounds: int = 1,
        include_wdl: bool = False,
    ) -> Dict[str, torch.Tensor]:
        z_reason = (self.reason(z_phys, history_feats=history_feats, rounds=rounds)
                    if (include_policy_value or include_voc) else None)
        return self.heads(
            z_phys,
            z_reason=z_reason,
            include_policy_value=include_policy_value,
            include_voc=include_voc,
            include_aux=include_aux,
            include_wdl=include_wdl,
        )

    def forward_play(self, sq_feats: torch.Tensor, rule_feats: torch.Tensor, rounds: int) -> Dict[str, torch.Tensor]:
        """G3: policy/value/WDL trên bàn cờ THẬT sau từng vòng Brain (đúng đường mà search dùng, không qua Dynamics).
        Mọi đầu ra có dạng (rounds, B, ...)."""
        states = self.reasoning(self.encode(sq_feats, rule_feats), rounds=rounds, all_rounds=True)
        z = torch.cat(states, 0)
        out = self.heads(z, z_reason=z, include_policy_value=True, include_voc=False, include_aux=False,
                         include_wdl=self.cfg.use_wdl)
        return {k: v.view(rounds, sq_feats.shape[0], -1) for k, v in out.items()}

    def forward_phase1(
        self,
        sq_feats_0: torch.Tensor,
        rule_feats_0: torch.Tensor,
        pv_actions: torch.Tensor,
        off_pv_actions: Optional[torch.Tensor] = None,
        batched: bool = True,
        brain_picks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, object]:
        """Full Phase 1 v4.1 forward pass over PV1 (K steps) and Off-PV refutation (K_off steps).

        batched=True (mặc định) cho kết quả toán học y hệt batched=False nhưng gọi GPU ít hơn nhiều:
          - nhánh PV và nhánh Off-PV đi chung một lệnh Dynamics mỗi bước (batch 2B);
          - ReasoningBrain + mọi head chạy MỘT lần trên cả 13 trạng thái (batch 13B) thay vì 13 lần.
        Mọi lớp đều xử lý từng mẫu độc lập (RMSNorm theo token, GAB/attention theo mẫu) nên gộp batch không đổi kết quả.

        brain_picks=(pv_idx, off_idx) (mỗi tensor (B,), từ `sample_brain_picks`): ReasoningBrain + head chiến lược
        chỉ chạy trên 5 trạng thái/mẫu — t=0, t=1, Off-PV m=0, cộng 1 trạng thái PV sâu (t = 2 + pv_idx) và
        1 trạng thái Off-PV sâu (m = 1 + off_idx) chọn ngẫu nhiên theo từng mẫu — thay vì cả 13. Head vật lý vẫn
        chạy trên đủ 13 trạng thái. Loss nhân trọng số importance nên kỳ vọng gradient = bản đủ 13 trạng thái.
        brain_picks=None: chạy Brain trên đủ 13 trạng thái (dùng cho validation).
        """
        if not batched:
            return self._forward_phase1_loop(sq_feats_0, rule_feats_0, pv_actions, off_pv_actions)
        B = sq_feats_0.shape[0]
        K = pv_actions.shape[1]
        grad_scale = self.cfg.dynamics_grad_scale if self.training else 1.0
        if off_pv_actions is not None and off_pv_actions.ndim == 1:
            off_pv_actions = off_pv_actions.unsqueeze(1)
        K_off = 0 if off_pv_actions is None else off_pv_actions.shape[1]

        z_0 = self.encode(sq_feats_0, rule_feats_0)
        latents = [z_0]
        off_pv_latents: List[torch.Tensor] = []
        z_pv, z_off = z_0, z_0
        for i in range(max(K, K_off)):
            run_pv, run_off = i < K, i < K_off
            if run_pv and run_off:
                z_out = self.step(torch.cat([z_pv, z_off], 0), torch.cat([pv_actions[:, i], off_pv_actions[:, i]], 0))
                z_pv_next, z_off_next = z_out[:B], z_out[B:]
            else:
                z_pv_next = self.step(z_pv, pv_actions[:, i]) if run_pv else None
                z_off_next = self.step(z_off, off_pv_actions[:, i]) if run_off else None
            if run_pv:
                latents.append(z_pv_next)
                z_pv = scale_gradient(z_pv_next, grad_scale)
            if run_off:
                off_pv_latents.append(z_off_next)
                z_off = scale_gradient(z_off_next, grad_scale)

        states = latents + off_pv_latents
        z_all = torch.cat(states, 0)

        if brain_picks is None:
            z_reason = self.reason(z_all)
            out_all = self.heads(z_all, z_reason=z_reason, include_policy_value=True, include_voc=False, include_aux=True)
            voc_root = self.heads.voc_head(z_reason[:B])
            chunks = {k: v.split(B, 0) for k, v in out_all.items()}
            preds_all = [{k: chunks[k][s] for k in chunks} for s in range(len(states))]
            preds_all[0]["voc_vol_logit"] = voc_root
            return {
                "latents": latents,
                "preds": preds_all[: K + 1],
                "off_pv_latents": off_pv_latents,
                "off_pv_preds": preds_all[K + 1:],
            }

        # --- Brain trên tập trạng thái đã chọn ---
        aux_all = self.heads(z_all, include_policy_value=False, include_voc=False, include_aux=True)
        chunks = {k: v.split(B, 0) for k, v in aux_all.items()}
        preds_all = [{k: chunks[k][s] for k in chunks} for s in range(len(states))]

        ar = torch.arange(B, device=z_0.device)
        strat = [latents[0]]
        if K >= 1:
            strat.append(latents[1])
        if K_off >= 1:
            strat.append(off_pv_latents[0])
        pv_idx, off_idx = brain_picks
        has_pv_deep, has_off_deep = K >= 2, K_off >= 2
        if has_pv_deep:
            strat.append(torch.stack(latents[2:], 0)[pv_idx.long(), ar])          # t = 2 + pv_idx
        if has_off_deep:
            strat.append(torch.stack(off_pv_latents[1:], 0)[off_idx.long(), ar])  # m = 1 + off_idx
        z_strat = torch.cat(strat, 0)
        z_reason = self.reason(z_strat)
        out_s = self.heads(z_strat, z_reason=z_reason, include_policy_value=True, include_voc=False, include_aux=False)
        sc = {k: v.split(B, 0) for k, v in out_s.items()}
        slot = 0

        def take():
            nonlocal slot
            d = {k: sc[k][slot] for k in sc}
            slot += 1
            return d

        preds_all[0].update(take())
        preds_all[0]["voc_vol_logit"] = self.heads.voc_head(z_reason[:B])
        if K >= 1:
            preds_all[1].update(take())
        if K_off >= 1:
            preds_all[K + 1].update(take())
        result = {
            "latents": latents,
            "preds": preds_all[: K + 1],
            "off_pv_latents": off_pv_latents,
            "off_pv_preds": preds_all[K + 1:],
            "brain_picks": (pv_idx, off_idx),
        }
        if has_pv_deep:
            result["pv_deep_pred"] = take()
        if has_off_deep:
            result["off_deep_pred"] = take()
        return result

    def _forward_phase1_loop(
        self,
        sq_feats_0: torch.Tensor,
        rule_feats_0: torch.Tensor,
        pv_actions: torch.Tensor,
        off_pv_actions: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Bản tham chiếu từng trạng thái một (chậm) — dùng để kiểm chứng bản batched."""
        K = pv_actions.shape[1]
        grad_scale = self.cfg.dynamics_grad_scale if self.training else 1.0

        z_0 = self.encode(sq_feats_0, rule_feats_0)
        latents = [z_0]
        preds = [
            self.predict(
                z_0,
                include_policy_value=True,
                include_voc=True,
                include_aux=True,
            )
        ]

        z_curr = z_0
        for t in range(K):
            z_next = self.step(z_curr, pv_actions[:, t])
            latents.append(z_next)
            preds.append(
                self.predict(
                    z_next,
                    include_policy_value=True,
                    include_voc=False,
                    include_aux=True,
                )
            )
            z_curr = scale_gradient(z_next, grad_scale)

        off_pv_latents: List[torch.Tensor] = []
        off_pv_preds: List[Dict[str, torch.Tensor]] = []
        if off_pv_actions is not None:
            if off_pv_actions.ndim == 1:
                off_pv_actions = off_pv_actions.unsqueeze(1)
            K_off = off_pv_actions.shape[1]
            z_off = z_0
            for m in range(K_off):
                z_off_next = self.step(z_off, off_pv_actions[:, m])
                off_pv_latents.append(z_off_next)
                off_pv_preds.append(
                    self.predict(
                        z_off_next,
                        include_policy_value=True,
                        include_voc=False,
                        include_aux=True,
                    )
                )
                z_off = scale_gradient(z_off_next, grad_scale)

        return {
            "latents": latents,
            "preds": preds,
            "off_pv_latents": off_pv_latents,
            "off_pv_preds": off_pv_preds,
        }

    def forward(
        self,
        sq_feats_0: torch.Tensor,
        rule_feats_0: torch.Tensor,
        pv_actions: torch.Tensor,
        off_pv_actions: Optional[torch.Tensor] = None,
        brain_picks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, object]:
        return self.forward_phase1(
            sq_feats_0,
            rule_feats_0,
            pv_actions,
            off_pv_actions=off_pv_actions,
            brain_picks=brain_picks,
        )

    @torch.no_grad()
    def infer_voc(
        self,
        sq_feats_0: torch.Tensor,
        rule_feats_0: torch.Tensor,
        legal_mask: torch.Tensor,
        history_feats: Optional[torch.Tensor] = None,
        top_m: Optional[int] = None,
        max_depth: Optional[int] = None,
    ) -> Dict[str, object]:
        """
        Terminal-Aware Adaptive Value-of-Computation (VoC) Test-Time Inference:
          - Recall-first 3-signal early-exit gate (HL-Gauss std, learned u_vol, Policy margin).
          - Parallel Top-M latent rollout up to `max_depth` plies on GPU.
          - Checks `term_logits` at every step: immediately freezes terminal beams
            (checkmate -> 0.995/0.005, draw -> 0.5) and uses FINAL LEAF VALUE rather than
            a diluted path average so deep ply 4-6 traps are never washed out.
        """
        was_training = self.training
        self.eval()

        B = sq_feats_0.shape[0]
        device = sq_feats_0.device
        M = top_m if top_m is not None else self.cfg.voc_top_m
        D_max = max_depth if max_depth is not None else self.cfg.voc_max_depth
        legal_bool = legal_mask.bool()

        z_0 = self.encode(sq_feats_0, rule_feats_0)
        root_pred = self.predict(
            z_0,
            history_feats=history_feats,
            include_policy_value=True,
            include_voc=True,
            include_aux=False,
        )

        masked_logits = root_pred["policy_logits"].float().masked_fill(~legal_bool, -1e9)
        probs = F.softmax(masked_logits, dim=-1)

        root_val, root_std = self.heads.value_head.value_stats(root_pred["value_logits"])
        root_u_vol = torch.sigmoid(root_pred["voc_vol_logit"].float())

        top2_probs, _ = probs.topk(k=min(2, probs.shape[-1]), dim=-1)
        root_margin = (top2_probs[:, 0] - top2_probs[:, 1]) if top2_probs.shape[-1] == 2 else torch.ones_like(root_val)

        is_calm = (
            (root_std < self.cfg.voc_std_thresh)
            & (root_u_vol < self.cfg.voc_vol_thresh)
            & (root_margin >= self.cfg.voc_policy_margin_thresh)
        )
        num_legal = legal_bool.sum(dim=-1)
        voc_triggered = (~is_calm) & (num_legal > 1)

        chosen_action = masked_logits.argmax(dim=-1)
        chosen_value = root_val.clone()
        depth_used = torch.zeros(B, dtype=torch.long, device=device)

        k_cand = min(M, int(num_legal.max().item()))
        cand_probs, cand_actions = probs.topk(k=k_cand, dim=-1)
        cand_values = root_val.unsqueeze(-1).expand(B, k_cand).clone()

        if voc_triggered.any() and D_max >= 1 and k_cand >= 2:
            trig_idx = torch.nonzero(voc_triggered, as_tuple=False).squeeze(-1)
            Bt = trig_idx.shape[0]
            z_sub = z_0[trig_idx]
            c_acts = cand_actions[trig_idx]
            c_probs = cand_probs[trig_idx]

            N_beam = Bt * k_cand
            z_beam = z_sub.unsqueeze(1).expand(Bt, k_cand, -1, -1).reshape(
                N_beam, self.cfg.total_tokens, self.cfg.d_model
            )
            a_beam = c_acts.reshape(N_beam)

            # Mỗi thế cờ dừng ĐỘC LẬP (giống hệt khi chạy riêng lẻ) => batch nhiều ván không đổi kết quả.
            # Chỉ chạy GPU cho các nhánh còn hoạt động.
            beam_done = torch.zeros(N_beam, dtype=torch.bool, device=device)
            beam_root_val = torch.full((N_beam,), 0.5, dtype=torch.float32, device=device)
            pos_of_beam = torch.arange(Bt, device=device).repeat_interleave(k_cand)
            pos_depth = torch.zeros(Bt, dtype=torch.long, device=device)
            z_beam = z_beam.clone()
            a_beam = a_beam.clone()
            std_stop = self.cfg.voc_std_thresh * 0.70

            for d in range(1, D_max + 1):
                act_idx = torch.nonzero(~beam_done, as_tuple=False).squeeze(-1)
                if act_idx.numel() == 0:
                    break
                z_new = self.step(z_beam[act_idx], a_beam[act_idx], add_jitter=False)
                pred_d = self.predict(z_new, include_policy_value=True, include_voc=False, include_aux=True)
                v_d, std_d = self.heads.value_head.value_stats(pred_d["value_logits"])
                # Even ply d -> root player's turn; odd ply d -> opponent's turn
                root_v_d = v_d if (d % 2 == 0) else (1.0 - v_d)

                term_cls = pred_d["term_logits"].argmax(dim=-1)
                is_mate_now = (term_cls == 1)
                is_draw_now = (term_cls == 2) | (term_cls == 3)
                # Side-to-move is mated -> opponent just delivered checkmate!
                mate_root_v = torch.full_like(root_v_d, 0.005 if (d % 2 == 0) else 0.995)
                step_val = torch.where(is_mate_now, mate_root_v,
                                       torch.where(is_draw_now, torch.full_like(root_v_d, 0.5), root_v_d))
                beam_root_val[act_idx] = step_val.float()
                now_done = is_mate_now | is_draw_now
                beam_done[act_idx] = now_done
                z_beam[act_idx] = z_new.to(z_beam.dtype)

                pos_act = pos_of_beam[act_idx]
                pos_depth[pos_act] = d
                # Dừng sớm theo TỪNG thế cờ: std TB của các nhánh còn chạy của thế đó < ngưỡng (từ ply 2)
                if d >= 2:
                    alive = ~now_done
                    s_sum = torch.zeros(Bt, device=device).index_add_(0, pos_act, (std_d.float() * alive))
                    s_cnt = torch.zeros(Bt, device=device).index_add_(0, pos_act, alive.float())
                    stop_pos = (s_cnt > 0) & (s_sum / s_cnt.clamp(min=1.0) < std_stop)
                    beam_done |= stop_pos[pos_of_beam]

                # Select next greedy legal action in latent space for next ply
                if d < D_max:
                    pred_legal = pred_d["legal_logits"] > 0.0
                    has_any = pred_legal.any(dim=-1, keepdim=True)
                    p_logits = pred_d["policy_logits"].float()
                    p_masked = torch.where(has_any, p_logits.masked_fill(~pred_legal, -1e9), p_logits)
                    a_beam[act_idx] = p_masked.argmax(dim=-1)

            q_beam = beam_root_val.view(Bt, k_cand)
            valid_cand = c_probs > 1e-8
            prior_bonus = self.cfg.voc_prior_blend * torch.log(c_probs.clamp(min=1e-6))
            score = (q_beam + prior_bonus).masked_fill(~valid_cand, -1e9)
            best_m = score.argmax(dim=-1)

            chosen_action[trig_idx] = c_acts[torch.arange(Bt, device=device), best_m]
            chosen_value[trig_idx] = q_beam[torch.arange(Bt, device=device), best_m]
            cand_values[trig_idx] = q_beam
            depth_used[trig_idx] = pos_depth

        if was_training:
            self.train()

        return {
            "action_id": chosen_action,
            "win_prob": chosen_value,
            "voc_triggered": voc_triggered,
            "depth_used": depth_used,
            "root_std": root_std,
            "root_u_vol": root_u_vol,
            "root_margin": root_margin,
            "candidate_actions": cand_actions,
            "candidate_values": cand_values,
        }

    def configure_phase2_rl(self, freeze_grounding_heads: bool = True) -> Dict[str, int]:
        """
        Phase 2 RL Discipline:
          - FREEZE Tier 1 (Encoder) + Tier 2 (Dynamics) + Grounding Heads 100%.
          - UNFREEZE Tier 3 (ReasoningBrain ~29-30% params + Zero-Init history_proj) +
            Strategic Heads (policy_head, value_head, voc_head).
        """
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        for p in self.dynamics.parameters():
            p.requires_grad_(False)
        self.encoder.eval()
        self.dynamics.eval()

        for p in self.reasoning.parameters():
            p.requires_grad_(True)

        strategic_names = ("policy_head", "value_head", "voc_head")
        for name, module in self.heads.named_children():
            req = True if (name in strategic_names or not freeze_grounding_heads) else False
            for p in module.parameters():
                p.requires_grad_(req)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}

    def count_parameters(self) -> Dict[str, int]:
        enc = sum(p.numel() for p in self.encoder.parameters())
        dyn = sum(p.numel() for p in self.dynamics.parameters())
        rsn = sum(p.numel() for p in self.reasoning.parameters())
        hds = sum(p.numel() for p in self.heads.parameters())
        tot = enc + dyn + rsn + hds
        return {
            "encoder": enc,
            "dynamics": dyn,
            "reasoning": rsn,
            "heads": hds,
            "total": tot,
            "reasoning_pct": round(100.0 * rsn / max(1, tot), 2),
        }
