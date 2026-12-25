"""ChessModelV5: Full V5 Breakthrough Architecture combining Parts 1 & 2."""
from __future__ import annotations
from dataclasses import asdict
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import V5Config
from .heads import (
    BilinearActionHead,
    ConceptsHead,
    FutureBoardHead,
    HLGaussValueHead,
    IntentGraph,
    MovesLeftHead,
    ShortTermHead,
    MoveReasoningHead,
    MultiMoveHead,
    ProphylaxisThreatModule,
    WDLHead,
)
from .layers import BiasRefresh, ChessformerAttackBias, RMSNorm, SwiGLU, V5CoreBlock


class ChessModelV5(nn.Module):
    def __init__(self, cfg: V5Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        T = cfg.total_tokens

        # Input embeddings [W]
        self.sq_proj = nn.Linear(cfg.in_square_dim, D)
        self.sq_pos = nn.Parameter(torch.randn(1, 64, D) * 0.02)
        self.sq_proj_hist = nn.Linear(cfg.in_hist_dim, D) if cfg.use_history else None
        if self.sq_proj_hist is not None:
            nn.init.zeros_(self.sq_proj_hist.weight)
            nn.init.zeros_(self.sq_proj_hist.bias)

        self.rule_proj = nn.Linear(cfg.in_rule_dim, D)
        self.reg = nn.Parameter(torch.randn(1, cfg.num_registers, D) * 0.02)
        self.in_norm = RMSNorm(D)

        # Bias [V + A]
        self.bias_net = ChessformerAttackBias(
            d_model=D,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_sq_layers,
            total_tokens=T,
            gab_mode=cfg.gab_mode,
            gab_per_layer=cfg.gab_per_layer,
            d_gab_sq=cfg.d_gab_sq,
            d_gab_basis=cfg.d_gab_basis,
            use_attack_bias=cfg.use_attack_bias,
            n_atk_channels=cfg.n_atk_channels,
        )

        # Depth-uP residual scaling [AG]
        res_scale = 1.0 / math.sqrt(cfg.depth_mult) if cfg.use_mup else 1.0

        # Square Backbone [AE, AC, AD] (li == 0 captures v1 without unused v_mix param for clean DDP)
        self.blocks = nn.ModuleList([
            V5CoreBlock(
                d_model=D,
                n_heads=cfg.n_heads,
                d_ff=cfg.d_ff,
                use_gated_attn=cfg.use_gated_attn,
                use_value_residual=(cfg.use_value_residual and li > 0),
                res_scale=res_scale,
            )
            for li in range(cfg.n_sq_layers)
        ])

        # Prophylaxis circuit [F]
        assert cfg.threat_mode in ("none", "aux", "feedback")
        self.threat_layer_idx = min(cfg.threat_layer_idx, max(0, cfg.n_sq_layers - 1))
        self.threat_mod = (
            ProphylaxisThreatModule(D, feedback=(cfg.threat_mode == "feedback"))
            if cfg.threat_mode != "none"
            else None
        )

        # Mắt mở từng tầng + đồ thị ý định: cộng thêm vào bản đồ chú ý, khởi tạo 0 (đầu ra lúc đầu y hệt)
        assert not cfg.use_bias_refresh or cfg.gab_mode == "chessformer"
        self.refresh = nn.ModuleList([
            BiasRefresh(D, cfg.n_heads, self.bias_net.num_geo + cfg.d_gab_basis, cfg.d_refresh_sq, cfg.d_refresh_hidden)
            for _ in range(cfg.n_sq_layers - 1)
        ]) if cfg.use_bias_refresh else None
        assert not cfg.use_intent or 0 < cfg.intent_layer < cfg.n_sq_layers
        self.intent = IntentGraph(D, cfg.n_heads, cfg.n_sq_layers - cfg.intent_layer, cfg.policy_proj, min(64, cfg.policy_proj)) if cfg.use_intent else None

        self.out_norm = RMSNorm(D)

        # Inference heads
        self.policy_head = BilinearActionHead(D, cfg.policy_proj)
        self.wdl_head = WDLHead(D)
        self.value_head = HLGaussValueHead(D, cfg.value_bins)
        self.mlh_head = MovesLeftHead(D) if cfg.use_moves_left else None

        # Phần cộng thêm vào policy (đã detach): k_dst = 0 => lúc đầu giống hệt policy chính
        self.opt_head = BilinearActionHead(D, cfg.policy_proj) if cfg.use_optimistic else None

        self.move_head = (
            MoveReasoningHead(
                d_model=D,
                d_move=cfg.d_move,
                n_move_heads=cfg.n_move_heads,
                d_ff_move=cfg.d_ff_move,
                move_feat_dim=cfg.move_feat_dim,
                res_scale=res_scale,
            )
            if cfg.use_move_reasoning
            else None
        )

        # Train-only Auxiliary Heads [E, Q, Z]
        aux = {}
        if cfg.use_future_head:
            aux["future"] = FutureBoardHead(D)
        if cfg.use_multimove_head:
            aux["multimove"] = MultiMoveHead(D, d_proj=min(64, cfg.policy_proj))
        if cfg.use_concepts_head:
            aux["concepts"] = ConceptsHead(D)
        if cfg.use_soft_policy:
            aux["soft_policy"] = BilinearActionHead(D, cfg.policy_proj)
        if cfg.use_optimistic:
            aux["st"] = ShortTermHead(D)
            for w in (self.opt_head.k_dst.weight, self.opt_head.promo_head.weight, self.opt_head.promo_head.bias):
                nn.init.zeros_(w)
        self.aux_heads = nn.ModuleDict(aux)

        if cfg.use_mup:
            self.apply_mup_init()

    def apply_mup_init(self) -> None:
        """
        Apply width-aware uP init [AG] to hidden & head matrices while strictly preserving
        all zero-initialized parameters for Step-0 identity.
        """
        m_w = max(self.cfg.width_mult, 1e-6)
        std_hidden = 0.02 / math.sqrt(m_w)
        std_head = 0.02 / m_w

        # Input projections: N(0, 0.02) matching sq_pos / reg (keep sq_proj_hist zero-init)
        for lin in (self.sq_proj, self.rule_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        # Re-init backbone 2D hidden Linear layers (skip zero-init gates and GAB final output)
        for blk in self.blocks:
            for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_o, blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
                nn.init.normal_(lin.weight, mean=0.0, std=std_hidden)

        if self.move_head is not None:
            mh = self.move_head
            for lin in (
                mh.in_proj,
                mh.w_qc, mh.w_kc, mh.w_vc, mh.w_oc,
                mh.w_qs, mh.w_ks, mh.w_vs, mh.w_os,
                mh.ffn.w_gate, mh.ffn.w_up, mh.ffn.w_down,
            ):
                nn.init.normal_(lin.weight, mean=0.0, std=std_hidden)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            nn.init.normal_(mh.q_wdl_head.weight, mean=0.0, std=std_head)
            nn.init.zeros_(mh.q_wdl_head.bias)

        # Output heads
        for lin in (self.policy_head.q_src, self.policy_head.k_dst, self.policy_head.promo_head):
            nn.init.normal_(lin.weight, mean=0.0, std=std_head)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        for head in (self.wdl_head, self.value_head):
            nn.init.normal_(head.attn_score.weight, mean=0.0, std=std_head)
            for idx, mod in enumerate(head.mlp):
                if isinstance(mod, nn.Linear):
                    is_out = idx == len(head.mlp) - 1
                    nn.init.normal_(mod.weight, mean=0.0, std=std_head if is_out else std_hidden)
                    nn.init.zeros_(mod.bias)

        # GAB dynamic MLP hidden layer (keep final output zero-init)
        if hasattr(self.bias_net, "dyn_mlp"):
            lin0 = self.bias_net.dyn_mlp[0]
            if isinstance(lin0, nn.Linear):
                nn.init.normal_(lin0.weight, mean=0.0, std=std_hidden)
                if lin0.bias is not None:
                    nn.init.zeros_(lin0.bias)

        # Prophylaxis threat heads [F] (keep gate.alpha zero-init)
        if self.threat_mod is not None:
            for lin in (self.threat_mod.src_head, self.threat_mod.dst_head):
                nn.init.normal_(lin.weight, mean=0.0, std=std_head)
                nn.init.zeros_(lin.bias)

        # Train-only Aux Heads [E, Q, Z]
        if "future" in self.aux_heads:
            fh = self.aux_heads["future"]
            for lin in (fh.sq_head, fh.kp_head, fh.attn_score):
                nn.init.normal_(lin.weight, mean=0.0, std=std_head)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            for idx, mod in enumerate(fh.surv_head):
                if isinstance(mod, nn.Linear):
                    is_out = idx == len(fh.surv_head) - 1
                    nn.init.normal_(mod.weight, mean=0.0, std=std_head if is_out else std_hidden)
                    nn.init.zeros_(mod.bias)
        if "multimove" in self.aux_heads:
            for h in self.aux_heads["multimove"].heads:
                for lin in (h.q_src, h.k_dst, h.promo_head):
                    nn.init.normal_(lin.weight, mean=0.0, std=std_head)
                    if lin.bias is not None:
                        nn.init.zeros_(lin.bias)
        if "concepts" in self.aux_heads:
            ch = self.aux_heads["concepts"]
            for lin in (ch.attn_score, ch.spatial_head):
                nn.init.normal_(lin.weight, mean=0.0, std=std_head)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            for idx, mod in enumerate(ch.global_head):
                if isinstance(mod, nn.Linear):
                    is_out = idx == len(ch.global_head) - 1
                    nn.init.normal_(mod.weight, mean=0.0, std=std_head if is_out else std_hidden)
                    nn.init.zeros_(mod.bias)

    @property
    def output_logit_scale(self) -> float:
        return 1.0

    def forward(
        self,
        sq_cur: torch.Tensor,
        rule_feats: torch.Tensor,
        sq_hist: Optional[torch.Tensor] = None,
        atk_bits: Optional[torch.Tensor] = None,
        move_aid: Optional[torch.Tensor] = None,
        move_src: Optional[torch.Tensor] = None,
        move_dst: Optional[torch.Tensor] = None,
        move_mask: Optional[torch.Tensor] = None,
        move_feats: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        value_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = sq_cur.shape[0]
        sq_proj_out = self.sq_proj(sq_cur)
        sq_tok = sq_proj_out + self.sq_pos.to(sq_proj_out.dtype)
        if self.sq_proj_hist is not None and sq_hist is not None:
            sq_tok = sq_tok + self.sq_proj_hist(sq_hist).to(sq_tok.dtype)

        rule_tok = self.rule_proj(rule_feats).unsqueeze(1).to(sq_tok.dtype)
        reg_tok = self.reg.expand(B, -1, -1).to(sq_tok.dtype)
        z = self.in_norm(torch.cat([sq_tok, rule_tok, reg_tok], dim=1))

        bias_all = self.bias_net(z, atk_bits=atk_bits)
        v1 = None
        threat_out: Dict[str, torch.Tensor] = {}
        basis = torch.cat([self.bias_net.geo_basis, self.bias_net.learned_basis], dim=0) if self.refresh is not None else None
        edges, intent_out = None, {}

        for li, blk in enumerate(self.blocks):
            b_l = bias_all[li] if bias_all is not None else None
            if self.refresh is not None and li > 0:
                r = self.refresh[li - 1](z, basis)
                b_l = r if b_l is None else b_l + r
            if self.intent is not None and li >= self.cfg.intent_layer:
                if edges is None:
                    edges, intent_out = self.intent(z)
                r = self.intent.bias(edges, li - self.cfg.intent_layer, z.shape[1])
                b_l = r if b_l is None else b_l + r
            z, v1 = blk(z, b_l, v1)
            if self.threat_mod is not None and self.cfg.threat_mode == "feedback" and li == self.threat_layer_idx:
                z, threat_out = self.threat_mod(z)

        z_out = self.out_norm(z)
        lscale = self.output_logit_scale

        out: Dict[str, torch.Tensor] = {
            "wdl_logits": self.wdl_head(z_out, logit_scale=lscale),
        }
        if value_only:
            return out

        out["value_logits"] = self.value_head(z_out, logit_scale=lscale)
        if self.mlh_head is not None:
            out["moves_left"] = self.mlh_head(z_out)
        base_logits = self.policy_head(z_out[:, :64, :], logit_scale=lscale)

        if self.move_head is not None and move_aid is not None:
            m_out = self.move_head(
                z_out=z_out,
                base_logits=base_logits,
                move_aid=move_aid,
                move_src=move_src,
                move_dst=move_dst,
                move_mask=move_mask,
                move_feats=move_feats,
                logit_scale=lscale,
            )
            out.update(m_out)
        else:
            out["policy_logits"] = base_logits

        if self.opt_head is not None:
            out["opt_policy_logits"] = out["policy_logits"].detach() + self.opt_head(z_out[:, :64, :], logit_scale=lscale)

        if self.threat_mod is not None:
            if self.cfg.threat_mode == "aux":
                _, threat_out = self.threat_mod(z_out)
            out.update(threat_out)

        if return_aux:
            out.update(intent_out)
            if "future" in self.aux_heads:
                out.update(self.aux_heads["future"](z_out, logit_scale=lscale))
            if "multimove" in self.aux_heads:
                out["multimove_logits"] = self.aux_heads["multimove"](z_out, logit_scale=lscale)
            if "st" in self.aux_heads:
                p = F.softmax(out["wdl_logits"].float(), dim=-1).detach()
                out["st_q"], out["st_logvar"] = self.aux_heads["st"](z_out, p[:, 0] - p[:, 2])
            if "soft_policy" in self.aux_heads:
                out["soft_policy_logits"] = self.aux_heads["soft_policy"](z_out[:, :64, :], logit_scale=lscale)
            if "concepts" in self.aux_heads:
                out.update(self.aux_heads["concepts"](z_out, logit_scale=lscale))

        return out

    def export_inference_state_dict(self) -> Dict[str, torch.Tensor]:
        """Strip train-only aux_heads.* parameters for 0ms-overhead deployment."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("aux_heads.")}

    def count_parameters(self, inference_only: bool = False) -> int:
        if inference_only:
            return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("aux_heads."))
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)
