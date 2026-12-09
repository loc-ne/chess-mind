"""
Chess World Model v3 Final (Spatial-Token Latent World Model).
Components:
  1. RepresentationEncoder (h_theta): 72 tokens (64 squares + 1 [RULE] + 7 [REG]) + Dynamic GAB
  2. ActionLocalizedDynamics (g_theta): Pure (u, v, promo) injection + Asymmetric GLU +
     Latent Jitter Noise + GAB Transformer + Exact Channel-Swap Involution (Pi_flip o S)
  3. PredictionHeads (f_theta):
     - Spatial Bilinear-to-1858 Policy Head
     - Spatial Bilinear-to-1858 Legal Mask Head
     - HL-Gauss 64-bin Distributional Value Head
     - Exact 13-class Square-State Grounding Head
     - Explicit Tactical-Graph Head (4ch: own_atk, opp_atk, pin_xray, hanging) [auxiliary]
     - Global [RULE] & Termination Head (castling 4, ep 9, check 1, termination 4)
"""
from __future__ import annotations
from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig
from .action_space import ACTION_SRC, ACTION_DST, ACTION_PROMO, NUM_ACTIONS
from .layers import RMSNorm, DynamicGeometricBias, GABTransformerBlock, PerspectiveInvolution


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
            square_feats: (B, 64, in_square_dim)
            rule_feats:   (B, in_rule_dim)
        Returns:
            z0: (B, 72, d_model)
        """
        B = square_feats.shape[0]
        sq_tok = self.sq_proj(square_feats) * self.sq_scale + self.sq_pos_emb
        rule_tok = self.rule_proj(rule_feats).unsqueeze(1) + self.rule_base
        reg_tok = self.reg_tokens.expand(B, -1, -1)

        z = torch.cat([sq_tok, rule_tok, reg_tok], dim=1)  # (B, 72, D)
        z = self.in_norm(z)
        attn_bias = self.gab(z)
        for blk in self.blocks:
            z = blk(z, attn_bias)
        return self.out_norm(z)


class ActionLocalizedDynamics(nn.Module):
    """
    Purely conditioned on canonical Action ID a_t -> (u, v, promo).
    Zero engine-only flags so Phase 1 pretraining and Phase 2 Latent MCTS are 100% identical.
    """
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

        # Asymmetric GLU fusion: RMSNorm((W_h Z) * sigmoid(W_g E_a))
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
        """
        Args:
            z_t:       (B, 72, D) latent state in current side-to-move perspective
            action_id: (B,) long tensor in [0, 1857]
            add_jitter: if None, uses self.training and cfg.jitter_sigma > 0
        Returns:
            z_next:    (B, 72, D) latent state in NEXT side-to-move perspective
        """
        B, T, D = z_t.shape
        use_jitter = self.training if add_jitter is None else add_jitter
        if use_jitter and self.cfg.jitter_sigma > 0.0:
            noise = (torch.rand_like(z_t) * 2.0 - 1.0) * self.cfg.jitter_sigma
            z_in = z_t + noise
        else:
            z_in = z_t

        u = self.action_src[action_id]    # (B,)
        v = self.action_dst[action_id]    # (B,)
        p = self.action_promo[action_id]  # (B,)

        # Build localized action conditioning E_a: (B, 72, D)
        a_ctx = self.action_emb(action_id).unsqueeze(1).expand(B, T, D).clone()
        p_vec = self.promo_emb(p)  # (B, D)

        batch_idx = torch.arange(B, device=z_t.device)
        z_u = z_in[batch_idx, u, :]  # piece representation at origin square u

        # Inject SRC role at u, DST role + physical piece copy shortcut at v
        a_ctx[batch_idx, u, :] = a_ctx[batch_idx, u, :] + self.role_src + p_vec
        a_ctx[batch_idx, v, :] = (
            a_ctx[batch_idx, v, :] + self.role_dst + p_vec + self.copy_src_to_dst(z_u)
        )

        # Asymmetric GLU fusion
        h = self.fuse_norm(self.w_h(z_in) * torch.sigmoid(self.w_g(a_ctx)))

        # Propagate tactical/ray consequences globally across all 72 tokens
        attn_bias = self.gab(h)
        for blk in self.blocks:
            h = blk(h, attn_bias)

        # Residual connection in same perspective, then exact (Pi_flip o S) to next turn
        z_same_persp = self.out_norm(z_in + h)
        z_next = self.involution(z_same_persp)
        return z_next


class BilinearActionHead(nn.Module):
    """
    Spatial Bilinear-to-1858 Gather Head.
    Computes 64x64 bilinear src->dst scores + underpromotion bias, then gathers exact 1,858 IDs.
    """
    def __init__(self, d_model: int, d_proj: int = 128):
        super().__init__()
        self.d_proj = d_proj
        self.scale = 1.0 / math.sqrt(d_proj)
        self.q_src = nn.Linear(d_model, d_proj, bias=False)
        self.k_dst = nn.Linear(d_model, d_proj, bias=False)
        # Underpromotion additive logits (for promo codes 0..3; code 0 masked to 0)
        self.promo_head = nn.Linear(d_model, 4, bias=True)

        self.register_buffer("action_src", torch.from_numpy(ACTION_SRC), persistent=False)
        self.register_buffer("action_dst", torch.from_numpy(ACTION_DST), persistent=False)
        self.register_buffer("action_promo", torch.from_numpy(ACTION_PROMO), persistent=False)
        self.register_buffer("is_underpromo", (torch.from_numpy(ACTION_PROMO) > 0).float(), persistent=False)

    def forward(self, z_board: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_board: (B, 64, D)
        Returns:
            logits:  (B, 1858)
        """
        q = self.q_src(z_board)  # (B, 64, d_proj)
        k = self.k_dst(z_board)  # (B, 64, d_proj)
        scores_64x64 = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, 64, 64)

        base_logits = scores_64x64[:, self.action_src, self.action_dst]  # (B, 1858)

        promo_all = self.promo_head(z_board)  # (B, 64, 4)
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
        """Returns value bin logits of shape (B, num_bins)."""
        weights = F.softmax(self.attn_score(z), dim=1)  # (B, 72, 1)
        pooled = (z * weights).sum(dim=1)               # (B, D)
        rule_tok = z[:, 64, :]                          # (B, D)
        return self.mlp(torch.cat([pooled, rule_tok], dim=-1))

    def expected_win_prob(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.bin_centers.to(probs.device)).sum(dim=-1)


class PredictionHeads(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        D = cfg.d_model
        self.policy_head = BilinearActionHead(D, d_proj=128)
        self.legal_head = BilinearActionHead(D, d_proj=64)
        self.value_head = HLGaussValueHead(D, cfg.num_value_bins)

        # Grounding & Auxiliary heads
        self.square_head = nn.Linear(D, cfg.num_square_classes)  # 13 classes per square
        self.tactical_head = nn.Linear(D, 4)                     # own_atk, opp_atk, pin, hanging

        # Global [RULE] token heads (castling 4, ep 9, in_check 1, termination 4)
        self.castling_head = nn.Linear(D, 4)
        self.ep_head = nn.Linear(D, 9)
        self.check_head = nn.Linear(D, 1)
        self.term_head = nn.Linear(D, 4)

    def forward(
        self,
        z: torch.Tensor,
        include_policy_value: bool = True,
        include_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        z_board = z[:, :64, :]
        z_rule = z[:, 64, :]
        out: Dict[str, torch.Tensor] = {}

        if include_policy_value:
            out["policy_logits"] = self.policy_head(z_board)
            out["value_logits"] = self.value_head(z)

        if include_aux:
            out["legal_logits"] = self.legal_head(z_board)
            out["square_logits"] = self.square_head(z_board)
            out["tactical_preds"] = self.tactical_head(z_board)
            out["castling_logits"] = self.castling_head(z_rule)
            out["ep_logits"] = self.ep_head(z_rule)
            out["check_logits"] = self.check_head(z_rule).squeeze(-1)
            out["term_logits"] = self.term_head(z_rule)

        return out


class ChessWorldModelV3(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = RepresentationEncoder(cfg)
        self.dynamics = ActionLocalizedDynamics(cfg)
        self.heads = PredictionHeads(cfg)

    def encode(self, square_feats: torch.Tensor, rule_feats: torch.Tensor) -> torch.Tensor:
        return self.encoder(square_feats, rule_feats)

    def step(
        self,
        z_t: torch.Tensor,
        action_id: torch.Tensor,
        add_jitter: Optional[bool] = None,
    ) -> torch.Tensor:
        return self.dynamics(z_t, action_id, add_jitter=add_jitter)

    def predict(
        self,
        z: torch.Tensor,
        include_policy_value: bool = True,
        include_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        return self.heads(z, include_policy_value=include_policy_value, include_aux=include_aux)

    def forward_phase1(
        self,
        sq_feats_0: torch.Tensor,
        rule_feats_0: torch.Tensor,
        pv_actions: torch.Tensor,
        off_pv_action: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """
        Full K=6 unrolled forward pass for Phase 1 Pretraining.
        Args:
            sq_feats_0:    (B, 64, 18) root canonical square features
            rule_feats_0:  (B, 16)     root canonical rule features
            pv_actions:    (B, K)      canonical action IDs for t=0..K-1
            off_pv_action: (B,)        optional random legal non-PV action ID from root
        Returns:
            dict with:
              - 'latents': list of K+1 tensors [z_0, z_hat_1, ..., z_hat_K]
              - 'preds':   list of K+1 prediction dicts
              - 'off_pv_pred': prediction dict for z_hat_off (if off_pv_action provided)
        """
        K = pv_actions.shape[1]
        z_0 = self.encode(sq_feats_0, rule_feats_0)

        latents = [z_0]
        preds = [self.predict(z_0, include_policy_value=True, include_aux=True)]

        z_curr = z_0
        for t in range(K):
            z_next = self.step(z_curr, pv_actions[:, t])
            latents.append(z_next)
            # At t == K-1 (final state z_hat_K), we only need aux + value (no policy target at t=K)
            preds.append(self.predict(z_next, include_policy_value=(t < K - 1), include_aux=True))
            z_curr = z_next

        off_pv_pred = None
        if off_pv_action is not None:
            z_off = self.step(z_0, off_pv_action)
            off_pv_pred = self.predict(z_off, include_policy_value=False, include_aux=True)

        return {
            "latents": latents,
            "preds": preds,
            "off_pv_pred": off_pv_pred,
        }

    def forward(
        self,
        sq_feats_0: torch.Tensor,
        rule_feats_0: torch.Tensor,
        pv_actions: torch.Tensor,
        off_pv_action: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Standard nn.Module forward (delegates to forward_phase1 for DDP/compile compatibility)."""
        return self.forward_phase1(
            sq_feats_0,
            rule_feats_0,
            pv_actions,
            off_pv_action=off_pv_action,
        )

    def count_parameters(self) -> Dict[str, int]:
        enc = sum(p.numel() for p in self.encoder.parameters())
        dyn = sum(p.numel() for p in self.dynamics.parameters())
        hds = sum(p.numel() for p in self.heads.parameters())
        return {"encoder": enc, "dynamics": dyn, "heads": hds, "total": enc + dyn + hds}
