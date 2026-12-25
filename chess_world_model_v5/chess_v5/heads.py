"""Inference & Auxiliary Heads for Chess Mind V5 (Parts 1 & 2)."""
from __future__ import annotations
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .action_space import ACTION_DST, ACTION_PROMO, ACTION_SRC, SQ_FLIP_RANK
from .layers import RMSNorm, SwiGLU, ZeroInitResidualGate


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

    def forward(self, z_board: torch.Tensor, logit_scale: float = 1.0) -> torch.Tensor:
        q = self.q_src(z_board)
        k = self.k_dst(z_board)
        scores_64x64 = torch.matmul(q, k.transpose(-1, -2)) * (self.scale * logit_scale)
        base_logits = scores_64x64[:, self.action_src, self.action_dst]
        promo_all = self.promo_head(z_board) * logit_scale
        promo_bias = promo_all[:, self.action_src, self.action_promo] * self.is_underpromo
        return base_logits + promo_bias


class WDLHead(nn.Module):
    """[win, draw, loss] logits from attention-pooled tokens + [RULE]."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )

    def forward(self, z: torch.Tensor, logit_scale: float = 1.0) -> torch.Tensor:
        weights = F.softmax(self.attn_score(z), dim=1)
        pooled = (z * weights).sum(dim=1)
        rule_tok = z[:, 64, :]
        return self.mlp(torch.cat([pooled, rule_tok], dim=-1)) * logit_scale


class IntentGraph(nn.Module):
    """
    Đồ thị ý định: từ token giữa thân, nháp nước của mình và nước địch đáp lại => 4 kênh cạnh (B, 4, 64, 64):
    mình đi, chiều ngược, địch đáp, chiều ngược; thang log1p(64 p). Mỗi tầng sau / mỗi head chú ý một trọng số riêng, khởi tạo 0.
    """
    def __init__(self, d_model: int, n_heads: int, n_after: int, d_me: int = 128, d_opp: int = 64):
        super().__init__()
        self.in_norm = RMSNorm(d_model)
        self.me = BilinearActionHead(d_model, d_me)
        self.opp = BilinearActionHead(d_model, d_opp)      # góc nhìn của địch (lật hàng), như MultiMoveHead k = 1
        self.W_int = nn.Parameter(torch.zeros(n_after, n_heads, 4))
        s, t = torch.from_numpy(ACTION_SRC).long(), torch.from_numpy(ACTION_DST).long()
        self.register_buffer("e_me", s * 64 + t, persistent=False)
        self.register_buffer("e_opp", (s ^ 56) * 64 + (t ^ 56), persistent=False)
        self.register_buffer("flip_rank", torch.from_numpy(SQ_FLIP_RANK), persistent=False)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = z.shape[0]
        h = self.in_norm(z)[:, :64]
        a, b = self.me(h), self.opp(h.index_select(1, self.flip_rank))
        ch = []
        for lg, e in ((a, self.e_me), (b, self.e_opp)):
            p = F.softmax(lg.float(), dim=-1)
            m = torch.log1p(64.0 * p.new_zeros(B, 4096).index_add(1, e, p)).view(B, 64, 64)
            ch += [m, m.transpose(1, 2)]
        return torch.stack(ch, dim=1), {"intent_me": a, "intent_opp": b}

    def bias(self, edges: torch.Tensor, i: int, T: int) -> torch.Tensor:
        return F.pad(torch.einsum("hr,brij->bhij", self.W_int[i].to(edges.dtype), edges), (0, T - 64, 0, T - 64))


class MovesLeftHead(nn.Module):
    """log1p(số nửa nước còn lại tới hết ván). Lớp cuối khởi tạo 0 => lúc đầu đoán đúng mức trung vị của data (~120 nửa nước)."""
    CENTER = 4.8

    def __init__(self, d_model: int):
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        pooled = (z * F.softmax(self.attn_score(z), dim=1)).sum(dim=1)
        return self.CENTER + self.mlp(torch.cat([pooled, z[:, 64, :]], dim=-1)).squeeze(-1).float()


class ShortTermHead(nn.Module):
    """Điểm ngắn hạn = điểm WDL hiện tại + phần lệch, và log phương sai của sai số. Chỉ dùng lúc train để biết thế nào là "bất ngờ"."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, z: torch.Tensor, q: torch.Tensor):
        pooled = (z * F.softmax(self.attn_score(z), dim=1)).sum(dim=1)
        o = self.mlp(torch.cat([pooled, z[:, 64, :]], dim=-1)).float()
        return q + o[:, 0], (o[:, 1] - 4.0).clamp(-9.0, 1.0)       # exp(-4) ~ sai số 0.14


class HLGaussValueHead(nn.Module):
    """Distributional 64-bin HL-Gauss Value Head over Win Probability [0, 1]."""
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

    def forward(self, z: torch.Tensor, logit_scale: float = 1.0) -> torch.Tensor:
        weights = F.softmax(self.attn_score(z), dim=1)
        pooled = (z * weights).sum(dim=1)
        rule_tok = z[:, 64, :]
        return self.mlp(torch.cat([pooled, rule_tok], dim=-1)) * logit_scale

    def expected_win_prob(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.bin_centers.to(probs.device)
        return (probs * centers).sum(dim=-1)


class ProphylaxisThreatModule(nn.Module):
    """
    [F] Explicit Prophylaxis Circuit: predicts 2-channel opponent threat spatial map (src, dst)
    at a middle layer and optionally injects magnitude-preserving log1p(64 * p) threat features
    back into square tokens via ZeroInitResidualGate (without RMSNorm(2) erasing threat intensity).
    """
    def __init__(self, d_model: int, feedback: bool = True):
        super().__init__()
        self.feedback = feedback
        self.src_head = nn.Linear(d_model, 1)
        self.dst_head = nn.Linear(d_model, 1)
        self.gate = ZeroInitResidualGate(2, d_model, use_norm=False) if feedback else None

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_sq = z[:, :64, :]
        src_logits = self.src_head(z_sq).squeeze(-1)  # (B, 64)
        dst_logits = self.dst_head(z_sq).squeeze(-1)  # (B, 64)
        if self.gate is not None:
            p_src = F.softmax(src_logits.float(), dim=-1)
            p_dst = F.softmax(dst_logits.float(), dim=-1)
            # Magnitude-preserving scale: uniform 1/64 -> log1p(1) ≈ 0.69, safe 0 -> 0.0, hot 0.5 -> 3.50
            m_threat = torch.log1p(64.0 * torch.stack([p_src, p_dst], dim=-1)).to(z.dtype)
            z_sq_new = self.gate(z_sq, m_threat)
            z = torch.cat([z_sq_new, z[:, 64:, :]], dim=1)
        return z, {"threat_src_logits": src_logits, "threat_dst_logits": dst_logits}


class MoveReasoningHead(nn.Module):
    """
    [D] + [R]: 1-layer Move-Token Reasoning with Cross-Attention to 72 board tokens,
    Masked Self-Attention among candidate moves, SwiGLU, zero-init policy residual over
    BilinearActionHead, and Action-Value Q_wdl(s, a) head.
    """
    def __init__(
        self,
        d_model: int,
        d_move: int,
        n_move_heads: int,
        d_ff_move: int,
        move_feat_dim: int = 31,
        res_scale: float = 1.0,
    ):
        super().__init__()
        assert d_move % n_move_heads == 0
        self.d_move = d_move
        self.n_heads = n_move_heads
        self.d_head = d_move // n_move_heads
        self.res_scale = res_scale

        self.in_proj = nn.Linear(4 * d_model + move_feat_dim, d_move)
        self.in_norm = RMSNorm(d_move)

        # Cross-Attention: Move tokens query 72 square/rule/reg tokens
        self.norm_cross_q = RMSNorm(d_move)
        self.norm_cross_kv = RMSNorm(d_model)
        self.w_qc = nn.Linear(d_move, d_move, bias=False)
        self.w_kc = nn.Linear(d_model, d_move, bias=False)
        self.w_vc = nn.Linear(d_model, d_move, bias=False)
        self.qc_norm = RMSNorm(self.d_head)
        self.kc_norm = RMSNorm(self.d_head)
        self.w_oc = nn.Linear(d_move, d_move, bias=False)
        self.gate_c = nn.Linear(d_move, n_move_heads, bias=False)
        nn.init.zeros_(self.gate_c.weight)

        # Masked Self-Attention among legal candidate moves
        self.norm_self = RMSNorm(d_move)
        self.w_qs = nn.Linear(d_move, d_move, bias=False)
        self.w_ks = nn.Linear(d_move, d_move, bias=False)
        self.w_vs = nn.Linear(d_move, d_move, bias=False)
        self.qs_norm = RMSNorm(self.d_head)
        self.ks_norm = RMSNorm(self.d_head)
        self.w_os = nn.Linear(d_move, d_move, bias=False)
        self.gate_s = nn.Linear(d_move, n_move_heads, bias=False)
        nn.init.zeros_(self.gate_s.weight)

        self.norm_ffn = RMSNorm(d_move)
        self.ffn = SwiGLU(d_move, d_ff_move)

        # Zero-init policy residual & Q_wdl(s, a) head
        self.delta_policy = nn.Linear(d_move, 1, bias=True)
        nn.init.zeros_(self.delta_policy.weight)
        nn.init.zeros_(self.delta_policy.bias)

        self.q_wdl_head = nn.Linear(d_move, 3)

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pad = (-self.d_head) % 8
        if pad:
            q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.d_head ** -0.5)
        if pad:
            o = o[..., :self.d_head]
        return o

    def forward(
        self,
        z_out: torch.Tensor,
        base_logits: torch.Tensor,
        move_aid: torch.Tensor,
        move_src: torch.Tensor,
        move_dst: torch.Tensor,
        move_mask: torch.Tensor,
        move_feats: torch.Tensor,
        logit_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        B, M = move_aid.shape
        D = z_out.shape[-1]
        H = self.n_heads
        dh = self.d_head
        T = z_out.shape[1]

        u_idx = move_src.clamp(0, 63).unsqueeze(-1).expand(-1, -1, D)
        v_idx = move_dst.clamp(0, 63).unsqueeze(-1).expand(-1, -1, D)
        z_u = z_out.gather(1, u_idx)
        z_v = z_out.gather(1, v_idx)

        pair_in = torch.cat([z_u, z_v, z_u - z_v, z_u * z_v, move_feats.to(z_out.dtype)], dim=-1)
        m_f = move_mask.unsqueeze(-1).to(z_out.dtype)
        e_m = self.in_norm(self.in_proj(pair_in)) * m_f

        # Cross-Attention: Move tokens -> 72 board tokens
        hx_q = self.norm_cross_q(e_m)
        hx_kv = self.norm_cross_kv(z_out)
        qc = self.qc_norm(self.w_qc(hx_q).view(B, M, H, dh)).transpose(1, 2)
        kc = self.kc_norm(self.w_kc(hx_kv).view(B, T, H, dh)).transpose(1, 2)
        vc = self.w_vc(hx_kv).view(B, T, H, dh).transpose(1, 2)
        oc = self._sdpa(qc, kc, vc)
        gc = 2.0 * torch.sigmoid(self.gate_c(hx_q)).transpose(1, 2).unsqueeze(-1)
        e_m = (e_m + self.res_scale * self.w_oc((oc * gc).transpose(1, 2).reshape(B, M, self.d_move))) * m_f

        # Masked Self-Attention among candidate moves (self-diagonal always unmasked to avoid NaN on padded rows)
        eye = torch.eye(M, dtype=torch.bool, device=move_mask.device).view(1, 1, M, M)
        self_mask = move_mask.view(B, 1, 1, M) | eye

        hx_s = self.norm_self(e_m)
        qs = self.qs_norm(self.w_qs(hx_s).view(B, M, H, dh)).transpose(1, 2)
        ks = self.ks_norm(self.w_ks(hx_s).view(B, M, H, dh)).transpose(1, 2)
        vs = self.w_vs(hx_s).view(B, M, H, dh).transpose(1, 2)
        os = self._sdpa(qs, ks, vs, mask=self_mask)
        gs = 2.0 * torch.sigmoid(self.gate_s(hx_s)).transpose(1, 2).unsqueeze(-1)
        e_m = (e_m + self.res_scale * self.w_os((os * gs).transpose(1, 2).reshape(B, M, self.d_move))) * m_f

        # FFN
        h_m = (e_m + self.res_scale * self.ffn(self.norm_ffn(e_m))) * m_f

        delta_m = (self.delta_policy(h_m).squeeze(-1) * logit_scale) * move_mask.to(h_m.dtype)
        safe_aid = move_aid.clamp(0, 1857)
        policy_logits = base_logits.scatter_add(1, safe_aid, delta_m.to(base_logits.dtype))
        move_logits = policy_logits.gather(1, safe_aid)

        q_wdl = self.q_wdl_head(h_m) * logit_scale

        return {
            "policy_logits": policy_logits,
            "move_logits": move_logits,
            "q_wdl": q_wdl,
        }


class FutureBoardHead(nn.Module):
    """[E] Multi-Horizon Future Board Head (t + 8, 16, 32 half-moves) — train-only."""
    def __init__(self, d_model: int):
        super().__init__()
        self.sq_head = nn.Linear(d_model, 3 * 13)
        self.kp_head = nn.Linear(d_model, 3 * 4)
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.surv_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3 * 12),
        )

    def forward(self, z_out: torch.Tensor, logit_scale: float = 1.0) -> Dict[str, torch.Tensor]:
        B = z_out.shape[0]
        z_sq = z_out[:, :64, :]
        fut_sq = self.sq_head(z_sq).view(B, 64, 3, 13).permute(0, 2, 1, 3) * logit_scale
        fut_kp = self.kp_head(z_sq).view(B, 64, 3, 4).permute(0, 2, 1, 3) * logit_scale

        w = F.softmax(self.attn_score(z_out), dim=1)
        pooled = (z_out * w).sum(dim=1)
        surv = self.surv_head(torch.cat([pooled, z_out[:, 64, :]], dim=-1)).view(B, 3, 12) * logit_scale
        return {"fut_sq_logits": fut_sq, "fut_kp_logits": fut_kp, "fut_surv_preds": surv}


class MultiMoveHead(nn.Module):
    """[Q] Predict next 3 half-moves (k=1,2,3) with exact perspective rank-flip for k=1,3."""
    def __init__(self, d_model: int, d_proj: int = 64):
        super().__init__()
        self.heads = nn.ModuleList([BilinearActionHead(d_model, d_proj) for _ in range(3)])
        self.register_buffer("flip_rank", torch.from_numpy(SQ_FLIP_RANK), persistent=False)

    def forward(self, z_out: torch.Tensor, logit_scale: float = 1.0) -> torch.Tensor:
        z_own = z_out[:, :64, :]
        z_opp = z_own.index_select(1, self.flip_rank)
        out = [
            self.heads[0](z_opp, logit_scale),  # k=1 (opponent perspective)
            self.heads[1](z_own, logit_scale),  # k=2 (own perspective)
            self.heads[2](z_opp, logit_scale),  # k=3 (opponent perspective)
        ]
        return torch.stack(out, dim=1)  # (B, 3, 1858)


class ConceptsHead(nn.Module):
    """[Z] Chess Concepts Auxiliary Head (16 global + 64x6 spatial) — train-only."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.global_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 16),
        )
        self.spatial_head = nn.Linear(d_model, 6)

    def forward(self, z_out: torch.Tensor, logit_scale: float = 1.0) -> Dict[str, torch.Tensor]:
        w = F.softmax(self.attn_score(z_out), dim=1)
        pooled = (z_out * w).sum(dim=1)
        cg = self.global_head(torch.cat([pooled, z_out[:, 64, :]], dim=-1)) * logit_scale
        cs = self.spatial_head(z_out[:, :64, :]) * logit_scale
        return {"concepts_global": cg, "concepts_spatial": cs}
