"""ChessMindNet: a transformer over the 64 squares that carries out a small, exact look-ahead inside one forward
pass.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from .cone import Cone
from .config import ModelConfig
from .features import unpack_atk_bits_gpu
from .heads import (
    BilinearActionHead,
    ConceptsHead,
    FutureBoardHead,
    HLGaussValueHead,
    MoveReasoningHead,
    MovesLeftHead,
    MultiMoveHead,
    ProphylaxisThreatModule,
    WDLHead,
)
from .ladder import ReplyLadder
from .layers import GROUP_OF_PIECE, AttentionBias, Permute, RMSNorm, TransformerBlock, pad_groups, sort_tokens
from .mid_cone import MidTrunkCone
from .rules import (
    BoardCounts,
    BoardSummary,
    MoveFootprint,
    PawnStream,
    PracticeHead,
    RayMessagePassing,
    SqueezeHead,
    TwoStepReach,
)

NUM_ACTIONS = 1858


def _spread(n: int, total: int) -> list:
    """n layer indices spread evenly inside a trunk of `total` layers."""
    out = [(i + 1) * total // (n + 1) - 1 for i in range(n)]
    if any(x < 0 for x in out) or len(set(out)) != n:
        raise ValueError(f"cannot place {n} modules inside {total} layers")
    return out


class ChessMindNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, T = cfg.d_model, cfg.total_tokens
        res_scale = 1.0 / math.sqrt(cfg.depth_mult)
        std = 0.02 / math.sqrt(max(cfg.width_mult, 1e-6))
        self.register_buffer("group_of_piece", torch.tensor(GROUP_OF_PIECE), persistent=False)

        # Inputs
        self.sq_proj = nn.Linear(cfg.in_square_dim, D)
        self.sq_pos = nn.Parameter(torch.randn(1, 64, D) * 0.02)
        self.sq_proj_hist = nn.Linear(cfg.in_hist_dim, D)
        self.rule_proj = nn.Linear(cfg.in_rule_dim, D)
        self.reg = nn.Parameter(torch.randn(1, cfg.num_registers, D) * 0.02)
        self.in_norm = RMSNorm(D)

        # Trunk
        self.bias_net = AttentionBias(
            D, cfg.n_heads, cfg.n_layers, T, cfg.d_bias_sq, cfg.n_bias_basis, cfg.n_attack_channels
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(
                D, cfg.n_heads, cfg.d_ff, value_residual=i > 0, res_scale=res_scale, typed_ffn=cfg.typed_ffn
            )
            for i in range(cfg.n_layers)
        )
        self.threat_layer = min(cfg.threat_layer, cfg.n_layers - 1)
        self.threat_mod = ProphylaxisThreatModule(D)
        self.out_norm = RMSNorm(D)

        # Heads
        self.policy_head = BilinearActionHead(D, cfg.policy_proj)
        self.wdl_head = WDLHead(D)
        self.value_head = HLGaussValueHead(D, cfg.value_bins)
        self.mlh_head = MovesLeftHead(D)
        self.move_head = MoveReasoningHead(D, cfg.d_move, cfg.n_move_heads, cfg.d_ff_move, cfg.move_feat_dim, res_scale)

        # Exact chess rules
        self.pawns = self.counts = self.rays = self.two_step = self.summary = self.footprint = None
        n_counts = n_effects = 0
        if cfg.rule_features:
            self.pawns = PawnStream(D, cfg.pawn_layers, cfg.d_pawn, std=std)
            self.count_layers = _spread(cfg.n_count_injections, cfg.n_layers)
            self.counts = BoardCounts(D, n_reinject=cfg.n_count_injections)
            self.ray_layers = _spread(cfg.n_ray_layers, cfg.n_layers)
            self.rays = nn.ModuleList(RayMessagePassing(D, C=7) for _ in range(cfg.n_ray_layers))
            self.two_step = TwoStepReach()
            n_counts = self.counts.N
            self.summary = BoardSummary(D, n_counts)
            self.footprint = MoveFootprint(D, cfg.d_move, n_counts=n_counts)
            n_effects = self.footprint.quiet.out.in_features

        # Look-ahead inside the forward pass
        if cfg.ladder:
            self.move_head.ladder = ReplyLadder(
                D,
                cfg.d_move,
                cfg.n_move_heads,
                cfg.ladder_replies,
                std=std,
                res_scale=res_scale,
                rounds=cfg.ladder_rounds,
            )
        if cfg.cone:
            ka, kb, kc = cfg.cone_width
            self.move_head.cone = Cone(
                D,
                cfg.d_move,
                cfg.n_move_heads,
                ka=ka,
                kb=kb,
                kc=kc,
                rounds=cfg.cone_rounds,
                d=cfg.d_cone,
                std=std,
                n_counts=n_counts,
            )
        self.mid_cone = None
        if cfg.mid_cone:
            if not 0 <= cfg.mid_cone_layer < cfg.n_layers - 1:
                raise ValueError("mid_cone_layer must leave at least one layer after it")
            self.mid_cone = MidTrunkCone(
                D,
                cfg.d_move,
                cfg.n_move_heads,
                cfg.move_feat_dim,
                cfg.policy_proj,
                cfg.mid_cone_width,
                cfg.d_cone,
                std,
                n_counts=n_counts,
                n_effects=n_effects,
            )

        # Training-only heads: stripped by inference_state_dict()
        aux = {
            "future": FutureBoardHead(D),
            "multimove": MultiMoveHead(D, d_proj=min(64, cfg.policy_proj)),
            "concepts": ConceptsHead(D),
            "soft_policy": BilinearActionHead(D, cfg.policy_proj),
        }
        if cfg.rule_features:
            aux["squeeze"] = SqueezeHead(D)
            aux["practice"] = PracticeHead(D, self.footprint.quiet.N)
        self.aux_heads = nn.ModuleDict(aux)

        self.sorted_path = False  # see TransformerBlock; switched on for training
        self._init_weights()
        for blk in self.blocks:
            blk.specialise()

    # ------------------------------------------------------------------------------------------------ initialisation

    def _init_weights(self) -> None:
        """Width-aware initialisation (muP). Layers that must start at zero keep their zeros."""
        m_w = max(self.cfg.width_mult, 1e-6)
        std_hidden, std_head = 0.02 / math.sqrt(m_w), 0.02 / m_w

        def init(lin: nn.Linear, std: float) -> None:
            nn.init.normal_(lin.weight, 0.0, std)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        def init_mlp(mlp: nn.Sequential) -> None:
            linears = [m for m in mlp if isinstance(m, nn.Linear)]
            for lin in linears:
                init(lin, std_head if lin is linears[-1] else std_hidden)

        nn.init.zeros_(self.sq_proj_hist.weight)
        nn.init.zeros_(self.sq_proj_hist.bias)
        for lin in (self.sq_proj, self.rule_proj):
            init(lin, 0.02)
        for blk in self.blocks:
            for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_o, blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
                init(lin, std_hidden)
        init(self.bias_net.dyn_mlp[0], std_hidden)

        mh = self.move_head
        for lin in (
            mh.in_proj,
            mh.w_qc,
            mh.w_kc,
            mh.w_vc,
            mh.w_oc,
            mh.w_qs,
            mh.w_ks,
            mh.w_vs,
            mh.w_os,
            mh.ffn.w_gate,
            mh.ffn.w_up,
            mh.ffn.w_down,
        ):
            init(lin, std_hidden)

        future, concepts = self.aux_heads["future"], self.aux_heads["concepts"]
        bilinear = [self.policy_head, *self.aux_heads["multimove"].heads]
        # fmt: skip
        for lin in (
            mh.q_wdl_head,
            self.threat_mod.src_head,
            self.threat_mod.dst_head,
            self.wdl_head.attn_score,
            self.value_head.attn_score,
            future.sq_head,
            future.kp_head,
            future.attn_score,
            concepts.attn_score,
            concepts.spatial_head,
            *(lin for h in bilinear for lin in (h.q_src, h.k_dst, h.promo_head)),
        ):
            init(lin, std_head)
        for mlp in (self.wdl_head.mlp, self.value_head.mlp, future.surv_head, concepts.global_head):
            init_mlp(mlp)

    def compile_blocks(self) -> ChessMindNet:
        """torch.compile module by module: identical layers share one compiled graph, so start-up stays short."""
        self.sorted_path = True
        parts = [
            *self.blocks,
            self.bias_net,
            self.threat_mod,
            self.policy_head,
            self.wdl_head,
            self.value_head,
            self.mlh_head,
            self.move_head,
        ]
        parts += [
            self.mid_cone,
            self.pawns,
            self.footprint,
            self.counts,
            self.summary,
            *(self.rays or ()),
            *self.aux_heads.values(),
        ]
        for m in parts:
            if m is not None:
                m.compile(dynamic=True)
        return self

    # ------------------------------------------------------------------------------------------------------- forward

    def forward(
        self,
        sq_cur: torch.Tensor,
        rule_feats: torch.Tensor,
        sq_hist: torch.Tensor,
        atk_bits: torch.Tensor,
        move_aid: torch.Tensor | None = None,
        move_src: torch.Tensor | None = None,
        move_dst: torch.Tensor | None = None,
        move_mask: torch.Tensor | None = None,
        move_feats: torch.Tensor | None = None,
        return_aux: bool = False,
        value_only: bool = False,
        group_sizes: list | None = None,
        n_policy: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            sq_cur, sq_hist, rule_feats: input planes from `features.build_features`.
            atk_bits: (B, 7, 64) uint64 attack graph as int64 bitboards.
            move_*: padded list of legal moves (B, M). Without it only the static policy is available.
            return_aux: also run the training-only heads.
            group_sizes: number of tokens per square type, if already counted on the CPU.
            n_policy: two jobs in one pass. Rows [:n_policy] return a policy, rows [n_policy:] return WDL only.
        """
        B = sq_cur.shape[0]
        moves = (move_src, move_dst, move_mask, move_feats)
        use_moves = move_aid is not None and not value_only and n_policy != 0
        n = B if n_policy is None else n_policy  # rows that come with a move list

        # 1. Tokens: 64 squares, 1 rule token, registers
        sq = self.sq_proj(sq_cur)
        sq = sq + self.sq_pos.to(sq.dtype) + self.sq_proj_hist(sq_hist).to(sq.dtype)
        summary, reinject, counts = None, [], None
        if self.counts is not None:
            sq = sq + self.pawns(sq_cur).to(sq.dtype)
            first, reinject, counts = self.counts(sq_cur, atk_bits)
            sq = sq + first.to(sq.dtype)
            summary = self.summary(sq_cur, counts)
        z = torch.cat(
            [sq, self.rule_proj(rule_feats).unsqueeze(1).to(sq.dtype), self.reg.expand(B, -1, -1).to(sq.dtype)], dim=1
        )
        z = self.in_norm(z if summary is None else z + summary.to(z.dtype))

        # 2. What the rules say about each candidate move: computed once, used in the trunk and in the move head
        rules = reply_extra = move_counts = None
        if self.footprint is not None and use_moves:
            rules = self.footprint.compute_rules(sq_cur[:n], *moves, atk_bits[:n], sq_hist[:n])
            reply_extra = self.footprint.reply_encoder(sq_cur[:n], atk_bits[:n])
            move_counts = counts[:n]

        # 3. Trunk
        shared_bias, attack = self.bias_net(z, atk_bits)
        T, D = z.shape[1:]
        route = None
        if self.cfg.typed_ffn:
            if self.sorted_path:
                route = sort_tokens(sq_cur, self.group_of_piece, T - 64, group_sizes)
            else:
                route = pad_groups(sq_cur, self.group_of_piece, self.training)
        is_sorted = isinstance(route, tuple)

        def pack(t):
            return Permute.apply(t.reshape(-1, D), route[1], route[2]) if is_sorted else t

        def unpack(t):
            return Permute.apply(t, route[2], route[1]).view(B, T, D) if is_sorted else t

        z, v1, rays, extra = pack(z), None, None, {}
        for i, block in enumerate(self.blocks):
            z, v1 = block(z, self.bias_net.layer(shared_bias, attack, i), v1, route)
            if i == self.threat_layer:
                zb, threat = self.threat_mod(unpack(z))
                z = pack(zb)
                extra.update(threat)
            if self.mid_cone is not None and use_moves and i == self.cfg.mid_cone_layer:
                zb = unpack(z)
                effects = None if rules is None else rules[2]
                zn, mid = self.mid_cone(zb[:n], sq_cur[:n], move_aid, *moves, effects=effects, counts=move_counts)
                z = pack(zn if n == B else torch.cat([zn, zb[n:]]))
            if reinject and i in self.count_layers:
                k = reinject[self.count_layers.index(i)].to(z.dtype)
                z = z + pack(torch.cat([k, k.new_zeros(B, T - 64, D)], 1))
            if self.rays is not None and i in self.ray_layers:
                if rays is None:
                    rays = unpack_atk_bits_gpu(atk_bits, torch.uint8)[:, :6]
                    with torch.no_grad():
                        rays = torch.cat([rays, self.two_step(sq_cur, rays)[:, None].to(rays.dtype)], 1)
                z = pack(self.rays[self.ray_layers.index(i)](unpack(z), rays))
        z = self.out_norm(unpack(z))

        # 4. Heads
        def policy(zp, with_effects=False):
            logits = self.policy_head(zp[:, :64])
            if move_aid is None:
                return {"policy_logits": logits}
            context = effects = None
            if self.footprint is not None:
                context = self.footprint(zp, sq_cur[:n], *moves, move_counts, return_effects=with_effects, rules=rules)
                if with_effects:
                    context, effects = context
            out = self.move_head(
                zp,
                logits,
                move_aid,
                *moves,
                move_context=context,
                reply_extra=reply_extra,
                counts=move_counts,
                sq_cur=sq_cur[:n],
                atk_bits=atk_bits[:n],
            )
            return {**out, "practice_targets": effects} if with_effects and effects is not None else out

        if n_policy is not None:
            out = {"wdl_logits": self.wdl_head(z[n:])} if n < B else {}
            if n:
                out["policy_logits"] = policy(z[:n])["policy_logits"]
            return out
        out = {"wdl_logits": self.wdl_head(z)}
        if value_only:
            return out
        out["value_logits"] = self.value_head(z)
        out["moves_left"] = self.mlh_head(z)
        out.update(policy(z, with_effects=return_aux))
        out.update(extra)
        if return_aux:
            if self.mid_cone is not None and use_moves:
                out.update(mid)
            for name, head in self.aux_heads.items():
                if name == "soft_policy":
                    out["soft_policy_logits"] = head(z[:, :64])
                elif name == "multimove":
                    out["multimove_logits"] = head(z)
                elif name == "squeeze":
                    out["squeeze"] = head(z)
                else:
                    out.update(head(z))
        return out

    # ------------------------------------------------------------------------------------------------------ utilities

    def ema_copy(self) -> ChessMindNet:
        return copy.deepcopy(self).eval().requires_grad_(False)

    def inference_state_dict(self) -> dict[str, torch.Tensor]:
        """Weights needed to play: drops the training-only heads."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("aux_heads.")}

    def count_parameters(self, inference_only: bool = False) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not (inference_only and n.startswith("aux_heads.")))
