"""
Chess Mind V5 Training Engine for Kaggle TPU v5e-8 (8-chip PyTorch/XLA PJRT).

Fully static-shape implementation of all 24 V5 spec items without touching `train_v5.py` (H100):
  - Pre-pads legal moves to fixed `M_FIXED` and pre-builds static `[F]`, `[C]`, `[B]` sub-batches on CPU.
  - Converts `atk_bits` to 4D `uint8` `(..., 7, 64, 8)` on CPU so XLA never runs int64->uint8 `.view()`.
  - Zero `torch.nonzero`, `.any()`, or per-step host syncs inside the traced TPU graph.
  - XLA-native `MuonAdamWXLA` (no `torch._foreach_*`, persistent 0-d device buffers for LR/step so WSD never recompiles).
  - Inter-compatible checkpoints (`ckpt_latest.pt`, `ckpt_best.pt`, `ckpt_best_infer.pt`, `ckpt.pt`) with `train_v5.py`.
  - Supports `--cpu-test` for local CPU verification without `torch_xla`.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import copy
import json
import math
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_v5.action_space import ACTION_DST, ACTION_MIRROR, ACTION_SRC, flip_square
from chess_v5.chess_ops import extract_all_batch, extract_attack_bitmasks, step_batch_positions
from chess_v5.config import PRESETS, V5Config, make_config
from chess_v5.features import build_features, hl_gauss_target, mirror_batch_gpu
from chess_v5.losses import (
    bellman_schedule_weight,
    blunder_tail_loss,
    concepts_loss,
    mirror_cons_schedule_weight,
    prune_leela_policy,
    surprise_weights,
)
from chess_v5.model import ChessModelV5
from chess_v5.optim import partition_parameters, wsd_lr_scale
from chess_v5.t80 import unpack_ctx
from train_v5 import discover_shards, load_shards_in_ram, parse_flags

# Standard starting board (White STM canonical) used as a guaranteed-legal dummy board for masked slots.
_DUMMY_BOARD = np.array([
    4, 2, 3, 5, 6, 3, 2, 4,
    1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    7, 7, 7, 7, 7, 7, 7, 7,
    10, 8, 9, 11, 12, 9, 8, 10,
], dtype=np.uint8)
_SWAP_PIECE_NP = np.array([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=np.uint8)
_FLIP_SQ_NP = np.array([flip_square(i) for i in range(64)], dtype=np.int64)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Chess Mind V5 TPU v5e-8 Trainer")
    p.add_argument("--t80", action="append", required=True, help="Shard dir(s) of Leela REC/REC_CTX (repeatable)")
    p.add_argument("--val-npy", default="", help="Path to val.npy (default: <first --t80>/val.npy)")
    p.add_argument("--t80-960", action="append", default=[], help="[I] Chess960 castling==0 shard dir(s)")
    p.add_argument("--subtle", action="append", default=[], help="Subtle positional mined REC_CTX shard dir(s)")
    p.add_argument("--skip-rows", type=int, default=0, help="Skip whole shards covering first N rows")
    p.add_argument("--subtle-frac", type=float, default=0.25, help="Fraction of batch replaced with subtle mined positions")
    p.add_argument("--init-from", default="", help="Initialize model + EMA weights from a full checkpoint (ckpt.pt/ckpt_best.pt)")
    p.add_argument("--limit", type=int, default=250_000_000, help="Max Leela positions to use")
    p.add_argument("--in-ram-gb", type=float, default=64.0, help="Load shards into RAM if <= GB, else mmap stream")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--preset", default="pro_v2", choices=list(PRESETS))
    p.add_argument("--flag", action="append", default=[], help="Override V5Config field, e.g. use_attack_bias=0")
    p.add_argument("--name", required=True)
    p.add_argument("--ab-dir", default="/kaggle/working/runs")
    p.add_argument("--note", default="")
    p.add_argument("--per-chip-batch", type=int, default=256, help="Batch size per TPU chip (256 x 8 = 2048 global)")
    p.add_argument("--max-moves", type=int, default=96, help="Fixed padded legal move dimension M_FIXED for XLA")
    p.add_argument("--lr-muon", type=float, default=1e-2)
    p.add_argument("--lr-adam", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--muon-weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--q-mix", type=float, default=0.7)
    p.add_argument("--w-mirror-cons", type=float, default=0.08, help="[B] Step 2 mirror consistency max weight")
    p.add_argument("--c960-frac", type=float, default=0.08, help="[I] Initial Chess960 fraction")
    p.add_argument("--skip-aux-warmup", action="store_true", help="Start Bellman [C] and Mirror Cons [B] at full weight immediately (for fine-tuning)")
    p.add_argument("--val-rows", type=int, default=50_000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-minutes", type=float, default=500.0, help="Gracefully checkpoint and exit before Kaggle 9h timeout")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-seed", type=int, default=91)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--cpu-test", action="store_true", help="Run single-process on CPU without torch_xla")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# XLA-Native Muon + AdamW Optimizer (no _foreach, no scalar-baking recompiles)
# --------------------------------------------------------------------------- #
def zeropower_via_newtonschulz5_xla(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalization running in bfloat16 on XLA/CUDA-bf16 and fp32 on CPU."""
    assert G.ndim in (2, 3)
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = G.device.type == "xla" or (G.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False))
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class MuonAdamWXLA(torch.optim.Optimizer):
    """
    XLA-compatible hybrid Muon + AdamW matching `MuonAdamW` math & state_dict layout.
    Uses persistent 0-d device buffers for LR scale and AdamW step count so changing LR
    never bakes new scalar constants into XLA HLO graphs.
    """

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 1e-2,
        lr_adam: float = 1e-3,
        weight_decay: float = 0.05,
        muon_weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        ns_steps: int = 5,
        width_mult: float = 1.0,
        use_mup: bool = True,
    ):
        parts = partition_parameters(model)
        m_w = max(width_mult, 1e-6) if use_mup else 1.0

        param_groups = [
            {
                "name": "muon_hidden",
                "params": [p for _, p in parts["muon_hidden"]],
                "kind": "muon",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "weight_decay": muon_weight_decay,
                "momentum": muon_momentum,
                "ns_steps": ns_steps,
            },
            {
                "name": "adamw_input_decay",
                "params": [p for _, p in parts["adamw_input_decay"]],
                "kind": "adamw",
                "lr": lr_adam,
                "base_lr": lr_adam,
                "weight_decay": weight_decay,
                "betas": adam_betas,
                "eps": adam_eps,
            },
            {
                "name": "adamw_input_nodc",
                "params": [p for _, p in parts["adamw_input_nodc"]],
                "kind": "adamw",
                "lr": lr_adam,
                "base_lr": lr_adam,
                "weight_decay": 0.0,
                "betas": adam_betas,
                "eps": adam_eps,
            },
            {
                "name": "adamw_head_decay",
                "params": [p for _, p in parts["adamw_head_decay"]],
                "kind": "adamw",
                "lr": lr_adam / m_w,
                "base_lr": lr_adam / m_w,
                "weight_decay": weight_decay,
                "betas": adam_betas,
                "eps": adam_eps,
            },
            {
                "name": "adamw_head_nodc",
                "params": [p for _, p in parts["adamw_head_nodc"]],
                "kind": "adamw",
                "lr": lr_adam / m_w,
                "base_lr": lr_adam / m_w,
                "weight_decay": 0.0,
                "betas": adam_betas,
                "eps": adam_eps,
            },
        ]
        non_empty = [g for g in param_groups if len(g["params"]) > 0]
        super().__init__(non_empty, {})
        self.param_names = {gname: [n for n, _ in plist] for gname, plist in parts.items()}
        self._lr_scale: float = 1.0
        self._lr_scale_buf: Optional[torch.Tensor] = None
        self._adam_step_buf: Optional[torch.Tensor] = None
        self._adam_step_int: int = 0

    def set_lr_scale(self, scale: float) -> None:
        self._lr_scale = float(scale)
        for group in self.param_groups:
            group["lr"] = group["base_lr"] * self._lr_scale

    def _sync_device_scalars(self, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._lr_scale_buf is None or self._lr_scale_buf.device != dev:
            self._lr_scale_buf = torch.ones((), dtype=torch.float32, device=dev)
        self._lr_scale_buf.copy_(torch.tensor(self._lr_scale, dtype=torch.float32))

        if self._adam_step_buf is None or self._adam_step_buf.device != dev:
            # Recover existing step count if state was loaded via load_state_dict
            init_step = 0
            for group in self.param_groups:
                if group["kind"] == "adamw" and group["params"]:
                    st0 = self.state.get(group["params"][0], {})
                    if "step" in st0:
                        init_step = int(st0["step"])
                        break
            self._adam_step_int = init_step
            self._adam_step_buf = torch.zeros((), dtype=torch.float32, device=dev)
            if init_step > 0:
                self._adam_step_buf.copy_(torch.tensor(float(init_step), dtype=torch.float32))
        return self._lr_scale_buf, self._adam_step_buf

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        first_p = next((p for g in self.param_groups for p in g["params"] if p.grad is not None), None)
        if first_p is None:
            return loss
        lr_scale_t, adam_step_t = self._sync_device_scalars(first_p.device)
        adam_step_t.add_(1.0)
        self._adam_step_int += 1

        for group in self.param_groups:
            kind = group["kind"]
            base_lr = float(group["base_lr"])
            wd = float(group["weight_decay"])
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue

            lr_t = lr_scale_t * base_lr

            if kind == "muon":
                beta = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                by_shape: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
                for p in params:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
                for shape, ps in by_shape.items():
                    grads = torch.stack([p.grad for p in ps], dim=0)
                    buf_list = []
                    for p in ps:
                        st = self.state[p]
                        if "momentum_buffer" not in st:
                            st["momentum_buffer"] = torch.zeros_like(p.grad)
                        buf_list.append(st["momentum_buffer"])
                    bufs = torch.stack(buf_list, dim=0)
                    bufs_new = bufs * beta + grads
                    for idx_p, b_t in enumerate(buf_list):
                        b_t.copy_(bufs_new[idx_p])
                    u = grads + beta * bufs_new
                    orth = zeropower_via_newtonschulz5_xla(u, steps=ns_steps)
                    scale = math.sqrt(shape[0] / float(shape[1]))
                    step_coef = -(lr_t * scale)
                    for idx_p, p in enumerate(ps):
                        if wd > 0.0:
                            p.mul_(1.0 - lr_t * wd)
                        p.add_(orth[idx_p].to(p.dtype) * step_coef.to(p.dtype))
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                bc1_t = 1.0 - torch.pow(float(beta1), adam_step_t)
                bc2_t = 1.0 - torch.pow(float(beta2), adam_step_t)
                for p in params:
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = self._adam_step_int - 1
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] = self._adam_step_int
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    g = p.grad.float()
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    m_hat = m / bc1_t
                    denom = (v / bc2_t).sqrt() + eps
                    upd = m_hat / denom
                    if wd > 0.0:
                        p.mul_(1.0 - lr_t * wd)
                    p.add_((-lr_t * upd).to(p.dtype))

        return loss


# --------------------------------------------------------------------------- #
# Static-Shape CPU Batch Preparation (Zero Dynamic Shapes on TPU)
# --------------------------------------------------------------------------- #
def _pad_moves_to_m(ext: Dict[str, torch.Tensor], m_fixed: int) -> Dict[str, torch.Tensor]:
    """Pad move_* tensors along dim 1 from M_cur <= M_fixed to exact M_fixed."""
    cur_m = int(ext["move_aid"].shape[1])
    if cur_m == m_fixed:
        return ext
    if cur_m > m_fixed:
        return {
            k: (v[:, :m_fixed] if k.startswith("move_") else v)
            for k, v in ext.items()
        }
    pad_n = m_fixed - cur_m
    out = dict(ext)
    for k in ("move_aid", "move_src", "move_dst", "move_mask", "move_feats"):
        t = ext[k]
        if t.dim() == 3:
            out[k] = F.pad(t, (0, 0, 0, pad_n))
        else:
            out[k] = F.pad(t, (0, pad_n))
    return out


def _atk_to_uint8_4d(atk_int64: torch.Tensor) -> torch.Tensor:
    """Zero-copy view (N, 7, 64) int64 -> (N, 7, 64, 8) uint8 on CPU so XLA avoids int64->uint8 bitcast."""
    arr = np.ascontiguousarray(atk_int64.numpy()).view(np.uint8).reshape(*atk_int64.shape, 8)
    return torch.from_numpy(arr)


def build_static_tpu_batch_cpu(
    raw_u8: torch.Tensor,
    cfg: V5Config,
    q_mix: float,
    m_fixed: int,
    subtle_mask: Optional[torch.Tensor] = None,
    need_bellman: bool = True,
    need_mirror_cons: bool = True,
    bellman_k: int = 3,
) -> Dict[str, torch.Tensor]:
    """
    Build a 100% static-shape CPU batch dictionary from raw REC/REC_CTX uint8 rows:
      - Unpacks REC_CTX on CPU
      - Runs Rust `extract_all_batch` and pads move_* to `m_fixed`
      - Applies [B] Step 1 random mirror augmentation on CPU
      - Pre-builds static sub-batches for [F] Prophylaxis, [C] Bellman Top-K, and [B] Mirror Cons
      - Pre-views every `atk_bits` tensor to 4D uint8 `(..., 7, 64, 8)`
    """
    B = raw_u8.shape[0]
    b = unpack_ctx(raw_u8, q_mix=q_mix)

    need_a = cfg.use_attack_bias
    need_d = cfg.use_move_reasoning
    need_z = cfg.use_concepts_head
    if need_a or need_d or need_z:
        ext = extract_all_batch(
            b["board"], b["flags"], b["ep"], max_moves=m_fixed, with_concepts=need_z
        )
        if need_d:
            ext = _pad_moves_to_m(ext, m_fixed)
        b.update(ext)

    # [B] Step 1: Mirror Augmentation on CPU (handles board, hist, ep, aids, nxt, move_*, atk_bits, fut, concepts)
    b_aug, _ = mirror_batch_gpu(b, prob=0.5)

    out: Dict[str, torch.Tensor] = {
        "board": b_aug["board"],
        "flags": b_aug["flags"],
        "ep": b_aug["ep"],
        "castling": b_aug["castling"],
        "check": b_aug["check"],
        "aids": b_aug["aids"],
        "pi": b_aug["pi"],
        "wdl": b_aug["wdl"],
        "win_prob": b_aug["win_prob"],
        "subtle_mask": subtle_mask.bool() if subtle_mask is not None else torch.zeros(B, dtype=torch.bool),
    }
    if cfg.use_history and "hist_boards" in b_aug:
        out["hist_boards"] = b_aug["hist_boards"]
        out["rep_bits"] = b_aug["rep_bits"]
        out["nhist"] = b_aug["nhist"]
    if cfg.use_future_head and "fut_board" in b_aug:
        out["fut_board"] = b_aug["fut_board"]
        out["fmask"] = b_aug["fmask"]
    if cfg.use_multimove_head and "nxt" in b_aug:
        out["nxt"] = b_aug["nxt"]
    if need_z and "concepts_global" in b_aug:
        out["concepts_global"] = b_aug["concepts_global"]
        out["concepts_spatial"] = b_aug["concepts_spatial"]
    if need_a:
        out["atk_u8"] = _atk_to_uint8_4d(b_aug["atk_bits"])
    if need_d:
        for k in ("move_aid", "move_src", "move_dst", "move_mask", "move_feats"):
            out[k] = b_aug[k]

    # [F] Prophylaxis static sub-batch (B_f = max(1, B // 5))
    if cfg.threat_mode != "none":
        B_f = max(1, min(B, B // 5))
        f_chk = b_aug["check"][:B_f]
        in_chk = f_chk != 0
        b_sub = b_aug["board"][:B_f]
        swap = torch.from_numpy(_SWAP_PIECE_NP)
        flip_idx = torch.from_numpy(_FLIP_SQ_NP)
        b_opp = swap[b_sub.long()][:, flip_idx]

        c = b_aug["castling"][:B_f]
        c_opp = torch.stack([c[:, 2], c[:, 3], c[:, 0], c[:, 1]], dim=-1)
        f_opp = (c_opp[:, 0] | (c_opp[:, 1] << 1) | (c_opp[:, 2] << 2) | (c_opp[:, 3] << 3)).to(torch.uint8)
        ep_opp = torch.full((B_f,), 8, dtype=torch.uint8)

        # Substitute safe dummy board where check != 0 so Rust never sees an illegal null-move position
        dummy_b = torch.from_numpy(_DUMMY_BOARD).unsqueeze(0).expand(B_f, 64)
        b_opp_safe = torch.where(in_chk.unsqueeze(-1), dummy_b, b_opp)
        c_opp_safe = torch.where(in_chk.unsqueeze(-1), torch.zeros_like(c_opp), c_opp)
        f_opp_safe = torch.where(in_chk, torch.zeros_like(f_opp), f_opp)

        out["f_board"] = b_opp_safe
        out["f_castling"] = c_opp_safe
        out["f_ep"] = ep_opp
        out["f_check_src"] = f_chk

        if need_a or need_d:
            ext_f = extract_all_batch(b_opp_safe, f_opp_safe, ep_opp, max_moves=m_fixed, with_concepts=False)
            if need_d:
                ext_f = _pad_moves_to_m(ext_f, m_fixed)
                for k in ("move_aid", "move_src", "move_dst", "move_mask", "move_feats"):
                    out[f"f_{k}"] = ext_f[k]
            if need_a:
                out["f_atk_u8"] = _atk_to_uint8_4d(ext_f["atk_bits"])

    # [C] Bellman Top-K static sub-batch (B_c = max(1, B // 8), K = 3)
    if need_bellman and need_d and "hist_boards" in b_aug:
        B_c = max(1, min(B, B // 8))
        prior_1858 = torch.zeros((B_c, 1858), dtype=torch.float32)
        sa = b_aug["aids"][:B_c].clamp(min=0)
        va = (b_aug["aids"][:B_c] >= 0).float()
        prior_1858.scatter_add_(1, sa, b_aug["pi"][:B_c] * va)
        legal_scores = prior_1858.gather(1, b_aug["move_aid"][:B_c].clamp(0, 1857))
        legal_scores = legal_scores.masked_fill(~b_aug["move_mask"][:B_c], -1e9)
        _, topk_pos = torch.topk(legal_scores, k=bellman_k, dim=-1)  # (B_c, K)

        aids_sub = b_aug["move_aid"][:B_c].gather(1, topk_pos)
        mask_sub = b_aug["move_mask"][:B_c].gather(1, topk_pos)
        rep_idx = torch.arange(B_c).unsqueeze(1).expand(B_c, bellman_k).reshape(-1)
        flat_aids = aids_sub.reshape(-1)

        child = step_batch_positions(
            b_aug["board"][rep_idx],
            b_aug["flags"][rep_idx],
            b_aug["ep"][rep_idx],
            b_aug["hist_boards"][rep_idx],
            b_aug["rep_byte"][rep_idx],
            b_aug["nhist"][rep_idx],
            flat_aids,
        )
        c_term = child["term_flag"]  # (N_c,) 0=live, 1=mate, 2=draw, 255=invalid
        c_live = (c_term == 0) & mask_sub.reshape(-1)
        N_c = B_c * bellman_k
        dummy_b = torch.from_numpy(_DUMMY_BOARD).unsqueeze(0).expand(N_c, 64)
        cb_safe = torch.where(c_live.unsqueeze(-1), child["board"], dummy_b)
        cf_safe = torch.where(c_live, child["flags"], torch.zeros_like(child["flags"]))
        ce_safe = torch.where(c_live, child["ep"], torch.full_like(child["ep"], 8))

        out["c_topk_pos"] = topk_pos
        out["c_mask_sub"] = mask_sub
        out["c_term"] = c_term
        out["c_board"] = cb_safe
        out["c_castling"] = torch.stack([(cf_safe >> i) & 1 for i in range(4)], dim=-1)
        out["c_ep"] = ce_safe
        out["c_check"] = (cf_safe >> 4) & 1
        out["c_hist"] = child["hist"]
        out["c_rep_bits"] = torch.stack([((child["rep"] >> i) & 1).float() for i in range(8)], dim=-1)
        out["c_nhist"] = child["nhist"]
        if need_a:
            c_atk = extract_attack_bitmasks(cb_safe, cf_safe, ce_safe)
            out["c_atk_u8"] = _atk_to_uint8_4d(c_atk)

    # [B] Step 2 Mirror Consistency static sub-batch (B_m = max(1, B // 10))
    if need_mirror_cons:
        B_m = max(1, min(B, B // 10))
        m_elig = b_aug["castling"][:B_m].sum(dim=-1) == 0
        sub_b = {
            k: (v[:B_m] if torch.is_tensor(v) and v.shape[0] == B else v)
            for k, v in b_aug.items()
        }
        sub_flip, _ = mirror_batch_gpu(sub_b, flip_mask=m_elig, prob=1.0)
        out["m_elig"] = m_elig
        out["m_board"] = sub_flip["board"]
        out["m_castling"] = sub_flip["castling"]
        out["m_ep"] = sub_flip["ep"]
        out["m_check"] = sub_flip["check"]
        if cfg.use_history and "hist_boards" in sub_flip:
            out["m_hist_boards"] = sub_flip["hist_boards"]
            out["m_rep_bits"] = sub_flip["rep_bits"]
            out["m_nhist"] = sub_flip["nhist"]
        if need_a:
            out["m_atk_u8"] = _atk_to_uint8_4d(sub_flip["atk_bits"])
        if need_d:
            sub_flip = _pad_moves_to_m(sub_flip, m_fixed)
            for k in ("move_aid", "move_src", "move_dst", "move_mask", "move_feats"):
                out[f"m_{k}"] = sub_flip[k]

    return out


def static_tpu_batch_stream(
    take: List[Tuple[str, int]],
    total_rows: int,
    width: int,
    rows_ram: Optional[np.ndarray],
    per_chip_bs: int,
    start_batch: int,
    rank: int,
    world_size: int,
    seed: int,
    cfg: V5Config,
    q_mix: float,
    m_fixed: int,
    rows_960: Optional[np.ndarray],
    c960_frac: float,
    rows_subtle: Optional[np.ndarray],
    subtle_frac: float,
    total_steps: int,
    need_bellman: bool,
    need_mirror_cons: bool,
    stop: threading.Event,
):
    """
    Background CPU prefetch thread yielding 100% static-shape CPU tensors sharded by `rank`.
    """
    q_out: queue.Queue = queue.Queue(4)
    global_bs = per_chip_bs * world_size
    per_epoch_batches = max(1, total_rows // global_bs)

    def work():
        try:
            mmaps = None if rows_ram is not None else [(np.load(f, mmap_mode="r"), m) for f, m in take]
            aux_rng = np.random.default_rng([seed, 777, rank])
            step_idx = start_batch
            cur_ep = -1
            perm = None

            if rows_ram is not None:
                while not stop.is_set():
                    ep, bi = divmod(step_idx, per_epoch_batches)
                    if ep != cur_ep:
                        perm = np.random.default_rng([seed, ep]).permutation(len(rows_ram))
                        cur_ep = ep
                    base = bi * global_bs + rank * per_chip_bs
                    idx = perm[base:base + per_chip_bs]
                    raw_np = np.ascontiguousarray(rows_ram[idx])
                    raw_np, sub_mask = _mix_aux_rows(
                        raw_np, step_idx, total_steps, rows_960, c960_frac, rows_subtle, subtle_frac, aux_rng
                    )
                    item = build_static_tpu_batch_cpu(
                        torch.from_numpy(raw_np),
                        cfg=cfg,
                        q_mix=q_mix,
                        m_fixed=m_fixed,
                        subtle_mask=sub_mask,
                        need_bellman=need_bellman,
                        need_mirror_cons=need_mirror_cons,
                    )
                    while not stop.is_set():
                        try:
                            q_out.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass
                    step_idx += 1
            else:
                assert mmaps is not None
                ep = start_batch // per_epoch_batches
                skip_global_batches = start_batch % per_epoch_batches
                while not stop.is_set():
                    rng = np.random.default_rng([seed, ep])
                    shard_order = rng.permutation(len(mmaps))
                    carry: Optional[np.ndarray] = None
                    emitted = 0
                    for si in shard_order:
                        if stop.is_set():
                            break
                        mm, m_rows = mmaps[si]
                        arr = np.ascontiguousarray(mm[:m_rows].view(np.uint8).reshape(m_rows, width))
                        arr = arr[rng.permutation(m_rows)]
                        if carry is not None and len(carry) > 0:
                            arr = np.concatenate([carry, arr], axis=0)
                        n_full = (len(arr) // global_bs) * global_bs
                        carry = arr[n_full:]
                        for off in range(0, n_full, global_bs):
                            if stop.is_set():
                                break
                            if emitted < skip_global_batches:
                                emitted += 1
                                continue
                            r_off = off + rank * per_chip_bs
                            raw_np = np.ascontiguousarray(arr[r_off:r_off + per_chip_bs])
                            raw_np, sub_mask = _mix_aux_rows(
                                raw_np, step_idx, total_steps, rows_960, c960_frac, rows_subtle, subtle_frac, aux_rng
                            )
                            item = build_static_tpu_batch_cpu(
                                torch.from_numpy(raw_np),
                                cfg=cfg,
                                q_mix=q_mix,
                                m_fixed=m_fixed,
                                subtle_mask=sub_mask,
                                need_bellman=need_bellman,
                                need_mirror_cons=need_mirror_cons,
                            )
                            while not stop.is_set():
                                try:
                                    q_out.put(item, timeout=0.5)
                                    break
                                except queue.Full:
                                    pass
                            emitted += 1
                            step_idx += 1
                    skip_global_batches = 0
                    ep += 1
        except Exception as e:
            q_out.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q_out.get()
        if isinstance(item, Exception):
            raise item
        yield item


def _mix_aux_rows(
    raw_np: np.ndarray,
    step_idx: int,
    total_steps: int,
    rows_960: Optional[np.ndarray],
    c960_frac: float,
    rows_subtle: Optional[np.ndarray],
    subtle_frac: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, torch.Tensor]:
    cur_bs = len(raw_np)
    if rows_960 is not None and len(rows_960) > 0 and c960_frac > 0.0:
        prog = step_idx / float(max(1, total_steps))
        frac_960 = c960_frac if prog < 0.85 else c960_frac * max(0.0, (1.0 - prog) / 0.15)
        n_960 = min(cur_bs, int(round(cur_bs * frac_960)))
        if n_960 > 0 and rows_960.shape[1] == raw_np.shape[1]:
            i960 = rng.integers(0, len(rows_960), size=n_960)
            dst = rng.choice(cur_bs, size=n_960, replace=False)
            raw_np[dst] = rows_960[i960]

    sub_mask = torch.zeros(cur_bs, dtype=torch.bool)
    if rows_subtle is not None and len(rows_subtle) > 0 and subtle_frac > 0.0:
        n_sub = min(cur_bs, int(round(cur_bs * subtle_frac)))
        if n_sub > 0 and rows_subtle.shape[1] == raw_np.shape[1]:
            isub = rng.integers(0, len(rows_subtle), size=n_sub)
            dst_sub = rng.choice(cur_bs, size=n_sub, replace=False)
            raw_np[dst_sub] = rows_subtle[isub]
            sub_mask[torch.from_numpy(dst_sub)] = True

    return raw_np, sub_mask


# --------------------------------------------------------------------------- #
# Static-Shape XLA Loss Functions (zero .any(), zero .sum() == 0 Python branches)
# --------------------------------------------------------------------------- #
def _future_board_loss_static(out: Dict[str, torch.Tensor], fut_board: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
    dev = fut_board.device
    m = fmask.float()
    sq_logits = out["fut_sq_logits"].float()
    ce_sq = F.cross_entropy(sq_logits.permute(0, 3, 1, 2), fut_board.long(), reduction="none").mean(dim=-1)
    w_sq = torch.tensor([1.0, 0.40, 0.15], device=dev).unsqueeze(0) * m
    l_sq = (ce_sq * w_sq).sum() / w_sq.sum().clamp(min=1e-6)

    fb = fut_board.long()
    kp_tgt = torch.stack([fb == 1, fb == 7, fb == 6, fb == 12], dim=-1).float()
    bce_kp = F.binary_cross_entropy_with_logits(out["fut_kp_logits"].float(), kp_tgt, reduction="none").mean(dim=(-1, -2))
    w_kp = torch.tensor([0.8, 1.0, 1.0], device=dev).unsqueeze(0) * m
    l_kp = (bce_kp * w_kp).sum() / w_kp.sum().clamp(min=1e-6)

    max_counts = torch.tensor([8, 2, 2, 2, 1, 1, 8, 2, 2, 2, 1, 1], dtype=torch.float32, device=dev)
    oh = F.one_hot(fb, 13)[..., 1:].float()
    surv_tgt = oh.sum(dim=2) / max_counts.view(1, 1, 12)
    sl1 = F.smooth_l1_loss(out["fut_surv_preds"].float(), surv_tgt, reduction="none").mean(dim=-1)
    w_surv = torch.tensor([0.5, 1.0, 1.0], device=dev).unsqueeze(0) * m
    l_surv = (sl1 * w_surv).sum() / w_surv.sum().clamp(min=1e-6)
    return l_sq + 0.5 * l_kp + 0.5 * l_surv


def _multimove_loss_static(mm_logits: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    weights = (0.50, 0.30, 0.15)
    total = mm_logits.sum() * 0.0
    w_sum = mm_logits.sum() * 0.0
    for k in range(3):
        tgt = nxt[:, k + 1].long()
        valid = (tgt >= 0).float()
        has_any = (valid.sum() > 0).float()
        ce = F.cross_entropy(mm_logits[:, k, :].float(), tgt.clamp(min=0), reduction="none")
        l_k = (ce * valid).sum() / valid.sum().clamp(min=1.0)
        total = total + (weights[k] * has_any) * l_k
        w_sum = w_sum + weights[k] * has_any
    return total / w_sum.clamp(min=1e-6)


def _prophylaxis_loss_static(
    threat_src_logits: torch.Tensor,
    threat_dst_logits: torch.Tensor,
    target_pi_opp: torch.Tensor,
    check_mask: torch.Tensor,
) -> torch.Tensor:
    dev = threat_src_logits.device
    valid = (check_mask == 0).float()
    src_idx = torch.as_tensor(ACTION_SRC ^ 56, dtype=torch.long, device=dev)
    dst_idx = torch.as_tensor(ACTION_DST ^ 56, dtype=torch.long, device=dev)

    p_src = torch.zeros((target_pi_opp.shape[0], 64), dtype=torch.float32, device=dev)
    p_dst = torch.zeros((target_pi_opp.shape[0], 64), dtype=torch.float32, device=dev)
    p_src.scatter_add_(1, src_idx.unsqueeze(0).expand_as(target_pi_opp), target_pi_opp.float())
    p_dst.scatter_add_(1, dst_idx.unsqueeze(0).expand_as(target_pi_opp), target_pi_opp.float())
    p_src = p_src / p_src.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    p_dst = p_dst / p_dst.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    ce_src = -(p_src * F.log_softmax(threat_src_logits.float(), dim=-1)).sum(dim=-1)
    ce_dst = -(p_dst * F.log_softmax(threat_dst_logits.float(), dim=-1)).sum(dim=-1)
    return ((ce_src + ce_dst) * valid).sum() / valid.sum().clamp(min=1.0)


def _sibling_ranking_loss_static(
    q_wdl: torch.Tensor,
    target_winp: torch.Tensor,
    eval_mask: torch.Tensor,
    delta_min: float = 0.04,
    beta: float = 6.0,
) -> torch.Tensor:
    probs = F.softmax(q_wdl.float(), dim=-1)
    q_hat = probs[..., 0] + 0.5 * probs[..., 1]
    diff_t = target_winp.unsqueeze(-1) - target_winp.unsqueeze(-2)
    diff_q = q_hat.unsqueeze(-1) - q_hat.unsqueeze(-2)
    pair_valid = eval_mask.unsqueeze(-1) & eval_mask.unsqueeze(-2) & (diff_t > delta_min)
    w = (diff_t * pair_valid.float()).clamp(min=0.0)
    loss_ij = F.softplus(-beta * diff_q)
    return (w * loss_ij).sum() / w.sum().clamp(min=1e-6)


def _mirror_consistency_loss_static(
    logits_orig: torch.Tensor,
    wdl_orig: torch.Tensor,
    logits_flip: torch.Tensor,
    wdl_flip: torch.Tensor,
    elig_mask: torch.Tensor,
    max_kl: float = 5.0,
) -> torch.Tensor:
    dev = logits_orig.device
    act_m = torch.as_tensor(ACTION_MIRROR, dtype=torch.long, device=dev)

    p_orig = F.softmax(logits_orig.float(), dim=-1).clamp(min=1e-8)
    log_p_orig = F.log_softmax(logits_orig.float(), dim=-1)
    logits_unflip = logits_flip.float()[:, act_m]
    p_unflip = F.softmax(logits_unflip, dim=-1).clamp(min=1e-8)
    log_p_unflip = F.log_softmax(logits_unflip, dim=-1)

    kl_p = 0.5 * (
        (p_orig.detach() * (p_orig.detach().log() - log_p_unflip)).sum(dim=-1)
        + (p_unflip.detach() * (p_unflip.detach().log() - log_p_orig)).sum(dim=-1)
    ).clamp(min=0.0, max=max_kl)

    w_orig = F.softmax(wdl_orig.float(), dim=-1).clamp(min=1e-8)
    log_w_orig = F.log_softmax(wdl_orig.float(), dim=-1)
    w_flip = F.softmax(wdl_flip.float(), dim=-1).clamp(min=1e-8)
    log_w_flip = F.log_softmax(wdl_flip.float(), dim=-1)

    kl_w = 0.5 * (
        (w_orig.detach() * (w_orig.detach().log() - log_w_flip)).sum(dim=-1)
        + (w_flip.detach() * (w_flip.detach().log() - log_w_orig)).sum(dim=-1)
    ).clamp(min=0.0, max=max_kl)

    m = elig_mask.float()
    return ((kl_p + kl_w) * m).sum() / m.sum().clamp(min=1.0)


def _forward_main_tpu(
    model: ChessModelV5,
    batch: Dict[str, torch.Tensor],
    cfg: V5Config,
    training: bool,
    return_aux: bool,
    prefix: str = "",
) -> Dict[str, torch.Tensor]:
    sq_cur, sq_hist, rule = build_features(
        batch[f"{prefix}board"],
        batch[f"{prefix}castling"],
        batch[f"{prefix}ep"],
        batch[f"{prefix}check"],
        hist_boards=batch.get(f"{prefix}hist_boards") if cfg.use_history else None,
        rep_bits=batch.get(f"{prefix}rep_bits") if cfg.use_history else None,
        nhist=batch.get(f"{prefix}nhist") if cfg.use_history else None,
        history_dropout=cfg.history_dropout if training else 0.0,
        training=training,
    )
    return model(
        sq_cur=sq_cur,
        rule_feats=rule,
        sq_hist=sq_hist if cfg.use_history else None,
        atk_bits=batch.get(f"{prefix}atk_u8") if cfg.use_attack_bias else None,
        move_aid=batch.get(f"{prefix}move_aid") if cfg.use_move_reasoning else None,
        move_src=batch.get(f"{prefix}move_src") if cfg.use_move_reasoning else None,
        move_dst=batch.get(f"{prefix}move_dst") if cfg.use_move_reasoning else None,
        move_mask=batch.get(f"{prefix}move_mask") if cfg.use_move_reasoning else None,
        move_feats=batch.get(f"{prefix}move_feats") if cfg.use_move_reasoning else None,
        return_aux=return_aux,
    )


def compute_tpu_step_loss(
    model: ChessModelV5,
    ema_model: ChessModelV5,
    batch: Dict[str, torch.Tensor],
    cfg: V5Config,
    step: int,
    total_steps: int,
    w_c: float,
    w_b_cons: float,
    cast_ctx,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Pure static-shape forward + all V5 losses on device. Returns (loss, detached_log_tensors).
    """
    B = batch["board"].shape[0]

    # 1. [F] Pre-built static null-move opponent policy targets via EMA (no_grad)
    opp_pi = None
    if cfg.threat_mode != "none" and "f_board" in batch:
        with torch.no_grad():
            f_sq_cur, f_sq_hist, f_rule = build_features(
                batch["f_board"], batch["f_castling"], batch["f_ep"],
                torch.zeros_like(batch["f_ep"]), training=False,
            )
            with cast_ctx():
                f_out = ema_model(
                    sq_cur=f_sq_cur,
                    rule_feats=f_rule,
                    sq_hist=f_sq_hist if cfg.use_history else None,
                    atk_bits=batch.get("f_atk_u8") if cfg.use_attack_bias else None,
                    move_aid=batch.get("f_move_aid") if cfg.use_move_reasoning else None,
                    move_src=batch.get("f_move_src") if cfg.use_move_reasoning else None,
                    move_dst=batch.get("f_move_dst") if cfg.use_move_reasoning else None,
                    move_mask=batch.get("f_move_mask") if cfg.use_move_reasoning else None,
                    move_feats=batch.get("f_move_feats") if cfg.use_move_reasoning else None,
                    return_aux=False,
                )
            opp_pi = F.softmax(f_out["policy_logits"].float(), dim=-1)

    # 2. Main Forward
    with cast_ctx():
        out = _forward_main_tpu(model, batch, cfg, training=True, return_aux=True)

    # 3. Core Policy [AM], WDL, HL-Gauss Value, Surprise [X]
    pi_clean = prune_leela_policy(batch["pi"], p_min=0.015, tau_pi=0.90)
    logp_all = F.log_softmax(out["policy_logits"].float(), dim=-1)
    sa = batch["aids"].clamp(min=0)
    va = (batch["aids"] >= 0).float()
    pol_per_sample = -(pi_clean * (logp_all.gather(1, sa) * va)).sum(dim=-1)

    logw = F.log_softmax(out["wdl_logits"].float(), dim=-1)
    wdl_per_sample = -(batch["wdl"].float() * logw).sum(dim=-1)

    val_tgt = hl_gauss_target(batch["win_prob"], out["value_logits"].shape[-1])
    val_per_sample = -(val_tgt * F.log_softmax(out["value_logits"].float(), dim=-1)).sum(dim=-1)

    with torch.no_grad():
        h_pi = -(pi_clean * pi_clean.clamp(min=1e-8).log() * va).sum(dim=-1)
        w_tgt = batch["wdl"].float()
        h_wdl = -(w_tgt * w_tgt.clamp(min=1e-8).log()).sum(dim=-1)
        kl_pol = (pol_per_sample.detach().float() - h_pi).clamp(min=0.0)
        kl_wdl = (wdl_per_sample.detach().float() - h_wdl).clamp(min=0.0)
    w_surp = surprise_weights(kl_pol, kl_wdl, step, total_steps)

    l_pol = (pol_per_sample * w_surp).mean()
    keep_v = (~batch["subtle_mask"]).float()
    val_w = keep_v * w_surp
    l_wdl = (wdl_per_sample * val_w).sum() / val_w.sum().clamp(min=1.0)
    l_val = (val_per_sample * val_w).sum() / val_w.sum().clamp(min=1.0)
    loss = l_pol + l_wdl + l_val

    top1 = (out["policy_logits"].argmax(dim=-1) == batch["aids"][:, 0]).float().mean()
    logs: Dict[str, torch.Tensor] = {
        "pol": pol_per_sample.mean().detach(),
        "wdl": ((wdl_per_sample * keep_v).sum() / keep_v.sum().clamp(min=1.0)).detach(),
        "val": ((val_per_sample * keep_v).sum() / keep_v.sum().clamp(min=1.0)).detach(),
        "top1": top1.detach(),
    }

    # 4. Aux Heads [E, Q, Z, F]
    if "fut_sq_logits" in out and "fut_board" in batch:
        l_e = _future_board_loss_static(out, batch["fut_board"], batch["fmask"])
        loss = loss + 0.15 * l_e
        logs["e"] = l_e.detach()

    if "multimove_logits" in out and "nxt" in batch:
        l_q_nxt = _multimove_loss_static(out["multimove_logits"], batch["nxt"])
        loss = loss + 0.20 * l_q_nxt
        logs["q_nxt"] = l_q_nxt.detach()

    if "concepts_global" in out and "concepts_global" in batch:
        l_z = concepts_loss(out, batch["concepts_global"], batch["concepts_spatial"])
        loss = loss + 0.10 * l_z
        logs["z"] = l_z.detach()

    if "threat_src_logits" in out and opp_pi is not None:
        B_f = opp_pi.shape[0]
        l_f = _prophylaxis_loss_static(
            out["threat_src_logits"][:B_f],
            out["threat_dst_logits"][:B_f],
            opp_pi,
            batch["f_check_src"],
        )
        loss = loss + 0.15 * l_f
        logs["f"] = l_f.detach()

    # 5. [C] + [AL] + [AJ] Static-shape Bellman Top-K
    if w_c > 0.0 and "q_wdl" in out and "c_topk_pos" in batch:
        topk_pos = batch["c_topk_pos"]
        B_c, K = topk_pos.shape
        with torch.no_grad():
            c_sq_cur, c_sq_hist, c_rule = build_features(
                batch["c_board"],
                batch["c_castling"],
                batch["c_ep"],
                batch["c_check"],
                hist_boards=batch["c_hist"] if cfg.use_history else None,
                rep_bits=batch["c_rep_bits"] if cfg.use_history else None,
                nhist=batch["c_nhist"] if cfg.use_history else None,
                training=False,
            )
            with cast_ctx():
                out_ema = ema_model(
                    sq_cur=c_sq_cur,
                    rule_feats=c_rule,
                    sq_hist=c_sq_hist if cfg.use_history else None,
                    atk_bits=batch.get("c_atk_u8") if cfg.use_attack_bias else None,
                    value_only=True,
                )
            wdl_child = F.softmax(out_ema["wdl_logits"].float(), dim=-1)
            q_live = wdl_child[:, [2, 1, 0]]  # flip [W, D, L] -> parent [L, D, W]

            c_term = batch["c_term"]
            dev = q_live.device
            mate_t = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=dev).view(1, 3)
            draw_t = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev).view(1, 3)
            q_tgt = torch.where((c_term == 1).unsqueeze(-1), mate_t, q_live)
            q_tgt = torch.where((c_term == 2).unsqueeze(-1), draw_t, q_tgt)
            q_tgt = q_tgt.view(B_c, K, 3)
            k_valid = batch["c_mask_sub"] & (c_term.view(B_c, K) != 255)

        q_pred_k = out["q_wdl"][:B_c].gather(1, topk_pos.unsqueeze(-1).expand(-1, -1, 3))
        ramp = w_c / 0.40
        ce_c = -(q_tgt * F.log_softmax(q_pred_k.float(), dim=-1)).sum(dim=-1)
        l_c = (ce_c * k_valid.float()).sum() / k_valid.float().sum().clamp(min=1.0)
        loss = loss + w_c * l_c
        logs["c"] = l_c.detach()

        v_k = q_tgt[..., 0] + 0.5 * q_tgt[..., 1]
        l_al = _sibling_ranking_loss_static(q_pred_k, v_k, k_valid, delta_min=0.04, beta=6.0)
        loss = loss + (0.10 * ramp) * l_al
        logs["al"] = l_al.detach()

        full_v = torch.zeros_like(out["move_logits"][:B_c], dtype=torch.float32)
        full_mask = torch.zeros_like(batch["move_mask"][:B_c])
        full_v.scatter_(1, topk_pos, v_k)
        full_mask.scatter_(1, topk_pos, k_valid)
        l_aj = blunder_tail_loss(out["move_logits"][:B_c], batch["move_mask"][:B_c], full_mask, full_v)
        loss = loss + (0.50 * ramp) * l_aj
        logs["aj"] = l_aj.detach()

    # 6. [B] Step 2 Mirror Consistency (static B_m sub-batch)
    if w_b_cons > 0.0 and "m_board" in batch:
        B_m = batch["m_board"].shape[0]
        with cast_ctx():
            out_flip = _forward_main_tpu(model, batch, cfg, training=True, return_aux=False, prefix="m_")
        l_cons = _mirror_consistency_loss_static(
            out["policy_logits"][:B_m], out["wdl_logits"][:B_m],
            out_flip["policy_logits"], out_flip["wdl_logits"],
            batch["m_elig"],
        )
        loss = loss + w_b_cons * l_cons
        logs["b_cons"] = l_cons.detach()

    return loss, logs


# --------------------------------------------------------------------------- #
# Distributed Static-Shape Validation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_leela_tpu(
    ema_model: ChessModelV5,
    val_np: np.ndarray,
    cfg: V5Config,
    dev: torch.device,
    cast_ctx,
    q_mix: float,
    m_fixed: int,
    eval_bs: int,
    rank: int,
    world_size: int,
    xm=None,
) -> Dict[str, float]:
    ema_model.eval()
    n_total = len(val_np)
    # Shard validation rows across ranks
    my_rows = val_np[rank::world_size]
    tot_pol = torch.zeros((), dtype=torch.float32, device=dev)
    tot_wdl = torch.zeros((), dtype=torch.float32, device=dev)
    tot_top = torch.zeros((), dtype=torch.float32, device=dev)
    tot_n = torch.zeros((), dtype=torch.float32, device=dev)

    if len(my_rows) > 0:
        u8_all = np.ascontiguousarray(my_rows.view(np.uint8).reshape(len(my_rows), -1))
        for i in range(0, len(u8_all), eval_bs):
            chunk = u8_all[i:i + eval_bs]
            real_k = len(chunk)
            if real_k < eval_bs:
                pad_rows = np.repeat(chunk[:1], eval_bs - real_k, axis=0)
                chunk = np.concatenate([chunk, pad_rows], axis=0)
            row_mask = torch.arange(eval_bs) < real_k
            b_det = unpack_ctx(torch.from_numpy(chunk), q_mix=q_mix)
            b_cpu: Dict[str, torch.Tensor] = {
                k: b_det[k]
                for k in ("board", "flags", "ep", "castling", "check", "aids", "pi", "wdl", "win_prob")
            }
            if cfg.use_history and "hist_boards" in b_det:
                b_cpu["hist_boards"] = b_det["hist_boards"]
                b_cpu["rep_bits"] = b_det["rep_bits"]
                b_cpu["nhist"] = b_det["nhist"]
            if cfg.use_attack_bias or cfg.use_move_reasoning:
                ext = extract_all_batch(b_det["board"], b_det["flags"], b_det["ep"], max_moves=m_fixed, with_concepts=False)
                if cfg.use_move_reasoning:
                    ext = _pad_moves_to_m(ext, m_fixed)
                    for k in ("move_aid", "move_src", "move_dst", "move_mask", "move_feats"):
                        b_cpu[k] = ext[k]
                if cfg.use_attack_bias:
                    b_cpu["atk_u8"] = _atk_to_uint8_4d(ext["atk_bits"])

            b_dev = {k: v.to(dev) for k, v in b_cpu.items() if torch.is_tensor(v)}
            rm_dev = row_mask.to(dev).float()
            with cast_ctx():
                out = _forward_main_tpu(ema_model, b_dev, cfg, training=False, return_aux=False)
            logp = F.log_softmax(out["policy_logits"].float(), dim=-1)
            sa = b_dev["aids"].clamp(min=0)
            va = (b_dev["aids"] >= 0).float()
            ce_pol = -(b_dev["pi"] * logp.gather(1, sa) * va).sum(dim=-1)
            ce_wdl = -(b_dev["wdl"] * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(dim=-1)
            top1 = (out["policy_logits"].argmax(dim=-1) == b_dev["aids"][:, 0]).float()

            tot_pol = tot_pol + (ce_pol * rm_dev).sum()
            tot_wdl = tot_wdl + (ce_wdl * rm_dev).sum()
            tot_top = tot_top + (top1 * rm_dev).sum()
            tot_n = tot_n + rm_dev.sum()

    if xm is not None:
        xm.mark_step()
        tot_pol = xm.all_reduce(xm.REDUCE_SUM, tot_pol)
        tot_wdl = xm.all_reduce(xm.REDUCE_SUM, tot_wdl)
        tot_top = xm.all_reduce(xm.REDUCE_SUM, tot_top)
        tot_n = xm.all_reduce(xm.REDUCE_SUM, tot_n)
        xm.mark_step()

    denom = max(1.0, float(tot_n.item()))
    ema_model.train()
    return {
        "ce_policy": float(tot_pol.item()) / denom,
        "ce_wdl": float(tot_wdl.item()) / denom,
        "top1": float(tot_top.item()) / denom,
    }


# --------------------------------------------------------------------------- #
# Worker Entry Point (Runs on All 8 TPU Chips or 1 CPU Process)
# --------------------------------------------------------------------------- #
def _mp_fn(index: int, args):
    if args.cpu_test:
        xm = None
        dev = torch.device("cpu")
        rank, world_size = 0, 1
        is_master = True
        cast_ctx = nullcontext
    else:
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        dev = xm.xla_device()
        rank = xr.global_ordinal() if hasattr(xr, "global_ordinal") else xm.get_ordinal()
        world_size = xr.world_size() if hasattr(xr, "world_size") else xm.xrt_world_size()
        is_master = xm.is_master_ordinal()
        cast_ctx = lambda: torch.autocast(device_type="xla", dtype=torch.bfloat16)

    out_dir = os.path.join(args.ab_dir, args.name)
    if is_master:
        os.makedirs(out_dir, exist_ok=True)
    if xm is not None:
        xm.rendezvous("mkdir")

    flags = parse_flags(args.flag)
    cfg = make_config(args.preset, **flags)

    torch.manual_seed(args.seed)
    model = ChessModelV5(cfg).to(dev)
    opt = MuonAdamWXLA(
        model,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_weight_decay,
        width_mult=cfg.width_mult,
        use_mup=cfg.use_mup,
    )
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())

    take, n_rows, width = discover_shards(args.t80, args.limit, args.skip_rows)
    if is_master and args.skip_rows:
        print(f"[{args.name}] skipped first {args.skip_rows:,} rows -> using {len(take)} shards", flush=True)
    use_mmap = (n_rows * width) > (args.in_ram_gb * (1024 ** 3))
    rows_ram = None if use_mmap else load_shards_in_ram(take, n_rows, width)

    val_path = args.val_npy or os.path.join(args.t80[0], "val.npy")
    val_np = np.load(val_path)[:args.val_rows]
    if len(val_np) == 0:
        raise SystemExit(f"ERROR: empty validation shard {val_path}")

    rows_960 = None
    if args.t80_960:
        t960, n960, w960 = discover_shards(args.t80_960, min(args.limit, 50_000_000))
        rows_960 = load_shards_in_ram(t960, n960, w960)

    rows_subtle = None
    if args.subtle:
        tsub, nsub, wsub = discover_shards(args.subtle, min(args.limit, 50_000_000))
        rows_subtle = load_shards_in_ram(tsub, nsub, wsub)
        if is_master:
            print(f"[{args.name}] subtle pool: {nsub:,} pos | mix_frac={args.subtle_frac:.2f}", flush=True)

    global_bs = args.per_chip_batch * world_size
    total = max(1, int(args.epochs * n_rows) // global_bs)

    sig = {
        "limit": args.limit,
        "preset": args.preset,
        "flags": flags,
        "bs": global_bs,
        "per_chip_bs": args.per_chip_batch,
        "world_size": world_size,
        "m_fixed": args.max_moves,
        "lr_muon": args.lr_muon,
        "lr_adam": args.lr_adam,
        "muon_wd": args.muon_weight_decay,
        "w_mirror_cons": args.w_mirror_cons,
        "skip_aux_warmup": bool(args.skip_aux_warmup),
        "seed": args.seed,
        "data_seed": args.data_seed,
    }
    if args.init_from:
        sig["init_from"] = os.path.basename(args.init_from)
    if args.subtle:
        sig["subtle_frac"] = args.subtle_frac

    if is_master:
        print(
            f"[{args.name}] TPU world_size={world_size} | {args.preset} {model.count_parameters()/1e6:.2f}M "
            f"(infer {model.count_parameters(inference_only=True)/1e6:.2f}M) | "
            f"global_bs={global_bs} ({args.per_chip_batch}x{world_size}) | M_FIXED={args.max_moves} | "
            f"{n_rows:,} pos ({'mmap' if use_mmap else 'RAM'}) | {total:,} steps",
            flush=True,
        )

    step, latest = 0, f"{out_dir}/ckpt_latest.pt"
    best_val_pol = float("inf")
    if os.path.exists(latest):
        c = torch.load(latest, map_location="cpu", weights_only=False)
        if c["sig"] != sig:
            raise SystemExit(f"ERROR: {latest} belongs to a different run {c['sig']}")
        model.load_state_dict(c["raw"])
        ema_model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        step = int(c["step"])
        best_val_pol = float(c.get("best_val_pol", float("inf")))
        if is_master:
            print(f"[{args.name}] Resumed from step {step}", flush=True)
    elif args.init_from:
        c0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd0 = c0["model"] if isinstance(c0, dict) and "model" in c0 else c0
        missing, unexpected = model.load_state_dict(sd0, strict=False)
        miss_aux = [k for k in missing if k.startswith("aux_heads.")]
        if miss_aux:
            raise SystemExit(
                f"ERROR --init-from: checkpoint missing {len(miss_aux)} aux_heads params (is it *_infer.pt?)."
            )
        if [k for k in missing if not k.startswith("aux_heads.")]:
            raise SystemExit(f"ERROR --init-from: missing core params: {missing[:5]}...")
        ema_model.load_state_dict(model.state_dict())
        if is_master:
            print(f"[{args.name}] Initialized from {args.init_from} (unexpected={len(unexpected)})", flush=True)

    if xm is not None:
        xm.broadcast_master_param(model)
        xm.broadcast_master_param(ema_model)

    def save_ckpt(path: str, payload: dict):
        if xm is not None:
            xm.save(payload, path + ".tmp", master_only=True)
            xm.rendezvous("save_tmp_" + os.path.basename(path))
            if is_master:
                os.replace(path + ".tmp", path)
            xm.rendezvous("save_done_" + os.path.basename(path))
        else:
            torch.save(payload, path + ".tmp")
            os.replace(path + ".tmp", path)

    def save_latest():
        save_ckpt(latest, {
            "sig": sig,
            "cfg": model.config_dict(),
            "step": step,
            "best_val_pol": best_val_pol,
            "model": ema_model.state_dict(),
            "raw": model.state_dict(),
            "opt": opt.state_dict(),
        })

    def maybe_save_best(metrics: Dict[str, float]):
        nonlocal best_val_pol
        cur_pol = float(metrics["ce_policy"])
        if cur_pol < best_val_pol:
            best_val_pol = cur_pol
            save_ckpt(f"{out_dir}/ckpt_best.pt", {
                "cfg": model.config_dict(),
                "model": ema_model.state_dict(),
                "sig": sig,
                "step": step,
                "val": metrics,
            })
            # Export inference-only state dict cleanly
            infer_sd = {k: v for k, v in ema_model.state_dict().items() if not k.startswith("aux_heads.")}
            save_ckpt(f"{out_dir}/ckpt_best_infer.pt", {
                "cfg": model.config_dict(),
                "model": infer_sd,
                "sig": sig,
                "step": step,
                "val": metrics,
            })

    stop = threading.Event()
    stream = static_tpu_batch_stream(
        take=take,
        total_rows=n_rows,
        width=width,
        rows_ram=rows_ram,
        per_chip_bs=args.per_chip_batch,
        start_batch=step,
        rank=rank,
        world_size=world_size,
        seed=args.data_seed,
        cfg=cfg,
        q_mix=args.q_mix,
        m_fixed=args.max_moves,
        rows_960=rows_960,
        c960_frac=args.c960_frac,
        rows_subtle=rows_subtle,
        subtle_frac=args.subtle_frac,
        total_steps=total,
        need_bellman=cfg.use_move_reasoning,
        need_mirror_cons=(args.w_mirror_cons > 0.0),
        stop=stop,
    )

    end = min(total, args.max_steps or total)
    log_path = f"{out_dir}/train_log.jsonl"
    acc_logs: Dict[str, torch.Tensor] = {}
    acc_n = 0
    t0 = time.time()
    t_begin = time.time()
    curve = []
    model.train()

    while step < end:
        # Check wall-clock budget cleanly (coordinated via master so all 8 chips exit together)
        elapsed_min = (time.time() - t_begin) / 60.0
        time_up_flag = torch.tensor(1 if (is_master and args.max_minutes > 0 and elapsed_min >= args.max_minutes) else 0, dtype=torch.int32, device=dev)
        if xm is not None:
            time_up_flag = xm.all_reduce(xm.REDUCE_SUM, time_up_flag)
            xm.mark_step()
        if int(time_up_flag.item()) > 0:
            if is_master:
                print(f"[{args.name}] Reached --max-minutes {args.max_minutes:.1f}; saving & stopping cleanly at step {step}", flush=True)
            break

        batch_cpu = next(stream)
        batch_dev = {k: v.to(dev) for k, v in batch_cpu.items() if torch.is_tensor(v)}

        w_c = 0.40 if args.skip_aux_warmup else bellman_schedule_weight(step, total, 0.40)
        w_b_cons = (
            (args.w_mirror_cons if args.skip_aux_warmup else mirror_cons_schedule_weight(step, total, args.w_mirror_cons))
            if args.w_mirror_cons > 0.0
            else 0.0
        )

        loss, step_logs = compute_tpu_step_loss(
            model=model,
            ema_model=ema_model,
            batch=batch_dev,
            cfg=cfg,
            step=step,
            total_steps=total,
            w_c=w_c,
            w_b_cons=w_b_cons,
            cast_ctx=cast_ctx,
        )

        loss.backward()
        if xm is not None:
            xm.reduce_gradients(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

        lr_scale = wsd_lr_scale(step, total)
        opt.set_lr_scale(lr_scale)
        opt.step()
        opt.zero_grad(set_to_none=True)

        # In-place EMA update on device
        decay = min(args.ema, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for q_p, p in zip(ema_model.parameters(), params):
                q_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

        if xm is not None:
            xm.mark_step()

        step_logs["grad_norm"] = gn.detach()
        for k, v in step_logs.items():
            acc_logs[k] = acc_logs[k] + v if k in acc_logs else v.clone()
        acc_n += 1
        step += 1

        if step % args.log_every == 0 or step == end:
            avg_logs: Dict[str, float] = {}
            for k, vt in acc_logs.items():
                val_t = vt / float(acc_n)
                if xm is not None:
                    val_t = xm.all_reduce(xm.REDUCE_SUM, val_t) / float(world_size)
                avg_logs[k] = float(val_t.item())
            if not all(math.isfinite(v) for v in avg_logs.values()):
                raise SystemExit(f"ERROR: non-finite loss at step {step}: {avg_logs}")
            dt = time.time() - t0
            pos_per_s = acc_n * global_bs / max(dt, 1e-6)
            if is_master:
                print(
                    f"[{step:5d}/{total}] scale {lr_scale:.2f} | {pos_per_s:6.0f} pos/s | "
                    + " | ".join(f"{k} {v:.4f}" for k, v in avg_logs.items()),
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "step": step,
                        "lr_scale": round(lr_scale, 4),
                        "pos_per_sec": round(pos_per_s, 1),
                        "w_c": round(w_c, 4),
                        "w_b_cons": round(w_b_cons, 4),
                        **avg_logs,
                    }) + "\n")
            acc_logs, acc_n, t0 = {}, 0, time.time()

        if args.val_every and step % args.val_every == 0 and step < end:
            m = evaluate_leela_tpu(
                ema_model, val_np, cfg, dev, cast_ctx, args.q_mix, args.max_moves,
                min(256, args.per_chip_batch), rank, world_size, xm=xm,
            )
            maybe_save_best(m)
            curve.append({"step": step, "seen": step * global_bs, **m})
            if is_master:
                print(f"  >>> VAL @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)

        if step % args.save_every == 0:
            save_latest()

    stop.set()
    save_latest()
    secs = time.time() - t_begin
    m = evaluate_leela_tpu(
        ema_model, val_np, cfg, dev, cast_ctx, args.q_mix, args.max_moves,
        min(256, args.per_chip_batch), rank, world_size, xm=xm,
    )
    maybe_save_best(m)
    curve.append({"step": step, "seen": step * global_bs, **m})
    if is_master:
        print(f"  >>> VAL final @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)

    save_ckpt(f"{out_dir}/ckpt.pt", {"cfg": model.config_dict(), "model": ema_model.state_dict(), "sig": sig})
    infer_sd = {k: v for k, v in ema_model.state_dict().items() if not k.startswith("aux_heads.")}
    save_ckpt(f"{out_dir}/ckpt_infer.pt", {"cfg": model.config_dict(), "model": infer_sd, "sig": sig})

    if is_master:
        res = {
            "name": args.name,
            **sig,
            "params": model.count_parameters(),
            "params_infer": model.count_parameters(inference_only=True),
            "device": "cpu-test" if args.cpu_test else f"tpu-v5e-{world_size}",
            "train_seconds": round(secs, 2),
            "val": m,
            "curve": curve,
            "note": args.note,
        }
        with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    if xm is not None:
        xm.rendezvous("done")


def main(argv=None):
    args = parse_args(argv)
    if args.cpu_test:
        _mp_fn(0, args)
        return
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    os.environ.setdefault("XLA_USE_BF16", "0")
    import torch_xla
    import torch_xla.distributed.xla_multiprocessing as xmp
    if hasattr(torch_xla, "launch"):
        torch_xla.launch(_mp_fn, args=(args,))
    else:
        xmp.spawn(_mp_fn, args=(args,), nprocs=None)


if __name__ == "__main__":
    main()
