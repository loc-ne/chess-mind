"""Hybrid Muon + AdamW Optimizer [Y], Spectral uP Scaling [AG], and WSD LR Schedule."""
from __future__ import annotations
import math
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn


_CUDA_BF16_OK: bool | None = None


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the orthogonalized matrix (polar factor) of 2D gradient G.
    Runs in bfloat16 on CUDA when supported, fp32 on CPU.
    """
    global _CUDA_BF16_OK
    assert G.ndim in (2, 3)
    a, b, c = 3.4445, -4.7750, 2.0315
    if G.is_cuda:
        if _CUDA_BF16_OK is None:
            _CUDA_BF16_OK = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        use_bf16 = _CUDA_BF16_OK
    else:
        use_bf16 = False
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


def wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.15,
    min_ratio: float = 0.05,
    shape: str = "cos",
) -> float:
    """Warmup-Stable-Decay (WSD) multiplier in [min_ratio, 1.0]. shape: đoạn giảm kiểu "cos" (các lượt cũ) hoặc "sqrt" = 1 - sqrt(x) (arXiv 2405.18392)."""
    if total_steps <= 0:
        return 1.0
    w_steps = max(1, int(round(warmup_frac * total_steps)))
    d_steps = max(1, int(round(decay_frac * total_steps)))
    stable_end = max(w_steps, total_steps - d_steps)

    if step < w_steps:
        return float(step + 1) / float(w_steps)
    if step < stable_end:
        return 1.0
    if step >= total_steps:
        return min_ratio
    prog = float(step - stable_end) / float(max(1, total_steps - stable_end))
    if shape == "sqrt":
        return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(prog))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def partition_parameters(model: nn.Module) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
    """
    Strictly partition 100% of trainable parameters into 5 disjoint groups:
      - muon_hidden:       2D hidden matrices in Transformer / MoveReasoning / GAB MLP hidden
      - adamw_input_decay: input/projection/basis 2D+ matrices
      - adamw_input_nodc:  norms, biases, 1D/3D params, pos/reg, gates, alpha, W_atk, v_mix
      - adamw_head_decay:  output head 2D matrices (scaled by 1/m_w under uP)
      - adamw_head_nodc:   output head 1D biases/norms (scaled by 1/m_w under uP)
    """
    groups: Dict[str, List[Tuple[str, nn.Parameter]]] = {
        "muon_hidden": [],
        "adamw_input_decay": [],
        "adamw_input_nodc": [],
        "adamw_head_decay": [],
        "adamw_head_nodc": [],
    }

    head_prefixes = (
        "policy_head.",
        "wdl_head.attn_score.",
        "wdl_head.mlp.2.",
        "value_head.attn_score.",
        "value_head.mlp.2.",
        "mlh_head.attn_score.",
        "mlh_head.mlp.2.",
        "opt_head.",
        "intent.me.",
        "intent.opp.",
        "aux_heads.st.attn_score.",
        "aux_heads.st.mlp.2.",
        "aux_heads.future.sq_head.",
        "aux_heads.future.kp_head.",
        "aux_heads.future.attn_score.",
        "aux_heads.future.surv_head.2.",
        "aux_heads.multimove.",
        "aux_heads.soft_policy.",
        "aux_heads.concepts.attn_score.",
        "aux_heads.concepts.global_head.2.",
        "aux_heads.concepts.spatial_head.",
        "threat_mod.src_head.",
        "threat_mod.dst_head.",
        "move_head.delta_policy.",
        "move_head.q_wdl_head.",
    )
    hidden_2d_markers = (
        ".w_q.",
        ".w_k.",
        ".w_v.",
        ".w_o.",
        ".w_qc.",
        ".w_kc.",
        ".w_vc.",
        ".w_oc.",
        ".w_qs.",
        ".w_ks.",
        ".w_vs.",
        ".w_os.",
        ".ffn.w_gate.",
        ".ffn.w_up.",
        ".ffn.w_down.",
        "move_head.in_proj.",
        ".dyn_mlp.0.",
        "wdl_head.mlp.0.",
        "value_head.mlp.0.",
        "mlh_head.mlp.0.",
        "aux_heads.st.mlp.0.",
        "aux_heads.future.surv_head.0.",
        "aux_heads.concepts.global_head.0.",
    )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith(head_prefixes)
        is_nodc = (
            param.ndim < 2
            or "norm" in name
            or name.endswith(".bias")
            or "sq_pos" in name
            or name == "reg"
            or "alpha" in name
            or "v_mix" in name
            or "W_atk" in name
            or "W_int" in name
            or "static_geo_weights" in name
            or "static_learned_weights" in name
            or "non_board_bias" in name
            or "learned_basis" in name
        )
        if is_head:
            if is_nodc or param.ndim != 2:
                groups["adamw_head_nodc"].append((name, param))
            else:
                groups["adamw_head_decay"].append((name, param))
        elif param.ndim == 2 and any(m in name for m in hidden_2d_markers):
            groups["muon_hidden"].append((name, param))
        else:
            if is_nodc or param.ndim != 2:
                groups["adamw_input_nodc"].append((name, param))
            else:
                groups["adamw_input_decay"].append((name, param))

    return groups


class MuonAdamW(torch.optim.Optimizer):
    """
    [Y] Hybrid Muon (Newton-Schulz 5-step orthogonalized momentum) + AdamW with
    Spectral uP [AG] width scaling (`sqrt(d_out / d_in)` for Muon, `1 / m_w` for AdamW heads).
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
        # Filter empty groups cleanly while preserving metadata
        non_empty = [g for g in param_groups if len(g["params"]) > 0]
        super().__init__(non_empty, {})
        self.param_names = {
            gname: [n for n, _ in plist] for gname, plist in parts.items()
        }

    def set_lr_scale(self, scale: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["base_lr"] * scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Cùng công thức với bản vòng-từng-tham-số cũ, nhưng gộp: Muon theo nhóm cùng kích thước (Newton-Schulz chạy theo lô),
        # AdamW bằng torch._foreach_* => vài chục kernel thay vì hàng nghìn (bản cũ tốn ~90 ms/bước trên H100).
        for group in self.param_groups:
            kind = group["kind"]
            lr = group["lr"]
            wd = group["weight_decay"]
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue

            if kind == "muon":
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                by_shape: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
                for p in params:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
                for shape, ps in by_shape.items():
                    grads = [p.grad for p in ps]
                    bufs = []
                    for p in ps:
                        st = self.state[p]
                        if "momentum_buffer" not in st:
                            st["momentum_buffer"] = torch.zeros_like(p.grad)
                        bufs.append(st["momentum_buffer"])
                    torch._foreach_mul_(bufs, beta)
                    torch._foreach_add_(bufs, grads)
                    u = torch.stack(grads) + beta * torch.stack(bufs)          # Nesterov
                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    scale = math.sqrt(shape[0] / float(shape[1]))               # Spectral uP: sqrt(d_out / d_in)
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_add_(ps, list(orth.unbind(0)), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                ms, vs, bc1, bc2 = [], [], [], []
                for p in params:
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    ms.append(st["exp_avg"])
                    vs.append(st["exp_avg_sq"])
                    bc1.append(1.0 - beta1 ** st["step"])
                    bc2.append(1.0 - beta2 ** st["step"])
                grads = [p.grad.float() for p in params]
                torch._foreach_mul_(ms, beta1)
                torch._foreach_add_(ms, grads, alpha=1.0 - beta1)
                torch._foreach_mul_(vs, beta2)
                torch._foreach_addcmul_(vs, grads, grads, value=1.0 - beta2)
                m_hat = torch._foreach_div(ms, bc1)
                denom = torch._foreach_sqrt(torch._foreach_div(vs, bc2))
                torch._foreach_add_(denom, eps)
                upd = torch._foreach_div(m_hat, denom)
                if wd > 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_add_(params, [x.to(p.dtype) for x, p in zip(upd, params)], alpha=-lr)

        return loss
