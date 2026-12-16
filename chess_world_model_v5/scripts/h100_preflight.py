"""
H100 Pre-Flight Verification Gate (3-5 min check before committing a full 400M run).

Verifies on the actual target machine & real datasets:
  1. Environment (PyTorch, CUDA/bf16, Rust backend `chess_v5_rust`).
  2. Data integrity for every enabled source (--t80, --t80-960, --golden, --syzygy-shard, --pairs).
  3. Exact per-loss trunk gradient balance (blocks every aux/secondary loss from dominating Policy).
  4. Real N-step training benchmark (with optional --compile & bf16): peak VRAM, pos/s, 400M ETA,
     0 NaN/Inf, and verified loss descent.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess_v5_rust  # noqa: E402
from chess_v5.chess_ops import extract_all_batch  # noqa: E402
from chess_v5.config import PRESETS, make_config  # noqa: E402
from chess_v5.features import hl_gauss_target, mirror_batch_gpu  # noqa: E402
from chess_v5.golden import GoldenMultiPVStream  # noqa: E402
from chess_v5.losses import (  # noqa: E402
    V5LossSuite,
    blunder_tail_loss,
    compute_bellman_topk_targets,
    concepts_loss,
    future_board_loss,
    mirror_consistency_loss,
    multimove_loss,
    prophylaxis_loss,
    prune_leela_policy,
    sibling_ranking_loss,
)
from chess_v5.model import ChessModelV5  # noqa: E402
from chess_v5.optim import MuonAdamW, wsd_lr_scale  # noqa: E402
from chess_v5.t80 import unpack_ctx  # noqa: E402
import train_v5  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pre-flight H100 verification for Chess Mind V5")
    p.add_argument("--t80", action="append", required=True, help="Leela REC/REC_CTX shard dir(s)")
    p.add_argument("--val-npy", default="", help="Optional val.npy path")
    p.add_argument("--t80-960", action="append", default=[], help="[I] Chess960 castling==0 shard dir(s)")
    p.add_argument("--syzygy-shard", default="", help="[G] Syzygy .npy shard")
    p.add_argument("--pairs", default="", help="[J] Minimal pairs .npz")
    p.add_argument("--golden", default="", help="[R,AL,AJ] Stockfish MultiPV .parquet/.npz")
    p.add_argument("--preset", default="pro_v2", choices=list(PRESETS))
    p.add_argument("--flag", action="append", default=[])
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--golden-batch", type=int, default=80)
    p.add_argument("--pairs-count", type=int, default=16)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out", default="preflight_report.json")
    return p.parse_args(argv)


def audit_data_sources(args) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    info: Dict[str, Any] = {}

    take, n_rows, width = train_v5.discover_shards(args.t80, 1_000_000_000)
    val_path = args.val_npy or os.path.join(args.t80[0], "val.npy")
    if not os.path.exists(val_path):
        errors.append(f"Missing validation shard: {val_path}")
        val_len = 0
    else:
        val_arr = np.load(val_path, mmap_mode="r")
        val_len = len(val_arr)
        if val_len == 0:
            errors.append(f"Empty validation shard: {val_path}")
    info["leela"] = {"shards": len(take), "rows": n_rows, "width_bytes": width, "val_rows": val_len}

    if args.t80_960:
        t960, n960, w960 = train_v5.discover_shards(args.t80_960, 50_000_000)
        sample_arr = np.load(t960[0][0], mmap_mode="r")[:min(4096, t960[0][1])]
        bad_castle = int(((sample_arr["flags"] & 0x0F) != 0).sum())
        if bad_castle > 0:
            errors.append(f"Chess960 shard has {bad_castle} rows with non-zero castling rights!")
        info["chess960"] = {"shards": len(t960), "rows": n960, "width_bytes": w960, "bad_castling_in_sample": bad_castle}

    if args.syzygy_shard:
        s_arr = np.load(args.syzygy_shard, mmap_mode="r")
        k = min(2048, len(s_arr))
        raw_s = np.ascontiguousarray(s_arr[:k].view(np.uint8).reshape(k, -1))
        b_s = np.stack([raw_s[:, :32] & 15, raw_s[:, :32] >> 4], axis=-1).reshape(k, 64)
        max_pcs = int((b_s > 0).sum(axis=1).max()) if k > 0 else 0
        bad_c = int(((s_arr[:k]["flags"] & 0x0F) != 0).sum()) if k > 0 else 0
        zero_p = int((s_arr[:k]["probs"].sum(axis=1) == 0).sum()) if k > 0 else 0
        if max_pcs > 6:
            errors.append(f"Syzygy shard has positions with {max_pcs} pieces (>6)!")
        if bad_c > 0:
            errors.append(f"Syzygy shard has {bad_c} rows with castling rights!")
        if zero_p > 0:
            errors.append(f"Syzygy shard has {zero_p} rows with empty policy probs!")
        info["syzygy"] = {"rows": len(s_arr), "sample_max_pieces": max_pcs, "bad_castling": bad_c, "zero_probs": zero_p}

    if args.pairs:
        d = np.load(args.pairs)
        v1 = d["v1"].astype(np.float32)
        v2 = d["v2"].astype(np.float32)
        if not (np.isfinite(v1).all() and np.isfinite(v2).all()):
            errors.append("Minimal pairs contain NaN/Inf in v1/v2!")
        dv = np.abs(v1 - v2)
        pos_frac = float((dv >= 0.20).mean()) if len(dv) > 0 else 0.0
        neg_frac = float((dv <= 0.03).mean()) if len(dv) > 0 else 0.0
        info["pairs"] = {"count": len(v1), "pos_frac_ge_020": round(pos_frac, 4), "neg_frac_le_003": round(neg_frac, 4)}

    if args.golden:
        gs = GoldenMultiPVStream(args.golden, batch_size=min(32, max(2, args.golden_batch)), shuffle=False)
        gb = gs.next_batch(torch.device("cpu"))
        ext = extract_all_batch(gb["board"], gb["flags"], gb["ep"], max_moves=256, with_concepts=False)
        eval_m, _ = train_v5._align_eval_moves_to_legal(
            ext["move_aid"], ext["move_mask"], gb["soft_q_actions"], gb["soft_q_win_probs"], gb["soft_q_mask"]
        )
        matched_rows = int(eval_m.any(dim=-1).sum())
        if matched_rows == 0:
            errors.append("Golden MultiPV batch had 0 moves matching Rust legal_moves!")
        info["golden"] = {"files": len(gs.files), "sample_batch": len(gb["board"]), "matched_rows": matched_rows}

    return info, errors


def audit_gradient_balance(
    model: ChessModelV5,
    ema_model: ChessModelV5,
    b: Dict[str, torch.Tensor],
    cfg,
    criterion: V5LossSuite,
    w_mirror_cons: float,
    cast,
) -> Tuple[Dict[str, float], float, List[str]]:
    errors: List[str] = []
    trunk = [p for n, p in model.named_parameters() if n.startswith("blocks.")]

    def gnorm(t: torch.Tensor) -> float:
        gs = torch.autograd.grad(t, trunk, retain_graph=True, allow_unused=True)
        return float(torch.sqrt(sum(g.float().pow(2).sum() for g in gs if g is not None)))

    with cast():
        out = train_v5.forward_model_from_batch(model, b, cfg, training=False, return_aux=True)

    pi_c = prune_leela_policy(b["pi"], p_min=criterion.p_min_am, tau_pi=criterion.tau_pi_am)
    sa, va = b["aids"].clamp(min=0), (b["aids"] >= 0).float()
    l_pol = -(pi_c * F.log_softmax(out["policy_logits"].float(), -1).gather(1, sa) * va).sum(-1).mean()
    l_wdl = -(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), -1)).sum(-1).mean()
    l_val = -(hl_gauss_target(b["win_prob"], cfg.value_bins) * F.log_softmax(out["value_logits"].float(), -1)).sum(-1).mean()
    l_e = future_board_loss(out, b["fut_board"], b["fmask"]) if "fut_sq_logits" in out else l_pol * 0.0
    l_q = multimove_loss(out["multimove_logits"], b["nxt"]) if "multimove_logits" in out else l_pol * 0.0
    l_z = concepts_loss(out, b["concepts_global"], b["concepts_spatial"]) if "concepts_global" in out else l_pol * 0.0

    B = len(b["board"])
    dev = b["board"].device
    opp_pi, opp_idx = train_v5.compute_null_move_opp_targets(ema_model, b, cfg, torch.arange(B, device=dev), cast=cast)
    l_f = (
        prophylaxis_loss(out["threat_src_logits"][opp_idx], out["threat_dst_logits"][opp_idx], opp_pi, b["check"][opp_idx])
        if ("threat_src_logits" in out and opp_pi is not None)
        else l_pol * 0.0
    )

    k_sub = min(B, max(1, B // 2))
    prior = torch.zeros((k_sub, 1858), device=dev)
    prior.scatter_add_(1, b["aids"][:k_sub].clamp(min=0), b["pi"][:k_sub] * (b["aids"][:k_sub] >= 0).float())
    ls = prior.gather(1, b["move_aid"][:k_sub].clamp(0, 1857)).masked_fill(~b["move_mask"][:k_sub], -1e9)
    _, topk = torch.topk(ls, k=min(3, ls.shape[1]), dim=-1)
    qt, kv = compute_bellman_topk_targets(ema_model, b, torch.arange(k_sub, device=dev), topk, cast=cast)
    qp = out["q_wdl"][:k_sub].gather(1, topk.unsqueeze(-1).expand(-1, -1, 3))
    l_c = (-(qt * F.log_softmax(qp.float(), -1)).sum(-1) * kv.float()).sum() / kv.float().sum().clamp(min=1.0)
    vk = qt[..., 0] + 0.5 * qt[..., 1]
    l_al = sibling_ranking_loss(qp, vk, kv, delta_min=0.0)
    fv = torch.zeros_like(out["move_logits"][:k_sub], dtype=torch.float32)
    fm = torch.zeros_like(b["move_mask"][:k_sub])
    fv.scatter_(1, topk, vk)
    fm.scatter_(1, topk, kv)
    l_aj = blunder_tail_loss(out["move_logits"][:k_sub], b["move_mask"][:k_sub], fm, fv)

    norms = {
        "pol": gnorm(l_pol),
        "wdl": gnorm(criterion.w_wdl * l_wdl),
        "val": gnorm(criterion.w_val * l_val),
        "c": gnorm(criterion.w_c_max * l_c),
        "al": gnorm(criterion.w_al * l_al),
        "aj": gnorm(criterion.w_aj * l_aj),
        "e": gnorm(criterion.w_e * l_e),
        "q_nxt": gnorm(criterion.w_q_nxt * l_q),
        "z": gnorm(criterion.w_z * l_z),
        "f": gnorm(criterion.w_f * l_f),
    }

    elig = torch.nonzero(b["castling"].sum(dim=-1) == 0, as_tuple=False).squeeze(-1)
    if len(elig) > 0 and w_mirror_cons > 0.0:
        sel = elig[:min(len(elig), max(1, B // 4))]
        sub_b = {k: (v[sel] if torch.is_tensor(v) and v.shape[0] == B else v) for k, v in b.items()}
        sub_flip, _ = mirror_batch_gpu(sub_b, prob=1.0)
        with cast():
            out_flip = train_v5.forward_model_from_batch(model, sub_flip, cfg, training=False, return_aux=False)
        l_b = mirror_consistency_loss(out["policy_logits"][sel], out["wdl_logits"][sel], out_flip["policy_logits"], out_flip["wdl_logits"])
        norms["b_cons"] = gnorm(w_mirror_cons * l_b)
    else:
        norms["b_cons"] = 0.0

    core_sum = norms["pol"] + norms["wdl"] + norms["val"]
    aux_sum = norms["e"] + norms["q_nxt"] + norms["z"] + norms["f"]
    aux_share = aux_sum / max(core_sum + aux_sum, 1e-8)

    for k in ("al", "aj", "c", "e", "q_nxt", "z", "f", "b_cons"):
        if norms[k] > norms["pol"] * 1.05:
            errors.append(f"Secondary/aux loss '{k}' trunk grad norm ({norms[k]:.4f}) exceeds Policy ({norms['pol']:.4f})!")
    if aux_share > 0.40:
        errors.append(f"AUX trunk gradient share ({aux_share:.1%}) exceeds 40% safety ceiling!")

    model.zero_grad(set_to_none=True)
    return {k: round(v, 5) for k, v in norms.items()}, round(aux_share, 4), errors


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    prec = args.precision
    if prec == "auto":
        prec = "fp32" if dev.type != "cuda" else (
            "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
        )
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[prec]
    cast = lambda: torch.autocast(device_type=dev.type, dtype=dtype, enabled=prec != "fp32")

    data_info, errors = audit_data_sources(args)

    flags = train_v5.parse_flags(args.flag)
    cfg = make_config(args.preset, **flags)
    torch.manual_seed(1)
    model = ChessModelV5(cfg).to(dev)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    criterion = V5LossSuite().to(dev)
    opt = MuonAdamW(model, lr_muon=1e-2, lr_adam=1e-3, weight_decay=0.05, muon_weight_decay=0.01, width_mult=cfg.width_mult, use_mup=cfg.use_mup)

    # Load one small sample batch for gradient balance audit
    take, n_rows, width = train_v5.discover_shards(args.t80, min(100_000, max(args.batch_size * 4, 64)))
    sample_rows = train_v5.load_shards_in_ram(take, n_rows, width)
    audit_bs = min(len(sample_rows), min(32, args.batch_size))
    raw_audit = torch.from_numpy(np.ascontiguousarray(sample_rows[:audit_bs])).to(dev)
    b_audit = train_v5.attach_rust_features(unpack_ctx(raw_audit), cfg)

    grad_norms, aux_share, grad_errors = audit_gradient_balance(model, ema_model, b_audit, cfg, criterion, w_mirror_cons=0.08, cast=cast)
    errors.extend(grad_errors)

    # Real N-step benchmark (optional torch.compile)
    fwd = torch.compile(model) if args.compile else model
    golden_stream = GoldenMultiPVStream(args.golden, batch_size=args.golden_batch, seed=11) if args.golden else None
    syz_rows = np.load(args.syzygy_shard).view(np.uint8).reshape(-1, width) if args.syzygy_shard else None
    pairs_data = dict(np.load(args.pairs)) if args.pairs else None
    aux_rng = np.random.default_rng(77)

    bs_eff = min(args.batch_size, len(sample_rows))
    pol_hist: List[float] = []
    t0 = time.time()
    for s in range(args.steps):
        idx = aux_rng.integers(0, len(sample_rows), size=bs_eff)
        raw_t = torch.from_numpy(np.ascontiguousarray(sample_rows[idx])).to(dev)
        b = train_v5.attach_rust_features(unpack_ctx(raw_t), cfg)
        b_aug, _ = mirror_batch_gpu(b, prob=0.5)
        opp_pi, opp_idx = None, None
        if cfg.threat_mode != "none":
            cand = torch.arange(max(1, bs_eff // 5), device=dev)
            opp_pi, opp_idx = train_v5.compute_null_move_opp_targets(ema_model, b_aug, cfg, cand, cast=cast)
        with cast():
            out = train_v5.forward_model_from_batch(fwd, b_aug, cfg, training=True, return_aux=True)
        loss, logs = criterion.compute_leela_loss(
            out=out, batch=b_aug, step=s, total_steps=max(args.steps, 10),
            ema_model=ema_model, use_history=cfg.use_history, use_attack_bias=cfg.use_attack_bias,
            opp_pi_targets=opp_pi, opp_sub_idx=opp_idx, cast=cast,
        )
        loss.backward()
        if golden_stream is not None:
            l_sf, _ = train_v5._step_golden(fwd, golden_stream, cfg, dev, cast, 0.05)
            (0.50 * l_sf).backward()
        if syz_rows is not None:
            l_syz = train_v5._step_syzygy(fwd, syz_rows, max(2, bs_eff // 16), aux_rng, cfg, dev, cast)
            (0.15 * l_syz).backward()
        if pairs_data is not None:
            l_j = train_v5._step_minimal_pairs(fwd, pairs_data, min(args.pairs_count, len(pairs_data["v1"])), aux_rng, cfg, dev, cast)
            (0.25 * l_j).backward()

        opt.set_lr_scale(wsd_lr_scale(s, max(args.steps, 10)))
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            errors.append(f"Non-finite gradient norm at preflight step {s}!")
            break
        opt.step()
        opt.zero_grad(set_to_none=True)
        pol_hist.append(logs["pol"])

    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = max(time.time() - t0, 1e-6)
    pos_per_s = (len(pol_hist) * bs_eff) / dt
    est_hours_400m = (400_000_000.0 / max(pos_per_s, 1.0)) / 3600.0
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0

    if len(pol_hist) >= 6 and pol_hist[-1] >= pol_hist[0]:
        errors.append(f"Policy loss did not decrease during preflight: {pol_hist[0]:.4f} -> {pol_hist[-1]:.4f}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "env": {
            "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "precision": prec,
            "compiled": bool(args.compile),
            "rust_module": chess_v5_rust.__name__,
        },
        "model": {
            "preset": args.preset,
            "params_total": model.count_parameters(),
            "params_infer": model.count_parameters(inference_only=True),
        },
        "data": data_info,
        "gradient_balance": {
            "trunk_grad_norms": grad_norms,
            "aux_share": aux_share,
        },
        "benchmark": {
            "steps_run": len(pol_hist),
            "batch_size": bs_eff,
            "pos_per_sec": round(pos_per_s, 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "est_hours_400m": round(est_hours_400m, 2),
            "pol_start": round(pol_hist[0], 4) if pol_hist else None,
            "pol_end": round(pol_hist[-1], 4) if pol_hist else None,
        },
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
