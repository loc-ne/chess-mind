"""
Chess Mind V5 Training Engine (H100 Ready — All 24 Spec Items Active Out-of-the-Box).

Implements all 24 Phase-Train items:
  Part 1 (Core): W (7-pos history), V (Chessformer GAB), A (Attack-Graph Bias), AE (16x32 heads),
                 AC (Gated Attn), AD (Value Residual), F (Prophylaxis Circuit), D (Move-Reasoning + SEE), R (Q_wdl)
  Part 2 (Signals): E (Future Board 8/16/32), Q (Multi-Move 3 ply), Z (Concepts), C (Bellman Top-K),
                    AL (Sibling Ranking), AJ (Blunder Tail), AK (Top-3 Recall check), AM (Soft Pruning)
  Part 3 (Engine): B (Mirror Aug + Consistency), G (Syzygy), I (Chess960 castling==0 + cooldown),
                   J (Minimal Pairs), Y (Muon + AdamW), X (Surprise Weighting), AG (uP + Depth-uP)
"""
from __future__ import annotations
import argparse
import copy
import glob
import json
import math
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from chess_v5.action_space import flip_square
from chess_v5.chess_ops import extract_all_batch
from chess_v5.config import PRESETS, V5Config, make_config
from chess_v5.features import (
    build_features,
    cp_to_win_prob,
    hl_gauss_target,
    mirror_batch_gpu,
    wdl_target,
    win_prob_to_wdl_target,
)
from chess_v5.golden import GoldenMultiPVStream
from chess_v5.losses import (
    V5LossSuite,
    bellman_schedule_weight,
    blunder_tail_loss,
    concepts_loss,
    minimal_pairs_delta_loss,
    mirror_cons_schedule_weight,
    mirror_consistency_loss,
    sibling_ranking_loss,
)
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW, wsd_lr_scale
from chess_v5.t80 import unpack_ctx


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--t80", action="append", required=True, help="Shard dir(s) of Leela REC/REC_CTX (repeatable)")
    p.add_argument("--val-npy", default="", help="Path to val.npy (default: <first --t80>/val.npy)")
    p.add_argument("--t80-960", action="append", default=[], help="[I] Chess960 castling==0 shard dir(s)")
    p.add_argument("--subtle", action="append", default=[], help="Subtle positional mined REC_CTX shard dir(s) (policy-only value mask)")
    p.add_argument("--skip-rows", type=int, default=0, help="Bỏ qua trọn các shard chứa N dòng đầu (data lượt trước đã học)")
    p.add_argument("--subtle-frac", type=float, default=0.25, help="Fraction of batch replaced with subtle mined positions")
    p.add_argument("--init-from", default="", help="Initialize model + EMA weights from a checkpoint (strict=False) for fine-tuning")
    p.add_argument("--syzygy-shard", default="", help="[G] Syzygy endgame .npy shard path")
    p.add_argument("--pairs", default="", help="[J] Minimal pairs .npz path")
    p.add_argument("--golden", default="", help="[R, AL, AJ] Stockfish MultiPV .parquet glob or .npz path")
    p.add_argument("--golden-batch", type=int, default=80, help="Stockfish Golden batch size per optimizer step")
    p.add_argument("--golden-weight", type=float, default=0.50, help="Loss weight for Golden MultiPV batch")
    p.add_argument("--soft-q-tau", type=float, default=0.05, help="Temperature for MultiPV Soft-Q policy distillation")
    p.add_argument("--limit", type=int, default=400_000_000, help="Max Leela positions to use")
    p.add_argument("--in-ram-gb", type=float, default=24.0, help="Load shards into RAM if <= GB, else mmap stream")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--preset", default="pro_v2", choices=list(PRESETS))
    p.add_argument("--flag", action="append", default=[], help="Override V5Config field, e.g. use_attack_bias=0")
    p.add_argument("--name", required=True)
    p.add_argument("--ab-dir", default="runs")
    p.add_argument("--note", default="")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr-muon", type=float, default=1e-2)
    p.add_argument("--lr-adam", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--muon-weight-decay", type=float, default=0.01)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--lr-decay", default="cos:0.15:0.05", help="Đoạn giảm LR: kiểu(cos|sqrt):phần cuối lượt:LR cuối / LR đỉnh")
    p.add_argument("--q-mix", type=float, default=0.7)
    p.add_argument("--val-q-mix", type=float, default=-1.0, help="q_mix khi chấm val (-1 = như --q-mix); giữ 0.7 để ce_wdl so được với các lượt cũ")
    p.add_argument("--w-mirror-cons", type=float, default=0.08, help="[B] Step 2 mirror consistency max weight (after 5%->10% warmup)")
    p.add_argument("--c960-frac", type=float, default=0.08, help="[I] Initial Chess960 fraction (cools down to 0)")
    p.add_argument("--syzygy-frac", type=float, default=0.03, help="[G] Syzygy batch fraction")
    p.add_argument("--pairs-count", type=int, default=16, help="[J] Minimal pairs per optimizer step")
    p.add_argument("--val-rows", type=int, default=50_000)
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-seed", type=int, default=91)
    p.add_argument("--max-steps", type=int, default=0)
    return p.parse_args(argv)


def parse_flags(items: List[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        low = v.lower()
        if low in ("1", "true"):
            out[k] = True
        elif low in ("0", "false"):
            out[k] = False
        else:
            try:
                out[k] = float(v) if "." in v else int(v)
            except ValueError:
                out[k] = v
    return out


def discover_shards(dirs: List[str], limit: int, skip_rows: int = 0) -> Tuple[List[Tuple[str, int]], int, int]:
    """Collect (path, count) across shard dirs up to `limit` rows, ensuring uniform record width."""
    files: List[str] = []
    for d in dirs:
        files.extend(sorted(glob.glob(f"{d}/train_*.npy")))
    if not files:
        raise SystemExit(f"ERROR: No train_*.npy shards found in {dirs}")

    take: List[Tuple[str, int]] = []
    n, width = 0, None
    skipped = 0
    for f in files:
        if n >= limit:
            break
        arr = np.load(f, mmap_mode="r")
        if skipped < skip_rows:          # bỏ TRỌN shard (kể cả shard vắt qua mốc) => không dòng nào đã học lọt vào
            skipped += len(arr)
            continue
        w = arr.dtype.itemsize
        if width is None:
            width = w
        elif width != w:
            raise SystemExit(f"ERROR: Mixed shard width {width} vs {w} in {f}")
        m = min(len(arr), limit - n)
        if m > 0:
            take.append((f, m))
            n += m
    assert width is not None
    return take, n, width


def load_shards_in_ram(take: List[Tuple[str, int]], total_rows: int, width: int) -> np.ndarray:
    out = np.empty((total_rows, width), np.uint8)
    at = 0
    for f, m in take:
        x = np.load(f)[:m]
        out[at:at + m] = x.view(np.uint8).reshape(m, width)
        at += m
    return out


def ram_batch_stream(rows: np.ndarray, bs: int, start_batch: int, seed: int, pin: bool, stop: threading.Event):
    q: queue.Queue = queue.Queue(8)
    per = max(1, len(rows) // bs)

    def work():
        try:
            k, perm, cur = start_batch, None, -1
            while not stop.is_set():
                ep, i = divmod(k, per)
                if ep != cur:
                    perm = np.random.default_rng([seed, ep]).permutation(len(rows))
                    cur = ep
                idx = perm[i * bs:(i + 1) * bs]
                x = torch.from_numpy(np.ascontiguousarray(rows[idx]))
                if pin:
                    x = x.pin_memory()
                while not stop.is_set():
                    try:
                        q.put(x, timeout=0.5)
                        break
                    except queue.Full:
                        pass
                k += 1
        except Exception as e:
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if isinstance(item, Exception):
            raise item
        yield item


def mmap_batch_stream(
    take: List[Tuple[str, int]],
    total_rows: int,
    width: int,
    bs: int,
    start_batch: int,
    seed: int,
    pin: bool,
    stop: threading.Event,
):
    """Streaming mmap reader for 400M REC_CTX (189 GB) without blowing host RAM."""
    q: queue.Queue = queue.Queue(8)
    per = max(1, total_rows // bs)

    def work():
        try:
            mmaps = [(np.load(f, mmap_mode="r"), m) for f, m in take]
            # Build cumulative boundaries once; stream chunks of 256k rows from shuffled shards
            ep = start_batch // per
            skip_batches = start_batch % per
            while not stop.is_set():
                rng = np.random.default_rng([seed, ep])
                shard_order = rng.permutation(len(mmaps))
                carry: Optional[np.ndarray] = None
                emitted_batches = 0

                for si in shard_order:
                    if stop.is_set():
                        break
                    mm, m_rows = mmaps[si]
                    # Read shard slice into contiguous uint8 buffer (typically <= 240 MB/shard)
                    arr = np.ascontiguousarray(mm[:m_rows].view(np.uint8).reshape(m_rows, width))
                    perm = rng.permutation(m_rows)
                    arr = arr[perm]
                    if carry is not None and len(carry) > 0:
                        arr = np.concatenate([carry, arr], axis=0)
                    n_full = (len(arr) // bs) * bs
                    carry = arr[n_full:]
                    for off in range(0, n_full, bs):
                        if stop.is_set():
                            break
                        if emitted_batches < skip_batches:
                            emitted_batches += 1
                            continue
                        x = torch.from_numpy(np.ascontiguousarray(arr[off:off + bs]))
                        if pin:
                            x = x.pin_memory()
                        while not stop.is_set():
                            try:
                                q.put(x, timeout=0.5)
                                break
                            except queue.Full:
                                pass
                        emitted_batches += 1
                if emitted_batches == 0 and carry is not None and len(carry) > 0 and not stop.is_set():
                    x = torch.from_numpy(np.ascontiguousarray(carry))
                    if pin:
                        x = x.pin_memory()
                    while not stop.is_set():
                        try:
                            q.put(x, timeout=0.5)
                            break
                        except queue.Full:
                            pass
                skip_batches = 0
                ep += 1
        except Exception as e:
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if isinstance(item, Exception):
            raise item
        yield item


def attach_rust_features(batch: Dict[str, torch.Tensor], cfg: V5Config) -> Dict[str, torch.Tensor]:
    """Enrich unpacked batch with Rust-computed Attack Bitmasks [A], Legal Move+SEE [D], and Concepts [Z]."""
    dev = batch["board"].device
    need_a = cfg.use_attack_bias
    need_d = cfg.use_move_reasoning
    need_z = cfg.use_concepts_head
    if not (need_a or need_d or need_z):
        return batch
    ext = extract_all_batch(
        batch["board"],
        batch["flags"],
        batch["ep"],
        max_moves=256,
        with_concepts=need_z,
        device=dev,
    )
    out = dict(batch)
    out.update(ext)
    return out


def forward_model_from_batch(
    model: ChessModelV5,
    batch: Dict[str, torch.Tensor],
    cfg: V5Config,
    training: bool,
    return_aux: bool,
) -> Dict[str, torch.Tensor]:
    sq_cur, sq_hist, rule = build_features(
        batch["board"],
        batch["castling"],
        batch["ep"],
        batch["check"],
        hist_boards=batch.get("hist_boards") if cfg.use_history else None,
        rep_bits=batch.get("rep_bits") if cfg.use_history else None,
        nhist=batch.get("nhist") if cfg.use_history else None,
        history_dropout=cfg.history_dropout if training else 0.0,
        training=training,
    )
    return model(
        sq_cur=sq_cur,
        rule_feats=rule,
        sq_hist=sq_hist if cfg.use_history else None,
        atk_bits=batch.get("atk_bits") if cfg.use_attack_bias else None,
        move_aid=batch.get("move_aid") if cfg.use_move_reasoning else None,
        move_src=batch.get("move_src") if cfg.use_move_reasoning else None,
        move_dst=batch.get("move_dst") if cfg.use_move_reasoning else None,
        move_mask=batch.get("move_mask") if cfg.use_move_reasoning else None,
        move_feats=batch.get("move_feats") if cfg.use_move_reasoning else None,
        return_aux=return_aux,
    )


@torch.no_grad()
def compute_null_move_opp_targets(
    ema_model: ChessModelV5,
    batch: Dict[str, torch.Tensor],
    cfg: V5Config,
    sub_idx: torch.Tensor,
    cast=None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    [F] Generate opponent policy targets on null-move positions, pre-filtering check == 0
    BEFORE calling Rust/model so illegal null-moves are never evaluated.
    Returns (opp_pi, valid_sub_idx) or (None, None).
    """
    valid_mask = batch["check"][sub_idx] == 0
    if not valid_mask.any():
        return None, None
    valid_idx = sub_idx[valid_mask]

    dev = batch["board"].device
    b_sub = batch["board"][valid_idx]
    swap = torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=torch.uint8, device=dev)
    flip_idx = torch.tensor([flip_square(i) for i in range(64)], dtype=torch.long, device=dev)
    b_opp = swap[b_sub.long()][:, flip_idx]

    c = batch["castling"][valid_idx]
    c_opp = torch.stack([c[:, 2], c[:, 3], c[:, 0], c[:, 1]], dim=-1)
    f_opp = (c_opp[:, 0] | (c_opp[:, 1] << 1) | (c_opp[:, 2] << 2) | (c_opp[:, 3] << 3)).to(torch.uint8)
    ep_opp = torch.full((len(valid_idx),), 8, dtype=torch.uint8, device=dev)
    chk_opp = torch.zeros(len(valid_idx), dtype=torch.uint8, device=dev)

    ext = extract_all_batch(b_opp, f_opp, ep_opp, max_moves=256, with_concepts=False, device=dev)
    sq_cur, sq_hist, rule = build_features(b_opp, c_opp, ep_opp, chk_opp, training=False)
    if cast is not None:
        with cast():
            out = ema_model(
                sq_cur=sq_cur,
                rule_feats=rule,
                sq_hist=sq_hist if cfg.use_history else None,
                atk_bits=ext.get("atk_bits") if cfg.use_attack_bias else None,
                move_aid=ext.get("move_aid") if cfg.use_move_reasoning else None,
                move_src=ext.get("move_src") if cfg.use_move_reasoning else None,
                move_dst=ext.get("move_dst") if cfg.use_move_reasoning else None,
                move_mask=ext.get("move_mask") if cfg.use_move_reasoning else None,
                move_feats=ext.get("move_feats") if cfg.use_move_reasoning else None,
                return_aux=False,
            )
    else:
        out = ema_model(
            sq_cur=sq_cur,
            rule_feats=rule,
            sq_hist=sq_hist if cfg.use_history else None,
            atk_bits=ext.get("atk_bits") if cfg.use_attack_bias else None,
            move_aid=ext.get("move_aid") if cfg.use_move_reasoning else None,
            move_src=ext.get("move_src") if cfg.use_move_reasoning else None,
            move_dst=ext.get("move_dst") if cfg.use_move_reasoning else None,
            move_mask=ext.get("move_mask") if cfg.use_move_reasoning else None,
            move_feats=ext.get("move_feats") if cfg.use_move_reasoning else None,
            return_aux=False,
        )
    return F.softmax(out["policy_logits"].float(), dim=-1), valid_idx


@torch.no_grad()
def evaluate_leela(
    model: ChessModelV5,
    val_raw: torch.Tensor,
    cfg: V5Config,
    dev: torch.device,
    cast,
    q_mix: float,
    bs: int = 512,
) -> Dict[str, float]:
    model.eval()
    tot_pol, tot_wdl, tot_top, n = 0.0, 0.0, 0.0, 0
    for i in range(0, len(val_raw), bs):
        b = unpack_ctx(val_raw[i:i + bs].to(dev), q_mix=q_mix)
        b = attach_rust_features(b, cfg)
        with cast():
            out = forward_model_from_batch(model, b, cfg, training=False, return_aux=False)
        logp = F.log_softmax(out["policy_logits"].float(), dim=-1)
        safe_aids = b["aids"].clamp(min=0)
        valid = (b["aids"] >= 0).float()
        ce_pol = -(b["pi"] * logp.gather(1, safe_aids) * valid).sum(dim=-1)
        ce_wdl = -(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(dim=-1)
        top1 = (out["policy_logits"].argmax(dim=-1) == b["aids"][:, 0]).float()

        k = len(b["board"])
        tot_pol += float(ce_pol.sum())
        tot_wdl += float(ce_wdl.sum())
        tot_top += float(top1.sum())
        n += k
    model.train()
    return {
        "ce_policy": tot_pol / max(1, n),
        "ce_wdl": tot_wdl / max(1, n),
        "top1": tot_top / max(1, n),
    }


def _align_eval_moves_to_legal(
    move_aid: torch.Tensor,
    move_mask: torch.Tensor,
    eval_aids: torch.Tensor,
    eval_winp: torch.Tensor,
    eval_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map evaluated candidate moves `(B, K)` onto the full legal move array `(B, M)`."""
    matches = (move_aid.unsqueeze(-1) == eval_aids.unsqueeze(1)) & move_mask.unsqueeze(-1) & eval_mask.unsqueeze(1)
    legal_eval_mask = matches.any(dim=-1)
    legal_eval_winp = (matches.float() * eval_winp.unsqueeze(1)).sum(dim=-1) / matches.float().sum(dim=-1).clamp(min=1.0)
    return legal_eval_mask, legal_eval_winp


def _step_golden(
    model: ChessModelV5,
    golden_stream: GoldenMultiPVStream,
    cfg: V5Config,
    dev: torch.device,
    cast,
    soft_q_tau: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    [R, AL, AJ, Z] Stockfish MultiPV supervision:
      Soft-Q policy CE + HLGauss Value + SF WDL + Move-Token Q_wdl [R] +
      Sibling Ranking [AL] + Blunder Tail Penalty [AJ] + Concepts [Z].
    """
    b = golden_stream.next_batch(dev)
    b, _ = mirror_batch_gpu(b, prob=0.5)
    b = attach_rust_features(b, cfg)
    with cast():
        out = forward_model_from_batch(model, b, cfg, training=True, return_aux=True)

    # 1. Soft-Q Policy CE
    sq_mask = b["soft_q_mask"].bool()
    sq_winp = b["soft_q_win_probs"].float()
    scaled = (sq_winp / max(soft_q_tau, 1e-3)).masked_fill(~sq_mask, -1e9)
    q_tgt = F.softmax(scaled, dim=-1) * sq_mask.float()
    q_tgt = q_tgt / q_tgt.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    logp = F.log_softmax(out["policy_logits"].float(), dim=-1)
    l_pol = -(q_tgt * logp.gather(1, b["soft_q_actions"].clamp(0, 1857))).sum(dim=-1).mean()

    # 2. HLGauss Value & Stockfish WDL
    p_root = cp_to_win_prob(b["eval_cp"], b["is_mate"])
    val_tgt = hl_gauss_target(p_root, cfg.value_bins)
    l_val = -(val_tgt * F.log_softmax(out["value_logits"].float(), dim=-1)).sum(dim=-1).mean()
    sf_wdl = wdl_target(b["eval_cp"], b["is_mate"], b["board"])
    l_wdl = -(sf_wdl * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(dim=-1).mean()

    loss = l_pol + l_val + 0.5 * l_wdl
    logs = {
        "sf_pol": float(l_pol.detach()),
        "sf_val": float(l_val.detach()),
    }

    # 3. [R] + [AL] + [AJ] on Move Tokens
    if "q_wdl" in out and "move_aid" in b:
        eval_m, eval_v = _align_eval_moves_to_legal(
            b["move_aid"], b["move_mask"], b["soft_q_actions"], sq_winp, sq_mask
        )
        if eval_m.any():
            # Supervise Q_wdl [R] with calibrated Stockfish 3-class [W, D, L] consistent with Leela [C]
            q_wdl_tgt = win_prob_to_wdl_target(eval_v, b["board"])
            ce_r = -(q_wdl_tgt * F.log_softmax(out["q_wdl"].float(), dim=-1)).sum(dim=-1)
            l_r = (ce_r * eval_m.float()).sum() / eval_m.float().sum().clamp(min=1.0)

            l_al = sibling_ranking_loss(out["q_wdl"], eval_v, eval_m, delta_min=0.02)
            l_aj = blunder_tail_loss(out["move_logits"], b["move_mask"], eval_m, eval_v)
            loss = loss + 0.5 * l_r + 0.10 * l_al + 0.5 * l_aj
            logs["r_q"] = float(l_r.detach())
            logs["al_sf"] = float(l_al.detach())
            logs["aj_sf"] = float(l_aj.detach())

    if "concepts_global" in out and "concepts_global" in b:
        l_z = concepts_loss(out, b["concepts_global"], b["concepts_spatial"])
        loss = loss + 0.10 * l_z

    return loss, logs


def _step_minimal_pairs(
    model: ChessModelV5,
    pairs_data: Dict[str, np.ndarray],
    n_pairs: int,
    rng: np.random.Generator,
    cfg: V5Config,
    dev: torch.device,
    cast,
) -> torch.Tensor:
    """[J] Compute Minimal Pairs Delta + Standard Loss on a mini-batch of counterfactual pairs."""
    N = len(pairs_data["board1"])
    idx = rng.integers(0, N, size=min(n_pairs, N))
    b1 = torch.from_numpy(pairs_data["board1"][idx]).to(dev)
    f1 = torch.from_numpy(pairs_data["flags1"][idx]).to(dev)
    e1 = torch.from_numpy(pairs_data["ep1"][idx]).to(dev)
    b2 = torch.from_numpy(pairs_data["board2"][idx]).to(dev)
    f2 = torch.from_numpy(pairs_data["flags2"][idx]).to(dev)
    e2 = torch.from_numpy(pairs_data["ep2"][idx]).to(dev)
    v1 = torch.from_numpy(pairs_data["v1"][idx]).float().to(dev)
    v2 = torch.from_numpy(pairs_data["v2"][idx]).float().to(dev)

    b_both = torch.cat([b1, b2], dim=0)
    f_both = torch.cat([f1, f2], dim=0)
    e_both = torch.cat([e1, e2], dim=0)
    P = len(idx)
    cast_both = torch.stack([(f_both >> i) & 1 for i in range(4)], dim=-1)
    batch_j = {
        "board": b_both,
        "flags": f_both,
        "castling": cast_both,
        "ep": e_both,
        "check": (f_both >> 4) & 1,
    }
    # [B] Synchronously mirror pairs where BOTH s1 and s2 have castling == 0
    both_nc = (cast_both[:P].sum(dim=-1) == 0) & (cast_both[P:].sum(dim=-1) == 0)
    pair_flip = both_nc & (torch.rand(P, device=dev) < 0.5)
    if pair_flip.any():
        batch_j, _ = mirror_batch_gpu(batch_j, flip_mask=torch.cat([pair_flip, pair_flip], dim=0))

    batch_j = attach_rust_features(batch_j, cfg)
    with cast():
        out_j = forward_model_from_batch(model, batch_j, cfg, training=True, return_aux=True)

    wdl1, wdl2 = out_j["wdl_logits"][:P], out_j["wdl_logits"][P:]
    val1, val2 = out_j["value_logits"][:P], out_j["value_logits"][P:]
    l_delta = minimal_pairs_delta_loss(
        wdl1, wdl2, v1, v2, val1, val2, model.value_head.bin_centers.to(dev)
    )
    v_all = torch.cat([v1, v2])
    t_val = hl_gauss_target(v_all, cfg.value_bins)
    l_val_abs = -(t_val * F.log_softmax(out_j["value_logits"].float(), dim=-1)).sum(dim=-1).mean()
    t_wdl = win_prob_to_wdl_target(v_all, batch_j["board"])
    l_wdl_abs = -(t_wdl * F.log_softmax(out_j["wdl_logits"].float(), dim=-1)).sum(dim=-1).mean()
    loss = 0.5 * (l_val_abs + l_wdl_abs) + 2.0 * l_delta
    if "concepts_global" in out_j and "concepts_global" in batch_j:
        loss = loss + 0.10 * concepts_loss(out_j, batch_j["concepts_global"], batch_j["concepts_spatial"])
    return loss


def _step_syzygy(
    model: ChessModelV5,
    syz_rows: np.ndarray,
    count: int,
    rng: np.random.Generator,
    cfg: V5Config,
    dev: torch.device,
    cast,
) -> torch.Tensor:
    """[G] Compute Syzygy WDL + DTZ-optimal Policy + HLGauss Value + Move Q_wdl [R]."""
    idx = rng.integers(0, len(syz_rows), size=min(count, len(syz_rows)))
    raw = torch.from_numpy(np.ascontiguousarray(syz_rows[idx])).to(dev)
    b = unpack_ctx(raw, q_mix=1.0)
    b, _ = mirror_batch_gpu(b, prob=0.5)
    b = attach_rust_features(b, cfg)
    with cast():
        out = forward_model_from_batch(model, b, cfg, training=True, return_aux=True)

    logp = F.log_softmax(out["policy_logits"].float(), dim=-1)
    sa = b["aids"].clamp(min=0)
    va = (b["aids"] >= 0).float()
    l_pol = -(b["pi"] * logp.gather(1, sa) * va).sum(dim=-1).mean()
    l_wdl = -(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(dim=-1).mean()
    v_tgt = hl_gauss_target(b["win_prob"], cfg.value_bins)
    l_val = -(v_tgt * F.log_softmax(out["value_logits"].float(), dim=-1)).sum(dim=-1).mean()
    loss = l_pol + l_wdl + l_val

    if "q_wdl" in out and "move_aid" in b:
        opt_mask, _ = _align_eval_moves_to_legal(
            b["move_aid"], b["move_mask"], b["aids"], torch.ones_like(b["pi"]), b["aids"] >= 0
        )
        if opt_mask.any():
            # Optimal DTZ moves match root WDL exactly
            q_tgt = b["wdl"].unsqueeze(1).expand_as(out["q_wdl"])
            ce_r = -(q_tgt * F.log_softmax(out["q_wdl"].float(), dim=-1)).sum(dim=-1)
            l_r = (ce_r * opt_mask.float()).sum() / opt_mask.float().sum().clamp(min=1.0)
            loss = loss + 0.5 * l_r
    if "concepts_global" in out and "concepts_global" in b:
        loss = loss + 0.10 * concepts_loss(out, b["concepts_global"], b["concepts_spatial"])
    return loss


def main(argv=None):
    args = parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    prec = args.precision
    if prec == "auto":
        prec = "fp32" if dev.type != "cuda" else (
            "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
        )
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[prec]
    cast = lambda: torch.autocast(device_type=dev.type, dtype=dtype, enabled=prec != "fp32")
    scaler = torch.amp.GradScaler("cuda", enabled=prec == "fp16")

    out_dir = os.path.join(args.ab_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    flags = parse_flags(args.flag)
    cfg = make_config(args.preset, **flags)

    torch.manual_seed(args.seed)
    model = ChessModelV5(cfg).to(dev)
    opt = MuonAdamW(
        model,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_weight_decay,
        width_mult=cfg.width_mult,
        use_mup=cfg.use_mup,
    )
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    criterion = V5LossSuite().to(dev)
    params = list(model.parameters())

    take, n_rows, width = discover_shards(args.t80, args.limit, args.skip_rows)
    if args.skip_rows:
        print(f"[{args.name}] bỏ qua {args.skip_rows:,} dòng đầu (đã học) => dùng {len(take)} shard từ {os.path.basename(take[0][0])}", flush=True)
    use_mmap = (n_rows * width) > (args.in_ram_gb * (1024 ** 3))
    rows_ram = None if use_mmap else load_shards_in_ram(take, n_rows, width)

    val_path = args.val_npy or os.path.join(args.t80[0], "val.npy")
    val_np = np.load(val_path)[:args.val_rows]
    if len(val_np) == 0:
        raise SystemExit(f"ERROR: empty validation shard {val_path}")
    val_raw = torch.from_numpy(np.ascontiguousarray(val_np.view(np.uint8).reshape(len(val_np), -1)))

    rows_960 = None
    if args.t80_960:
        t960, n960, w960 = discover_shards(args.t80_960, min(args.limit, 50_000_000))
        rows_960 = load_shards_in_ram(t960, n960, w960)

    rows_subtle = None
    if args.subtle:
        tsub, nsub, wsub = discover_shards(args.subtle, min(args.limit, 50_000_000))
        rows_subtle = load_shards_in_ram(tsub, nsub, wsub)
        print(f"[{args.name}] subtle pool: {nsub:,} pos | mix_frac={args.subtle_frac:.2f} (policy-only value mask)", flush=True)

    syz_rows = None
    if args.syzygy_shard:
        s_arr = np.load(args.syzygy_shard)
        syz_rows = s_arr.view(np.uint8).reshape(len(s_arr), -1)

    pairs_data = dict(np.load(args.pairs)) if args.pairs else None
    golden_stream = GoldenMultiPVStream(args.golden, batch_size=args.golden_batch, seed=args.data_seed + 11) if args.golden else None

    val_q_mix = args.q_mix if args.val_q_mix < 0 else args.val_q_mix
    grad_accum = max(1, args.grad_accum)
    total = max(1, int(args.epochs * n_rows) // (args.batch_size * grad_accum))
    sig = {
        "limit": args.limit,
        "preset": args.preset,
        "flags": flags,
        "bs": args.batch_size,
        "grad_accum": grad_accum,
        "lr_muon": args.lr_muon,
        "lr_adam": args.lr_adam,
        "muon_wd": args.muon_weight_decay,
        "w_mirror_cons": args.w_mirror_cons,
        "seed": args.seed,
        "data_seed": args.data_seed,
    }
    if args.init_from:
        sig["init_from"] = os.path.basename(args.init_from)
    if args.q_mix != 0.7:
        sig["q_mix"] = args.q_mix
    kind, frac, low = args.lr_decay.split(":")
    lr_dec = (kind, float(frac), float(low))
    if kind not in ("cos", "sqrt") or not (0.0 < lr_dec[1] <= 0.95 and 0.0 <= lr_dec[2] < 1.0):
        raise SystemExit(f"LỖI --lr-decay {args.lr_decay!r}: dạng cos:0.15:0.05")
    if args.lr_decay != "cos:0.15:0.05":
        sig["lr_decay"] = args.lr_decay
    if args.subtle:
        sig["subtle_frac"] = args.subtle_frac
    print(
        f"[{args.name}] {args.preset} {model.count_parameters() / 1e6:.2f}M "
        f"(infer {model.count_parameters(inference_only=True) / 1e6:.2f}M) | {prec} | "
        f"{n_rows:,} pos ({'mmap' if use_mmap else 'RAM'}) | {total:,} opt steps (accum={grad_accum})",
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
        scaler.load_state_dict(c["scaler"])
        step = c["step"]
        best_val_pol = float(c.get("best_val_pol", float("inf")))
        print(f"Resumed from step {step}", flush=True)
    elif args.init_from:
        c0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd0 = c0["model"] if isinstance(c0, dict) and "model" in c0 else c0
        if cfg.use_soft_policy and not any(k.startswith("aux_heads.soft_policy.") for k in sd0):
            # head mới: bắt đầu từ chính policy_head đã học, khỏi học lại từ ngẫu nhiên
            sd0 = {**sd0, **{"aux_heads.soft_policy." + k[len("policy_head."):]: v for k, v in sd0.items() if k.startswith("policy_head.")}}
            print(f"[{args.name}] head policy mềm chép từ policy_head", flush=True)
        if cfg.use_intent and not any(k.startswith("intent.") for k in sd0):
            # nháp bắt đầu từ policy_head và head "nước địch đáp" đã học
            src = {"intent.me.": "policy_head.", "intent.opp.": "aux_heads.multimove.heads.0."}
            sd0 = {**sd0, **{a + k[len(b):]: v * 0.5 for a, b in src.items() for k, v in sd0.items() if k.startswith(b)}}      # x0.5: tầng giữa chưa khớp, đừng quá tự tin
        missing, unexpected = model.load_state_dict(sd0, strict=False)
        miss_aux = [k for k in missing if k.startswith("aux_heads.") and not k.startswith("aux_heads.st.")]
        if miss_aux:
            raise SystemExit(f"LỖI --init-from: checkpoint thiếu {len(miss_aux)} tham số aux_heads (đây là bản *_infer.pt?). "
                             "Dùng ckpt_best.pt / ckpt_latest.pt (đủ head phụ), không thì head phụ bị khởi tạo ngẫu nhiên.")
        moi = [k for k in missing if k.startswith(("mlh_head.", "opt_head.", "aux_heads.st."))]      # head mới thêm: checkpoint cũ không có là đúng
        if moi:
            print(f"[{args.name}] head moves-left khởi tạo mới ({len(moi)} tensor)", flush=True)
        if [k for k in missing if not k.startswith(("aux_heads.", "mlh_head.", "opt_head.", "refresh.", "intent."))]:
            raise SystemExit(f"LỖI --init-from: thiếu tham số thân model: {missing[:5]}... (sai preset / sai checkpoint?)")
        ema_model.load_state_dict(model.state_dict())
        print(
            f"[{args.name}] Initialized weights from {args.init_from} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )

    def save(path: str):
        torch.save(
            {
                "sig": sig,
                "cfg": model.config_dict(),
                "step": step,
                "best_val_pol": best_val_pol,
                "model": ema_model.state_dict(),
                "raw": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
            },
            path + ".tmp",
        )
        os.replace(path + ".tmp", path)

    def maybe_save_best(metrics: Dict[str, float]):
        nonlocal best_val_pol
        cur_pol = float(metrics["ce_policy"])
        if cur_pol < best_val_pol:
            best_val_pol = cur_pol
            torch.save({"cfg": model.config_dict(), "model": ema_model.state_dict(), "sig": sig, "step": step, "val": metrics}, f"{out_dir}/ckpt_best.pt.tmp")
            os.replace(f"{out_dir}/ckpt_best.pt.tmp", f"{out_dir}/ckpt_best.pt")
            torch.save({"cfg": model.config_dict(), "model": ema_model.export_inference_state_dict(), "sig": sig, "step": step, "val": metrics}, f"{out_dir}/ckpt_best_infer.pt.tmp")
            os.replace(f"{out_dir}/ckpt_best_infer.pt.tmp", f"{out_dir}/ckpt_best_infer.pt")

    if args.compile:
        # dynamic=True: kích thước batch phụ ([F] 20%, [C] con, [B] 10%) và số nước M đổi theo bước; không có nó sẽ biên dịch lại liên tục.
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        fwd = torch.compile(model, dynamic=True)
        ema_fwd = torch.compile(ema_model, dynamic=True)          # dùng chung tham số với ema_model, cập nhật EMA vẫn áp lên ema_model
    else:
        fwd, ema_fwd = model, ema_model
    stop = threading.Event()
    if use_mmap:
        stream = mmap_batch_stream(take, n_rows, width, args.batch_size, step * grad_accum, args.data_seed, dev.type == "cuda", stop)
    else:
        assert rows_ram is not None
        stream = ram_batch_stream(rows_ram, args.batch_size, step * grad_accum, args.data_seed, dev.type == "cuda", stop)
    aux_rng = np.random.default_rng([args.data_seed, 777])

    end = min(total, args.max_steps or total)
    log_path = f"{out_dir}/train_log.jsonl"
    run_logs: Dict[str, float] = {}
    run_n = 0
    t0 = time.time()
    t_begin = time.time()
    bad = 0
    curve = []
    model.train()

    while step < end:
        step_logs: Dict[str, float] = {}
        for _acc in range(grad_accum):
            raw_t = next(stream).to(dev, non_blocking=True)

            # [I] Curriculum Chess960 castling == 0 mixing with linear cooldown to 0% in final 15%
            # Placed at random indices in batch so prefix subsets ([F], [C], [B]) stay unbiased
            if rows_960 is not None and len(rows_960) > 0:
                prog = step / float(max(1, total))
                frac_960 = args.c960_frac if prog < 0.85 else args.c960_frac * max(0.0, (1.0 - prog) / 0.15)
                cur_bs = len(raw_t)
                n_960 = min(cur_bs, int(round(cur_bs * frac_960)))
                if n_960 > 0 and rows_960.shape[1] == raw_t.shape[1]:
                    i960 = aux_rng.integers(0, len(rows_960), size=n_960)
                    dst_idx = torch.from_numpy(aux_rng.choice(cur_bs, size=n_960, replace=False)).to(dev)
                    t960 = torch.from_numpy(np.ascontiguousarray(rows_960[i960])).to(dev, non_blocking=True)
                    raw_t[dst_idx] = t960

            # Subtle positional fine-tune mix (policy-only: value/WDL masked out on subtle_mask)
            subtle_mask = None
            if rows_subtle is not None and len(rows_subtle) > 0 and args.subtle_frac > 0.0:
                cur_bs = len(raw_t)
                n_sub = min(cur_bs, int(round(cur_bs * args.subtle_frac)))
                if n_sub > 0 and rows_subtle.shape[1] == raw_t.shape[1]:
                    isub = aux_rng.integers(0, len(rows_subtle), size=n_sub)
                    dst_sub = torch.from_numpy(aux_rng.choice(cur_bs, size=n_sub, replace=False)).to(dev)
                    tsub = torch.from_numpy(np.ascontiguousarray(rows_subtle[isub])).to(dev, non_blocking=True)
                    raw_t[dst_sub] = tsub
                    subtle_mask = torch.zeros(cur_bs, dtype=torch.bool, device=dev)
                    subtle_mask[dst_sub] = True

            b = unpack_ctx(raw_t, q_mix=args.q_mix)
            b = attach_rust_features(b, cfg)

            # [B] Step 1: GPU Mirror Augmentation (castling == 0)
            b_aug, _ = mirror_batch_gpu(b, prob=0.5)

            # [F] Sample 20% subset for null-move prophylaxis targets (pre-filtered check == 0)
            opp_pi, opp_idx = None, None
            if cfg.threat_mode != "none":
                sub_n = max(1, min(len(b_aug["board"]), len(b_aug["board"]) // 5))
                cand_idx = torch.arange(sub_n, device=dev)
                opp_pi, opp_idx = compute_null_move_opp_targets(ema_fwd, b_aug, cfg, cand_idx, cast=cast)

            with cast():
                out = forward_model_from_batch(fwd, b_aug, cfg, training=True, return_aux=True)

            loss, micro_logs = criterion.compute_leela_loss(
                out=out,
                batch=b_aug,
                step=step,
                total_steps=total,
                ema_model=ema_fwd,
                use_history=cfg.use_history,
                use_attack_bias=cfg.use_attack_bias,
                opp_pi_targets=opp_pi,
                opp_sub_idx=opp_idx,
                cast=cast,
                subtle_mask=subtle_mask,
            )

            # [B] Step 2: Mirror Consistency Loss on 10% eligible subset (after 5%->10% warmup)
            w_b_cons = mirror_cons_schedule_weight(step, total, args.w_mirror_cons) if args.w_mirror_cons > 0.0 else 0.0
            if w_b_cons > 0.0:
                elig = torch.nonzero(b_aug["castling"].sum(dim=-1) == 0, as_tuple=False).squeeze(-1)
                if len(elig) > 0:
                    k_cons = min(len(elig), max(1, len(b_aug["board"]) // 10))
                    sel = elig[:k_cons]
                    sub_b = {k: (v[sel] if torch.is_tensor(v) and v.shape[0] == len(b_aug["board"]) else v) for k, v in b_aug.items()}
                    sub_flip, _ = mirror_batch_gpu(sub_b, prob=1.0)
                    with cast():
                        out_flip = forward_model_from_batch(fwd, sub_flip, cfg, training=True, return_aux=False)
                    l_cons = mirror_consistency_loss(
                        out["policy_logits"][sel], out["wdl_logits"][sel],
                        out_flip["policy_logits"], out_flip["wdl_logits"],
                    )
                    loss = loss + w_b_cons * l_cons
                    micro_logs["b_cons"] = float(l_cons.detach())

            scaler.scale(loss / grad_accum).backward()
            for k, v in micro_logs.items():
                step_logs[k] = step_logs.get(k, 0.0) + v / grad_accum

        # Auxiliary multi-source mini-batches once per optimizer step (Golden SF, Syzygy, Minimal Pairs)
        extra_loss = None
        if golden_stream is not None:
            l_sf, sf_logs = _step_golden(fwd, golden_stream, cfg, dev, cast, args.soft_q_tau)
            extra_loss = args.golden_weight * l_sf
            step_logs.update(sf_logs)

        if syz_rows is not None and args.syzygy_frac > 0.0:
            n_syz = max(2, int(round(args.batch_size * args.syzygy_frac)))
            l_syz = _step_syzygy(fwd, syz_rows, n_syz, aux_rng, cfg, dev, cast)
            extra_loss = (0.15 * l_syz) if extra_loss is None else (extra_loss + 0.15 * l_syz)
            step_logs["syz"] = float(l_syz.detach())

        if pairs_data is not None and args.pairs_count > 0:
            l_j = _step_minimal_pairs(fwd, pairs_data, args.pairs_count, aux_rng, cfg, dev, cast)
            extra_loss = (0.25 * l_j) if extra_loss is None else (extra_loss + 0.25 * l_j)
            step_logs["pairs_j"] = float(l_j.detach())

        if extra_loss is not None:
            scaler.scale(extra_loss).backward()

        lr_scale = wsd_lr_scale(step, total, decay_frac=lr_dec[1], min_ratio=lr_dec[2], shape=lr_dec[0])
        opt.set_lr_scale(lr_scale)

        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):
            scaler.step(opt)
            step_logs["grad_norm"] = float(gn.detach())
            bad = 0
        else:
            bad += 1
            if bad >= 20:
                raise SystemExit("ERROR: non-finite gradients for 20 consecutive steps")
        scaler.update()
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            decay = min(args.ema, (1.0 + step) / (10.0 + step))
            torch._foreach_lerp_([q.data for q in ema_model.parameters()], [p.data for p in params], 1.0 - decay)

        step += 1
        run_n += 1
        for k, v in step_logs.items():
            run_logs[k] = run_logs.get(k, 0.0) + v

        if step % args.log_every == 0 or step == end:
            avg_logs = {k: v / run_n for k, v in run_logs.items()}
            if not all(math.isfinite(v) for v in avg_logs.values()):
                raise SystemExit(f"ERROR: non-finite loss at step {step}: {avg_logs}")
            dt = time.time() - t0
            pos_per_s = run_n * args.batch_size * grad_accum / max(dt, 1e-6)
            vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0
            w_c_cur = bellman_schedule_weight(step - 1, total, criterion.w_c_max)
            w_b_cur = mirror_cons_schedule_weight(step - 1, total, args.w_mirror_cons) if args.w_mirror_cons > 0.0 else 0.0
            prog_cur = (step - 1) / float(max(1, total))
            frac_960_cur = (
                (args.c960_frac if prog_cur < 0.85 else args.c960_frac * max(0.0, (1.0 - prog_cur) / 0.15))
                if rows_960 is not None
                else 0.0
            )
            print(
                f"[{step:5d}/{total}] scale {lr_scale:.2f} | {pos_per_s:6.0f} pos/s | "
                + " | ".join(f"{k} {v:.4f}" for k, v in avg_logs.items()),
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps({
                        "step": step,
                        "lr_scale": lr_scale,
                        "pos_per_sec": round(pos_per_s, 1),
                        "vram_gb": round(vram_gb, 3),
                        "w_c": round(w_c_cur, 4),
                        "w_b_cons": round(w_b_cur, 4),
                        "frac_960": round(frac_960_cur, 4),
                        **avg_logs,
                    }) + "\n"
                )
            run_logs, run_n, t0 = {}, 0, time.time()

        if args.val_every and step % args.val_every == 0 and step < end:
            m = evaluate_leela(ema_model, val_raw, cfg, dev, cast, val_q_mix)
            maybe_save_best(m)
            curve.append({"step": step, "seen": step * args.batch_size * grad_accum, **m})
            print(f"  >>> VAL @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)

        if step % args.save_every == 0:
            save(latest)

    stop.set()
    save(latest)
    secs = time.time() - t_begin
    m = evaluate_leela(ema_model, val_raw, cfg, dev, cast, val_q_mix)
    maybe_save_best(m)
    curve.append({"step": step, "seen": step * args.batch_size * grad_accum, **m})
    print(f"  >>> VAL final @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)

    torch.save({"cfg": model.config_dict(), "model": ema_model.state_dict(), "sig": sig}, f"{out_dir}/ckpt.pt")
    torch.save({"cfg": model.config_dict(), "model": ema_model.export_inference_state_dict(), "sig": sig}, f"{out_dir}/ckpt_infer.pt")

    gpu = torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"
    res = {
        "name": args.name,
        **sig,
        "params": model.count_parameters(),
        "params_infer": model.count_parameters(inference_only=True),
        "precision": prec,
        "gpu": gpu,
        "train_seconds": round(secs, 2),
        "val": m,
        "curve": curve,
        "note": args.note,
    }
    with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    if step >= total:
        kq = os.path.join(args.ab_dir, "KET_QUA.md")
        if not os.path.exists(kq):
            with open(kq, "w", encoding="utf-8") as f:
                f.write("| lượt | preset | cờ | thế | seed | CE policy | top1 | CE WDL | giây | GPU | ghi chú |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
        with open(kq, "a", encoding="utf-8") as f:
            f.write(
                f"| {args.name} | {args.preset} | {json.dumps(flags) if flags else 'v5_full'} | {args.limit:,} | {args.seed} | "
                f"{m['ce_policy']:.4f} | {m['top1']:.2%} | {m['ce_wdl']:.4f} | {round(secs)} | {gpu} | {args.note} |\n"
            )
    return m


if __name__ == "__main__":
    main()
