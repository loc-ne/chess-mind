"""
Low-cost GPU Subtle Positional Miner for Chess Mind V5.

Filters existing Leela REC_CTX shards (e.g. t91c) without Stockfish MultiPV:
  - Layer 5 (Complexity & Clarity):
      min_pieces <= total_pieces <= max_pieces (default 6..28),
      not in check, Leela #1 move clear (p1 >= 0.45, p1 - p2 >= 0.15).
  - Layer 1 (True Quiet Positional Move):
      Leela #1 move is NOT a capture, NOT en passant, NOT a promotion,
      NOT a check, and NOT simply moving a piece currently attacked by opponent.
  - Layer 4 (Deep-over-Shallow Surprise):
      Current V5 1-ply policy does NOT pick Leela's #1 move (pred_top1 != aid0)
      AND assigns probability <= max_v5_prob (default 0.25) to Leela's #1 move.

Outputs standard REC_CTX (474B) shards `train_XXXX.npy` + `mine_stats.json`
ready to mix via `train_v5.py --subtle <out_dir> --subtle-frac 0.25`.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import ACTION_DST, ACTION_PROMO, ACTION_SRC  # noqa: E402
from chess_v5.chess_ops import extract_all_batch  # noqa: E402
from chess_v5.config import V5Config  # noqa: E402
from chess_v5.features import build_features  # noqa: E402
from chess_v5.model import ChessModelV5  # noqa: E402
from chess_v5.t80 import REC_CTX, unpack_ctx  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Mine subtle positional training positions using V5 1-ply + Leela t91c.")
    p.add_argument("--ckpt", required=True, help="Path to base V5 checkpoint (e.g. ckpt_best_infer.pt)")
    p.add_argument("--t80", action="append", required=True, help="Input Leela shard dir(s) with train_*.npy (repeatable)")
    p.add_argument("--out-dir", required=True, help="Output directory for mined REC_CTX train_XXXX.npy shards")
    p.add_argument("--limit", type=int, default=115_000_000, help="Max source positions to scan")
    p.add_argument("--skip-rows", type=int, default=0, help="Skip whole shards covering the first N rows (already trained on)")
    p.add_argument("--max-keep", type=int, default=5_000_000, help="Stop early once this many subtle positions are mined")
    p.add_argument("--shard-size", type=int, default=500_000, help="Positions per output train_XXXX.npy shard")
    p.add_argument("--chunk-size", type=int, default=16_384, help="Rows read per mmap chunk")
    p.add_argument("--batch-size", type=int, default=1024, help="GPU inference batch size for V5 Layer-4 filter")
    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")

    # Layer 5 (Complexity & Clarity)
    p.add_argument("--min-pieces", type=int, default=6)
    p.add_argument("--max-pieces", type=int, default=28)
    p.add_argument("--min-p1", type=float, default=0.45, help="Minimum Leela top-1 visit probability")
    p.add_argument("--min-margin", type=float, default=0.15, help="Minimum Leela (p1 - p2) probability margin")

    # Layer 1 (True Quiet Move)
    p.add_argument("--allow-attacked-src", action="store_true", help="If set, allow quiet moves of pieces under opponent attack")

    # Layer 4 (Deep-over-Shallow)
    p.add_argument("--max-v5-prob", type=float, default=0.25, help="Keep only if V5 1-ply prob on Leela #1 <= this threshold")
    return p.parse_args(argv)


def _unpack_boards_np(packed_u8: np.ndarray) -> np.ndarray:
    """(N, 32) uint8 nibbles -> (N, 64) uint8 piece codes 0..12."""
    n = packed_u8.shape[0]
    out = np.empty((n, 64), dtype=np.uint8)
    out[:, 0::2] = packed_u8 & 15
    out[:, 1::2] = packed_u8 >> 4
    return out


def filter_stage_a_numpy(
    chunk: np.ndarray,
    min_pieces: int,
    max_pieces: int,
    min_p1: float,
    min_margin: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Fast CPU NumPy filter:
      - Layer 5: piece count in [min_pieces, max_pieces], not in check, clear Leela #1 (p1 & p1-p2).
      - Layer 1 pre-filter: non-capture, non-promotion, non-en-passant.
    Returns (keep_idx, boards_keep, aid0_keep, n_pass_layer5).
    """
    n = len(chunk)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 64), dtype=np.uint8), np.empty(0, dtype=np.int64), 0

    boards = _unpack_boards_np(chunk["board"])
    n_pieces = (boards > 0).sum(axis=1)
    not_in_check = (chunk["flags"] & 16) == 0

    a0 = chunk["aids"][:, 0].astype(np.int64)
    probs = chunk["probs"].astype(np.float32)
    p_sum = np.maximum(probs.sum(axis=1), 1.0)
    p1 = probs[:, 0] / p_sum
    p2 = probs[:, 1] / p_sum

    m_l5 = (
        (n_pieces >= min_pieces)
        & (n_pieces <= max_pieces)
        & not_in_check
        & (a0 >= 0)
        & (a0 < len(ACTION_SRC))
        & (p1 >= min_p1)
        & ((p1 - p2) >= min_margin)
    )
    n_l5 = int(m_l5.sum())
    if n_l5 == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 64), dtype=np.uint8), np.empty(0, dtype=np.int64), 0

    idx5 = np.flatnonzero(m_l5)
    b5 = boards[idx5]
    a0_5 = a0[idx5]
    ep5 = chunk["ep"][idx5]

    src = ACTION_SRC[a0_5]
    dst = ACTION_DST[a0_5]
    promo = ACTION_PROMO[a0_5]
    rows = np.arange(len(idx5))
    src_piece = b5[rows, src]
    dst_piece = b5[rows, dst]

    # Non-capture, non-underpromo, non-queen-promo, non-en-passant
    is_quiet_fast = (
        (dst_piece == 0)
        & (promo == 0)
        & ~((src_piece == 1) & (dst >= 56))
        & ~((src_piece == 1) & (ep5 < 8) & (dst == 40 + ep5))
    )
    keep_sub = np.flatnonzero(is_quiet_fast)
    return idx5[keep_sub], b5[keep_sub], a0_5[keep_sub], n_l5


def filter_stage_b_rust(
    boards: np.ndarray,
    flags: np.ndarray,
    ep: np.ndarray,
    aid0: np.ndarray,
    allow_attacked_src: bool = False,
) -> Tuple[np.ndarray, Dict[str, torch.Tensor]]:
    """
    Exact Layer 1 verification using Rust `extract_all_batch`:
      - Leela #1 move must be legal
      - Not a capture (move_feats[:, 6] > 0.5)
      - Not a promotion (move_feats[:, 13:17].sum == 0)
      - Does NOT give check (move_feats[:, 17] < 0.5)
      - Moving piece's origin square is NOT attacked by any opponent piece (unless allow_attacked_src)
    Returns (sub_idx_kept, sliced_ext_cpu_dict) so Stage C reuses Rust features with zero recompute.
    """
    k = len(boards)
    if k == 0:
        return np.empty(0, dtype=np.int64), {}

    ext = extract_all_batch(boards, flags, ep, max_moves=256, with_concepts=False, device=None)
    aid0_t = torch.from_numpy(aid0)
    hit = (ext["move_aid"] == aid0_t.unsqueeze(1)) & ext["move_mask"]
    found = hit.any(dim=1)
    slot = hit.float().argmax(dim=1)
    ar = torch.arange(k)
    f0 = ext["move_feats"][ar, slot]  # (k, 31)

    no_cap = f0[:, 6] > 0.5
    no_promo = f0[:, 13:17].sum(dim=1) < 0.5
    no_check = f0[:, 17] < 0.5
    keep = found & no_cap & no_promo & no_check

    if not allow_attacked_src:
        opp_atk_u64 = ext["atk_bits"].numpy().view(np.uint64)[:, 1, :]  # (k, 64)
        opp_atk_union = np.bitwise_or.reduce(opp_atk_u64, axis=1)  # (k,)
        src = ACTION_SRC[aid0].astype(np.uint64)
        src_attacked = ((opp_atk_union >> src) & np.uint64(1)) != 0
        keep = keep & torch.from_numpy(~src_attacked)

    sub_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    if len(sub_idx) == 0:
        return np.empty(0, dtype=np.int64), {}
    ext_kept = {key: val[sub_idx] for key, val in ext.items()}
    return sub_idx.numpy(), ext_kept


@torch.no_grad()
def filter_stage_c_model(
    model: ChessModelV5,
    cfg: V5Config,
    chunk_sub: np.ndarray,
    ext_cpu: Dict[str, torch.Tensor],
    aid0_sub: np.ndarray,
    batch_size: int,
    max_v5_prob: float,
    dev: torch.device,
    cast,
) -> np.ndarray:
    """
    Layer 4 (Deep-over-Shallow): run V5 1-ply forward on Layer 1+5 survivors.
    Keep positions where V5 top-1 != Leela #1 AND V5 prob on Leela #1 <= max_v5_prob.
    """
    n = len(chunk_sub)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    raw_u8 = np.ascontiguousarray(chunk_sub.view(np.uint8).reshape(n, -1))
    kept_parts: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        raw_t = torch.from_numpy(raw_u8[start:end]).to(dev, non_blocking=True)
        b = unpack_ctx(raw_t)
        for k, v in ext_cpu.items():
            b[k] = v[start:end].to(dev, non_blocking=True)

        sq_cur, sq_hist, rule = build_features(
            b["board"], b["castling"], b["ep"], b["check"],
            hist_boards=b.get("hist_boards") if cfg.use_history else None,
            rep_bits=b.get("rep_bits") if cfg.use_history else None,
            nhist=b.get("nhist") if cfg.use_history else None,
        )
        with cast():
            out = model(
                sq_cur, rule,
                sq_hist=sq_hist if cfg.use_history else None,
                atk_bits=b.get("atk_bits") if cfg.use_attack_bias else None,
                move_aid=b.get("move_aid") if cfg.use_move_reasoning else None,
                move_src=b.get("move_src") if cfg.use_move_reasoning else None,
                move_dst=b.get("move_dst") if cfg.use_move_reasoning else None,
                move_mask=b.get("move_mask") if cfg.use_move_reasoning else None,
                move_feats=b.get("move_feats") if cfg.use_move_reasoning else None,
            )

        B = end - start
        legal_cnt = torch.zeros((B, 1858), dtype=torch.int16, device=dev)
        legal_cnt.scatter_add_(1, b["move_aid"].clamp(0, 1857), b["move_mask"].to(torch.int16))
        legal_1858 = legal_cnt > 0
        logits = out["policy_logits"].float().masked_fill(~legal_1858, -1e9)
        pred_top1 = logits.argmax(dim=-1)
        probs = F.softmax(logits, dim=-1)

        a0_t = torch.from_numpy(aid0_sub[start:end]).to(dev, non_blocking=True)
        v5_prob_a0 = probs.gather(1, a0_t.unsqueeze(1)).squeeze(1)

        keep = (pred_top1 != a0_t) & (v5_prob_a0 <= max_v5_prob)
        idx_local = torch.nonzero(keep, as_tuple=False).squeeze(-1).cpu().numpy()
        if len(idx_local) > 0:
            kept_parts.append(idx_local + start)

    return np.concatenate(kept_parts) if kept_parts else np.empty(0, dtype=np.int64)


def main(argv=None) -> Dict[str, object]:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prec = args.precision
    if prec == "auto":
        prec = "fp32" if dev.type != "cuda" else (
            "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
        )
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[prec]
    cast = lambda: torch.autocast(device_type=dev.type, dtype=dtype, enabled=prec != "fp32")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = V5Config(**ck["cfg"])
    model = ChessModelV5(cfg).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    fwd = torch.compile(model, dynamic=True) if args.compile else model

    files: List[str] = []
    for d in args.t80:
        files.extend(sorted(glob.glob(f"{d}/train_*.npy")))
    if not files:
        raise SystemExit(f"ERROR: no train_*.npy found in {args.t80}")

    t0 = time.time()
    scanned = 0
    pass_l5 = 0
    pass_l1 = 0
    pass_l4 = 0
    shard_idx = 0
    buf_list: List[np.ndarray] = []
    buf_n = 0

    def flush_shard():
        nonlocal shard_idx, buf_list, buf_n
        if buf_n == 0:
            return
        arr = np.concatenate(buf_list, axis=0)
        path = os.path.join(args.out_dir, f"train_{shard_idx:04d}.npy")
        np.save(path + ".tmp.npy", arr)
        os.replace(path + ".tmp.npy", path)
        print(f"  [saved] {path} ({len(arr):,} rows)", flush=True)
        shard_idx += 1
        buf_list = []
        buf_n = 0

    print(
        f"[mine_subtle_v5] ckpt={args.ckpt} | dev={dev} ({prec}) | files={len(files)} | "
        f"limit={args.limit:,} | max_keep={args.max_keep:,}",
        flush=True,
    )

    skipped = 0
    for fp in files:
        if scanned >= args.limit or pass_l4 >= args.max_keep:
            break
        mm = np.load(fp, mmap_mode="r")
        if skipped < args.skip_rows:
            skipped += len(mm)
            continue
        if mm.dtype.itemsize != REC_CTX.itemsize:
            raise SystemExit(f"ERROR: expected REC_CTX ({REC_CTX.itemsize}B) in {fp}, got {mm.dtype.itemsize}B")

        file_n = min(len(mm), args.limit - scanned)
        for off in range(0, file_n, args.chunk_size):
            if pass_l4 >= args.max_keep:
                break
            chunk = np.array(mm[off:min(file_n, off + args.chunk_size)], copy=True)
            scanned += len(chunk)

            # Stage A: Layer 5 + fast Layer 1
            idx_a, b_a, a0_a, n_l5 = filter_stage_a_numpy(
                chunk, args.min_pieces, args.max_pieces, args.min_p1, args.min_margin
            )
            pass_l5 += n_l5
            if len(idx_a) == 0:
                continue

            # Stage B: exact Layer 1 via Rust
            idx_b, ext_b = filter_stage_b_rust(
                b_a, chunk["flags"][idx_a], chunk["ep"][idx_a], a0_a,
                allow_attacked_src=args.allow_attacked_src,
            )
            pass_l1 += len(idx_b)
            if len(idx_b) == 0:
                continue

            idx_ab = idx_a[idx_b]
            a0_ab = a0_a[idx_b]
            chunk_ab = chunk[idx_ab]

            # Stage C: Layer 4 via V5 1-ply GPU
            idx_c = filter_stage_c_model(
                fwd, cfg, chunk_ab, ext_b, a0_ab,
                batch_size=args.batch_size,
                max_v5_prob=args.max_v5_prob,
                dev=dev,
                cast=cast,
            )
            if len(idx_c) == 0:
                continue

            kept = chunk_ab[idx_c]
            rem = args.max_keep - pass_l4
            if len(kept) > rem:
                kept = kept[:rem]
            pass_l4 += len(kept)
            buf_list.append(kept)
            buf_n += len(kept)
            if buf_n >= args.shard_size:
                flush_shard()

        dt = max(1e-6, time.time() - t0)
        print(
            f"[scan {scanned:>11,}] L5={pass_l5:>9,} ({100.0 * pass_l5 / max(1, scanned):5.2f}%) | "
            f"L1={pass_l1:>8,} ({100.0 * pass_l1 / max(1, scanned):5.2f}%) | "
            f"L4(kept)={pass_l4:>8,} ({100.0 * pass_l4 / max(1, scanned):5.2f}%) | "
            f"{scanned / dt:,.0f} pos/s",
            flush=True,
        )

    flush_shard()
    elapsed = time.time() - t0
    stats = {
        "scanned": scanned,
        "pass_layer5": pass_l5,
        "pass_layer1": pass_l1,
        "pass_layer4": pass_l4,
        "keep_rate": pass_l4 / max(1, scanned),
        "shards_written": shard_idx,
        "elapsed_s": elapsed,
        "pos_per_s": scanned / max(1e-6, elapsed),
        "args": vars(args),
    }
    stats_path = os.path.join(args.out_dir, "mine_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved {pass_l4:,} subtle positions in {shard_idx} shard(s) -> {stats_path}", flush=True)
    return stats


if __name__ == "__main__":
    main()
