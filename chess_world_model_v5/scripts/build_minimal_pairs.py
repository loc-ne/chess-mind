"""
[J] Minimal Pairs (Counterfactuals) Builder:
Mutates positions by 1 square/pawn/minor via Rust `mutate_minimal_pairs`, evaluates with Stockfish,
and keeps 80% positive causal pairs (|dV| >= 0.20) + 20% hard negative pairs (|dV| <= 0.03).
"""
from __future__ import annotations
import argparse
import math
import os
import shutil
import sys

import chess
import chess.engine
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.chess_ops import mutate_minimal_pairs  # noqa: E402
from chess_v5.t80 import REC  # noqa: E402


def canonical_to_board(b: np.ndarray, flags: int, ep: int) -> chess.Board:
    cb = chess.Board(None)
    for sq in np.flatnonzero(b):
        c = int(b[sq]) - 1
        cb.set_piece_at(int(sq), chess.Piece(c % 6 + 1, c < 6))
    cb.castling_rights = sum(
        m for bit, m in enumerate((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)) if (flags >> bit) & 1
    )
    cb.ep_square = 40 + int(ep) if ep < 8 else None
    cb.turn = chess.WHITE
    return cb


def sf_win_prob(score: chess.engine.PovScore) -> float:
    s = score.pov(chess.WHITE)
    if s.is_mate():
        return 0.995 if s.mate() > 0 else 0.005
    return 1.0 / (1.0 + math.exp(-0.00368208 * s.score()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source Leela .npy shard")
    ap.add_argument("--out", required=True, help="Output .npz minimal pairs file")
    ap.add_argument("--val-out", default="", help="Optional val_counterfactual .npz")
    ap.add_argument("--engine", default=shutil.which("stockfish") or "/usr/games/stockfish")
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--target-pairs", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    arr = np.load(args.src, mmap_mode="r")
    raw = arr.view(np.uint8).reshape(len(arr), -1)
    b_all = np.stack([raw[:, :32] & 15, raw[:, :32] >> 4], axis=-1).reshape(-1, 64)
    f_all = arr["flags"]
    e_all = arr["ep"]

    # Filter middlegame/endgame (10..28 pieces)
    pc_cnt = (b_all > 0).sum(axis=1)
    elig = np.flatnonzero((pc_cnt >= 10) & (pc_cnt <= 28))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(elig)

    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    limit = chess.engine.Limit(depth=args.depth)

    pos_cap = int(args.target_pairs * 0.80)
    neg_cap = args.target_pairs - pos_cap
    pos_list, neg_list = [], []

    chunk = 1024
    for start in range(0, len(elig), chunk):
        if len(pos_list) >= pos_cap and len(neg_list) >= neg_cap:
            break
        sel = elig[start:start + chunk]
        b1 = np.ascontiguousarray(b_all[sel], dtype=np.uint8)
        f1 = np.ascontiguousarray(f_all[sel], dtype=np.uint8)
        e1 = np.ascontiguousarray(e_all[sel], dtype=np.uint8)
        mut = mutate_minimal_pairs(b1, f1, e1, seed=args.seed + start)
        for i in np.flatnonzero(mut["valid"]):
            cb1 = canonical_to_board(b1[i], int(f1[i]), int(e1[i]))
            cb2 = canonical_to_board(mut["board2"][i], int(mut["flags2"][i]), int(mut["ep2"][i]))
            v1 = sf_win_prob(engine.analyse(cb1, limit)["score"])
            v2 = sf_win_prob(engine.analyse(cb2, limit)["score"])
            dv = abs(v1 - v2)
            rec = (b1[i], f1[i], e1[i], mut["board2"][i], mut["flags2"][i], mut["ep2"][i], v1, v2, mut["mut_type"][i])
            if dv >= 0.20 and len(pos_list) < pos_cap:
                pos_list.append(rec)
            elif dv <= 0.03 and len(neg_list) < neg_cap:
                neg_list.append(rec)
            if len(pos_list) >= pos_cap and len(neg_list) >= neg_cap:
                break

    engine.quit()
    all_recs = pos_list + neg_list
    if not all_recs:
        raise SystemExit("ERROR: 0 minimal pairs matched criteria")
    rng.shuffle(all_recs)

    def pack_npz(recs, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(
            path,
            board1=np.stack([r[0] for r in recs]).astype(np.uint8),
            flags1=np.array([r[1] for r in recs], dtype=np.uint8),
            ep1=np.array([r[2] for r in recs], dtype=np.uint8),
            board2=np.stack([r[3] for r in recs]).astype(np.uint8),
            flags2=np.array([r[4] for r in recs], dtype=np.uint8),
            ep2=np.array([r[5] for r in recs], dtype=np.uint8),
            v1=np.array([r[6] for r in recs], dtype=np.float32),
            v2=np.array([r[7] for r in recs], dtype=np.float32),
            mut_type=np.array([r[8] for r in recs], dtype=np.uint8),
        )

    val_n = min(5000, len(all_recs) // 10) if args.val_out else 0
    if val_n > 0:
        pack_npz(all_recs[:val_n], args.val_out)
        pack_npz(all_recs[val_n:], args.out)
    else:
        pack_npz(all_recs, args.out)
    print(f"Built {len(pos_list)} pos + {len(neg_list)} neg minimal pairs -> {args.out}")


if __name__ == "__main__":
    main()
