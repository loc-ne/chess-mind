"""
[G] Syzygy Endgame Shard Builder (60% game-derived + 30% technical classics + 10% balanced random <=5 pieces).
Labels WDL and DTZ-optimal policy via `chess_v5_rust.probe_syzygy_batch`.
"""
from __future__ import annotations
import argparse
import os
import sys
from typing import List, Tuple

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.chess_ops import probe_syzygy_batch  # noqa: E402
from chess_v5.t80 import REC_CTX, pack_nibble_boards  # noqa: E402

TECHNICAL_CONFIGS: List[Tuple[str, str]] = [
    ("KPK", "KPk"),
    ("KPPKP", "KPPkp"),
    ("KRKP", "KRkp"),
    ("KRKB", "KRkb"),
    ("KRKN", "KRkn"),
    ("KQKP", "KQkp"),
    ("KQKR", "KQkr"),
    ("KBNK", "KBNk"),
    ("KBBKN", "KBBkn"),
    ("KRBKR", "KRBkr"),
]


def board_to_canonical(b: chess.Board) -> Tuple[np.ndarray, int, int]:
    arr = np.zeros(64, dtype=np.uint8)
    stm = b.turn
    for sq, p in b.piece_map().items():
        c_sq = (sq ^ 56) if stm == chess.BLACK else sq
        code = p.piece_type + (0 if p.color == stm else 6)
        arr[c_sq] = code
    flags = 16 if b.is_check() else 0
    ep = chess.square_file(b.ep_square) if b.ep_square is not None else 8
    return arr, flags, ep


def sample_random_endgame(rng: np.random.Generator, spec: str) -> chess.Board | None:
    """Generate a legal FIDE position matching piece-string `spec` (uppercase=White, lowercase=Black)."""
    for _ in range(32):
        b = chess.Board(None)
        sqs = rng.choice(64, size=len(spec), replace=False)
        ok = True
        for ch, sq in zip(spec, sqs):
            pt = chess.PIECE_SYMBOLS.index(ch.lower())
            color = chess.WHITE if ch.isupper() else chess.BLACK
            if pt == chess.PAWN and chess.square_rank(int(sq)) in (0, 7):
                ok = False
                break
            b.set_piece_at(int(sq), chess.Piece(pt, color))
        if not ok:
            continue
        b.turn = bool(rng.integers(0, 2))
        if b.is_valid():
            return b
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syzygy", required=True, help="Path to Syzygy 3-4-5 WDL+DTZ directory")
    ap.add_argument("--out", required=True, help="Output .npy shard (REC_CTX)")
    ap.add_argument("--seed-npy", default="", help="Optional REC/REC_CTX shard to extract <=5pc game endgames (60%)")
    ap.add_argument("--count", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=55)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    boards, flags, eps = [], [], []

    # 1. Game-derived <= 5 piece positions if seed-npy provided
    n_game = int(args.count * 0.60) if args.seed_npy else 0
    if n_game > 0:
        src = np.load(args.seed_npy, mmap_mode="r")
        raw = src.view(np.uint8).reshape(len(src), -1)[:, :32]
        for i in rng.permutation(len(raw)):
            if len(boards) >= n_game:
                break
            b_u8 = np.stack([raw[i] & 15, raw[i] >> 4], -1).reshape(-1)
            if int((b_u8 > 0).sum()) <= 5 and int(src[i]["flags"] & 0x0F) == 0:
                boards.append(b_u8)
                flags.append(int(src[i]["flags"]))
                eps.append(int(src[i]["ep"]))

    # 2. Technical classics & balanced random <= 5 pieces
    n_found_game = len(boards)
    n_tech = int(args.count * 0.30) + max(0, n_game - n_found_game)
    tech_end = n_found_game + n_tech
    random_specs = ["KQkr", "KRkn", "KBNk", "KPk", "KPPk", "KRkp", "KQkp", "KBkp", "KNkp"]
    while len(boards) < args.count:
        use_tech = len(boards) < tech_end
        spec = TECHNICAL_CONFIGS[int(rng.integers(0, len(TECHNICAL_CONFIGS)))][1] if use_tech else random_specs[int(rng.integers(0, len(random_specs)))]
        cb = sample_random_endgame(rng, spec)
        if cb is None:
            continue
        arr, fl, ep = board_to_canonical(cb)
        boards.append(arr)
        flags.append(fl)
        eps.append(ep)

    b_np = np.stack(boards[:args.count]).astype(np.uint8)
    f_np = np.array(flags[:args.count], dtype=np.uint8)
    e_np = np.array(eps[:args.count], dtype=np.uint8)

    res = probe_syzygy_batch(args.syzygy, b_np, f_np, e_np)
    keep = res["valid"]
    n_ok = int(keep.sum())
    if n_ok == 0:
        raise SystemExit(f"ERROR: 0 valid Syzygy positions found in {args.syzygy}")
    out = np.zeros(n_ok, dtype=REC_CTX)
    out["board"] = pack_nibble_boards(b_np[keep])
    out["aids"] = res["aids"][keep]
    out["probs"] = np.round(res["probs"][keep] * 65535).astype(np.uint16)
    out["flags"] = f_np[keep]
    out["ep"] = e_np[keep]
    out["n"] = res["n_moves"][keep]
    wdl = res["wdl"][keep]
    q = wdl[:, 0] - wdl[:, 2]
    d = wdl[:, 1]
    out["q"], out["d"], out["zq"], out["zd"] = q, d, q, d

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, out)
    print(f"Saved {n_ok:,} Syzygy DTZ-optimal positions -> {args.out}")


if __name__ == "__main__":
    main()
