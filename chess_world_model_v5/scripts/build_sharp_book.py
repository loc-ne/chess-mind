"""Build & Stockfish-verify a sharp/asymmetric Polyglot (.bin) opening book for Chess Mind V5.

Design:
- Each line is tagged with side ("W" or "B") so White prep lines never pollute Black's book choices
  and Black prep lines never pollute White's book choices inside a single .bin file.
- Covers high-complexity, double-edged mainlines + common Lichess sidelines:
  * White (1. e4 / 1. d4): Open Sicilian (Najdorf/Dragon/Sveshnikov/Taimanov), Ruy Lopez & Anti-Berlin,
    Italian/Scotch, French Winawer, Caro-Kann Tal/h4, Pirc/Modern Austrian, KID Samisch & Mar del Plata,
    Grunfeld, Catalan, Nimzo, QGD/Slav/QGA, Benoni Four Pawns.
  * Black: Sicilian Najdorf + all Anti-Sicilians (Alapin, Closed, Grand Prix, Moscow, Morra, Bowdler),
    fighting 1...e5 (Two Knights vs Italian, 4...Nf6 vs Scotch, 2...Nf6 vs Vienna, Open/Zaitsev vs Ruy),
    KID / Benoni / Grunfeld vs 1. d4 + Catalan, London, Jobava, Trompowsky, Torre, 1. c4, 1. Nf3.

Usage:
    python scripts/build_sharp_book.py [--out openings/sharp_v5.bin] [--verify-sf path/to/stockfish.exe]
"""
from __future__ import annotations
import argparse
import os
import struct
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import chess
import chess.engine
import chess.polyglot

# (side: "W"|"B", weight, space-separated SAN line)
SHARP_LINES: List[Tuple[str, int, str]] = [
    # =========================================================================
    # WHITE REPERTOIRE (only White-to-move plies are recorded)
    # =========================================================================
    # --- 1. e4 vs Sicilian ---
    ("W", 120, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O"),
    ("W", 100, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Be7 Qf3 Qc7 O-O-O Nbd7"),
    ("W", 95,  "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5 Ndb5 d6 Bg5 a6 Na3 b5 Nd5 Be7 Bxf6 Bxf6 c3"),
    ("W", 90,  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Bd7 O-O-O"),
    ("W", 85,  "e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6 Nc3 Qc7 Be3 a6 Qd2 Nf6 O-O-O"),
    ("W", 80,  "e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6 Bd3 Bc5 Nb3 Ba7 Qe2 Nc6 Be3"),
    ("W", 75,  "e4 c5 Nf3 g6 d4 cxd4 Nxd4 Bg7 Nc3 Nc6 Be3 Nf6 Bc4 O-O Bb3"),

    # --- 1. e4 vs 1...e5 (Ruy Lopez, Anti-Berlin, Italian, Scotch, Petroff, Philidor) ---
    ("W", 95,  "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Na5 Bc2 c5 d4"),
    ("W", 95,  "e4 e5 Nf3 Nc6 Bb5 Nf6 d3 Bc5 c3 O-O O-O d6 Re1 a6 Ba4 Ba7 h3"),
    ("W", 75,  "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O a6 a4 Ba7 Re1 O-O h3"),
    ("W", 70,  "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3 Nge7 Bc4 Ne5 Be2 Qg6 O-O"),
    ("W", 85,  "e4 e5 Nf3 Nf6 d4 Nxe4 Bd3 d5 Nxe5 Nd7 Nxd7 Bxd7 O-O Bd6 c4"),
    ("W", 75,  "e4 e5 Nf3 d6 d4 exd4 Nxd4 Nf6 Nc3 Be7 Bf4 O-O Qd2"),

    # --- 1. e4 vs French / Caro-Kann / Pirc / Modern / Scandi / Alekhine ---
    ("W", 95,  "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Qg4 Qc7 Qxg7 Rg8 Qxh7 cxd4"),
    ("W", 90,  "e4 e6 d4 d5 Nc3 Nf6 e5 Nfd7 f4 c5 Nf3 Nc6 Be3 Qb6 Na4 Qa5+ c3"),
    ("W", 85,  "e4 e6 d4 d5 Nc3 dxe4 Nxe4 Nd7 Nf3 Ngf6 Nxf6+ Nxf6 Bd3 c5 dxc5"),
    ("W", 95,  "e4 c6 d4 d5 e5 Bf5 h4 h5 Bd3 Bxd3 Qxd3 e6 Bg5 Qb6 Nd2"),
    ("W", 90,  "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3"),
    ("W", 80,  "e4 d6 d4 Nf6 Nc3 g6 f4 Bg7 Nf3 O-O Bd3 Na6 O-O c5 d5"),
    ("W", 75,  "e4 g6 d4 Bg7 Nc3 d6 f4 Nf6 Nf3 O-O Bd3 Na6 O-O c5 d5"),
    ("W", 75,  "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6 Nf3 c6 Bc4 Bf5 Bd2 e6 Qe2"),
    ("W", 75,  "e4 Nf6 e5 Nd5 d4 d6 Nf3 g6 Bc4 Nb6 Bb3 Bg7 Ng5 d5 f4"),

    # --- 1. d4 sharp lines ---
    ("W", 105, "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 f3 O-O Be3 e5 d5 Nh5 Qd2 f5 O-O-O"),
    ("W", 100, "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5 f3"),
    ("W", 95,  "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7 Bc4 c5 Ne2 Nc6 Be3 O-O O-O"),
    ("W", 90,  "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5 O-O Nc6 a3 Bxc3 bxc3"),
    ("W", 90,  "d4 Nf6 c4 e6 g3 d5 Bg2 dxc4 Nf3 Nc6 Qa4 Bb4+ Bd2 Nd5 Bxb4 Nxb4 O-O"),
    ("W", 90,  "d4 Nf6 c4 e6 Nf3 d5 Nc3 c6 Bg5 h6 Bxf6 Qxf6 e3 Nd7 Bd3"),
    ("W", 85,  "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6 e4 g6 f4 Bg7 Bb5+ Nfd7 a4"),
    ("W", 85,  "d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5 Bg5 c6 e3 Be7 Bd3 Nbd7 Qc2 O-O Nge2"),
    ("W", 85,  "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5 e3 e6 Bxc4 Bb4 O-O O-O Qe2"),
    ("W", 80,  "d4 d5 c4 dxc4 e4 Nf6 e5 Nd5 Bxc4 Nb6 Bb3 Nc6 Ne2"),
    ("W", 80,  "d4 f5 c4 Nf6 g3 e6 Bg2 Be7 Nf3 O-O O-O d6 Nc3 Qe8"),

    # =========================================================================
    # BLACK REPERTOIRE (only Black-to-move plies are recorded)
    # =========================================================================
    # --- vs 1. e4: Sicilian Najdorf (primary, ~70% weight) ---
    ("B", 120, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7"),
    ("B", 110, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Qb6 Qd2 Qxb2 Rb1 Qa3"),
    ("B", 110, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be2 e5 Nb3 Be7 O-O O-O Be3 Be6"),
    ("B", 95,  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bc4 e6 Bb3 b5 O-O Be7 Qf3 Qc7"),
    ("B", 95,  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 f3 e5 Nb3 Be6 Be3 Be7 Qd2 O-O"),
    ("B", 90,  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 h3 e5 Nde2 h5 Bg5 Be6"),
    ("B", 85,  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 a4 e5 Nf3 Be7 Bc4 O-O O-O Be6"),
    # --- vs 1. e4: Anti-Sicilians ---
    ("B", 100, "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 cxd4 d6 Bc4 Nb6 Bb5 dxe5 Nxe5 Bd7"),
    ("B", 95,  "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6 f4 e6 Nf3 Nge7 O-O O-O"),
    ("B", 95,  "e4 c5 Nc3 Nc6 f4 g6 Nf3 Bg7 Bb5 Nd4 O-O Nxb5 Nxb5 d5"),
    ("B", 90,  "e4 c5 f4 d5 exd5 Nf6 Bb5+ Bd7 Bxd7+ Qxd7 c4 e6 Qe2 Bd6"),
    ("B", 90,  "e4 c5 Nf3 d6 Bb5+ Bd7 Bxd7+ Qxd7 O-O Nc6 c3 Nf6 Re1 e6 d4 cxd4 cxd4 d5"),
    ("B", 90,  "e4 c5 d4 cxd4 c3 Nf6 e5 Nd5 Nf3 Nc6 cxd4 d6 Bc4 Nb6 Bb5"),
    ("B", 85,  "e4 c5 Bc4 e6 Nc3 a6 a4 Nc6 Nf3 Nf6 O-O d5 exd5 exd5"),

    # --- vs 1. e4: Fighting 1...e5 (Italian, Scotch, Vienna, Ruy Lopez — ~30% weight) ---
    ("B", 70,  "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Bc5 c3 d6 O-O a6 a4 Ba7 Re1 O-O h3 h6"),
    ("B", 70,  "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Na5 Bb5+ c6 dxc6 bxc6 Be2 h6"),
    ("B", 65,  "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2 Nd5 c4 Ba6"),
    ("B", 65,  "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4 Nf3 Be7 d4 O-O Bd3 f5"),
    ("B", 65,  "e4 e5 Nc3 Nf6 Bc4 Nxe4 Qh5 Nd6 Bb3 Be7 Nf3 Nc6 Nxe5 O-O O-O Nxe5 Qxe5 Bf6"),
    ("B", 70,  "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Nxe4 d4 b5 Bb3 d5 dxe5 Be6"),

    # --- vs 1. d4: Grunfeld / Nimzo / Semi-Slav / sharp KID (all >= -45 cp @ SF19 d22) ---
    ("B", 120, "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7 Nf3 c5 Rb1 O-O Be2 cxd4 cxd4 Qa5+"),
    ("B", 115, "d4 Nf6 c4 g6 Nc3 d5 Nf3 Bg7 Qb3 dxc4 Qxc4 O-O e4 Na6 Be2 c5"),
    ("B", 110, "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 f3 O-O Be3 c5 Nge2 Nc6 d5 Ne5"),
    ("B", 110, "d4 Nf6 c4 g6 Nf3 Bg7 g3 O-O Bg2 d6 O-O Nc6 Nc3 a6 h3 Rb8"),
    ("B", 105, "d4 Nf6 c4 g6 g3 Bg7 Bg2 O-O Nf3 d6 O-O Nc6 Nc3 a6"),
    ("B", 110, "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5 O-O Nc6 a3 Bxc3 bxc3 dxc4 Bxc4 Qc7"),
    ("B", 105, "d4 Nf6 c4 e6 Nf3 d5 Nc3 c6 Bg5 h6 Bxf6 Qxf6 e3 Nd7 Bd3 dxc4 Bxc4 g6"),
    ("B", 105, "d4 Nf6 Nf3 g6 g3 Bg7 Bg2 O-O O-O d6 c4 Nc6 Nc3 a6"),
    ("B", 105, "d4 Nf6 Bf4 g6 e3 Bg7 Nf3 O-O Be2 d6 h3 c5 c3 Qb6 Qb3"),
    ("B", 100, "d4 Nf6 Nf3 g6 Bf4 Bg7 e3 O-O Be2 d6 O-O c5 c3 Qb6"),
    ("B", 100, "d4 Nf6 Nc3 d5 Bf4 a6 e3 c5 Nf3 Nc6 dxc5 e6"),
    ("B", 100, "d4 Nf6 Bg5 Ne4 Bf4 c5 f3 Qa5+ c3 Nf6 d5 Qb6"),
    ("B", 95,  "d4 Nf6 Bg5 Ne4 h4 d5 Nd2 Nxg5 hxg5 c5 e3 Nc6 Ngf3 e6"),
    ("B", 95,  "d4 Nf6 Nf3 g6 Bg5 Bg7 e3 O-O Be2 d6 O-O c5 c3 Qb6"),

    # --- vs 1. c4 / 1. Nf3 ---
    ("B", 110, "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5 Bg2 Nb6 O-O Be7"),
    ("B", 100, "c4 e5 Nc3 Nf6 Nf3 Bb4 Qc2 O-O a3 Bxc3 Qxc3 Re8"),
    ("B", 100, "Nf3 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 Qa4+ Bd7 Qb3 Nb6 d4 Bg7"),
    ("B", 95,  "Nf3 Nf6 g3 g6 Bg2 Bg7 O-O O-O d4 d6 c4 Nc6 Nc3 a6"),
]


def _encode_polyglot_move(board: chess.Board, move: chess.Move) -> int:
    """Encode chess.Move into 16-bit Polyglot move integer."""
    from_sq = move.from_square
    to_sq = move.to_square
    if board.is_castling(move):
        if move.to_square == chess.G1:
            to_sq = chess.H1
        elif move.to_square == chess.C1:
            to_sq = chess.A1
        elif move.to_square == chess.G8:
            to_sq = chess.H8
        elif move.to_square == chess.C8:
            to_sq = chess.A8
    promo_map = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
    promo = promo_map[move.promotion]
    return (promo << 12) | (from_sq << 6) | to_sq


def verify_lines_with_sf(
    lines: List[Tuple[str, int, str]],
    sf_path: str,
    depth: int = 22,
    threads: int = 8,
    min_cp_w: int = 0,
    min_cp_b: int = -45,
) -> List[Tuple[str, int, str]]:
    """Evaluate every line leaf with Stockfish and enforce sound + complex (queens on board)."""
    eng = chess.engine.SimpleEngine.popen_uci(sf_path)
    eng.configure({"Threads": threads, "Hash": 512})
    kept: List[Tuple[str, int, str]] = []
    dropped: List[Tuple[str, int, str, int, str]] = []
    try:
        for idx, (side, w, line) in enumerate(lines, 1):
            b = chess.Board()
            for san in line.split():
                b.push(b.parse_san(san))
            has_queens = bool(b.pieces(chess.QUEEN, chess.WHITE) and b.pieces(chess.QUEEN, chess.BLACK))
            info = eng.analyse(b, chess.engine.Limit(depth=depth))
            pov = chess.WHITE if side == "W" else chess.BLACK
            score = info["score"].pov(pov).score(mate_score=10000)
            limit = min_cp_w if side == "W" else min_cp_b
            ok = (score >= limit) and has_queens
            reason = "OK" if ok else ("NO_Q" if not has_queens else "DROP")
            print(f"[{idx:02d}/{len(lines)}] {side} {score:+4d} cp Q={int(has_queens)} ({reason}) | {line[:64]}")
            if ok:
                kept.append((side, w, line))
            else:
                dropped.append((side, w, line, score, reason))
    finally:
        eng.quit()
    print(f"Stockfish d{depth} verification: kept {len(kept)}/{len(lines)}, dropped {len(dropped)}")
    for side, w, line, sc, rsn in dropped:
        print(f"  DROPPED [{side} {sc:+d} cp {rsn}]: {line}")
    return kept


def build_book(out_path: str, lines: Optional[List[Tuple[str, int, str]]] = None) -> int:
    use_lines = SHARP_LINES if lines is None else lines
    weights: Dict[Tuple[int, int], int] = defaultdict(int)
    for side, w, line in use_lines:
        want_turn = chess.WHITE if side == "W" else chess.BLACK
        b = chess.Board()
        for san in line.split():
            mv = b.parse_san(san)
            if b.turn == want_turn:
                key = chess.polyglot.zobrist_hash(b)
                pm = _encode_polyglot_move(b, mv)
                weights[(key, pm)] = min(65535, weights[(key, pm)] + w)
            b.push(mv)

    entries = sorted(weights.items(), key=lambda kv: (kv[0][0], -kv[1], kv[0][1]))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        for (key, pm), w in entries:
            f.write(struct.pack(">QHHI", key, pm, w, 0))
    return len(entries)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "openings", "sharp_v5.bin"))
    ap.add_argument("--verify-sf", default="", help="Path to Stockfish binary to verify leaf evals")
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    lines = SHARP_LINES
    if args.verify_sf:
        lines = verify_lines_with_sf(lines, args.verify_sf, depth=args.depth, threads=args.threads)

    n = build_book(args.out, lines)
    with chess.polyglot.open_reader(args.out) as reader:
        start_moves = [(e.move.uci(), e.weight) for e in reader.find_all(chess.Board())]
        b_e4 = chess.Board(); b_e4.push_san("e4")
        e4_moves = [(e.move.uci(), e.weight) for e in reader.find_all(b_e4)]
        b_d4 = chess.Board(); b_d4.push_san("d4")
        d4_moves = [(e.move.uci(), e.weight) for e in reader.find_all(b_d4)]
    print(f"Built {args.out}: {n} entries")
    print(f"  White startpos : {start_moves}")
    print(f"  Black vs 1.e4  : {e4_moves}")
    print(f"  Black vs 1.d4  : {d4_moves}")


if __name__ == "__main__":
    main()
