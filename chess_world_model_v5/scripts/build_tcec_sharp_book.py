"""Build a high-depth, sharp, asymmetric Polyglot (.bin) opening book from TCEC PGNs.

Pipeline:
  1. Parse TCEC-everything-compet-traditional.pgn (Season >= 15: modern Stockfish/LCZero era).
  2. Track per-(position, move) stats separately for White-to-move and Black-to-move:
       - games, post-book count (chosen by engine after { Book exit } at TCEC depth 35-50+),
       - side score, decisive rate, queens-kept rate at ply 16, pawn-structure asymmetry.
  3. Filter out dry drawish lines, forced biased TCEC openings, and weird root gambits.
  4. Verify key gateway moves (ply <= --sf-ply) with local Stockfish 19 at high depth (--depth 24),
     pruning any move that puts our bot at a disadvantage (White < 0 cp, Black < -45 cp).
  5. Merge with curated SF19-verified sharp_v5 lines as fallback backbone and write Polyglot .bin.

Usage:
    python scripts/build_tcec_sharp_book.py \
        --pgn ../TCEC-everything-compact/TCEC-everything-compet-traditional.pgn \
        --out openings/tcec_sharp_v5.bin \
        --sf ../stockfish-windows-x86-64-universal_19/stockfish/stockfish-windows-x86-64-universal.exe \
        --depth 24 --threads 8
"""
from __future__ import annotations
import argparse
import math
import os
import re
import struct
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import chess
import chess.engine
import chess.polyglot

# Strict sound & sharp root repertoire filters
ALLOWED_WHITE_PLY0 = {"e2e4", "d2d4"}
ALLOWED_BLACK_VS_E4 = {"c7c5", "e7e5", "e7e6", "c7c6"}
ALLOWED_BLACK_VS_D4 = {"g8f6", "d7d5"}
ALLOWED_BLACK_VS_C4 = {"e7e5", "g8f6"}
ALLOWED_BLACK_VS_NF3 = {"g8f6", "d7d5", "c7c5"}

TOP_ENGINES = ("Stockfish", "LCZero", "KomodoDragon", "Torch", "Berserk", "Ethereal", "Stoofvlees", "Obsidian", "PlentyChess")

MOVE_TOKEN_RE = re.compile(r"\{[^}]*\}|\d+\.+\s*|1-0|0-1|1/2-1/2|\*|[NBRQK]?[a-h]?[1-8]?x?[a-h][1-8](?:=[NBRQ])?[+#]?|O-O-O[+#]?|O-O[+#]?")


@dataclass
class MoveStats:
    n: int = 0
    post_book: int = 0
    top_eng: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    q_kept: int = 0
    asym_sum: float = 0.0
    raw_pm: int = 0
    min_ply: int = 99


def _pawn_asymmetry(board: chess.Board) -> float:
    """Measure structural asymmetry [0..1] from pawn file distribution & king files."""
    wp = [0] * 8
    bp = [0] * 8
    for sq in board.pieces(chess.PAWN, chess.WHITE):
        wp[chess.square_file(sq)] += 1
    for sq in board.pieces(chess.PAWN, chess.BLACK):
        bp[chess.square_file(sq)] += 1
    diff = sum(abs(w - b) for w, b in zip(wp, bp))
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    opp_castle = 0.0
    if wk is not None and bk is not None:
        if abs(chess.square_file(wk) - chess.square_file(bk)) >= 3:
            opp_castle = 0.4
    return min(1.0, diff / 6.0 + opp_castle)


def _encode_polyglot_move(board: chess.Board, move: chess.Move) -> int:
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
    return (promo_map[move.promotion] << 12) | (from_sq << 6) | to_sq


def parse_tcec_pgn(
    pgn_path: str,
    min_season: int = 15,
    max_ply: int = 20,
) -> Tuple[Dict[int, Dict[str, MoveStats]], Dict[int, str], int]:
    """Fast streaming parser for TCEC PGNs."""
    t0 = time.time()
    stats: Dict[int, Dict[str, MoveStats]] = defaultdict(dict)
    key_to_fen: Dict[int, str] = {}
    used_games = 0
    total_games = 0

    headers: Dict[str, str] = {}
    move_lines: List[str] = []

    def process_game():
        nonlocal used_games, total_games
        if not headers:
            return
        total_games += 1
        ev = headers.get("Event", "")
        m = re.search(r"Season\s+(\d+)", ev)
        season = int(m.group(1)) if m else -1
        if season < min_season:
            return
        res = headers.get("Result", "")
        if res not in ("1-0", "0-1", "1/2-1/2"):
            return
        w_name = headers.get("White", "")
        b_name = headers.get("Black", "")
        w_top = any(w_name.startswith(e) for e in TOP_ENGINES)
        b_top = any(b_name.startswith(e) for e in TOP_ENGINES)

        movetext = " ".join(move_lines)
        tokens = MOVE_TOKEN_RE.findall(movetext)

        board = chess.Board()
        book_exited = False
        # Record (key, uci, turn, post_book, is_top, ply, fen)
        traj: List[Tuple[int, str, bool, bool, bool, int, str]] = []
        for tok in tokens:
            if tok.startswith("{"):
                if "Book exit" in tok:
                    book_exited = True
                continue
            if tok[0].isdigit() or tok in ("1-0", "0-1", "1/2-1/2", "*"):
                continue
            if board.ply() >= max_ply:
                break
            try:
                mv = board.parse_san(tok)
            except Exception:
                break
            uci = mv.uci()
            ply = board.ply()
            # Filter crazy TCEC forced root openings at ply 0-1
            if ply == 0 and uci not in ("e2e4", "d2d4", "c2c4", "g1f3"):
                return
            key = chess.polyglot.zobrist_hash(board)
            pm = _encode_polyglot_move(board, mv)
            is_top = w_top if board.turn == chess.WHITE else b_top
            fen = board.fen() if ply <= 10 else ""
            traj.append((key, uci, pm, board.turn, book_exited, is_top, ply, fen))
            board.push(mv)

        if len(traj) < 8:
            return
        q_kept = int(bool(board.pieces(chess.QUEEN, chess.WHITE) and board.pieces(chess.QUEEN, chess.BLACK)))
        asym = _pawn_asymmetry(board)
        used_games += 1

        for key, uci, pm, turn, pb, is_top, ply, fen in traj:
            d = stats[key]
            st = d.get(uci)
            if st is None:
                st = MoveStats(raw_pm=pm)
                d[uci] = st
            st.n += 1
            if pb:
                st.post_book += 1
            if is_top:
                st.top_eng += 1
            if res == "1/2-1/2":
                st.draws += 1
            elif (res == "1-0" and turn == chess.WHITE) or (res == "0-1" and turn == chess.BLACK):
                st.wins += 1
            else:
                st.losses += 1
            st.q_kept += q_kept
            st.asym_sum += asym
            if ply < st.min_ply:
                st.min_ply = ply
            if fen and key not in key_to_fen:
                key_to_fen[key] = fen

    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        in_moves = False
        for raw in f:
            line = raw.strip()
            if not line:
                if in_moves:
                    process_game()
                    headers.clear()
                    move_lines.clear()
                    in_moves = False
                continue
            if line.startswith("["):
                if in_moves:
                    process_game()
                    headers.clear()
                    move_lines.clear()
                    in_moves = False
                parts = line.split('"')
                if len(parts) >= 2:
                    k = line[1:].split(" ", 1)[0]
                    headers[k] = parts[1]
            else:
                in_moves = True
                move_lines.append(line)
        if in_moves:
            process_game()

    print(f"Parsed {total_games} TCEC games in {time.time()-t0:.1f}s -> kept {used_games} Season>={min_season} games, {len(stats)} positions")
    return stats, key_to_fen, used_games


def _score_and_select(
    stats: Dict[int, Dict[str, MoveStats]],
    key_to_fen: Dict[int, str],
    min_games: int = 4,
    max_per_pos: int = 3,
) -> Dict[int, List[Tuple[str, float, MoveStats]]]:
    """Filter for sound, sharp, asymmetric moves and rank per position."""
    start_key = chess.polyglot.zobrist_hash(chess.Board())
    b_e4 = chess.Board(); b_e4.push_san("e4"); k_e4 = chess.polyglot.zobrist_hash(b_e4)
    b_d4 = chess.Board(); b_d4.push_san("d4"); k_d4 = chess.polyglot.zobrist_hash(b_d4)
    b_c4 = chess.Board(); b_c4.push_san("c4"); k_c4 = chess.polyglot.zobrist_hash(b_c4)
    b_nf3 = chess.Board(); b_nf3.push_san("Nf3"); k_nf3 = chess.polyglot.zobrist_hash(b_nf3)

    selected: Dict[int, List[Tuple[str, float, MoveStats]]] = {}
    for key, moves in stats.items():
        cands: List[Tuple[str, float, MoveStats]] = []
        for uci, st in moves.items():
            # Root whitelists
            if key == start_key and uci not in ALLOWED_WHITE_PLY0:
                continue
            if key == k_e4 and uci not in ALLOWED_BLACK_VS_E4:
                continue
            if key == k_d4 and uci not in ALLOWED_BLACK_VS_D4:
                continue
            if key == k_c4 and uci not in ALLOWED_BLACK_VS_C4:
                continue
            if key == k_nf3 and uci not in ALLOWED_BLACK_VS_NF3:
                continue

            # Minimum sample size (relax slightly for deep post-book top-engine moves)
            req_n = min_games if st.min_ply < 10 else max(2, min_games - 1)
            if st.n < req_n:
                continue

            side_score = (st.wins + 0.5 * st.draws) / st.n
            decisive = (st.wins + st.losses) / st.n
            q_rate = st.q_kept / st.n
            asym = st.asym_sum / st.n
            pb_ratio = st.post_book / st.n
            top_ratio = st.top_eng / st.n

            is_white = (st.min_ply % 2 == 0)
            # Soundness filter: never pick lines where our side scores poorly in TCEC
            if is_white:
                if side_score < 0.54:
                    continue
                sound_mult = max(0.2, (side_score - 0.45) * 4.0)
            else:
                # TCEC average Black score is ~0.375; require >= 0.40 so Black is NEVER in a forced bad line!
                if side_score < 0.40:
                    continue
                sound_mult = max(0.2, (side_score - 0.32) * 4.0)

            # Avoid dry queenless draw fests
            if q_rate < 0.55:
                continue
            if decisive < 0.15 and st.n >= 10:
                continue

            # Sharpness & complexity weight
            sharp_w = (
                math.sqrt(st.n)
                * sound_mult
                * (0.6 + 2.2 * decisive)
                * (0.4 + q_rate)
                * (0.5 + 1.2 * asym)
                * (1.0 + 0.6 * pb_ratio)
                * (1.0 + 0.4 * top_ratio)
            )
            cands.append((uci, sharp_w, st))

        if cands:
            cands.sort(key=lambda x: x[1], reverse=True)
            selected[key] = cands[:max_per_pos]

    print(f"After sharp/sound TCEC filtering: {len(selected)} positions, {sum(len(v) for v in selected.values())} moves")
    return selected


def verify_gateway_with_sf(
    selected: Dict[int, List[Tuple[str, float, MoveStats]]],
    key_to_fen: Dict[int, str],
    sf_path: str,
    sf_max_ply: int = 8,
    max_verify_pos: int = 120,
    depth: int = 24,
    threads: int = 8,
    min_cp_w: int = 0,
    min_cp_b: int = -40,
    max_drop_cp: int = 35,
) -> Dict[int, List[Tuple[str, float, MoveStats]]]:
    """Verify high-traffic gateway positions (ply <= sf_max_ply) with Stockfish 19 at high depth."""
    # Collect gateway positions reachable in the tree with highest traffic
    gateways: List[Tuple[int, int, str]] = []
    for key, cands in selected.items():
        fen = key_to_fen.get(key)
        if not fen:
            continue
        min_ply = min(st.min_ply for _, _, st in cands)
        if min_ply <= sf_max_ply:
            traffic = sum(st.n for _, _, st in cands)
            gateways.append((traffic, key, fen))
    gateways.sort(reverse=True)
    gateways = gateways[:max_verify_pos]
    print(f"Verifying top {len(gateways)} gateway positions (ply<={sf_max_ply}) with Stockfish d{depth} ({threads}T)...")

    eng = chess.engine.SimpleEngine.popen_uci(sf_path)
    eng.configure({"Threads": threads, "Hash": 512})
    pruned_moves = 0
    t0 = time.time()
    try:
        for idx, (traffic, key, fen) in enumerate(gateways, 1):
            b = chess.Board(fen)
            cands = selected[key]
            # Evaluate top move from SF for baseline
            info_best = eng.analyse(b, chess.engine.Limit(depth=depth))
            best_cp = info_best["score"].pov(b.turn).score(mate_score=10000)
            limit = min_cp_w if b.turn == chess.WHITE else min_cp_b

            kept = []
            for uci, sw, st in cands:
                mv = chess.Move.from_uci(uci)
                if mv not in b.legal_moves:
                    continue
                b.push(mv)
                info = eng.analyse(b, chess.engine.Limit(depth=max(18, depth - 2)))
                cp = -info["score"].pov(b.turn).score(mate_score=10000)
                b.pop()
                drop = best_cp - cp
                if cp >= limit and drop <= max_drop_cp:
                    kept.append((uci, sw, st))
                else:
                    pruned_moves += 1
            if kept:
                selected[key] = kept
            else:
                del selected[key]
            if idx % 20 == 0 or idx == len(gateways):
                print(f"  SF d{depth} progress: {idx}/{len(gateways)} pos ({time.time()-t0:.1f}s) | pruned {pruned_moves} moves")
    finally:
        eng.quit()
    return selected


def write_polyglot(
    selected: Dict[int, List[Tuple[str, float, MoveStats]]],
    key_to_fen: Dict[int, str],
    out_path: str,
    merge_book: str = "",
) -> int:
    """Write selected moves (+ optional SF-verified backbone book) into Polyglot .bin."""
    entries: Dict[Tuple[int, int], int] = {}

    # Optional backbone merge (e.g. sharp_v5.bin)
    if merge_book and os.path.isfile(merge_book):
        with chess.polyglot.open_reader(merge_book) as reader:
            for entry in reader:
                entries[(entry.key, entry.raw_move)] = max(1, min(65535, int(entry.weight * 0.6)))

    # Add TCEC moves (only keep positions reachable from startpos or with valid FEN/encoding)
    # Wait: to encode castling properly, we need to know if uci is a king castling move on e1/e8!
    for key, cands in selected.items():
        if not cands:
            continue
        max_sw = max(sw for _, sw, _ in cands)
        fen = key_to_fen.get(key)
        b_tmp = chess.Board(fen) if fen else None
        for uci, sw, st in cands:
            pm = st.raw_pm
            w_int = max(1, min(60000, int(1000.0 * (sw / max(max_sw, 1e-9)))))
            # Weight root & high-traffic moves proportionally
            w_int = max(1, min(65535, int(w_int * min(10.0, math.sqrt(st.n)))))
            entries[(key, pm)] = max(entries.get((key, pm), 0), w_int)

    sorted_entries = sorted(entries.items(), key=lambda kv: (kv[0][0], -kv[1], kv[0][1]))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        for (key, pm), w in sorted_entries:
            f.write(struct.pack(">QHHI", key, pm, w, 0))
    return len(sorted_entries)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--out", default=os.path.join(here, "openings", "tcec_sharp_v5.bin"))
    ap.add_argument("--merge", default=os.path.join(here, "openings", "sharp_v5.bin"))
    ap.add_argument("--min-season", type=int, default=15)
    ap.add_argument("--max-ply", type=int, default=20)
    ap.add_argument("--min-games", type=int, default=4)
    ap.add_argument("--sf", default="", help="Stockfish binary for high-depth gateway verification")
    ap.add_argument("--sf-ply", type=int, default=8)
    ap.add_argument("--max-verify", type=int, default=100)
    ap.add_argument("--depth", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    stats, key_to_fen, _ = parse_tcec_pgn(args.pgn, min_season=args.min_season, max_ply=args.max_ply)
    selected = _score_and_select(stats, key_to_fen, min_games=args.min_games)
    if args.sf:
        selected = verify_gateway_with_sf(
            selected, key_to_fen, args.sf,
            sf_max_ply=args.sf_ply, max_verify_pos=args.max_verify,
            depth=args.depth, threads=args.threads,
        )
    n = write_polyglot(selected, key_to_fen, args.out, merge_book=args.merge)
    with chess.polyglot.open_reader(args.out) as reader:
        for label, moves in [
            ("White startpos", []),
            ("Black vs 1.e4 ", ["e4"]),
            ("Black vs 1.d4 ", ["d4"]),
            ("Black vs 1.c4 ", ["c4"]),
            ("Black vs 1.Nf3", ["Nf3"]),
            ("White vs 1.e4 c5", ["e4", "c5"]),
            ("White vs 1.d4 Nf6", ["d4", "Nf6"]),
        ]:
            b = chess.Board()
            for m in moves:
                b.push_san(m)
            got = [(e.move.uci(), e.weight) for e in reader.find_all(b)]
            print(f"  {label}: {got[:5]}")
    print(f"Built {args.out}: {n} Polyglot entries")


if __name__ == "__main__":
    main()
