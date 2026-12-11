"""
Phân tích vì sao model A (mạnh hơn) không thắng: đi lại từng ván hòa/thua trong PGN của eval_arena.py,
chấm mọi thế cờ bằng Stockfish (trọng tài độc lập), rồi phân loại nguyên nhân và chỉ ra nước hỏng.

  apt-get install -y stockfish
  python scripts/analyze_arena.py arena_games.pgn [--depth 12] [--engine /usr/games/stockfish]

Phân loại mỗi ván không thắng:
  - THẮNG_MÀ_KHÔNG_CHUYỂN_HÓA : A từng có xác suất thắng >= 80% rồi để hòa/thua
  - PAT_KHI_ĐANG_THẮNG        : A đi nước gây pat trong lúc đang thắng
  - BỊ_CHIẾU_VĨNH_VIỄN         : lặp 3 lần do đối thủ chiếu liên tục
  - LẶP_KHI_ĐANG_HƠN           : lặp 3 lần trong lúc A đang hơn (>= 60%)
  - HÒA_THẬT_SỰ                : thế cờ cân bằng suốt (không bao giờ > 60%)
  - THUA_DO_SAI_LẦM            : ván thua, có nước sai làm sụt >= 25%
Mỗi ván in ra các nước làm A sụt xác suất thắng nhiều nhất (FEN, nước đã đi, nước Stockfish chọn).
"""
from __future__ import annotations
import argparse
import math
import shutil
from collections import Counter

import chess
import chess.engine
import chess.pgn

RANDOM_OPENING_PLIES = 4


def win_prob(score: chess.engine.PovScore, color: chess.Color) -> float:
    s = score.pov(color)
    if s.is_mate():
        return 1.0 if s.mate() > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-0.00368208 * s.score()))


def analyze_game(game, engine, limit, a_prefix="A["):
    a_white = game.headers.get("White", "").startswith(a_prefix)
    a_color = chess.WHITE if a_white else chess.BLACK
    board = game.board()
    evals, moves = [], []  # evals[i] = xác suất thắng của A tại thế cờ trước nửa nước i
    for mv in game.mainline_moves():
        info = engine.analyse(board, limit)
        evals.append((win_prob(info["score"], a_color), info.get("pv", [None])[0]))
        moves.append((board.copy(stack=False), mv))
        board.push(mv)
    if board.is_game_over():
        final = 1.0 if board.is_checkmate() and board.turn != a_color else (0.0 if board.is_checkmate() else 0.5)
    else:
        final = win_prob(engine.analyse(board, limit)["score"], a_color)
    evals.append((final, None))

    blunders = []  # nước của A làm xác suất thắng của A sụt
    for i, (b, mv) in enumerate(moves):
        if i < RANDOM_OPENING_PLIES or b.turn != a_color:
            continue
        drop = evals[i][0] - evals[i + 1][0]
        if drop > 0.05:
            blunders.append((drop, i, b, mv, evals[i][1], evals[i][0], evals[i + 1][0]))
    blunders.sort(key=lambda x: -x[0])

    peak = max(e[0] for e in evals[RANDOM_OPENING_PLIES:]) if len(evals) > RANDOM_OPENING_PLIES else 0.5
    result = game.headers.get("Result", "*")
    a_won = (result == "1-0" and a_white) or (result == "0-1" and not a_white)
    a_lost = (result == "0-1" and a_white) or (result == "1-0" and not a_white)
    term = game.headers.get("Termination", "")

    if a_won:
        cat = "A_THẮNG"
    elif board.is_stalemate():
        stalemated_by_a = board.turn != a_color
        cat = "PAT_KHI_ĐANG_THẮNG" if (stalemated_by_a and evals[-2][0] >= 0.6) else "PAT_KHÁC"
    elif board.is_repetition(3) or board.can_claim_threefold_repetition():
        opp_checks = sum(1 for b, mv in moves[-8:] if b.turn != a_color and b.gives_check(mv))
        if opp_checks >= 3:
            cat = "BỊ_CHIẾU_VĨNH_VIỄN"
        elif max(e[0] for e in evals[-12:]) >= 0.6:
            cat = "LẶP_KHI_ĐANG_HƠN"
        elif peak >= 0.8:
            cat = "THẮNG_MÀ_KHÔNG_CHUYỂN_HÓA"
        else:
            cat = "HÒA_THẬT_SỰ"
    elif a_lost:
        cat = "THUA_DO_SAI_LẦM" if blunders and blunders[0][0] >= 0.25 else "THUA_TỪ_TỪ"
    elif peak >= 0.8:
        cat = "THẮNG_MÀ_KHÔNG_CHUYỂN_HÓA"
    elif peak < 0.6:
        cat = "HÒA_THẬT_SỰ"
    else:
        cat = "HÒA_KHÁC"
    return {"cat": cat, "a_white": a_white, "result": result, "term": term, "peak": peak,
            "plies": len(moves), "blunders": blunders[:3], "round": game.headers.get("Round", "?")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--engine", default=shutil.which("stockfish") or "/usr/games/stockfish")
    ap.add_argument("--all", action="store_true", help="Phân tích cả ván A thắng (mặc định chỉ hòa/thua)")
    args = ap.parse_args()

    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    limit = chess.engine.Limit(depth=args.depth)
    cats = Counter()
    n = 0
    with open(args.pgn, encoding="utf-8") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            res = game.headers.get("Result", "*")
            a_white = game.headers.get("White", "").startswith("A[")
            a_won = (res == "1-0" and a_white) or (res == "0-1" and not a_white)
            if a_won and not args.all:
                cats["A_THẮNG"] += 1
                continue
            r = analyze_game(game, engine, limit)
            cats[r["cat"]] += 1
            n += 1
            print(f"\n=== Ván {r['round']} | A cầm {'Trắng' if r['a_white'] else 'Đen'} | {r['result']} "
                  f"{r['term']} | {r['plies']} nửa nước | đỉnh xác suất thắng của A: {r['peak']:.0%} | => {r['cat']}")
            for drop, i, b, mv, best, before, after in r["blunders"]:
                print(f"   nửa nước {i + 1}: A đi {b.san(mv)} ({before:.0%} -> {after:.0%}, sụt {drop:.0%}) | "
                      f"Stockfish chọn {b.san(best) if best else '?'} | FEN {b.fen()}")
    engine.quit()
    print("\n==================== TỔNG KẾT ====================")
    for k, v in cats.most_common():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
