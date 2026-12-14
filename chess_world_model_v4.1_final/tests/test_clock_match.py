"""scripts/clock_match.py: điểm và đồng hồ của từng bên đúng khi chiếu hết, hết giờ, hòa; PGN đọc lại được."""
import io
import os
import sys
import time

import chess
import chess.pgn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.clock_match import play_game, to_pgn  # noqa: E402


def script(moves, wait=0.0):
    it = iter(moves)

    def go(board, sec):
        time.sleep(wait)
        return chess.Move.from_uci(next(it)), 10
    return go


def main():
    white, black = ["f2f3", "g2g4"], ["e7e5", "d8h4"]
    for a_white in (True, False):                       # Đen chiếu hết
        e = (script(white), script(black)) if a_white else (script(black), script(white))
        r = play_game(e, chess.STARTING_FEN, a_white, 60, 1)
        assert r["score"] == (0.0 if a_white else 1.0) and r["why"] == "CHECKMATE" and r["nodes"] == [20, 20]
        assert all(60 < c <= 62 for c in r["clk"]) and len(r["clk"]) == 4
        g = chess.pgn.read_game(io.StringIO(str(to_pgn({"g": 0, **r}, "60+1"))))
        assert g.headers["Result"] == "0-1" and g.end().board().is_checkmate() and abs(g.next().clock() - r["clk"][0]) < 0.01
    slow, fast = script(white, 0.3), script(black)
    for a_white, e, why in ((True, (slow, fast), "TIME_G3+module"), (False, (script(black), script(white, 0.3)), "TIME_Leela")):
        r = play_game(e, chess.STARTING_FEN, a_white, 0.2, 1)
        assert r["why"] == why and r["score"] == (0.0 if a_white else 1.0) and not r["moves"]
    r = play_game((script(white, 0.3), fast), "4k2r/8/8/8/8/8/8/4K3 b - - 0 1", False, 0.2, 1)    # A (Đen) hết giờ, Trắng chỉ còn Vua
    assert r["score"] == 0.5
    r = play_game((fast, fast), "4k3/8/8/8/8/8/8/4K3 w - - 0 1", True, 60, 1)
    assert r["score"] == 0.5 and r["why"] == "INSUFFICIENT_MATERIAL"
    print("OK")


main()
