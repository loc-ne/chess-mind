"""UCI engine, for chess GUIs, cutechess-cli and lichess-bot.

    chessmind-uci runs/base/ckpt_best_infer.pt

`go nodes 1` plays the raw network. `go nodes N`, `go movetime T` and clock times use the search.
"""

from __future__ import annotations

import argparse
import math

import chess

from .search import Player


def _budget(words: list[str], turn: bool) -> tuple[int, float | None]:
    """(node limit, seconds or None) from the arguments of `go`."""
    v = {
        k: int(words[words.index(k) + 1])
        for k in ("nodes", "movetime", "wtime", "btime", "winc", "binc", "movestogo")
        if k in words
    }
    nodes = v.get("nodes", 10**9)
    if "movetime" in v:
        return nodes, v["movetime"] / 1000
    side = "w" if turn == chess.WHITE else "b"
    if side + "time" in v:
        left, inc = v[side + "time"] / 1000, v.get(side + "inc", 0) / 1000
        return nodes, max(0.02, min(left / v.get("movestogo", 30) + 0.8 * inc, 0.4 * left))
    return (nodes, None) if "nodes" in v else (400, None)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--device")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args(argv)
    player, board = None, chess.Board()
    say = lambda s: print(s, flush=True)
    while True:
        try:
            words = input().split()
        except EOFError:
            return
        match words:
            case ["uci"]:
                say("id name ChessMind\nid author the ChessMind authors\nuciok")
            case ["isready"]:
                player = player or Player.from_checkpoint(a.checkpoint, a.device, batch_size=a.batch_size)
                say("readyok")
            case ["position", *rest]:
                moves = rest[rest.index("moves") + 1 :] if "moves" in rest else []
                board = chess.Board() if rest[0] == "startpos" else chess.Board(" ".join(rest[1:7]))
                for m in moves:
                    board.push_uci(m)
            case ["go", *rest]:
                player = player or Player.from_checkpoint(a.checkpoint, a.device, batch_size=a.batch_size)
                if not any(board.legal_moves):
                    say("bestmove 0000")
                    continue
                nodes, seconds = _budget(rest, board.turn)
                r = player.best_move(board) if nodes <= 1 else player.search(board, nodes, seconds)
                x = min(max(r.score, 1e-4), 1 - 1e-4)
                cp = round(-400 * math.log10(1 / x - 1))
                pv = " ".join(m.uci() for m in r.pv)
                say(
                    f"info nodes {r.nodes} time {round(r.seconds * 1000)} score cp {cp} pv {pv}\nbestmove {r.move.uci()}"
                )
            case ["quit"]:
                return


if __name__ == "__main__":
    main()
