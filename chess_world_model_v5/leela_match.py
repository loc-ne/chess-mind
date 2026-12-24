"""v5 đấu lc0 CHÍNH CHỦ (phần mềm + mạng của Leela, có lịch sử ván), mỗi khai cuộc 2 ván đổi màu, rồi xem các ván thua hỏng ở giai đoạn nào.

  python leela_match.py --ckpt ckpt_infer.pt --lc0 .../lc0 --net t1-256x10...pb.gz --games 200              # 0-search: mỗi nước hỏi mạng một lần
  python leela_match.py ... --nodes 400 --games 100                                                         # cùng số nodes, v5 dùng combo của bot
Công bằng: không bên nào có tablebase; cả hai bên dựng cây mới ở mỗi nước (không giữ cây cũ); lc0 gom 8 lá mỗi lượt như v5.
"""
from __future__ import annotations
import argparse
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.pgn
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "chess_world_model_v4.1_final"))
from search_v5 import PUCTv5  # noqa: E402
from tune_v5 import elo, pair_ci  # noqa: E402

GIAI_DOAN = ("khai cuộc (>= 25 quân)", "trung cuộc (15-24 quân)", "tàn cuộc (< 15 quân)")


class Lc0:
    """Một tiến trình lc0. move() trả (nước đi, điểm kỳ vọng 0..1 của bên đi theo lc0)."""
    def __init__(self, exe: str, net: str, backend: str = ""):
        cmd = [exe, f"--weights={net}", "--threads=1", "--minibatch-size=8", "--max-prefetch=0", "--show-wdl=true", "--nncache=20000"]
        self.p = subprocess.Popen(cmd + ([f"--backend={backend}"] if backend else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.say("uci")
        self.until("uciok")
        self.sync()

    def say(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, key: str):
        seen = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("lc0 tắt giữa chừng. Dòng cuối: " + " | ".join(seen[-3:]))
            seen.append(line.strip())
            if line.startswith(key):
                return seen

    def sync(self):
        self.say("isready")
        self.until("readyok")

    def move(self, board: chess.Board, nodes: int):
        self.say("ucinewgame")                                   # cây mới, như bên v5
        self.say(f"position fen {board.root().fen()} moves " + " ".join(m.uci() for m in board.move_stack))
        self.say(f"go nodes {nodes}")
        seen = self.until("bestmove")
        w = next((x.split(" wdl ")[1].split()[:3] for x in reversed(seen) if " wdl " in x), None)
        m = chess.Move.from_uci(seen[-1].split()[1])
        if m not in board.legal_moves:
            raise RuntimeError(f"lc0 đi nước sai luật {m} ở {board.fen()}")
        return m, (None if w is None else (int(w[0]) + 0.5 * int(w[1])) / 1000)

    def close(self):
        self.p.kill()


def v5_moves(e: PUCTv5, boards, nodes: int):
    if nodes <= 1:
        out = []
        for i in range(0, len(boards), 64):
            for moves, p, _, v, _ in e.evaluate(boards[i:i + 64]):
                out.append((moves[int(p.argmax())], v))
        return out
    if e.pool is not None:
        e.pool.start([], nodes)                                  # bỏ cây của nước trước
    return [(r.move, r.root_q) for r in e.search_many(boards, nodes=nodes)]


def giai_doan(b: chess.Board) -> int:
    n = chess.popcount(b.occupied)
    return 0 if n >= 25 else 1 if n >= 15 else 2


def cho_hong(evs, nguong: float = 0.4):
    """evs = [(ply, giai đoạn, điểm của v5 theo lc0)]. Thời điểm đầu tiên sau lần cuối lc0 còn chấm v5 >= ngưỡng. None = kém từ đầu / không có điểm."""
    last = max((i for i, x in enumerate(evs) if x[2] >= nguong), default=None)
    return None if last is None or last + 1 >= len(evs) else evs[last + 1]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lc0", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--backend", default="")
    ap.add_argument("--nodes", type=int, default=1, help="1 = 0-search")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--procs", type=int, default=4, help="số tiến trình lc0")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--max-ply", type=int, default=400)
    ap.add_argument("--out", default="leela_match")
    a = ap.parse_args()
    from chess_wm.openings import load_openings
    book = load_openings("book")
    n = min(a.games - a.games % 2, 2 * len(book))
    e = PUCTv5(a.ckpt, vl_batch=8, c_puct=0.5, light=3.5, forget=8.0, reflex=5.0, anchor=3.0, root_c=0.6, compile_model=a.compile and a.nodes > 1)
    if a.compile and a.nodes > 1:
        e.warmup(max_batch=n // 2 * 8)
    pool = queue.Queue()
    eng = [Lc0(a.lc0, a.net, a.backend) for _ in range(a.procs)]
    for x in eng:
        pool.put(x)

    def ask(b):
        x = pool.get()
        try:
            return x.move(b, a.nodes)
        finally:
            pool.put(x)

    boards = [chess.Board(book[g // 2]) for g in range(n)]
    white = [g % 2 == 0 for g in range(n)]                       # v5 cầm Trắng
    res, evs, tu = [None] * n, [[] for _ in range(n)], [{} for _ in range(n)]
    print(f"v5 {e.model.count_parameters(inference_only=True) / 1e6:.1f}M tham số vs lc0 {os.path.basename(a.net)} | "
          f"{'0-search' if a.nodes <= 1 else f'{a.nodes} nodes'} | {n} ván", flush=True)
    t0 = last = time.time()
    with ThreadPoolExecutor(a.procs) as ex:
        while any(r is None for r in res):
            for mine in (True, False):
                idx = [g for g in range(n) if res[g] is None and ((boards[g].turn == chess.WHITE) == white[g]) == mine]
                bs = [boards[g] for g in idx]
                for g, (m, v) in zip(idx, v5_moves(e, bs, a.nodes) if mine and bs else ex.map(ask, bs)):
                    b = boards[g]
                    if mine:
                        tu[g][b.ply()] = v
                    elif v is not None:
                        evs[g].append((b.ply(), giai_doan(b), 1.0 - v))
                    b.push(m)
                    o = b.outcome(claim_draw=False)
                    if o is not None:
                        res[g] = 0.5 if o.winner is None else float((o.winner == chess.WHITE) == white[g])
                    elif b.is_repetition(3) or b.halfmove_clock >= 100 or len(b.move_stack) >= a.max_ply:
                        res[g] = 0.5
            if time.time() - last > 30:
                last = time.time()
                print(f"  {sum(r is not None for r in res)}/{n} ván xong | +{res.count(1.0)} ={res.count(0.5)} -{res.count(0.0)} | {(last - t0) / 60:.1f} phút", flush=True)
    for x in eng:
        x.close()

    with open(a.out + ".pgn", "w", encoding="utf-8") as f:
        for g, b in enumerate(boards):
            pg = chess.pgn.Game.from_board(b)
            pg.headers.update(Event=f"v5 vs lc0, {a.nodes} nodes", White="v5" if white[g] else "lc0", Black="lc0" if white[g] else "v5",
                              Round=str(g // 2 + 1), Result="1/2-1/2" if res[g] == 0.5 else "1-0" if (res[g] == 1.0) == white[g] else "0-1")
            print(pg, end="\n\n", file=f)
    w, d, l = (res.count(x) for x in (1.0, 0.5, 0.0))
    pairs = [(res[2 * k] + res[2 * k + 1]) / 2 for k in range(n // 2)]
    s, ci = elo(sum(res) / n), pair_ci(pairs)
    verdict = "quá ít ván để kết luận" if n < 40 else "V5 MẠNH HƠN" if s > ci else "LEELA MẠNH HƠN" if s < -ci else "chưa phân biệt được"
    lines = [f"v5 vs lc0 ({'0-search' if a.nodes <= 1 else f'{a.nodes} nodes'}, {n} ván): +{w} ={d} -{l} => {s:+.0f} ±{ci:.0f} Elo => {verdict} ({(time.time() - t0) / 60:.1f} phút)"]
    dem, lac, khong = [0, 0, 0], [], 0
    for g in range(n):
        if res[g] == 0.0:
            h = cho_hong(evs[g])
            if h is None:
                khong += 1
                continue
            dem[h[1]] += 1
            gan = [tu[g][p] for p in (h[0] - 1, h[0] + 1) if p in tu[g]]
            if gan:
                lac.append(gan[0] - h[2])
    if l:
        lines.append(f"{l} ván thua, v5 bắt đầu hỏng (lc0 chấm v5 tụt hẳn dưới 0.40) ở: "
                     + ", ".join(f"{t}: {k}" for t, k in zip(GIAI_DOAN, dem)) + (f", kém ngay từ đầu: {khong}" if khong else ""))
    if lac:
        lines.append(f"Lúc đó v5 tự chấm cao hơn lc0 trung bình {sum(lac) / len(lac):+.2f} (dương nhiều = không biết mình đang kém)")
    print("\n" + "\n".join(lines), flush=True)
    with open(a.out + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"w": w, "d": d, "l": l, "elo": s, "ci": ci, "nodes": a.nodes, "hong": dem, "kem_tu_dau": khong}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
