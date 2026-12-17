"""Đấu hai checkpoint v5 (A vs B), cùng search Rust, cùng số nodes mỗi nước, khai cuộc sách v4.1, mỗi khai cuộc 2 ván đổi màu.
Mọi ván chạy song song (batch GPU lớn). In +thắng =hòa -thua, Elo ± 95% (theo cặp ván).

  python scripts/duel_v5.py --a ckpt_A_infer.pt --b ckpt_B_infer.pt [--nodes 400] [--games 100] [--syzygy DIR]
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import chess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from search_v5 import PUCTv5  # noqa: E402
from tune_v5 import elo, pair_ci  # noqa: E402

BOOK = os.path.join(os.path.dirname(HERE), "chess_world_model_v4.1_final", "openings", "balanced_1000.epd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--nodes", type=int, default=400)
    ap.add_argument("--games", type=int, default=100, help="chẵn")
    ap.add_argument("--vl-batch", type=int, default=8)
    ap.add_argument("--syzygy", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out", default="duel.json")
    a = ap.parse_args()
    assert a.games % 2 == 0

    with open(BOOK, encoding="utf-8") as f:
        openings = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    eng = {}
    for k, ck in (("A", a.a), ("B", a.b)):
        t = time.time()
        e = PUCTv5(ck, vl_batch=a.vl_batch, syzygy_path=a.syzygy, compile_model=a.compile)
        e.warmup(max_batch=a.games // 2 * a.vl_batch)
        eng[k] = e
        print(f"{k}: {ck} (làm nóng {time.time() - t:.0f}s)", flush=True)

    n = a.games
    boards = [chess.Board(openings[g // 2 % len(openings)]) for g in range(n)]
    a_white = [g % 2 == 0 for g in range(n)]
    res = [None] * n          # điểm của A
    t0, last = time.time(), time.time()
    while any(r is None for r in res):
        for k, is_a in (("A", True), ("B", False)):
            idx = [g for g in range(n) if res[g] is None and (boards[g].turn == chess.WHITE) == (a_white[g] == is_a)]
            if not idx:
                continue
            for g, r in zip(idx, eng[k].search_many([boards[g] for g in idx], nodes=a.nodes)):
                b = boards[g]
                b.push(r.move)
                o = b.outcome(claim_draw=False)
                if o is None and (b.is_repetition(3) or b.halfmove_clock >= 100 or b.ply() >= 400):
                    res[g] = 0.5
                elif o is not None:
                    res[g] = 0.5 if o.winner is None else float((o.winner == chess.WHITE) == a_white[g])
        if time.time() - last > 60:
            done = [r for r in res if r is not None]
            print(f"  {len(done)}/{n} ván xong | A {sum(done):.1f}/{len(done)} | {(time.time() - t0) / 60:.1f} phút", flush=True)
            last = time.time()

    w = sum(r == 1.0 for r in res); l = sum(r == 0.0 for r in res); d = n - w - l
    s = (w + 0.5 * d) / n
    ci = pair_ci([(res[2 * k] + res[2 * k + 1]) / 2 for k in range(n // 2)])
    e = elo(s)
    verdict = "A MẠNH HƠN" if e > ci else "B MẠNH HƠN" if e < -ci else "chưa phân biệt được"
    line = f"A vs B ({a.nodes} nodes): +{w} ={d} -{l} => {e:+.0f} ±{ci:.0f} Elo => {verdict} ({(time.time() - t0) / 60:.1f} phút)"
    print("\n" + line, flush=True)
    json.dump({"a": a.a, "b": a.b, "nodes": a.nodes, "w": w, "d": d, "l": l, "elo": e, "ci": ci, "line": line},
              open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
