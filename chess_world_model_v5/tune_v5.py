"""
Tinh chỉnh tham số search của v5 bằng tự đấu (A/B), nhanh trên một T4:
  - một model, compile một lần, dùng chung cho mọi bộ tham số (mỗi bộ chỉ có pool Rust riêng);
  - mọi ván chạy song song, mỗi nước số nodes cố định, khai cuộc sách, mỗi khai cuộc 2 ván đổi màu;
  - dò lần lượt từng tham số (q_init, c_puct, fpu, policy_temp): thử giá trị lân cận đấu với bộ tốt nhất hiện tại,
    hơn rõ thì nhận; hết thời gian thì dừng và in bộ tốt nhất.

Chạy:  python tune_v5.py --ckpt ckpt_best_infer.pt [--nodes 300] [--games 96] [--minutes 75] [--syzygy DIR]
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import threading
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "chess_world_model_v4.1_final"))
import chess_v5_rust  # noqa: E402
from search_v5 import PUCTv5  # noqa: E402

BASE = {"q_init": 0.5, "c_puct": 1.75, "fpu": 0.15, "policy_temp": 1.0}
# thứ tự dò: tham số nghi ảnh hưởng nhiều nhất trước
STEPS = [("q_init", [0.75, 0.25]), ("c_puct", [2.3, 1.35]), ("fpu", [0.3, 0.05]), ("policy_temp", [1.25, 0.85]),
         ("q_init", [0.9, 0.1]), ("c_puct", [2.8, 1.1])]


def elo(score: float) -> float:
    s = min(max(score, 1e-4), 1 - 1e-4)
    return -400.0 * math.log10(1.0 / s - 1.0)


def pair_ci(pairs) -> float:
    n = len(pairs)
    if n < 2:
        return float("inf")
    m = sum(pairs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in pairs) / (n - 1) / n)
    return 0.5 * (elo(m + 1.96 * se) - elo(m - 1.96 * se))


class Tuner:
    def __init__(self, a):
        self.a = a
        self.base = PUCTv5(a.ckpt, vl_batch=a.vl_batch, syzygy_path=a.syzygy, compile_model=a.compile, **BASE)
        t = time.time()
        print(f"Làm nóng model (compile, vài phút; batch tới {a.games // 2 * a.vl_batch})", flush=True)
        self.base.warmup(max_batch=a.games // 2 * a.vl_batch)
        print(f"  xong {time.time() - t:.0f}s", flush=True)
        from chess_wm.openings import load_openings
        self.openings = load_openings("book")

    def engine(self, prm: dict) -> PUCTv5:
        e = copy.copy(self.base)  # dùng chung model (đã compile); pool Rust + cache riêng
        e.c_puct, e.temp, e.q_init, e.fpu = prm["c_puct"], prm["policy_temp"], prm["q_init"], prm["fpu"]
        e.cache, e.stop = {}, threading.Event()
        e.pool = chess_v5_rust.PuctPoolV5(prm["c_puct"], prm["fpu"], prm["q_init"], self.a.vl_batch, 400_000, self.a.syzygy)
        return e

    def match(self, pa: dict, pb: dict, off: int):
        """A vs B, self.a.games ván. Trả (điểm A 0..1, ±Elo 95% theo cặp, w, d, l)."""
        A, B = self.engine(pa), self.engine(pb)
        n = self.a.games
        boards = [chess.Board(self.openings[(off + g // 2) % len(self.openings)]) for g in range(n)]
        a_white = [g % 2 == 0 for g in range(n)]
        res = [None] * n  # điểm của A
        t0 = time.time()
        while any(r is None for r in res):
            for eng, is_a in ((A, True), (B, False)):
                idx = [g for g in range(n) if res[g] is None and (boards[g].turn == chess.WHITE) == (a_white[g] == is_a)]
                if not idx:
                    continue
                out = eng.search_many([boards[g] for g in idx], nodes=self.a.nodes)
                for g, r in zip(idx, out):
                    b = boards[g]
                    b.push(r.move)
                    o = b.outcome(claim_draw=False)
                    if o is None and (b.is_repetition(3) or b.halfmove_clock >= 100 or b.ply() >= 400):
                        res[g] = 0.5
                    elif o is not None:
                        res[g] = 0.5 if o.winner is None else float((o.winner == chess.WHITE) == a_white[g])
        w = sum(r == 1.0 for r in res); l = sum(r == 0.0 for r in res); d = n - w - l
        pairs = [(res[2 * k] + res[2 * k + 1]) / 2 for k in range(n // 2)]
        return (w + 0.5 * d) / n, pair_ci(pairs), w, d, l, time.time() - t0

    def run(self):
        best, t_end, log, off = dict(BASE), time.time() + self.a.minutes * 60, [], 0
        for name, vals in STEPS:
            for v in vals:
                if time.time() > t_end:
                    break
                if best[name] == v:
                    continue
                cand = {**best, name: v}
                s, ci, w, d, l, sec = self.match(cand, best, off)
                off += self.a.games // 2  # khai cuộc mới mỗi trận
                e = elo(s)
                ok = e > max(10.0, 0.5 * ci)
                line = (f"{name}={v} vs {best[name]}: +{w} ={d} -{l} => {e:+.0f} ±{ci:.0f} Elo ({sec / 60:.1f} phút)"
                        f" => {'NHẬN' if ok else 'giữ cũ'}")
                print(line, flush=True)
                log.append(line)
                if ok:
                    best = cand
                    break  # đã đổi hướng tốt; sang tham số kế
            if time.time() > t_end:
                print("Hết thời gian.", flush=True)
                break
        flags = f'"--q-init", "{best["q_init"]}", "--c-puct", "{best["c_puct"]}", "--fpu", "{best["fpu"]}", "--policy-temp", "{best["policy_temp"]}"'
        print("\nBỘ TỐT NHẤT:", best)
        print("Dán vào cell bot:  EXTRA = [" + flags + "]", flush=True)
        return best, log, flags


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--games", type=int, default=96, help="ván mỗi trận (chẵn)")
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--vl-batch", type=int, default=8)
    ap.add_argument("--syzygy", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out", default="tune_v5.json")
    a = ap.parse_args()
    a.games -= a.games % 2
    best, log, flags = Tuner(a).run()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"best": best, "log": log, "extra": flags, "nodes": a.nodes, "games": a.games}, f, ensure_ascii=False, indent=1)
