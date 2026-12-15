"""
Đo chất lượng nhãn data Leela THEO THÁNG trước khi cào (không cần GPU, không cần model):

  python scripts/t91_probe.py --stockfish SF19 --out probe.json [--positions 500 --nodes 300000 --workers 2]

Mỗi tháng của test91 lấy 1 file (giữa tháng), thêm 1 file BT4 làm mốc. Chỉ tải phần đầu file cho đủ số thế (vài MB), bỏ ván Chess960,
lọc thế như lúc cào thật (t80.sample_game). Stockfish chấm nước Leela thăm nhiều nhất:
  regret : P(thắng) nước tốt nhất của Stockfish - P(thắng) nước Leela (cùng số nodes; nước trùng = 0). Thấp = nhãn policy tốt.
  trung  : nước Leela trùng nước tốt nhất của Stockfish.
  r(q,SF): tương quan q search của Leela với P(thắng) Stockfish (nhãn value/WDL).
Chạy lại cùng --out thì bỏ qua các tháng đã đo xong.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import t80  # noqa: E402
from chess_wm.action_space import action_id_to_uci  # noqa: E402
from scripts.t80_build import NET_ERR, SOURCES, games_of, get, list_files, url_of  # noqa: E402

K = 0.00368208          # cùng thang P(thắng) với eval_offline / analyze_arena


def wp(s: chess.engine.PovScore) -> float:
    s = s.pov(chess.WHITE)                  # to_chess: bên đi luôn là Trắng
    if s.is_mate():
        return 1.0 if s.mate() > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-K * s.score()))


def month_of(name: str) -> str:
    return re.search(r"-(\d{6})\d\d-\d{4}\.tar$", name).group(1)


def pick_files(per_month: int):
    """{nhãn: [file theo thứ tự ưu tiên]}: mỗi tháng test91 vài file giữa tháng, và BT4 làm mốc."""
    by = {}
    for f in list_files(SOURCES["test91"], 50_000_000):
        by.setdefault(month_of(f), []).append(f)
    out = {}
    for m, fs in sorted(by.items()):
        mid = len(fs) // 2
        out[f"t91 {m}"] = fs[mid:] + fs[:mid]          # file giữa tháng trước; file sau dùng khi file đầu toàn Chess960 / hỏng
    bt4 = list_files(SOURCES["bt4"], 100_000_000)
    out["BT4 (mốc)"] = bt4[len(bt4) // 2:] + bt4[:len(bt4) // 2]
    return out, per_month


def positions_of(name: str, need: int, rng: np.random.Generator):
    """Tối đa `need` thế (bản ghi 140 byte) từ đầu file, 2 thế mỗi ván. Ngắt tải khi đủ."""
    got, odd, games = [], 0, 0
    with get(url_of(name)) as f:
        for gz in games_of(f):
            try:
                g = t80.read_game(gz)
            except (ValueError, t80.zlib.error):
                continue
            if not t80.is_standard(g):
                odd += 1
                if odd >= 300 and games < 0.05 * odd:
                    return None                     # file toàn Chess960
                continue
            games += 1
            got.append(t80.sample_game(g, 2, rng))
            if sum(len(x[0]) for x in got) >= need:
                break
    if not got:
        return None
    g, zq, zd = (np.concatenate([x[i] for x in got]) for i in range(3))
    return t80.convert(g, zq, zd)[:need], games


def board_and_move(r):
    b = np.stack([r["board"] & 15, r["board"] >> 4], 1).reshape(-1)
    c = t80.to_chess(b, [(int(r["flags"]) >> i) & 1 for i in range(4)], int(r["ep"]))
    u = action_id_to_uci(int(r["aids"][0]))
    legal = {m.uci().removesuffix("q") if m.promotion == chess.QUEEN else m.uci(): m for m in c.legal_moves}
    return c, legal.get(u)


class Pool:
    """Mỗi luồng một Stockfish 1 thread."""

    def __init__(self, path: str, n: int):
        self.path, self.local, self.all = path, threading.local(), []
        self.lock = threading.Lock()

    def engine(self):
        e = getattr(self.local, "e", None)
        if e is None:
            e = chess.engine.SimpleEngine.popen_uci(self.path)
            e.configure({"Threads": 1, "Hash": 64})
            self.local.e = e
            with self.lock:
                self.all.append(e)
        return e

    def close(self):
        for e in self.all:
            e.quit()


def grade(pool: Pool, r, nodes: int):
    c, mv = board_and_move(r)
    if mv is None or not c.is_valid():
        return None
    e, lim = pool.engine(), chess.engine.Limit(nodes=nodes)
    top = e.analyse(c, lim)
    best = top["pv"][0]
    p_best = wp(top["score"])
    if best == mv:
        p_mine = p_best
    else:
        p_mine = wp(e.analyse(c, lim, root_moves=[mv])["score"])
        p_best = max(p_best, p_mine)                # SF ở số nodes này có thể đánh giá nước Leela cao hơn nước nó chọn
    return p_best - p_mine, float(best == mv), (float(r["q"]) + 1) / 2, p_best


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=500, help="số thế mỗi tháng")
    ap.add_argument("--nodes", type=int, default=300_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--only", default="", help="chỉ đo các nhãn chứa chuỗi này (để test)")
    a = ap.parse_args()
    res = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {}
    groups, _ = pick_files(1)
    print(f"{len(groups)} nhóm: {', '.join(groups)}", flush=True)
    pool = Pool(a.stockfish, a.workers)
    try:
        for k, (label, files) in enumerate(groups.items()):
            if label in res or (a.only and a.only not in label):
                continue
            got = None
            for name in files[:5]:
                try:
                    got = positions_of(name, a.positions, np.random.default_rng(k))
                except NET_ERR as e:
                    print(f"  {name}: lỗi mạng {e!r}, thử file khác", flush=True)
                    continue
                if got is not None:
                    break
            if got is None:
                print(f"{label}: không lấy được thế nào (Chess960 / lỗi mạng)", flush=True)
                continue
            recs, games = got
            with ThreadPoolExecutor(a.workers) as ex:
                rows = [x for x in ex.map(lambda r: grade(pool, r, a.nodes), recs) if x is not None]
            reg, hit, q, p = map(np.array, zip(*rows))
            (m, e), (h, _) = ci(reg), ci(hit)
            res[label] = {"file": name, "games": games, "n": len(rows), "regret": m, "regret_ci": e, "match": h,
                          "corr_q": float(np.corrcoef(q, p)[0, 1]), "blunder_5pct": float((reg >= 0.05).mean()),
                          "regrets": [round(float(v), 5) for v in reg]}
            print(f"{label}: regret {m:.4f} ±{e:.4f} | trùng {h:.1%} | nước sai ≥5%: {(reg >= 0.05).mean():.1%} | "
                  f"r(q,SF) {res[label]['corr_q']:.3f} | {len(rows)} thế, {games} ván", flush=True)
            with open(a.out + ".tmp", "w", encoding="utf-8") as f:
                json.dump(res, f)
            os.replace(a.out + ".tmp", a.out)
    finally:
        pool.close()
    print("\n=== TỔNG KẾT (regret thấp = nhãn policy tốt; so với dòng BT4) ===")
    for label, v in res.items():
        print(f"{label:12s} regret {v['regret']:.4f} ±{v['regret_ci']:.4f}  trùng {v['match']:.1%}  sai≥5% {v['blunder_5pct']:.1%}  r(q,SF) {v['corr_q']:.3f}")


main()
