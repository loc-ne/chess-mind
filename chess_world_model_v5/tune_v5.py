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
from search_v5 import FORGET, LIGHT, REFLEX, PUCTv5  # noqa: E402

BASE = {"q_init": 0.5, "c_puct": 1.75, "fpu": 0.15, "policy_temp": 1.0,
        "memory": 0.0, "mem_kappa": 30.0, "mem_alpha": 0.5, "mem_decay": 0.7,  # memory = lambda của "trí nhớ ảo tưởng" (0 = tắt)
        "light": LIGHT, "light_sigma": 0.1, "light_tau": 3.0, "light_beta": 1.0,
        "reflex": REFLEX, "reflex_kappa": 20.0, "reflex_decay": 0.5,  # reflex = beta của "phản xạ" (0 = tắt)
        "anchor": 1.0, "root_c": 1.0, "forget": FORGET,  # gamma của "quên nước dở" (0 = tắt)
        "fog": 0.0, "sweep": 0.0, "live": 0.0, "grow": 0.0, "tilt": 0.0, "duel": 0.0,  # sương mù, tổng kiểm, nhịp search, nghiêng prior theo q_wdl (0 = tắt)
        "trap": 0.0,  # "gài bẫy": coi đối thủ có thể đi theo bản năng (0 = tắt)
        "scl": 0.0,  # "đóng băng địch" (search-contempt): số lượt thăm trước khi đóng băng nút đối thủ (0 = tắt)
        "vloss": 1.0,  # lá đang chờ GPU: 1 = tính là thua (cách cũ), 0 = như lc0
        "haste": 0.0, "haste_q": 0.8,  # "dứt điểm" theo head moves-left (0 = tắt; 1 và 0.8 = như lc0)
        "optim": 0.0,  # 1 = dùng optimistic policy
        "keep": 1.0}  # light = độ sáng "đèn soi góc chết" (0 = tắt)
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


def parse_over(items) -> dict:
    """["memory=0.4", "light=1"] -> {"memory": 0.4, "light": 1.0}; tên phải có trong BASE."""
    over = {}
    for x in items:
        k, sep, v = x.partition("=")
        if not sep or k not in BASE:
            raise ValueError(f"tham số lạ {x!r}; dạng TÊN=SỐ, có: {sorted(BASE)}")
        over[k] = float(v)
    return over


class Tuner:
    def __init__(self, a):
        self.a = a
        self.base = PUCTv5(a.ckpt, vl_batch=a.vl_batch, syzygy_path=a.syzygy, compile_model=a.compile,
                           **{k: BASE[k] for k in ("q_init", "c_puct", "fpu", "policy_temp")})
        self.base_b = None if not a.ckpt_b else PUCTv5(a.ckpt_b, vl_batch=a.vl_batch, syzygy_path=a.syzygy, compile_model=a.compile,
                                                       **{k: BASE[k] for k in ("q_init", "c_puct", "fpu", "policy_temp")})
        t = time.time()
        print(f"Làm nóng model (compile, vài phút; batch tới {a.games // 2 * a.vl_batch})", flush=True)
        for e in (self.base, self.base_b):
            if e is not None:
                e.warmup(max_batch=a.games // 2 * a.vl_batch)
        print(f"  xong {time.time() - t:.0f}s", flush=True)
        from chess_wm.openings import load_openings
        self.openings = load_openings("book")

    def engine(self, prm: dict, base=None) -> PUCTv5:
        e = copy.copy(base or self.base)  # dùng chung model (đã compile); pool Rust + cache riêng
        e.c_puct, e.temp, e.q_init, e.fpu = prm["c_puct"], prm["policy_temp"], prm["q_init"], prm["fpu"]
        e.cache, e.stop = {}, threading.Event()
        e.pool = chess_v5_rust.PuctPoolV5(prm["c_puct"], prm["fpu"], prm["q_init"], self.a.vl_batch, 400_000, self.a.syzygy)
        e.set_memory(prm["memory"], prm["mem_kappa"], prm["mem_alpha"], prm["mem_decay"])
        e.keep = prm["keep"]  # trọng lượng cây giữ lại từ nước trước
        e.set_light(prm["light"], prm["light_sigma"], prm["light_tau"], prm["light_beta"])
        e.set_reflex(prm["reflex"], prm["reflex_kappa"], prm["reflex_decay"])
        e.set_forget(prm["forget"])
        e.set_focus(prm["anchor"], prm["root_c"])
        e.set_extra(prm["fog"], prm["sweep"], prm["live"], prm["grow"], prm["duel"])
        e.set_haste(prm["haste"], prm["haste_q"])
        e.set_vloss(prm["vloss"])
        e.set_trap(prm["trap"])
        e.set_scl(prm["scl"])
        e.tilt = prm["tilt"]
        e.optim = prm["optim"]
        return e

    def match(self, pa: dict, pb: dict, off: int, deadline: float = float("inf")):
        """A vs B, self.a.games ván (quá deadline thì dừng, chỉ tính các cặp khai cuộc đã xong cả hai ván). Trả (điểm A 0..1, ±Elo 95% theo cặp, w, d, l)."""
        A, B = self.engine(pa), self.engine(pb, self.base_b)
        n = self.a.games
        boards = [chess.Board(self.openings[(off + g // 2) % len(self.openings)]) for g in range(n)]
        a_white = [g % 2 == 0 for g in range(n)]
        res = [None] * n  # điểm của A
        t0 = last = time.time()
        while any(r is None for r in res) and time.time() < deadline:
            if time.time() - last > 60:
                last = time.time()
                print(f"    {sum(r is not None for r in res)}/{n} ván xong: +{res.count(1.0)} ={res.count(0.5)} -{res.count(0.0)} | {(last - t0) / 60:.1f} phút", flush=True)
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
        done = [k for k in range(n // 2) if res[2 * k] is not None and res[2 * k + 1] is not None]
        if 2 * len(done) < n:
            print(f"    hết giờ: bỏ {n - 2 * len(done)} ván chưa xong cặp", flush=True)
        res = [res[i] for k in done for i in (2 * k, 2 * k + 1)]
        n = len(res)
        if n == 0:
            self.last_pairs = []
            return 0.5, float("inf"), 0, 0, 0, time.time() - t0
        w = sum(r == 1.0 for r in res); l = sum(r == 0.0 for r in res); d = n - w - l
        pairs = self.last_pairs = [(res[2 * k] + res[2 * k + 1]) / 2 for k in range(n // 2)]
        return (w + 0.5 * d) / n, pair_ci(pairs), w, d, l, time.time() - t0

    def ab(self, over: dict):
        """BASE + over (A) vs BASE (B), nhiều trận khai cuộc khác nhau, cộng dồn tới hết giờ."""
        base = {**BASE, **self.a.base_over}
        cand, t_end, off, W, pairs, log = {**base, **over}, time.time() + self.a.minutes * 60, 0, [0, 0, 0], [], []
        line, sec = "", 0.0
        # còn ít hơn một trận thì không mở trận mới: trận cắt sớm chỉ giữ lại ván ngắn => lệch
        while time.time() + 0.9 * sec < t_end and off < len(self.openings):  # hết khai cuộc thì dừng: ván lặp lại không thêm thông tin
            _, _, w, d, l, sec = self.match(cand, base, off, t_end)
            off += self.a.games // 2
            pairs += self.last_pairs
            if not pairs:
                break
            W = [x + y for x, y in zip(W, (w, d, l))]
            e, ci = elo(sum(pairs) / len(pairs)), pair_ci(pairs)
            verdict = "A MẠNH HƠN" if e > ci else "A YẾU HƠN" if e < -ci else "chưa phân biệt được"
            name = f"[{self.a.ckpt} vs {self.a.ckpt_b}] " if self.a.ckpt_b else ""
            line = f"{name}{over} vs {self.a.base_over or 'gốc'} ({self.a.nodes} nodes, {sum(W)} ván): +{W[0]} ={W[1]} -{W[2]} => {e:+.0f} ±{ci:.0f} Elo => {verdict} (trận này {sec / 60:.1f} phút)"
            print(line, flush=True)
            log.append(line)
            with open(self.a.out, "w", encoding="utf-8") as f:  # ngắt giữa chừng vẫn còn kết quả
                json.dump({"ab": over, "base": base, "log": log, "wdl": W, "elo": e, "ci": ci, "nodes": self.a.nodes}, f, ensure_ascii=False, indent=1)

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
    ap.add_argument("--ckpt-b", default=None, help="Model riêng cho bên B trong --ab (bỏ trống = cùng model với A)")
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--games", type=int, default=96, help="ván mỗi trận (chẵn)")
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--vl-batch", type=int, default=8)
    ap.add_argument("--syzygy", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out", default="tune_v5.json")
    ap.add_argument("--ab", action="append", default=[], metavar="TÊN=GIÁ_TRỊ",
                    help="Chỉ đấu BASE + các tham số này với BASE tới hết --minutes, vd --ab memory=0.4 (lặp lại được)")
    ap.add_argument("--base", action="append", default=[], metavar="TÊN=GIÁ_TRỊ", help="Đổi BASE của bên B trong --ab, vd --base light=0")
    a = ap.parse_args()
    a.games -= a.games % 2
    if a.ckpt_b and not a.ab:
        ap.error("--ckpt-b cần --ab")
    if a.ab:
        try:
            over, a.base_over = parse_over(a.ab), parse_over(a.base)
        except ValueError as e:
            ap.error(str(e))
        Tuner(a).ab(over)
        sys.exit(0)
    best, log, flags = Tuner(a).run()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"best": best, "log": log, "extra": flags, "nodes": a.nodes, "games": a.games}, f, ensure_ascii=False, indent=1)
