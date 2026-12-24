"""Kiểm định shard test80 trước khi train:  python scripts/t80_check.py DIR [--need 50000000]
Đủ số thế, không trùng nhiều, không lẫn vào val, nhãn hợp lệ theo luật cờ, phân bố giai đoạn và điểm. Thoát mã 1 nếu không đạt."""
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm.action_space import action_id_to_uci  # noqa: E402
from chess_wm.t80 import to_chess  # noqa: E402


def keys(x: np.ndarray) -> np.ndarray:
    """Băm 64 bit: quân + nhập thành + ep."""
    b = x["board"].copy().view("<u8").reshape(len(x), 4)
    h = x["flags"].astype(np.uint64) & np.uint64(15) | x["ep"].astype(np.uint64) << np.uint64(8)
    with np.errstate(over="ignore"):
        for i in range(4):
            h = (h ^ b[:, i]) * np.uint64(0x9E3779B97F4A7C15)
            h ^= h >> np.uint64(29)
    return h


def one(job):
    """Kiểm một shard (chạy trong tiến trình con)."""
    p, n_check = job
    rng, bad, n_legal, ctx = np.random.default_rng([0, int(os.path.basename(p)[6:10])]), 0, 0, np.zeros(4, np.int64)
    x = np.load(p)
    hs = keys(x)
    n_st = int((x["pad"] > 0).sum()) if "pad" in x.dtype.names else 0
    cnt = ((x["board"] & 15) > 0).sum(1) + ((x["board"] >> 4) > 0).sum(1)
    phase = [(cnt >= 25).sum(), ((cnt >= 15) & (cnt < 25)).sum(), (cnt < 15).sum()]
    e = np.abs(x["q"].astype(np.float32))
    score = [(e < 0.2).sum(), ((e >= 0.2) & (e < 0.8)).sum(), (e >= 0.8).sum()]
    nmove, top = x["n"].sum(dtype=np.int64), x["probs"][:, 0].sum(dtype=np.int64) / 65535
    ok = np.isfinite(x["q"]) & np.isfinite(x["zq"]) & (e <= 1.001) & (x["d"] >= -1e-3) & (x["d"] <= 1.001) & (x["n"] > 0) \
        & (np.abs(x["probs"].sum(1, dtype=np.int64) - 65535) < 64)
    bad_label = int((~ok).sum())
    if "fmask" in x.dtype.names:                                     # ngữ cảnh ván: tỉ lệ có bàn cờ sau 8/16/32 nửa nước, có >= 7 thế trước
        ctx = np.array([((x["fmask"] >> k) & 1).sum() for k in range(3)] + [(x["nhist"] == 7).sum()])
    for r in x[rng.choice(len(x), min(n_check, len(x)), replace=False)]:
        b = np.stack([r["board"] & 15, r["board"] >> 4], 1).reshape(-1)
        c = to_chess(b, [(int(r["flags"]) >> i) & 1 for i in range(4)], int(r["ep"]))
        legal = {m.uci().removesuffix("q") if m.promotion == chess.QUEEN else m.uci() for m in c.legal_moves}
        n_legal += 1
        nxt_ok = "nxt" not in x.dtype.names or (r["nxt"][0] >= 0 and action_id_to_uci(int(r["nxt"][0])) in legal)    # nước đã đi phải hợp lệ
        bad += not (nxt_ok and c.is_valid() and c.is_check() == bool(r["flags"] >> 4 & 1) and all(action_id_to_uci(int(k)) in legal for k in r["aids"] if k >= 0))
    return hs, n_st, np.array(phase), np.array(score), nmove, top, bad_label, ctx, bad, n_legal


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--need", type=int, default=0)
    ap.add_argument("--legal-per-shard", type=int, default=300)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="Số shard kiểm cùng lúc")
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(f"{a.dir}/train_*.npy") if re.fullmatch(r"train_\d+\.npy", os.path.basename(f)))      # bỏ .tmp.npy dở
    if not files:
        raise SystemExit("LỖI: không có shard")
    with open(f"{a.dir}/files.json") as f:
        src = json.load(f)
    hs, months, tot, t0 = [], {}, None, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (p, r) in enumerate(zip(files, ex.map(one, [(p, a.legal_per_shard) for p in files])), 1):
            hs.append(r[0])
            tot = list(r[1:]) if tot is None else [u + v for u, v in zip(tot, r[1:])]
            m = re.search(r"-(\d{6})\d\d-", src["train"][int(os.path.basename(p)[6:10])]).group(1)
            months[m] = months.get(m, 0) + len(r[0])
            if i % 50 == 0:
                s = time.time() - t0
                print(f"  ... {i}/{len(files)} shard, {s / 60:.1f} phút, còn ~{s / i * (len(files) - i) / 60:.1f} phút", flush=True)
    n_st, phase, score, nmove, top, bad_label, ctx, bad, n_legal = tot
    n = sum(map(len, hs))
    if n_st:
        print(f"Có nhãn điểm ngắn hạn (optimistic policy): {n_st / 1e6:.1f}M thế ({n_st / n:.0%})")
    h = np.concatenate(hs)
    h.sort()
    uniq = 1 + int((h[1:] != h[:-1]).sum())
    hv = keys(np.load(f"{a.dir}/val.npy"))
    at = np.minimum(np.searchsorted(h, hv), n - 1)
    pct = lambda v: " / ".join(f"{100 * i / n:.0f}%" for i in v)
    print(f"Số thế: {n:,} trong {len(files)} shard, {len(months)} tháng ({min(months)}..{max(months)})")
    print(f"Không trùng nhau: {uniq:,} ({uniq / n:.1%}) | val có mặt trong train: {(h[at] == hv).mean():.1%}")
    print(f"Đúng luật cờ: {n_legal - bad:,}/{n_legal:,} thế kiểm ngẫu nhiên | nhãn hỏng: {bad_label:,}")
    print(f"Khai cuộc / trung cuộc / tàn cuộc: {pct(phase)} | cân bằng / nghiêng / gần ngã ngũ: {pct(score)}")
    if ctx.any():
        print(f"Ngữ cảnh ván: có bàn cờ sau 8/16/32 nửa nước {pct(ctx[:3])} | đủ 7 thế trước {100 * ctx[3] / n:.0f}%")
    print(f"Mỗi thế có điểm cho {nmove / n:.1f} nước, nước đầu chiếm {top / n:.0%} lượt thăm")
    why = [t for t, on in ((f"thiếu thế (cần {a.need:,})", n < a.need), ("trùng quá 20%", uniq < 0.8 * n), ("sai luật cờ", bad), ("nhãn hỏng", bad_label)) if on]
    print("KHÔNG ĐẠT: " + ", ".join(why) if why else "ĐẠT")
    raise SystemExit(bool(why))


if __name__ == "__main__":
    main()
