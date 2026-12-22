"""
Bài thi chiến thuật cho search v5: cùng model, cùng số node, mỗi bộ tham số tìm ra bao nhiêu đòn (nước đầu của puzzle Lichess).
Nhóm "góc chết" = thế mà policy thô gán cho lời giải < --blind (mặc định 2%): đúng chỗ PUCT hay bỏ sót.
So theo cặp trên cùng thế (McNemar), nên thấy được chênh lệch nhỏ. KHÔNG thay cho đấu Elo: soi nhiều quá có thể giỏi
puzzle mà yếu ván thật.

  python tactics_v5.py --ckpt ckpt_best_infer.pt --try light=1 [--try light=2,light_tau=2] [--nodes 800] [--count 1500]
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
QUIET = 1 << 10  # motifs_18.json: quietMove


def load(path: str, count: int, min_rating: int, seed: int):
    """[(board, lời giải, rating, motif_mask)]. fen_canonical: bên giải luôn là Trắng."""
    import pyarrow.parquet as pq
    with open(os.path.join(ROOT, "vocab", "actions_1858.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    t = pq.read_table(path, columns=["fen_canonical", "policy_ids", "puzzle_rating", "motif_mask"],
                      filters=[("puzzle_rating", ">=", min_rating)]).to_pylist()
    random.Random(seed).shuffle(t)
    out = []
    for r in t:
        b = chess.Board(r["fen_canonical"])
        m = chess.Move.from_uci(vocab[r["policy_ids"][0]])
        if m not in b.legal_moves:
            continue  # nhập thành / quy ước khác: bỏ (~0.2%)
        out.append((b, m, r["puzzle_rating"], r["motif_mask"]))
        if len(out) == count:
            break
    return out


def solved(b: chess.Board, got: chess.Move, want: chess.Move) -> bool:
    if got == want:
        return True
    b = b.copy()
    b.push(got)
    return b.is_checkmate()  # Lichess chấp nhận mọi nước chiếu hết


def p_value(a: int, b: int) -> float:
    """McNemar chính xác hai phía: a, b = số thế chỉ một bên giải được."""
    n = a + b
    if n == 0:
        return 1.0
    log_c = lambda k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
    return min(1.0, 2 * sum(math.exp(log_c(k)) for k in range(min(a, b) + 1)))


def main():
    from tune_v5 import BASE, Tuner, parse_over
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--try", dest="tries", action="append", required=True, metavar="TÊN=GIÁ_TRỊ[,...]")
    ap.add_argument("--base", action="append", default=[], metavar="TÊN=GIÁ_TRỊ", help="Đổi bộ gốc để so (mặc định: tắt hết); mỗi --try cộng thêm lên bộ này")
    ap.add_argument("--data", default=os.path.join(ROOT, "output", "a_puzzle.parquet"))
    ap.add_argument("--nodes", type=int, default=800)
    ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--min-rating", type=int, default=2000)
    ap.add_argument("--blind", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=64, help="số thế search cùng lúc")
    ap.add_argument("--vl-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out", default="tactics_v5.json")
    a = ap.parse_args()
    try:
        overs = [parse_over(x.split(",")) for x in a.tries]
        base_over = parse_over(a.base)
    except ValueError as e:
        ap.error(str(e))
    a.syzygy, a.games = None, 2 * a.batch  # Tuner làm nóng tới batch = games / 2 * vl_batch
    ps = load(a.data, a.count, a.min_rating, a.seed)
    tn = Tuner(a)
    prior = []
    for i in range(0, len(ps), a.batch):
        for (b, m, _, _), (moves, p, *_r) in zip(ps[i:i + a.batch], tn.base.evaluate([x[0] for x in ps[i:i + a.batch]])):
            prior.append(float(p[moves.index(m)]))
    groups = {"tất cả": [True] * len(ps), f"góc chết (policy < {a.blind:.0%})": [x < a.blind for x in prior],
              "nước lặng": [bool(x[3] & QUIET) for x in ps]}
    print(f"{len(ps)} thế rating >= {a.min_rating}, {a.nodes} nodes; " + ", ".join(f"{k}: {sum(v)}" for k, v in groups.items()), flush=True)

    def run(prm):
        e, ok, t = tn.engine(prm), [], time.time()
        for i in range(0, len(ps), a.batch):
            part = ps[i:i + a.batch]
            ok += [solved(b, r.move, m) for (b, m, _, _), r in zip(part, e.search_many([x[0] for x in part], nodes=a.nodes))]
        return ok, time.time() - t

    plain = {**BASE, "light": 0.0, "memory": 0.0, "reflex": 0.0, "forget": 0.0, **base_over}  # gốc = tắt hết, trừ --base
    base, sec = run(plain)
    pct = lambda ok, g: 100 * sum(o for o, k in zip(ok, g) if k) / max(1, sum(g))
    print(f"gốc {base_over or ''} ({sec:.0f}s): " + " | ".join(f"{k} {pct(base, g):.1f}%" for k, g in groups.items()), flush=True)
    rep = {"nodes": a.nodes, "n": len(ps), "base": {k: pct(base, g) for k, g in groups.items()}, "tries": []}
    for over in overs:
        ok, sec = run({**plain, **over})
        row = {"params": over}
        print(f"{over} ({sec:.0f}s):", flush=True)
        for k, g in groups.items():
            win = sum(o and not b for o, b, x in zip(ok, base, g) if x)
            lose = sum(b and not o for o, b, x in zip(ok, base, g) if x)
            pv = p_value(win, lose)
            print(f"    {k}: {pct(ok, g):.1f}% ({pct(ok, g) - pct(base, g):+.1f}) | thêm {win}, mất {lose}, p = {pv:.3f}"
                  + (" => RÕ" if pv < 0.05 else ""), flush=True)
            row[k] = {"pct": pct(ok, g), "win": win, "lose": lose, "p": pv}
        rep["tries"].append(row)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
