"""
G1 chẩn đoán (spec §3.4b, §13): MAE value của model trên LÁ search vs trên thế GỐC trong ván, tách lá yên tĩnh /
không yên tĩnh. Nhãn = Stockfish (O3, mặc định depth 14), gửi đủ chuỗi nước từ đầu ván để chấm lặp nước đúng.

Bước 1 — sinh dump khi chơi arena với mode puct:
  python eval_arena.py --ckpt-a CKPT --mode-a puct --nodes-a 800 --ckpt-b CKPT --mode-b voc --games 40 \\
      --leaf-dump /content/leaf_dump.jsonl --leaf-dump-rate 0.02
Bước 2 — chấm và so:
  python scripts/leaf_value_mae.py /content/leaf_dump.jsonl --depth 14 --workers 24 --max 6000 \\
      --out /content/drive/MyDrive/leaf_labeled.jsonl

Đọc kết quả:
  * MAE lá >> MAE gốc      => value sai ở đúng nơi search nhìn (Chẩn đoán 1) => G2 Leaf-DAgger có lợi.
  * MAE lá không yên tĩnh >> lá yên tĩnh => nên bật dừng ở thế yên tĩnh (§3.4b).
  * q (sau search) ở gốc có MAE < v (thô) => search đang sửa được value.
File --out (có nhãn Stockfish) dùng lại làm dữ liệu cho G2.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import queue
import random
import shutil
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

WIN_PROB_K = 0.00368208  # = chess_wm.losses.WIN_PROB_K (nhãn value của Phase 1)


def score_to_p(score: chess.engine.PovScore, turn: chess.Color):
    s = score.pov(turn)
    if s.is_mate():
        m = s.mate()
        return (0.995 if m > 0 else 0.005), None, m
    cp = s.score()
    return 1.0 / (1.0 + math.exp(-cp * WIN_PROB_K)), cp, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--workers", type=int, default=0, help="Số engine song song (0 = số CPU - 1)")
    ap.add_argument("--max", type=int, default=0, help="Giới hạn số bản ghi (lấy ngẫu nhiên, cân bằng lá/gốc)")
    ap.add_argument("--stockfish-path", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.dump, encoding="utf-8") if l.strip()]
    if args.max and len(recs) > args.max:
        rng = random.Random(0)
        roots = [r for r in recs if r["kind"] == "root"]
        leaves = [r for r in recs if r["kind"] == "leaf"]
        half = args.max // 2
        roots = rng.sample(roots, min(half, len(roots)))
        leaves = rng.sample(leaves, min(args.max - len(roots), len(leaves)))
        recs = roots + leaves
    path = args.stockfish_path or shutil.which("stockfish") or "/usr/games/stockfish"
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(recs)} bản ghi | Stockfish {path} depth {args.depth} | {workers} engine", flush=True)

    pool: "queue.Queue" = queue.Queue()
    engines = []
    for _ in range(workers):
        e = chess.engine.SimpleEngine.popen_uci(path)
        e.configure({"Threads": 1, "Hash": 64})
        engines.append(e)
        pool.put(e)

    def label(rec):
        b = chess.Board()
        try:
            for u in rec["moves"]:
                b.push_uci(u)
        except ValueError:
            b = chess.Board(rec["fen"])  # ván không bắt đầu từ thế đầu: dùng FEN (mất lịch sử lặp)
        eng = pool.get()
        try:
            info = eng.analyse(b, chess.engine.Limit(depth=args.depth))
        finally:
            pool.put(eng)
        p, cp, mate = score_to_p(info["score"], b.turn)
        rec = dict(rec)
        rec.update(sf_p=round(p, 5), sf_cp=cp, sf_mate=mate, sf_depth=args.depth,
                   sf_best=info["pv"][0].uci() if info.get("pv") else None)
        return rec

    done = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(label, recs)):
            done.append(r)
            if (i + 1) % 500 == 0:
                print(f"  ... {i + 1}/{len(recs)}", flush=True)
    for e in engines:
        try:
            e.quit()
        except Exception:
            pass

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in done:
                f.write(json.dumps(r) + "\n")
        print(f"Đã ghi nhãn: {args.out}")

    def report(name, rows, key="v"):
        if not rows:
            print(f"  {name:<28} n=0")
            return
        errs = [r[key] - r["sf_p"] for r in rows]
        mae = sum(abs(e) for e in errs) / len(errs)
        bias = sum(errs) / len(errs)
        sd = math.sqrt(sum((abs(e) - mae) ** 2 for e in errs) / max(1, len(errs) - 1))
        big = sum(abs(e) > 0.2 for e in errs) / len(errs)
        print(f"  {name:<28} n={len(rows):<6} MAE={mae:.4f} ±{1.96 * sd / math.sqrt(len(rows)):.4f} "
              f"| lệch TB {bias:+.4f} | sai >0.2: {big:.1%}")

    roots = [r for r in done if r["kind"] == "root"]
    leaves = [r for r in done if r["kind"] == "leaf"]
    print("\n=== MAE value (xác suất thắng, góc nhìn bên đi) so với Stockfish ===")
    report("gốc: v thô (model)", roots)
    report("gốc: q sau search", roots, key="q")
    report("gốc yên tĩnh: v thô", [r for r in roots if r["quiet"]])
    report("gốc không yên tĩnh: v thô", [r for r in roots if not r["quiet"]])
    report("lá: tất cả", leaves)
    report("lá yên tĩnh", [r for r in leaves if r["quiet"]])
    report("lá không yên tĩnh", [r for r in leaves if not r["quiet"]])
    if roots:
        agree = sum(r.get("move") == r.get("sf_best") for r in roots) / len(roots)
        print(f"\n  Nước search chọn trùng bestmove Stockfish d{args.depth}: {agree:.1%} ({len(roots)} thế gốc)")


if __name__ == "__main__":
    main()
