"""
G4 chặng 4.0 — search còn chọn sai bao nhiêu, và có gì để sửa không? Không train.

  search : python scripts/g4_probe.py search --ckpt G3.pt --out DIR [--shard 0/2]   # model nghĩ ở nhiều mức nodes
  grade  : python scripts/g4_probe.py grade --out DIR --stockfish SF19              # Stockfish chấm các nước đã chọn
  report : python scripts/g4_probe.py report --out DIR

Thế cờ: positions/g4_probe.jsonl.gz (hot val của G2, model chưa từng train; 'rand' = mẫu không thiên lệch, 'prio' = thế khó).
Mỗi nước model chọn, 4 nước nhiều lượt thăm nhất và nước tốt nhất của Stockfish được chấm trong CÙNG một lượt `searchmoves`,
nên regret so với nhau được và không nước nào bị bỏ vì nằm ngoài MultiPV.
Chạy lại cùng lệnh => bỏ qua thế đã xong.
"""
from __future__ import annotations
import argparse
import glob
import gzip
import json
import os
import random
import sys
import time

import chess
import chess.engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.sf_label import _entry, _p  # noqa: E402

BUDGETS = "200,700,1400,2700,10800"
READ_AT, PLAY, LONG = "1400", "2700", "10800"   # module đọc cây ở ~nửa ngân sách; 1 giây trên T4 ~ 2700 nodes
BAD = 0.05                                       # mất từ 5% xác suất thắng trở lên = chọn sai rõ


def board_of(r: dict) -> chess.Board:
    b = chess.Board(r["start"])
    for u in r["moves"].split():
        b.push_uci(u)
    return b


def read_jsonl(pattern: str) -> dict:
    out = {}
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # dòng cuối bị cắt khi dừng giữa chừng
                    continue
                out[r["id"]] = r
    return out


def open_append(path: str):
    """Mở để ghi tiếp; dòng cuối bị cắt thì xuống dòng trước."""
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")
    return open(path, "a", encoding="utf-8")


def cmd_search(args):
    import torch
    from chess_wm import ChessWorldModelV4, WorldModelConfig
    from chess_wm.grounded_search import GroundedPUCT
    k, n = map(int, args.shard.split("/"))
    with gzip.open(args.positions, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    if args.limit:  # bản nhanh: lấy nhóm ngẫu nhiên trước vì kết luận dựa trên nhóm này
        recs = sorted(recs, key=lambda r: r["part"] != "rand")[:args.limit]
    recs = recs[k::n]
    done = read_jsonl(f"{args.out}/search_*.jsonl")
    recs = [r for r in recs if r["id"] not in done]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    model = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    s = GroundedPUCT(model.to(device).eval(), device, vl_batch=32, syzygy_path=args.syzygy or None, wdl_mix=args.wdl_mix)
    budgets = [int(x) for x in args.budgets.split(",")]
    print(f"[{args.shard}] {len(recs)} thế, mức {budgets}, WDL mix {args.wdl_mix}. {s.pick_precision()}", flush=True)
    t0 = last = time.time()
    with open_append(f"{args.out}/search_{k}.jsonl") as f:
        for i in range(0, len(recs), args.trees):
            part = recs[i:i + args.trees]
            boards = [board_of(r) for r in part]
            rows = [{**r, "by": {}} for r in part]
            for b in budgets:
                s.clear_cache()  # mỗi mức là một lượt nghĩ mới, đúng như lúc chơi
                for row, res in zip(rows, s.search(boards, nodes=b)):
                    top = sorted(res.visits.items(), key=lambda x: -x[1])[:6]
                    row["by"][str(b)] = {"move": res.move.uci(), "q": round(res.root_q, 4), "top": top}
                    if b == budgets[0]:
                        row["raw"] = (res.raw_move or res.move).uci()
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            if time.time() - last > 120 or i + args.trees >= len(recs):
                last = time.time()
                d = i + len(part)
                print(f"[{args.shard}] {d}/{len(recs)} thế | còn ~{(last - t0) / d * (len(recs) - d) / 60:.0f} phút", flush=True)


# ------------------------------------------------------------------ chấm
_E, _C = None, None


def _init(cfg):
    global _E, _C
    _C = cfg
    _E = chess.engine.SimpleEngine.popen_uci(cfg["stockfish"])
    _E.configure({"Threads": 1, "Hash": 64})


def _grade(r: dict):
    b = board_of(r)
    try:
        free = _E.analyse(b, chess.engine.Limit(nodes=_C["free"]))
        best = free["pv"][0].uci()
        top = [m for m, _ in r["by"].get(READ_AT, {"top": []})["top"][:4]]
        cands = list(dict.fromkeys([best, r["sf0"], r["raw"], *(x["move"] for x in r["by"].values()), *top]))
        infos = _E.analyse(b, chess.engine.Limit(nodes=_C["each"] * len(cands)), multipv=len(cands),
                           root_moves=[chess.Move.from_uci(u) for u in cands])
        p = {i["pv"][0].uci(): round(_p(_entry(i), b.turn), 5) for i in infos if i.get("pv") and "score" in i}
        return {"id": r["id"], "best": best, "p": p} if set(cands) <= set(p) else None
    except (chess.engine.EngineError, KeyError):
        return None
    except chess.engine.EngineTerminatedError:
        _init(_C)
        return None


def cmd_grade(args):
    import multiprocessing as mp
    recs, done = read_jsonl(f"{args.out}/search_*.jsonl"), read_jsonl(f"{args.out}/grades.jsonl")
    todo = [r for i, r in recs.items() if i not in done]
    n = args.workers or os.cpu_count() or 1
    print(f"Stockfish chấm {len(todo)} thế ({n} tiến trình)", flush=True)
    t0 = last = time.time()
    bad = 0
    cfg = {"stockfish": args.stockfish, "free": args.free_nodes, "each": args.nodes_each}
    with mp.get_context("spawn").Pool(n, initializer=_init, initargs=(cfg,)) as pool, open_append(f"{args.out}/grades.jsonl") as f:
        for i, g in enumerate(pool.imap_unordered(_grade, todo), 1):
            if g is None:
                bad += 1
            else:
                f.write(json.dumps(g) + "\n")
                f.flush()
            if time.time() - last > 120:
                last = time.time()
                print(f"  {i}/{len(todo)} thế | còn ~{(last - t0) / i * (len(todo) - i) / 60:.0f} phút", flush=True)
    print(f"Chấm xong, lỗi {bad} thế", flush=True)
    if bad > 0.02 * max(1, len(todo)):
        raise SystemExit("LỖI: quá nhiều thế không chấm được")


# ------------------------------------------------------------------ báo cáo
def mean(x):
    return sum(x) / max(1, len(x))


def boot(rows, fn, n=1000, seed=0):
    """Khoảng 95% của fn(rows) bằng bootstrap theo thế."""
    rng = random.Random(seed)
    v = sorted(fn([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(n))
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def cmd_report(args):
    recs, grades = read_jsonl(f"{args.out}/search_*.jsonl"), read_jsonl(f"{args.out}/grades.jsonl")
    groups = {"rand": [], "prio": []}
    budgets = None
    for i, g in grades.items():
        r, p = recs[i], g["p"]
        budgets = budgets or sorted(r["by"], key=int)
        best = max(p.values())
        row = {"raw": best - p[r["raw"]], **{b: best - p[r["by"][b]["move"]] for b in budgets}}
        top = [m for m, _ in r["by"][READ_AT]["top"][:4]]
        # Trần của module: chọn được nước tốt nhất trong 4 nước đã đọc và nước search sẽ đi
        row["ceil"] = min([best - p[m] for m in top] + [row[PLAY]])
        groups[r["part"]].append(row)
    if not budgets:
        raise SystemExit("LỖI: chưa có thế nào được chấm")
    out = {}
    for name, rows in groups.items():
        if not rows:
            continue
        print(f"\n=== {'Thế ngẫu nhiên (số chính)' if name == 'rand' else 'Thế khó'}: {len(rows)} thế ===")
        print(f"  {'mức':<26}{'regret':>9}{'chọn sai ≥5%':>15}{'sai ≥10%':>11}{'đúng (≤1%)':>13}")
        out[name] = {"n": len(rows)}
        for k in ["raw", *budgets, "ceil"]:
            x = [r[k] for r in rows]
            m = {"regret": mean(x), "bad5": mean([v >= BAD for v in x]), "bad10": mean([v >= 0.1 for v in x]),
                 "ok": mean([v <= 0.01 for v in x])}
            out[name][k] = m
            label = {"raw": "trực giác (0 search)", "ceil": f"trần: top 4 ở {READ_AT}"}.get(k, f"{k} nodes")
            print(f"  {label:<26}{m['regret']:>9.4f}{m['bad5']:>14.1%}{m['bad10']:>11.1%}{m['ok']:>13.1%}")
        wrong = [r for r in rows if r[PLAY] >= BAD]
        out[name]["wrong"] = w = {
            "n": len(wrong), "long_fix": mean([r[LONG] < BAD for r in wrong]), "top4_has": mean([r["ceil"] < BAD for r in wrong]),
            "only_top4": mean([r[LONG] >= BAD and r["ceil"] < BAD for r in wrong])}
        print(f"  {w['n']} thế chọn sai rõ ở {PLAY} nodes: nghĩ lâu gấp 4 sửa được {w['long_fix']:.0%}; "
              f"nước tốt nằm trong 4 nước đã đọc {w['top4_has']:.0%}; chỉ module sửa được {w['only_top4']:.0%}")
    rows = groups["rand"] or groups["prio"]
    fl = lambda rs: mean([r[LONG] for r in rs]) / max(1e-9, mean([r[PLAY] for r in rs]))   # noqa: E731
    fc = lambda rs: mean([r["ceil"] for r in rs]) / max(1e-9, mean([r[PLAY] for r in rs]))  # noqa: E731
    left, ceil, play = fl(rows), fc(rows), mean([r[PLAY] for r in rows])
    cl, cc = boot(rows, fl), boot(rows, fc)
    ok = [play >= 0.005, left >= 0.5, ceil <= 0.5]
    out["verdict"] = {"pass": all(ok), "play_regret": play, "left_after_4x": left, "left_after_4x_ci": cl, "ceil": ceil, "ceil_ci": cc}
    print("\n" + "=" * 78 + "\nKẾT QUẢ CHẶNG 4.0")
    print(f"  [{'ĐẠT' if ok[0] else 'KHÔNG'}] Search 1 giây còn sai đáng kể: regret {play:.4f} (cần ≥ 0.0050)")
    print(f"  [{'ĐẠT' if ok[1] else 'KHÔNG'}] Nghĩ lâu gấp 4 không tự sửa hết: còn {left:.0%} lỗi, 95% {cl[0]:.0%}–{cl[1]:.0%} (cần ≥ 50%)")
    print(f"  [{'ĐẠT' if ok[2] else 'KHÔNG'}] 4 nước đã đọc đủ để sửa: chọn hoàn hảo thì còn {ceil:.0%} lỗi, 95% {cc[0]:.0%}–{cc[1]:.0%} (cần ≤ 50%)")
    print("  => " + ("CÓ CHỖ ĐỂ SỬA: làm chặng 4.1" if all(ok) else "CHƯA ĐẠT: xem lại trước khi làm 4.1")
          + "\n  (Trần là mức của người chọn hoàn hảo; module thật chỉ lấy được một phần.)")
    with open(f"{args.out}/report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "grade", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--positions", default=os.path.join(ROOT, "positions", "g4_probe.jsonl.gz"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--budgets", default=BUDGETS)
    ap.add_argument("--wdl-mix", type=float, default=0.5)
    ap.add_argument("--trees", type=int, default=32, help="số thế nghĩ cùng lúc (chung batch GPU)")
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--stockfish")
    ap.add_argument("--free-nodes", type=int, default=1_000_000)
    ap.add_argument("--nodes-each", type=int, default=400_000)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    if not {READ_AT, PLAY, LONG} <= set(args.budgets.split(",")):
        ap.error(f"--budgets phải có {READ_AT}, {PLAY}, {LONG}")
    os.makedirs(args.out, exist_ok=True)
    {"search": cmd_search, "grade": cmd_grade, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
