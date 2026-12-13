"""
G4 trên Kaggle: G4 chọn nước có tốt hơn G3 không, và thông số search nào hợp nhất (c_puct, fpu, policy_temp, WDL mix chưa từng được dò).

  search : python scripts/g4_tune.py search --g3 G3.pt --g4 G4.pt --out DIR --shard 0/2
  (chấm : python scripts/g4_probe.py grade --out DIR --stockfish SF19)
  pick   : python scripts/g4_tune.py pick --out DIR       -> DIR/pick.json {name, search, mix}

Mỗi cấu hình đi cùng số nodes trên cùng các thế (chưa từng train). Thiếu --g4 => dò cho G3.
"""
from __future__ import annotations
import argparse
import gzip
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT  # noqa: E402
from scripts.g4_probe import board_of, boot, mean, open_append, read_jsonl  # noqa: E402

DEF = {"c_puct": 1.75, "fpu_reduction": 0.15, "policy_temp": 1.0}
# (tên, thông số khác mặc định, WDL mix). "goc" = mặc định
GRID = [("goc", {}, 0.5), ("c1.2", {"c_puct": 1.2}, 0.5), ("c0.8", {"c_puct": 0.8}, 0.5), ("c2.5", {"c_puct": 2.5}, 0.5),
        ("fpu0.30", {"fpu_reduction": 0.3}, 0.5), ("fpu0.05", {"fpu_reduction": 0.05}, 0.5),
        ("w0.75", {}, 0.75), ("w0.75 c1.2", {"c_puct": 1.2}, 0.75), ("w0.75 c2.5", {"c_puct": 2.5}, 0.75),
        ("w1.0", {}, 1.0), ("w1.0 c2.5", {"c_puct": 2.5}, 1.0),
        ("w0.25", {}, 0.25), ("w0.25 c1.2", {"c_puct": 1.2}, 0.25),
        ("t1.4", {"policy_temp": 1.4}, 0.5)]


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval().requires_grad_(False)


def cmd_search(args):
    k, n = map(int, args.shard.split("/"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with gzip.open(f"{ROOT}/positions/g4_probe.jsonl.gz", "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    recs = ([r for r in recs if r["part"] == "rand"][:args.positions // 2] + [r for r in recs if r["part"] != "rand"][:args.positions // 2])[k::n]
    done = read_jsonl(f"{args.out}/search_*.jsonl")
    recs = [r for r in recs if r["id"] not in done]
    models = {"g3": load(args.g3, dev)}
    if args.g4:
        models["g4"] = load(args.g4, dev)
    main_m = "g4" if args.g4 else "g3"
    confs = ([("g3 goc", "g3", {}, 0.5)] if args.g4 else []) + [(f"{main_m} {a}", main_m, b, c) for a, b, c in GRID]
    ss = []
    for name, m, prm, mix in confs:
        s = GroundedPUCT(models[m], dev, vl_batch=32, syzygy_path=args.syzygy or None, wdl_mix=mix, backend="rust", **{**DEF, **prm})
        msg = s.pick_precision()
        ss.append((name, s))
    print(f"[{args.shard}] {len(recs)} thế x {len(ss)} cấu hình x {args.nodes} nodes. {msg}", flush=True)
    t0 = last = time.time()
    with open_append(f"{args.out}/search_{k}.jsonl") as f:
        for i in range(0, len(recs), args.trees):
            part = recs[i:i + args.trees]
            boards = [board_of(r) for r in part]
            rows = [{**r, "by": {}} for r in part]
            for name, s in ss:
                s.clear_cache()
                for row, res in zip(rows, s.search(boards, nodes=args.nodes)):
                    row["by"][name] = {"move": res.move.uci()}
                    row.setdefault("raw", (res.raw_move or res.move).uci())
                s.clear_cache()
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            if time.time() - last > 120:
                last = time.time()
                m = i + len(part)
                print(f"[{args.shard}] {m}/{len(recs)} thế | còn ~{(last - t0) / m * (len(recs) - m) / 60:.0f} phút", flush=True)


def cmd_pick(args):
    recs, grades = read_jsonl(f"{args.out}/search_*.jsonl"), read_jsonl(f"{args.out}/grades.jsonl")
    rows = {"rand": [], "prio": []}
    for i, g in grades.items():
        best = max(g["p"].values())
        rows[recs[i]["part"]].append({a: best - g["p"][b["move"]] for a, b in recs[i]["by"].items()})
    allr = rows["rand"] + rows["prio"]
    if not allr:
        raise SystemExit("LỖI: chưa có thế nào được chấm")
    names = list(allr[0])
    g4 = "g4 goc" in names
    main_m = "g4" if g4 else "g3"
    ref = f"{main_m} goc"
    print(f"\n=== Regret của nước search chọn: {len(rows['rand'])} thế ngẫu nhiên, {len(rows['prio'])} thế khó ===")
    print(f"  {'cấu hình':<16}{'ngẫu nhiên':>12}{'khó':>9}{'chung':>9}{'so với ' + ref + ' (95%)':>36}")
    out = {}
    for a in names:
        d = [r[a] - r[ref] for r in allr]
        lo, hi = boot(d, mean, n=600)
        out[a] = {"rand": mean([r[a] for r in rows["rand"]]), "prio": mean([r[a] for r in rows["prio"]]), "diff": mean(d), "ci": [lo, hi]}
        print(f"  {a:<16}{out[a]['rand']:>12.4f}{out[a]['prio']:>9.4f}{mean([r[a] for r in allr]):>9.4f}{f'{mean(d):+.4f} ({lo:+.4f}..{hi:+.4f})':>36}")
    if g4:
        d, base = [r["g4 goc"] - r["g3 goc"] for r in allr], mean([r["g3 goc"] for r in allr])
        lo, hi = boot(d, mean)
        print(f"\n  G4 so với G3 (cùng search mặc định): regret {mean(d) / max(base, 1e-9):+.0%} "
              f"(95% {lo / max(base, 1e-9):+.0%}..{hi / max(base, 1e-9):+.0%}; âm = tốt hơn)")
    best = min((a for a in names if a.startswith(main_m)), key=lambda a: out[a]["diff"])
    c = out[best]
    # Dò nhiều cấu hình thì cái tốt nhất luôn có phần may: chỉ đổi khi hơn mặc định rõ (~1 độ lệch chuẩn)
    if best == ref or c["diff"] > -(c["ci"][1] - c["ci"][0]) / 4:
        best = ref
    prm, mix = next((b, m) for a, b, m in GRID if f"{main_m} {a}" == best)
    print(f"  => Dùng '{best}'" + (" (không cấu hình nào hơn mặc định đủ rõ)" if best == ref else ""))
    with open(f"{args.out}/pick.json", "w", encoding="utf-8") as f:
        json.dump({"name": best, "search": ",".join(f"{k}={v}" for k, v in prm.items()), "mix": mix, "all": out}, f, indent=1)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "pick"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--g3")
    ap.add_argument("--g4", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--nodes", type=int, default=1350)
    ap.add_argument("--trees", type=int, default=32)
    ap.add_argument("--syzygy", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"search": cmd_search, "pick": cmd_pick}[args.cmd](args)


if __name__ == "__main__":
    main()
