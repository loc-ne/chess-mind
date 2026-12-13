"""
Bài nghiên cứu qua đêm (kaggle_night.py): mọi thông số search x mọi module nghĩ lại, trên cùng các thế G3 chưa học.

  search : python scripts/g4_night.py search --ckpt G3.pt --mods a.pt,b.pt --out DIR --shard 0/2
  (chấm  : python scripts/g4_probe.py grade --out DIR --stockfish SF19)
  pick   : python scripts/g4_night.py pick --out DIR       -> DIR/pick.json: các ứng viên để đấu

Một cây search cho ra nước của search thường và nước của từng module, nên module gần như không tốn thêm GPU.
Cấu hình mặc định còn được đọc ở nhiều mức nodes: module học từ cây 200-400 nodes, phải biết ở mức chơi thật nó còn giúp không.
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
from chess_wm.grounded_search import GroundedPUCT  # noqa: E402
from chess_wm.rethink import load_rethinker  # noqa: E402
from scripts.g4_probe import board_of, boot, mean, open_append, read_jsonl  # noqa: E402
from scripts.g4_rethink import K, pool_pos  # noqa: E402
from scripts.g4_tune import DEF, GRID, load  # noqa: E402

SNAPS = (400, 800, 1600, 3200)
AT = 1600            # mức so các cấu hình
NETS = [("leela", {}), ("leela c3", {"c_puct": 3.0, "policy_temp": 1.36}), ("leela-policy", {}), ("leela-value", {})]      # đo ở NET_AT nodes; c3: gần thông số gốc của Leela
NET_AT = 800


def mod_name(args: dict) -> str:
    return "brain" if args["brain"] else "latent" if args["latent"] else "scalar"


def cmd_search(args):
    k, n = map(int, args.shard.split("/"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with gzip.open(f"{ROOT}/positions/g4_probe.jsonl.gz", "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    # Nhóm ngẫu nhiên và nhóm khó xen kẽ: hết giờ giữa chừng thì phần đã làm vẫn cân
    a, b = ([r for r in recs if (r["part"] == "rand") == x][:args.positions // 2] for x in (True, False))
    recs = [r for p in zip(a, b) for r in p][k::n]
    done = read_jsonl(f"{args.out}/search_*.jsonl")
    recs = [r for r in recs if r["id"] not in done]
    model = load(args.ckpt, dev)
    mods = {}
    for p in filter(None, args.mods.split(",")):
        m, play = load_rethinker(p, dev)
        mods[mod_name(m.args)] = (m, play["margin"])
    ss = []
    for name, prm, mix in GRID:
        s = GroundedPUCT(model, dev, vl_batch=32, syzygy_path=args.syzygy or None, wdl_mix=mix, backend="rust", **{**DEF, **prm})
        msg = s.pick_precision()
        ss.append((name, s))
    if os.environ.get("LEELA_ONNX"):
        from chess_wm.leela import LeelaNet
        for name, prm in NETS:
            s = GroundedPUCT(model, dev, vl_batch=32, syzygy_path=args.syzygy or None, wdl_mix=0.5, backend="rust", **{**DEF, **prm})
            s.pick_precision()
            LeelaNet.from_env().plug(s, name.split()[0])
            ss.append((f"@{name}", s))
    print(f"[{args.shard}] {len(recs)} thế x {len(ss)} cấu hình, module: {', '.join(mods) or 'không có'}. {msg}", flush=True)
    t0 = last = time.time()
    nodes, spent = 0, 0.0             # tốc độ: chỉ tính các cấu hình của G3
    with open_append(f"{args.out}/search_{k}.jsonl") as f:
        for i in range(0, len(recs), args.trees):
            if args.hours and time.time() - t0 > args.hours * 3600:
                print(f"[{args.shard}] Hết phần giờ của bước này, dừng ở {i}/{len(recs)} thế", flush=True)
                break
            part = recs[i:i + args.trees]
            pos = [pool_pos(board_of(r)) for r in part]
            rows = [{**r, "by": {}} for r in part]
            for name, s in ss:
                t1 = time.time()
                s.clear_cache()
                for j, at in enumerate(SNAPS if name == "goc" else (NET_AT,) if name[0] == "@" else (AT,)):
                    if j:
                        s.pool.extend(at)
                    else:
                        s.pool.start(pos, at)
                    s._run_pool()
                    res = s.pool.results()
                    for row, r in zip(rows, res):
                        row["by"][f"{name}||{at}"] = {"move": r["move"]}
                        row.setdefault("raw", r["raw_move"])
                        if name == "@leela":
                            row["by"]["@leela||0"] = {"move": r["raw_move"]}
                    if mods and name[0] != "@":
                        d = s.pool.read(K, 6)
                        for m, (net, margin) in mods.items():
                            ch = s.final_choice(d, s.rethink_logits(d, net), margin)
                            for t, (row, r) in enumerate(zip(rows, res)):
                                row["by"][f"{name}|{m}|{at}"] = {"move": ch.get(t, (r["move"],))[0]}
                if name[0] != "@":
                    nodes, spent = nodes + sum(r["nodes"] for r in res), spent + time.time() - t1
                s.clear_cache()
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            with open(f"{args.out}/speed_{k}.json", "w") as g:
                json.dump({"nps": nodes / spent}, g)
            if time.time() - last > 180:
                last = time.time()
                m = i + len(part)
                print(f"[{args.shard}] {m}/{len(recs)} thế | G3 {nodes / spent:.0f} nodes/s | còn tối đa ~{(last - t0) / m * (len(recs) - m) / 60:.0f} phút", flush=True)


def cmd_pick(args):
    recs, grades = read_jsonl(f"{args.out}/search_*.jsonl"), read_jsonl(f"{args.out}/grades.jsonl")
    rows = []
    for i, g in grades.items():
        best = max(g["p"].values())
        rows.append({"goc||0": best - g["p"][recs[i]["raw"]], **{a: best - g["p"][b["move"]] for a, b in recs[i]["by"].items()}})
    if not rows:
        raise SystemExit("LỖI: chưa có thế nào được chấm")
    names = list(rows[0])
    reg = {a: mean([r[a] for r in rows]) for a in names}

    def diff(a, ref):
        d = [r[a] - r[ref] for r in rows]
        lo, hi = boot(d, mean, n=400)
        return mean(d), (hi - lo) / 2
    pct = lambda a, ref: (lambda d: f"{d[0] / reg[ref]:+.1%} ±{d[1] / reg[ref]:.1%}")(diff(a, ref))
    mods = [m for m in ("scalar", "latent", "brain") if f"goc|{m}|{AT}" in names]
    print(f"\n=== A. Nghĩ lâu hơn và module, theo số nodes ({len(rows)} thế, âm = tốt hơn search thường cùng nodes) ===")
    print(f"  {'nodes':>6}{'lỗi của search':>16}" + "".join(f"{m:>18}" for m in mods))
    for at in SNAPS:
        ref = f"goc||{at}"
        print(f"  {at:>6}{reg[ref]:>16.4f}" + "".join(f"{pct(f'goc|{m}|{at}', ref):>18}" for m in mods))
    leela = None
    if f"@leela||{NET_AT}" in names:
        ref = f"goc||{NET_AT}"
        print(f"\n=== L. Mạng Leela 20 triệu tham số trong CÙNG bộ search, so với G3 (38,75 triệu) ===")
        print(f"  {'trực giác, không search':<42}{pct('@leela||0', 'goc||0'):>18}")
        for k, what in (("leela", "cả mạng Leela"), ("leela c3", "cả mạng Leela, thông số search của Leela"), ("leela-policy", "policy Leela + value G3"), ("leela-value", "policy G3 + value Leela")):
            print(f"  {f'{what}, {NET_AT} nodes':<52}{pct(f'@{k}||{NET_AT}', ref):>18}")
        leela = min(("leela", "leela c3"), key=lambda k: reg[f"@{k}||{NET_AT}"])
    ref = f"goc||{AT}"
    print(f"\n=== B. Thông số search ở {AT} nodes, so với cấu hình mặc định không module ===")
    print(f"  {'cấu hình':<14}" + "".join(f"{m or 'không module':>18}" for m in ("", *mods)))
    for c, _, _ in GRID:
        print(f"  {c:<14}" + "".join(f"{'mốc' if f'{c}|{m}|{AT}' == ref else pct(f'{c}|{m}|{AT}', ref):>18}" for m in ("", *mods)))
    # Ứng viên: bản tốt nhất có module, bản tốt nhất chỉ chỉnh thông số. Tốt nhất trong nhiều bản luôn có phần may: phải đấu mới tin
    cands = []
    for group in (mods, [""]):
        x = [f"{c}|{m}|{AT}" for c, _, _ in GRID for m in group if f"{c}|{m}|{AT}" != ref]
        if not x:
            continue
        b = min(x, key=reg.get)
        d = diff(b, ref)
        if d[0] < 0:
            c, m, _ = b.split("|")
            prm, mix = next((p, w) for n, p, w in GRID if n == c)
            cands.append({"name": c + (f"+{m}" if m else ""), "search": ",".join(f"{k}={v}" for k, v in prm.items()), "mix": mix, "mod": m, "diff": d[0] / reg[ref], "ci": d[1] / reg[ref]})
    cands.sort(key=lambda c: c["diff"])
    print("\n  => Đem đi đấu: " + (", ".join(f"{c['name']} ({c['diff']:+.1%})" for c in cands) or "không bản nào tốt hơn mặc định"))
    with open(f"{args.out}/pick.json", "w", encoding="utf-8") as f:
        json.dump({"cands": cands, "leela": leela and ",".join(f"{k}={v}" for k, v in dict(NETS)[leela].items()), "regret": reg, "n": len(rows)}, f, indent=1)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "pick"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--mods", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--trees", type=int, default=32)
    ap.add_argument("--syzygy", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"search": cmd_search, "pick": cmd_pick}[args.cmd](args)


if __name__ == "__main__":
    main()
