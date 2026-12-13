"""
G4 chặng 4.1 — tạo dữ liệu, train và thi module "nghĩ lại sau khi tính" (chess_wm/rethink.py). Chạy bởi kaggle_g4_1.py.

  data  : search các thế train, chụp cây ở 400 và 1350 nodes          -> DIR/data_<k>_<i>.npz
  train : G3 đóng băng, chỉ train module                             -> DIR/mod_<tên>.pt
  exam  : thế G3 CHƯA học (nhóm ngẫu nhiên của g4_probe), mọi cách dùng ở cùng thời gian với search thường -> DIR/search_<k>.jsonl
          rồi `g4_probe.py grade` để Stockfish 19 chấm
  pick  : so từng cách với search thường, chọn cách tốt nhất           -> DIR/g4_module.pt (nếu có cách tốt hơn)
Nhãn train: điểm MultiPV 4 của Stockfish đã có từ G2 (positions/g4_train.jsonl.gz). Nước nằm ngoài MultiPV coi như kém hơn
nước cuối MultiPV một chút (điểm thật chỉ có thể bằng hoặc thấp hơn).
"""
from __future__ import annotations
import argparse
import copy
import glob
import gzip
import json
import os
import sys
import time

import chess
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT  # noqa: E402
from chess_wm.rethink import Rethinker, base_logits, module_latents, run_module  # noqa: E402
from scripts.g4_probe import board_of, boot, mean, open_append, read_jsonl  # noqa: E402

K = 4
SNAPS = (400, 1350)
PLAY = 2700          # ~1 giây trên T4
TUNE = 120           # ‰ khai cuộc để riêng, không train: chọn epoch và margin
KEYS = ("board", "castling", "hist", "ep", "check", "mask", "aid", "stat", "root_v")
MODS = {"latent": {}, "scalar": {"latent": False, "d": 128}, "deep": {"depth": 6}, "brain": {"depth": 6, "brain": True}}  # deep, brain: chặng 4.2


def load_search(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    model = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    model.to(dev).eval().requires_grad_(False)
    s = GroundedPUCT(model, dev, vl_batch=32, syzygy_path=args.syzygy or None, wdl_mix=args.wdl_mix, backend="rust")
    print(f"[{args.shard}] WDL mix {args.wdl_mix}. {s.pick_precision()}", flush=True)
    return model, s, dev


def pool_pos(b: chess.Board):
    return b.root().fen(), [m.uci() for m in b.move_stack]


# ------------------------------------------------------------------ dữ liệu
def cmd_data(args):
    k, n = map(int, args.shard.split("/"))
    src = args.positions or f"{ROOT}/positions/g4_train.jsonl.gz"
    with (gzip.open if src.endswith(".gz") else open)(src, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f][:args.limit or None][k::n]
    size, t0, last = args.trees * -(-1024 // args.trees), time.time(), time.time()     # ~1024 thế một file, không đổi theo --trees
    _, s, _ = load_search(args)
    snaps = [int(x) for x in args.snaps.split(",")] if args.snaps else SNAPS
    made = new = 0
    for c in range(0, len(recs), size):
        path = f"{args.out}/data_{k}_{c // size:04d}.npz"
        if os.path.exists(path):
            made += min(size, len(recs) - c)
            continue
        if args.hours and time.time() - t0 > args.hours * 3600:
            break
        rows = {x: [] for x in (*KEYS, "line", "p", "known", "best", "g", "snap")}
        for i in range(c, min(c + size, len(recs)), args.trees):
            part = recs[i:min(i + args.trees, c + size)]
            s.clear_cache()
            s.pool.start([(r["f"], r["m"].split()) for r in part], snaps[0])
            for j, snap in enumerate(snaps):
                if j:
                    s.pool.extend(snap)
                s._run_pool()
                d = s.pool.read(K, args.depth)
                for x in (*KEYS, "line"):
                    rows[x].append(d[x])
                p, kn = np.zeros((len(part), K), np.float32), np.zeros((len(part), K), bool)
                for t, (r, mv) in enumerate(zip(part, d["moves"])):
                    # n nước đầu là MultiPV; sau đó (thế nóng) là nước G2 chọn được chấm riêng, có thể rất tệ: không dùng làm sàn
                    floor = max(0.0, min(list(r["p"].values())[:r.get("n", 4)]) - 0.01)
                    for a, u in enumerate(mv):
                        p[t, a], kn[t, a] = r["p"].get(u, floor), u in r["p"]
                rows["p"].append(p)
                rows["known"].append(kn)
                rows["best"].append(np.array([max(r["p"].values()) for r in part], np.float32))
                rows["g"].append(np.array([r["g"] for r in part], np.int16))
                rows["snap"].append(np.full(len(part), snap, np.int32))
        np.savez_compressed(path + ".tmp.npz", **{x: np.concatenate(v) for x, v in rows.items()})
        os.replace(path + ".tmp.npz", path)
        new += min(size, len(recs) - c)
        made += min(size, len(recs) - c)
        if time.time() - last > 120:
            last = time.time()
            rate = new / (last - t0)
            left = (len(recs) - made) / rate
            if args.hours:
                left = min(left, args.hours * 3600 - (last - t0))
            print(f"[{args.shard}] {made}/{len(recs)} thế | {rate:.1f} thế/s | còn ~{left / 60:.0f} phút", flush=True)
    print(f"[{args.shard}] Dữ liệu: {made} thế, mỗi thế {len(snaps)} lần chụp", flush=True)


# ------------------------------------------------------------------ train
def target_loss(logits, p, best, aid, tau=0.015):
    ok = aid >= 0
    logp = torch.log_softmax(logits, -1)
    q = torch.softmax((p / tau).masked_fill(~ok, -1e9), -1)
    ce = -(q * logp.masked_fill(~ok, 0.0)).sum(-1).mean()
    # Phần regret tính trong 4 nước này: module không sửa được nước nằm ngoài
    top = p.masked_fill(~ok, -1.0).max(1, keepdim=True).values
    er = (logp.exp() * (top - p).masked_fill(~ok, 0.0)).sum(-1).mean()
    return 0.3 * ce + 20.0 * er, er


def regret_at(logits, base, p, best, margin):
    """Regret khi đổi nước chỉ nếu hơn cột 0 (nước của search) ít nhất margin."""
    top, i = logits.max(1)
    i = torch.where(top - logits[:, 0] > margin, i, torch.zeros_like(i))
    r = best - p.gather(1, i[:, None]).squeeze(1)
    r0 = best - p[:, 0]
    return r.clamp(min=0), r0.clamp(min=0), i != 0


def cmd_train(args):
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(x for x in glob.glob(f"{args.out}/data_*.npz") if ".tmp" not in x)
    if not files:
        raise SystemExit("LỖI: không có dữ liệu để train")
    names = args.name.split(",")        # nhiều module học chung từng lô: latent của G3 chỉ phải tính một lần
    specs = {n: MODS[n] for n in names}
    depth = max(x.get("depth", 2) for x in specs.values())
    cols = {x: [] for x in (*KEYS, *(("line",) if depth > 2 else ()), "p", "known", "best", "g")}
    for x in files:
        with np.load(x) as z:
            for c in cols:
                v = z[c]
                if c in KEYS[:6]:
                    v = v[:, :1 + depth * K]
                cols[c].append(v)
    if cols["mask"][0].shape[1] < 1 + depth * K:
        raise SystemExit("LỖI: dữ liệu không đủ sâu, tạo lại với --depth 6")
    data = {c: torch.from_numpy(np.concatenate(v)) for c, v in cols.items()}
    keep = (data["aid"] >= 0).sum(1) >= 2
    data = {c: v[keep] for c, v in data.items()}
    tune = data["g"] < TUNE
    i_tr, i_tu = (~tune).nonzero().squeeze(1), tune.nonzero().squeeze(1)
    known = data["known"][data["aid"] >= 0].float().mean()
    print(f"[{args.name}] {len(i_tr)} mẫu train, {len(i_tu)} mẫu chỉnh | {known:.0%} nước có điểm Stockfish trực tiếp", flush=True)
    if not len(i_tr) or not len(i_tu):
        raise SystemExit("LỖI: thiếu dữ liệu")
    latent = any(n != "scalar" for n in names)
    model = None
    cfg_d = 8
    amp, amp_dtype = False, torch.float16
    if latent:
        model, s, _ = load_search(args)
        amp, amp_dtype, cfg_d = s.amp, s.amp_dtype, model.cfg.d_model
    use_hist = s.use_history if latent else True
    nets, emas, opts = {}, {}, {}
    for n in names:
        torch.manual_seed(0)
        nets[n] = Rethinker(d_model=cfg_d if n != "scalar" else 8, k=K, **{"d": 256, **specs[n]}).to(dev)
        emas[n] = copy.deepcopy(nets[n]).eval().requires_grad_(False)
        opts[n] = torch.optim.AdamW(nets[n].parameters(), lr=args.lr, weight_decay=0.05)
        print(f"[{n}] {sum(x.numel() for x in nets[n].parameters()) / 1e6:.2f}M tham số", flush=True)
    share = lambda b: module_latents(model, b, 1 + depth * K, use_hist, amp_dtype if amp else None) if latent else None
    bs = args.batch
    per = max(1, len(i_tr) // bs)
    total, step, t0 = per * args.epochs, 0, time.time()

    def batch(idx):
        b = {c: data[c][idx].to(dev, non_blocking=True) for c in cols if c not in ("g", "known")}
        return b

    def evaluate():
        outs = {n: {x: [] for x in ("l", "b", "p", "best")} for n in names}
        with torch.no_grad():
            for i in range(0, len(i_tu), 64):
                b = batch(i_tu[i:i + 64])
                z = share(b)
                for n, out in outs.items():
                    out["l"].append(run_module(emas[n], model, b, use_hist, amp_dtype if amp else None, z))
                    out["b"].append(base_logits(b["stat"], b["aid"]))
                    out["p"].append(b["p"])
                    out["best"].append(b["best"])
        return {n: best_margin({x: torch.cat(v) for x, v in out.items()}) for n, out in outs.items()}

    def best_margin(o):
        best = None
        for m in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
            r, r0, ch = regret_at(o["l"], o["b"], o["p"], o["best"], m)
            x = {"margin": m, "regret": float(r.mean()), "base": float(r0.mean()), "changed": float(ch.float().mean()),
                 "better": float((r < r0 - 0.005).float().mean()), "worse": float((r > r0 + 0.005).float().mean())}
            if best is None or x["regret"] < best["regret"]:
                best = x
        return best

    pick, ep, last = {}, 0, t0
    gen = torch.Generator().manual_seed(0)
    while step < total:
        [x.train() for x in nets.values()]
        perm = i_tr[torch.randperm(len(i_tr), generator=gen)]
        run, nb = dict.fromkeys(names, 0.0), 0
        for i in range(per):
            frac = step / total
            lr = args.lr * min(1.0, (step + 1) / min(300, max(1, total // 10))) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * frac)))
            b = batch(perm[i * bs:(i + 1) * bs])
            z = share(b)
            for n, net in nets.items():
                opt = opts[n]
                for pg in opt.param_groups:
                    pg["lr"] = lr
                loss, er = target_loss(run_module(net, model, b, use_hist, amp_dtype if amp else None, z), b["p"], b["best"], b["aid"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if not torch.isfinite(gn):
                    raise SystemExit("LỖI: gradient không hữu hạn")
                opt.step()
                with torch.no_grad():
                    w = min(0.998, (step + 1) / (step + 10))
                    for a, c in zip(emas[n].parameters(), net.parameters()):
                        a.lerp_(c, 1 - w)
                run[n] += float(loss.detach())
            step, nb = step + 1, nb + 1
            if time.time() - last > 120:
                last = time.time()
                print(f"[{args.name}] bước {step}/{total} | loss {' '.join(f'{v / nb:.4f}' for v in run.values())} | còn ~{(last - t0) / step * (total - step) / 60:.0f} phút", flush=True)
        ep += 1
        for n, e in evaluate().items():
            print(f"[{n}] epoch {ep}/{args.epochs} | loss {run[n] / nb:.4f} | tập chỉnh: regret {e['base']:.4f} -> {e['regret']:.4f} "
                  f"(margin {e['margin']}, đổi {e['changed']:.1%}: tốt hơn {e['better']:.1%}, kém hơn {e['worse']:.1%})", flush=True)
            if n not in pick or e["regret"] < pick[n]["regret"]:
                pick[n] = {**e, "epoch": ep}
                torch.save({"args": emas[n].args, "model": emas[n].state_dict(), "tune": pick[n], "play": {"margin": e["margin"]}}, f"{args.out}/mod_{n}.tmp")
    for n in names:
        os.replace(f"{args.out}/mod_{n}.tmp", f"{args.out}/mod_{n}.pt")
        print(f"[{n}] Xong sau {(time.time() - t0) / 60:.0f} phút, giữ epoch {pick[n]['epoch']}", flush=True)


# ------------------------------------------------------------------ thi
EXAM = ("latent", "scalar", "brain")
VARIANTS = ("base", *(f"final_{x}" for x in EXAM), *(f"mid_{x}" for x in EXAM), "mid_visits")


def cmd_exam(args):
    from chess_wm.rethink import load_rethinker
    k, n = map(int, args.shard.split("/"))
    with gzip.open(f"{ROOT}/positions/g4_probe.jsonl.gz", "rt", encoding="utf-8") as f:
        recs = [r for r in map(json.loads, f) if r["part"] == "rand"][:args.limit or None][k::n]
    done = read_jsonl(f"{args.out}/search_*.jsonl")
    recs = [r for r in recs if r["id"] not in done]
    _, s, dev = load_search(args)
    mods = {x: load_rethinker(f"{args.out}/mod_{x}.pt", dev) for x in EXAM}
    # Giá của một lần nghĩ lại, tính ra nodes trên máy này khi đánh MỘT ván
    b0 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
    s.search([b0], movetime=1.0)
    s.clear_cache()
    r = s.search([b0], movetime=1.0)[0]
    nps = r.stats.nodes / r.stats.seconds
    read = lambda x: s.pool.read(K, mods[x][0].depth if x in mods else 2)
    costs = {}
    for x in EXAM:
        for j in range(13):
            if j == 3:
                t = time.time()
            s.rethink_logits(read(x), mods[x][0])
        costs[x] = (time.time() - t) / 10
    cost = max(costs.values())      # bài thi: mọi bản chịu giá của bản đắt nhất
    # Phần ngân sách mất cho module. Sàn 3%: máy chơi thật là T4, chậm hơn A100
    frac = min(0.3, max(0.03, cost * nps / PLAY))
    play = max(SNAPS[1], round(PLAY * (1 - frac)))
    with open(f"{args.out}/cost_{k}.json", "w") as f:
        json.dump({"ms": cost * 1000, "nps": nps, "frac": frac, "nodes": play,
                   "by": {x: min(0.3, max(0.03, c * nps / PLAY)) for x, c in costs.items()}}, f)
    print(f"[{args.shard}] {len(recs)} thế | một lần nghĩ lại {cost * 1000:.0f} ms, search {nps:.0f} nodes/s "
          f"=> bên có module chỉ được {play} nodes, search thường {PLAY}", flush=True)
    t0 = last = time.time()
    with open_append(f"{args.out}/search_{k}.jsonl") as f:
        for i in range(0, len(recs), args.trees):
            part = recs[i:i + args.trees]
            pos = [pool_pos(board_of(r)) for r in part]
            rows = [{**r, "by": {}} for r in part]
            s.clear_cache()

            def put(name, change=None):
                for t, (row, res) in enumerate(zip(rows, s.pool.results())):
                    row["by"][name] = {"move": (change or {}).get(t, (res["move"],))[0]}
                    row["raw"] = res["raw_move"]
            s.pool.start(pos, play)
            s._run_pool()
            for x in EXAM:
                d = read(x)
                put(f"final_{x}", s.final_choice(d, s.rethink_logits(d, mods[x][0]), mods[x][1]["margin"]))
            s.pool.extend(PLAY)
            s._run_pool()
            put("base")
            for x in (*EXAM, "visits"):
                s.pool.start(pos, play // 2)
                s._run_pool()
                d = read(x)
                lg = s.rethink_logits(d, mods[x][0] if x in mods else None)
                s.pool.set_root_prior(s.new_prior(d, lg, args.mix))
                s.pool.extend(play if x != "visits" else PLAY)
                s._run_pool()
                put(f"mid_{x}")
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            if time.time() - last > 120:
                last = time.time()
                m = i + len(part)
                print(f"[{args.shard}] thi {m}/{len(recs)} thế | còn ~{(last - t0) / m * (len(recs) - m) / 60:.0f} phút", flush=True)


def cmd_pick(args):
    recs, grades = read_jsonl(f"{args.out}/search_*.jsonl"), read_jsonl(f"{args.out}/grades.jsonl")
    rows = []
    for i, g in grades.items():
        best = max(g["p"].values())
        rows.append({v: best - g["p"][recs[i]["by"][v]["move"]] for v in VARIANTS})
    if not rows:
        raise SystemExit("LỖI: chưa có thế nào được chấm")
    name = {"base": "search thường (mốc)", "final_latent": "cuối, đủ", "final_scalar": "cuối, chỉ số", "mid_latent": "giữa, đủ",
            "mid_scalar": "giữa, chỉ số", "final_brain": "cuối, 4.2b Brain", "mid_brain": "giữa, 4.2b Brain", "mid_visits": "giữa, không module"}
    print(f"\n=== {len(rows)} thế G3 chưa học, cùng thời gian, Stockfish 19 chấm ===")
    print(f"  {'cách':<22}{'regret':>9}{'so với mốc (95%)':>30}{'sai ≥5%':>10}{'tốt hơn':>10}{'kém hơn':>10}")
    out = {}
    for v in VARIANTS:
        diff = [r[v] - r["base"] for r in rows]
        lo, hi = boot(diff, mean)
        out[v] = {"regret": mean([r[v] for r in rows]), "diff": mean(diff), "ci": [lo, hi]}
        print(f"  {name[v]:<22}{out[v]['regret']:>9.4f}{f'{mean(diff):+.4f} ({lo:+.4f}..{hi:+.4f})':>30}"
              f"{mean([r[v] >= 0.05 for r in rows]):>10.1%}{mean([d < -0.005 for d in diff]):>10.1%}{mean([d > 0.005 for d in diff]):>10.1%}")
    best = min(VARIANTS[1:], key=lambda v: out[v]["diff"])
    ok = out[best]["diff"] < 0
    out["pick"] = best if ok else None
    with open(f"{args.out}/pick.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if not ok:
        print("=> KHÔNG cách nào chọn nước tốt hơn search thường trong cùng thời gian. Chặng 4.1 TRƯỢT, không cần đấu.")
        return
    mode, src = best.split("_")
    ck = {"model": None, "args": None, "play": {}} if src == "visits" else torch.load(f"{args.out}/mod_{src}.pt", map_location="cpu", weights_only=False)
    ck["play"] = {**ck["play"], "mode": mode, "frac": 0.5, "mix": args.mix}
    torch.save(ck, f"{args.out}/g4_module.pt")
    sure = out[best]["ci"][1] < 0
    print(f"=> Chọn cách '{name[best]}' để đấu. " + ("Tốt hơn vượt sai số." if sure else "Có tốt hơn nhưng còn trong sai số: phải đợi trận đấu."))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "exam", "pick"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--positions", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--hours", type=float, default=0, help="data: dừng tạo thêm sau ngần ấy giờ")
    ap.add_argument("--snaps", default="", help="data: chụp cây ở ngần này nodes, vd 400 (mặc định 400,1350)")
    ap.add_argument("--trees", type=int, default=32)
    ap.add_argument("--wdl-mix", type=float, default=0.5)
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--name", default="latent", help=f"module cần train, nhiều cái thì cách nhau dấu phẩy: {', '.join(MODS)}")
    ap.add_argument("--depth", type=int, default=2, help="data: đọc mỗi biến bao nhiêu nước (4.2 cần 6)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mix", type=float, default=0.75, help="mid: phần của module trong prior mới")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"data": cmd_data, "train": cmd_train, "exam": cmd_exam, "pick": cmd_pick}[args.cmd](args)


if __name__ == "__main__":
    main()
