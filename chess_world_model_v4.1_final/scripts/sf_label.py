"""
G2 bước 2 — chọn thế cờ, chấm bằng Stockfish MultiPV, xuất parquet golden-3 (spec §5.2, §5.3).

  python scripts/sf_label.py --games DIR_GAMES --out DIR_ROUND --builder chess_wm_builder --labels 100000 \\
      --stockfish /content/sf17/stockfish_best --sf-nodes 250000

Chọn thế (selected.jsonl, tất định theo seed):
  * 40% ngẫu nhiên: bắt được lỗi mà cả trực giác lẫn search cùng không thấy, và là mẫu KHÔNG thiên lệch để đo regret.
  * 60% theo ưu tiên: search đổi ý so với trực giác (a0 != aM) + |q sau search - v thô|.
  * Hai thế được chọn trong cùng ván cách nhau >= 2 nửa nước: mỗi mẫu đã train cả 6 nước PV tiếp theo, thế liền kề gần trùng.
  * Tách train/val theo KHAI CUỘC (không theo thế): hai ván cùng khai cuộc không bao giờ nằm ở hai phía.

Nhãn (labels.jsonl, cùng định dạng lichess_db_eval + thông tin của model):
  * MultiPV 4 với số node cố định (chi phí mỗi thế như nhau), gửi đủ lịch sử nước đi.
  * Nước của trực giác (a0) và của search (aM) nếu ngoài top 4 được chấm riêng bằng `searchmoves` rồi thêm vào MultiPV.
    Nhờ đó mẫu luôn cho biết nước MODEL ĐỊNH ĐI tệ hơn bao nhiêu, và Off-PV là đòn trừng phạt chính lỗi đó.
Chạy lại cùng lệnh => bỏ qua các thế đã chấm.

Chấm phụ trên máy khác (không cần builder): máy chính chấm từ đầu selected.jsonl, máy phụ chấm từ cuối lên:
  python scripts/sf_label.py --label-only --selected selected.jsonl --out DIR --labels-name labels_laptop.jsonl \\
      --stockfish SF [--max-new 50000]
Rồi chép labels_laptop.jsonl vào thư mục vòng: máy chính đọc mọi labels*.jsonl nên bỏ qua các thế đó.
"""
from __future__ import annotations
import argparse
import glob
import json
import math
import os
import random
import subprocess
import sys
import time
import zlib

import chess
import chess.engine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.collect_positions import read_jsonl  # noqa: E402

WIN_PROB_K = 0.00368208  # = chess_wm.losses.WIN_PROB_K = chess_wm_builder
K_STEPS = 6              # builder cần PV1 đủ 6 nửa nước (trừ khi ván kết thúc sớm hơn)
MULTIPV = 4


# ------------------------------------------------------------------ chọn thế
def priority(r: dict) -> float:
    flip = (0.5 + max(0.0, r["nM"] - r["n0"])) if r["a0"] != r["aM"] else 0.0
    return flip + min(abs(r["q"] - r["v"]), 0.25) / 0.25


def select(args) -> list:
    path = os.path.join(args.out, "selected.jsonl")
    if os.path.exists(path):
        recs = list(read_jsonl(path))
        print(f"Dùng lại {len(recs):,} thế đã chọn ({path})", flush=True)
        return recs
    cands, games = [], 0
    for p in sorted(glob.glob(os.path.join(args.games, "games_*.jsonl"))):
        for g in read_jsonl(p):
            games += 1
            b = chess.Board(g["start"])
            moves = g["moves"].split()
            by_i = {r["i"]: r for r in g["recs"]}
            split = "val" if zlib.crc32(g["start"].encode()) % 1000 < args.val_permille else "train"
            for i in range(len(moves) + 1):
                r = by_i.get(i)
                if r is not None:
                    cands.append({**r, "gid": g["gid"], "start": g["start"], "moves": " ".join(moves[:i]), "src": g["opp"],
                                  "split": split, "epd": b.epd()})
                if i < len(moves):
                    b.push_uci(moves[i])
    print(f"{games:,} ván, {len(cands):,} thế ứng viên", flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(cands)
    used_epd, used_ply, out = set(), {}, []

    def take(pool, part, limit):
        n = 0
        for r in pool:
            if n >= limit:
                break
            plies = used_ply.setdefault(r["gid"], set())
            if r["epd"] in used_epd or any(r["i"] + d in plies for d in (-1, 0, 1)):
                continue
            used_epd.add(r["epd"])
            plies.add(r["i"])
            out.append({**r, "part": part, "id": f"{r['gid']}:{r['i']}"})
            n += 1
        return n

    n_rand = take(cands, "rand", int(args.labels * args.random_frac))
    n_prio = take(sorted(cands, key=priority, reverse=True), "prio", args.labels - n_rand)
    rng.shuffle(out)  # dừng chấm sớm vẫn được một mẫu cân đối
    print(f"Chọn {len(out):,}: {n_rand:,} ngẫu nhiên + {n_prio:,} ưu tiên", flush=True)
    if len(out) < args.labels:
        print(f"  (ít hơn --labels {args.labels:,}: không đủ thế cách nhau >= 2 nước)", flush=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    return out


# ------------------------------------------------------------------ chấm (mỗi tiến trình một engine)
_ENG, _CFG = None, None


def _open_engine():
    global _ENG
    _ENG = chess.engine.SimpleEngine.popen_uci(_CFG["stockfish"])
    _ENG.configure({"Threads": 1, "Hash": _CFG["hash"]})


def _init(cfg: dict):
    global _CFG
    _CFG = cfg
    _open_engine()


def _entry(info) -> dict:
    s = info["score"].white()  # lichess_db_eval: điểm theo góc nhìn Trắng
    e = {"mate": s.mate()} if s.is_mate() else {"cp": s.score()}
    e["line"] = " ".join(m.uci() for m in info["pv"])
    return e


def _extend_pv(board: chess.Board, pv: list, nodes: int) -> list:
    """PV của Stockfish đôi khi ngắn hơn 6 nước (bị cắt bởi bảng băm): chạy tiếp từ cuối PV."""
    b = board.copy()
    for m in pv:
        b.push(m)
    for _ in range(3):
        if len(pv) >= K_STEPS or not any(b.generate_legal_moves()) or b.is_insufficient_material():
            break
        more = _ENG.analyse(b, chess.engine.Limit(nodes=nodes)).get("pv") or []
        if not more:
            break
        for m in more:
            b.push(m)
        pv = pv + more
    return pv


def _label(r: dict):
    try:
        b = chess.Board(r["start"])
        for u in r["moves"].split():
            b.push_uci(u)
        nodes = _CFG["nodes"]
        infos = _ENG.analyse(b, chess.engine.Limit(nodes=nodes), multipv=MULTIPV)
        infos = [i for i in infos if i.get("pv") and "score" in i]
        if len(infos) < 2:
            return None
        depth, knodes = infos[0].get("depth", 0), infos[0].get("nodes", nodes) // 1000
        if not infos[0]["score"].is_mate():
            infos[0]["pv"] = _extend_pv(b, list(infos[0]["pv"]), nodes // 10)
        seen = {i["pv"][0].uci() for i in infos}
        extra = [chess.Move.from_uci(u) for u in dict.fromkeys((r["a0"], r["aM"])) if u not in seen]
        if extra:  # cùng số node mỗi biến như lượt MultiPV chính
            ex = _ENG.analyse(b, chess.engine.Limit(nodes=nodes * len(extra) // MULTIPV), root_moves=extra,
                              multipv=len(extra))
            infos += [i for i in ex if i.get("pv") and "score" in i]
        return {"fen": b.epd(), "evals": [{"depth": depth, "knodes": knodes, "pvs": [_entry(i) for i in infos]}],
                **{k: r[k] for k in ("id", "part", "split", "src", "v", "q", "a0", "aM", "start", "moves")}}
    except chess.engine.EngineError:
        return None
    except chess.engine.EngineTerminatedError:
        _open_engine()
        return None


def read_labels(out_dir: str) -> dict:
    """Gộp nhãn của mọi máy (labels.jsonl, labels_*.jsonl) theo id."""
    return {l["id"]: l for p in sorted(glob.glob(os.path.join(out_dir, "labels*.jsonl"))) for l in read_jsonl(p)}


def label(args, recs: list):
    import multiprocessing as mp
    path = os.path.join(args.out, args.labels_name)
    done = set(read_labels(args.out))
    if os.path.exists(path):
        with open(path, "rb+") as f:  # dòng cuối bị cắt: xuống dòng để không dính vào dòng mới
            if f.seek(0, 2) > 0:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")
    todo = [r for r in recs if r["id"] not in done]
    if args.label_only:
        todo.reverse()
    if args.max_new:
        todo = todo[:args.max_new]
    print(f"Đã chấm {len(done):,}, còn {len(todo):,} thế", flush=True)
    if not todo:
        return
    n = args.workers or (os.cpu_count() or 1)
    cfg = {"stockfish": args.stockfish, "nodes": args.sf_nodes, "hash": 64}
    t0 = last = time.time()
    ok = fail = 0
    with mp.get_context("spawn").Pool(n, initializer=_init, initargs=(cfg,)) as pool, open(path, "a", encoding="utf-8") as f:
        for i, res in enumerate(pool.imap_unordered(_label, todo, chunksize=2), 1):
            if res is None:
                fail += 1
            else:
                ok += 1
                f.write(json.dumps(res) + "\n")
            if time.time() - last >= 60:
                last = time.time()
                f.flush()
                rate = i / (last - t0)
                print(f"  {len(done) + i:,}/{len(recs):,} | {rate:.1f} thế/s | còn ~{(len(todo) - i) / rate / 60:.0f} phút",
                      flush=True)
    print(f"Chấm xong: +{ok:,} (lỗi/bỏ {fail}) trong {time.time() - t0:.0f}s", flush=True)
    if ok == 0:
        raise SystemExit("LỖI: không chấm được thế nào")


# ------------------------------------------------------------------ báo cáo + parquet
def _p(entry: dict, white: bool) -> float:
    if "mate" in entry:
        return 1.0 if (entry["mate"] > 0) == white else 0.0
    cp = entry["cp"] if white else -entry["cp"]
    return 1.0 / (1.0 + math.exp(-WIN_PROB_K * cp))


def report(labels: list):
    """Regret = Stockfish cho biết nước đã chọn kém nước tốt nhất bao nhiêu (xác suất thắng)."""
    groups: dict = {}
    for l in labels:
        white = l["fen"].split()[1] == "w"
        p = {e["line"].split()[0]: _p(e, white) for e in l["evals"][0]["pvs"]}
        best = max(p.values())
        first = l["evals"][0]["pvs"][0]["line"].split()[0]
        row = (best - p.get(l["a0"], min(p.values())), best - p.get(l["aM"], min(p.values())),
               l["a0"] == first, l["aM"] == first, abs(l["v"] - p[first]), abs(l["q"] - p[first]))
        for k in (l["part"], l["part"] + "/" + ("self" if l["src"] == "self" else "vs-SF")):
            groups.setdefault(k, []).append(row)
    print("\n=== Model so với nhãn Stockfish ===")
    print(f"  {'nhóm':<12} {'n':>7} | regret: trực giác  search | sai nặng (>0.10): trực giác  search | "
          f"trùng nước 1: trực giác  search | MAE value: thô  sau search")
    for k, rows in sorted(groups.items()):
        n = len(rows)
        m = [sum(r[j] for r in rows) / n for j in range(6)]
        big = [sum(r[j] > 0.10 for r in rows) / n for j in (0, 1)]
        print(f"  {k:<12} {n:>7,} | {m[0]:>17.4f} {m[1]:>7.4f} | {big[0]:>27.1%} {big[1]:>7.1%} | "
              f"{m[2]:>23.1%} {m[3]:>7.1%} | {m[4]:>14.4f} {m[5]:>11.4f}")
    print("  Nhóm 'rand' là mẫu không thiên lệch. 'prio' phải có regret trực giác cao hơn 'rand', nếu không ưu tiên vô ích.\n",
          flush=True)


def build(args, labels: list):
    for split in ("train", "val"):
        rows = [l for l in labels if l["split"] == split]
        d = os.path.join(args.out, f"parquet_{split}")
        raw = os.path.join(args.out, f"raw_{split}.jsonl")
        if not rows:
            raise SystemExit(f"LỖI: không có mẫu {split}")
        with open(raw, "w", encoding="utf-8") as f:
            for l in rows:
                f.write(json.dumps({"fen": l["fen"], "evals": l["evals"]}) + "\n")
        # Không pacing/diversity: phân phối đã được chọn ở trên. depth/knodes do --sf-nodes quyết định.
        p = subprocess.run([args.builder, raw, d, f"target={len(rows)}", "min_depth=1", "min_knodes=0", "pacing=0",
                            "diversity=0", f"val_permille={0 if split == 'train' else 1000}", "row_group=4096"],
                           capture_output=True, text=True, encoding="utf-8")
        os.remove(raw)
        if p.returncode not in (0, 2):  # 2 = ít mẫu hơn target vì bộ lọc: bình thường ở đây
            raise SystemExit(f"LỖI builder ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        m = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
        rej = {k: v for k, v in m["rejects"].items() if v}
        print(f"{split}: {m['counts']['total']:,}/{len(rows):,} mẫu -> {d} | loại: {rej}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--games")
    ap.add_argument("--out", required=True)
    ap.add_argument("--builder")
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--labels", type=int, default=100_000)
    ap.add_argument("--random-frac", type=float, default=0.4)
    ap.add_argument("--sf-nodes", type=int, default=250_000)
    ap.add_argument("--val-permille", type=int, default=60)
    ap.add_argument("--workers", type=int, default=0, help="0 = số CPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label-only", action="store_true", help="máy phụ: chỉ chấm, từ cuối danh sách lên")
    ap.add_argument("--selected", help="selected.jsonl cho --label-only")
    ap.add_argument("--labels-name", default="labels.jsonl")
    ap.add_argument("--max-new", type=int, default=0, help="chấm tối đa bấy nhiêu thế mới (0 = hết)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.label_only:
        if not args.selected:
            ap.error("--label-only cần --selected")
        label(args, list(read_jsonl(args.selected)))
        return
    if not args.games or not args.builder:
        ap.error("cần --games và --builder")
    label(args, select(args))
    labels = list(read_labels(args.out).values())
    report(labels)
    build(args, labels)


if __name__ == "__main__":
    main()
