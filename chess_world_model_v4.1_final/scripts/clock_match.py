"""
Model của mình (G3, bản trộn Leela...) đấu mạng Leela bằng ĐỒNG HỒ CẢ VÁN (mặc định 1+1). Hai bên dùng cùng bộ search Rust, cùng cách chia giờ của bot Lichess.

  python scripts/clock_match.py play --ckpt G3.pt --rethink g4_module.pt --out DIR --shard 0/2 [--tc 60+1 --games 200]
  python scripts/clock_match.py report --out DIR
Cần LEELA_ONNX, LEELA_INDEX. Mỗi tiến trình một GPU, mỗi lúc MỘT ván: bên đang đi được trọn GPU. Thời gian của module (nếu có) tính vào đồng hồ của mình. WDL mix mặc định 0.5.
Mỗi cặp ván 2k, 2k+1 chung khai cuộc k, đổi màu. Ván xong được ghi ngay vào games_*.jsonl; chạy lại thì bỏ qua ván đã có.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import time

import chess
import chess.pgn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lichess_bot import think_time  # noqa: E402

A, B = "G3+module", "Leela"


def play_game(engines, fen: str, a_white: bool, base: float, inc: float, max_plies: int = 400) -> dict:
    """engines = (A, B), mỗi bên là hàm (board, giây) -> (nước, số nodes). Điểm tính cho A."""
    board = chess.Board(fen)
    start = board.ply()
    clock, nodes, spent = [base, base], [0, 0], [0.0, 0.0]
    clks, score, why = [], None, ""
    while score is None:
        end = board.outcome(claim_draw=True)
        if end is not None:
            score = 0.5 if end.winner is None else float((end.winner == chess.WHITE) == a_white)
            why = end.termination.name
            break
        if len(clks) >= max_plies:
            score, why = 0.5, "PLY_CAP"
            break
        k = 0 if (board.turn == chess.WHITE) == a_white else 1
        t = time.perf_counter()
        mv, n = engines[k](board, think_time(clock[k], inc, board.ply() - start, 30.0))
        t = time.perf_counter() - t
        clock[k] -= t
        spent[k] += t
        nodes[k] += n
        if clock[k] <= 0:
            score = 0.5 if board.has_insufficient_material(not board.turn) else float(k)
            why = "TIME_" + (A, B)[k]
            break
        clock[k] += inc
        board.push(mv)
        clks.append(round(clock[k], 2))
    return {"fen": fen, "a_white": a_white, "score": score, "why": why, "moves": [m.uci() for m in board.move_stack], "clk": clks,
            "nodes": nodes, "spent": [round(x, 2) for x in spent]}


def read_games(out: str) -> dict:
    res = {}
    for p in sorted(glob.glob(f"{out}/games_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:      # dòng cuối bị cắt dở
                    continue
                res[r["g"]] = r
    return res


def cmd_play(args):
    import torch
    from chess_wm.grounded_search import GroundedPUCT
    from chess_wm.leela import LeelaNet
    from chess_wm.openings import load_openings
    from eval_arena import load_model
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k, n = map(int, args.shard.split("/"))
    base, inc = map(float, args.tc.split("+"))
    model = load_model(args.ckpt, dev)
    own = {a: float(b) for a, b in (x.split("=") for x in args.search_leela.split(",") if x)}
    mk = lambda **kw: GroundedPUCT(model, dev, vl_batch=args.vl_batch, syzygy_path=args.syzygy or None, backend="rust", **kw)
    global A
    A = args.name
    ss = [mk(wdl_mix=args.wdl_mix, rethink=args.rethink), mk(**own)]
    print(ss[0].pick_precision(), f"| {A} | WDL mix {args.wdl_mix} | module: {ss[0].rethink_play or 'không'}", flush=True)
    LeelaNet(os.environ["LEELA_ONNX"], os.environ["LEELA_INDEX"], threads=1, need_gpu=os.environ.get("LEELA_CPU") != "1").plug(ss[1], "leela")

    def engine(s):
        def go(board, sec):
            r = s.search([board], movetime=sec)[0]
            return r.move, r.stats.nodes
        return go
    engines = [engine(s) for s in ss]
    fens = load_openings("book")
    for name, e in zip((A, B), engines):        # làm nóng GPU, đo thời gian của module
        for f in fens[-4:]:
            t = time.time()
            m = e(chess.Board(f), 1.0)[1]
        print(f"[{args.shard}] {name}: {m / (time.time() - t):.0f} nodes/s", flush=True)
    done = read_games(args.out)
    t0 = time.time()
    with open(f"{args.out}/games_{k}.jsonl", "a", encoding="utf-8") as f:
        f.write("\n" if f.tell() else "")       # lần trước có thể bị ngắt giữa dòng
        for p in range(k, args.games // 2, n):
            if args.hours and time.time() - t0 > args.hours * 3600:
                print(f"[{args.shard}] Hết giờ, dừng", flush=True)
                break
            for g in (2 * p, 2 * p + 1):
                if g in done:
                    continue
                for s in ss:
                    s.clear_cache()
                r = {"g": g, **play_game(engines, fens[p % len(fens)], g % 2 == 0, base, inc, args.max_plies)}
                f.write(json.dumps(r) + "\n")
                f.flush()
                sc = [x["score"] for x in read_games(args.out).values()]
                print(f"[{args.shard}] ván {g + 1}: {A} {'Trắng' if r['a_white'] else 'Đen'} {('THUA', 'HÒA', 'THẮNG')[int(2 * r['score'])]} ({r['why']}, {len(r['clk'])} nửa nước, "
                      f"{sum(r['spent']):.0f}s) | {A} +{sc.count(1.0)} ={sc.count(0.5)} -{sc.count(0.0)}", flush=True)


def to_pgn(r: dict, tc: str) -> chess.pgn.Game:
    game = chess.pgn.Game()
    game.setup(chess.Board(r["fen"]))
    w = r["score"] if r["a_white"] else 1 - r["score"]
    for key, v in (("Event", f"{A} vs {B}"), ("Round", str(r["g"] + 1)), ("White", A if r["a_white"] else B), ("Black", B if r["a_white"] else A),
                   ("Result", {1: "1-0", 0: "0-1"}.get(w, "1/2-1/2")), ("TimeControl", tc), ("Termination", r["why"])):
        game.headers[key] = v
    node = game
    for u, c in zip(r["moves"], r["clk"]):
        node = node.add_variation(chess.Move.from_uci(u))
        node.set_clock(c)
    return game


def cmd_report(args):
    global A
    A = args.name
    from eval_arena import elo_diff, match_pairs, pair_ci
    rs = read_games(args.out)
    if not rs:
        raise SystemExit("LỖI: chưa có ván nào")
    with open(f"{args.out}/solo.pgn", "w", encoding="utf-8") as f:
        for g in sorted(rs):
            print(to_pgn(rs[g], args.tc), file=f, end="\n\n")
    sc = {g: r["score"] for g, r in rs.items()}
    v = list(sc.values())
    w, d, l = v.count(1.0), v.count(0.5), v.count(0.0)
    elo, ci = elo_diff(w, d, l)[0], pair_ci(match_pairs(sc))
    why = {}
    for r in rs.values():
        why[r["why"]] = why.get(r["why"], 0) + 1
    out = [f"{A} với {B}, {args.tc}, {len(v)} ván: thắng {w}, hòa {d}, thua {l} => {elo:+.0f} ±{ci:.0f} Elo cho {A}"
           + (f" => {A.upper()} MẠNH HƠN" if elo > ci else " => LEELA MẠNH HƠN" if elo < -ci else " => chưa phân biệt được")]
    for i, name in enumerate((A, B)):
        s = sum(r["spent"][i] for r in rs.values())
        out.append(f"  {name}: {sum(r['nodes'][i] for r in rs.values()) / max(s, 1e-9):.0f} nodes/s, {s / len(v):.0f} giây nghĩ mỗi ván, thua vì hết giờ {why.get('TIME_' + name, 0)}")
    out.append("  Kết thúc: " + ", ".join(f"{a}={b}" for a, b in sorted(why.items(), key=lambda x: -x[1])))
    print("\n" + "\n".join(out), flush=True)
    with open(f"{args.out}/tongket.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["play", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--rethink", default="")
    ap.add_argument("--wdl-mix", type=float, default=0.5)
    ap.add_argument("--name", default="G3+module", help="Tên bên mình trong PGN và tổng kết")
    ap.add_argument("--search-leela", default="", help="vd c_puct=3.0,policy_temp=1.36")
    ap.add_argument("--tc", default="60+1")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--vl-batch", type=int, default=32)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--syzygy", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"play": cmd_play, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
