"""
G2 bước 1 — Actor: puct chơi nhiều ván, ghi lại thế cờ model phải quyết định (spec §5.1).

  python scripts/collect_positions.py --ckpt CKPT --out DIR --openings "/content/data_gold_v4/train_*.parquet" \\
      --positions 300000 --nodes 160 --workers 11 --stockfish /content/sf17/stockfish_best --syzygy /content/syzygy

  * Mỗi worker là một tiến trình (search bị giới hạn bởi CPU Python) chạy `--parallel` ván chung batch GPU.
  * 2 loại ván: tự chơi, và đấu Stockfish đủ sức với số node cố định (mạnh, không cố tình đi sai như UCI_Elo).
  * Khai cuộc là thế cờ thật lấy từ golden; `--temp-plies` nước đầu chọn ngẫu nhiên theo lượt thăm để ván không lặp.
  * Chỉ ghi thế model có thể học được: không phải nước duy nhất, >= 5 quân, chưa lặp, đồng hồ 50 nước < 60
    (Encoder không thấy lịch sử, nên nhãn phụ thuộc lịch sử chỉ là nhiễu), chưa ngã ngũ.
  * Mỗi dòng JSONL là một ván (FEN đầu + mọi nước đi + bản ghi từng thế), đủ để dựng lại lịch sử cho G3.
  * Chạy lại cùng lệnh => đếm số thế đã có trong DIR và chỉ thu phần còn thiếu.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # nhiều tiến trình: mỗi tiến trình 1 luồng CPU

import chess
import chess.engine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAX_PLIES = 240
SKIP_FIRST_PLIES = 2      # thế ngay sau khai cuộc golden: PV của golden đã phủ
DECIDED_Q = 0.97          # q gốc vượt ngưỡng này...
DECIDED_STREAK = 4        # ...trong ngần này lượt của model liên tiếp => xử thắng/thua, dừng ván
SF_NODES = (8_000, 25_000, 80_000)


def read_jsonl(path: str):
    """Bỏ qua dòng hỏng (dòng cuối bị cắt khi runtime ngắt)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def count_positions(out_dir: str) -> int:
    return sum(len(g["recs"]) for p in glob.glob(os.path.join(out_dir, "games_*.jsonl")) for g in read_jsonl(p))


class Game:
    __slots__ = ("gid", "start", "board", "opp", "model_color", "recs", "streak", "result", "ply")

    def __init__(self, gid: str, start: str, opp: str, model_color):
        self.gid, self.start, self.opp, self.model_color = gid, start, opp, model_color
        self.board = chess.Board(start)
        self.recs = []
        self.streak = 0
        self.result = None
        self.ply = 0

    def model_to_move(self) -> bool:
        return self.model_color is None or self.board.turn == self.model_color

    def check_end(self) -> bool:
        b = self.board
        if self.result is not None:
            return True
        if b.is_checkmate():
            self.result = "0-1" if b.turn == chess.WHITE else "1-0"
        elif (not any(b.generate_legal_moves()) or b.is_insufficient_material() or b.halfmove_clock >= 100
              or b.is_repetition(3)):
            self.result = "1/2-1/2"
        elif self.ply >= MAX_PLIES:
            self.result = "*"
        return self.result is not None

    def to_json(self) -> str:
        return json.dumps({"gid": self.gid, "start": self.start, "opp": self.opp,
                           "model": None if self.model_color is None else ("w" if self.model_color else "b"),
                           "result": self.result or "*", "moves": " ".join(m.uci() for m in self.board.move_stack),
                           "recs": self.recs})


def on_search(g: Game, rr, temp_plies: int, rng: random.Random) -> chess.Move:
    """Ghi thế cờ (nếu hợp lệ) và chọn nước đi thật."""
    b = g.board
    if rr.source == "tablebase":  # <= 5 quân: kết quả đã biết chính xác, không còn gì để học
        win = rr.root_q > 0.75
        g.result = "1/2-1/2" if 0.25 < rr.root_q < 0.75 else ("1-0" if win == (b.turn == chess.WHITE) else "0-1")
        return rr.move
    if rr.source != "search":
        return rr.move
    q, v = rr.root_q, rr.root_v_raw
    g.streak = g.streak + 1 if (q >= DECIDED_Q or q <= 1.0 - DECIDED_Q) else 0
    if g.streak >= DECIDED_STREAK:
        g.result = "1-0" if (q > 0.5) == (b.turn == chess.WHITE) else "0-1"
        return rr.move
    if (g.ply >= SKIP_FIRST_PLIES and b.halfmove_clock < 60 and 0.04 < q < 0.96
            and chess.popcount(b.occupied) >= 5 and not b.is_repetition(2)):
        total = max(1, sum(rr.visits.values()))
        a0, am = rr.raw_move.uci(), rr.move.uci()
        g.recs.append({"i": g.ply, "v": round(v, 4), "q": round(q, 4), "a0": a0, "aM": am,
                       "n0": round(rr.visits.get(a0, 0) / total, 3), "nM": round(rr.visits.get(am, 0) / total, 3)})
    if g.ply < temp_plies:
        ms = list(rr.visits)
        return chess.Move.from_uci(rng.choices(ms, weights=[rr.visits[m] for m in ms])[0])
    return rr.move


def worker(args_d: dict, wid: int, target: int, counter, stop, t_start: float):
    args = argparse.Namespace(**args_d)
    import torch
    from chess_wm import ChessWorldModelV4, WorldModelConfig
    from chess_wm.grounded_search import GroundedPUCT
    from chess_wm.openings import load_openings

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    model = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    del ck
    model.to(device).eval()
    srch = GroundedPUCT(model, device, vl_batch=args.vl_batch, syzygy_path=args.syzygy or None, cache_size=200_000)

    run = f"{int(t_start):x}"
    rng = random.Random(f"{args.seed}-{run}-{wid}")
    openings = load_openings(args.openings, n=args.n_openings, seed=args.seed)
    eng = None
    if args.sf_frac > 0 and args.stockfish:
        eng = chess.engine.SimpleEngine.popen_uci(args.stockfish)
        eng.configure({"Threads": 1, "Hash": 32})
    n_started = 0

    def new_game() -> Game:
        nonlocal n_started
        n_started += 1
        start = rng.choice(openings)
        if eng is not None and rng.random() < args.sf_frac:
            return Game(f"{run}-{wid}-{n_started}", start, f"sf{rng.choice(SF_NODES)}", rng.random() < 0.5)
        return Game(f"{run}-{wid}-{n_started}", start, "self", None)

    out = open(os.path.join(args.out, f"games_{run}_{wid:02d}.jsonl"), "w", encoding="utf-8")
    slots = [new_game() for _ in range(args.parallel)]
    try:
        while not stop.is_set():
            for i, g in enumerate(slots):
                while g.check_end():
                    out.write(g.to_json() + "\n")
                    out.flush()
                    g = slots[i] = new_game()
            mine = [g for g in slots if g.model_to_move()]
            theirs = [g for g in slots if not g.model_to_move()]
            if mine:
                before = sum(len(g.recs) for g in mine)
                for g, rr in zip(mine, srch.search([g.board for g in mine], nodes=args.nodes)):
                    mv = on_search(g, rr, args.temp_plies, rng)
                    g.board.push(mv)
                    g.ply += 1
                with counter.get_lock():
                    counter.value += sum(len(g.recs) for g in mine) - before
                    if counter.value >= target:
                        stop.set()
            for g in theirs:
                mv = eng.play(g.board, chess.engine.Limit(nodes=int(g.opp[2:]))).move
                g.board.push(mv)
                g.ply += 1
    finally:
        for g in slots:  # ván dở vẫn có thế cờ dùng được
            if g.recs:
                out.write(g.to_json() + "\n")
        out.close()
        if eng is not None:
            eng.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--openings", required=True, help="glob parquet golden, file .epd, hoặc 'book'")
    ap.add_argument("--n-openings", type=int, default=20_000)
    ap.add_argument("--positions", type=int, default=300_000)
    ap.add_argument("--nodes", type=int, default=160)
    ap.add_argument("--vl-batch", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=28, help="Số ván song song mỗi worker")
    ap.add_argument("--workers", type=int, default=0, help="0 = số CPU - 1")
    ap.add_argument("--sf-frac", type=float, default=0.35, help="Tỉ lệ ván đấu Stockfish")
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--syzygy", default=None)
    ap.add_argument("--temp-plies", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import multiprocessing as mp
    os.makedirs(args.out, exist_ok=True)
    done = count_positions(args.out)
    target = args.positions - done
    print(f"Đã có {done:,}/{args.positions:,} thế", flush=True)
    if target <= 0:
        return
    ctx = mp.get_context("spawn")
    counter, stop = ctx.Value("q", 0), ctx.Event()
    n = args.workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    procs = [ctx.Process(target=worker, args=(vars(args), w, target, counter, stop, t0), daemon=True) for w in range(n)]
    for p in procs:
        p.start()
    print(f"{n} worker × {args.parallel} ván | {args.nodes} nodes/nước", flush=True)
    last, t_first = t0, None
    while any(p.is_alive() for p in procs):
        time.sleep(1)
        bad = [p for p in procs if p.exitcode not in (None, 0)]
        if bad:
            stop.set()
            for p in procs:
                p.join(60)
            raise SystemExit(f"LỖI: {len(bad)} worker chết (exit {bad[0].exitcode}); dữ liệu đã ghi vẫn giữ, chạy lại để tiếp")
        c = counter.value
        if t_first is None and c > 0:
            t_first = (time.time(), c)
        if time.time() - last >= 60 and t_first is not None and c > t_first[1]:
            last = time.time()
            rate = (c - t_first[1]) / (last - t_first[0])
            print(f"  {done + c:,}/{args.positions:,} thế | {rate:.0f} thế/s | còn ~{max(0, target - c) / rate / 60:.0f} phút",
                  flush=True)
    print(f"XONG: {count_positions(args.out):,} thế trong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
