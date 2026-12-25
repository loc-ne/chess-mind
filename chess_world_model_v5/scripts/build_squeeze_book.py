"""Dựng sách khai cuộc "siết" (Polyglot .bin) bằng chính v5: tránh cửa hòa kể cả khi ĐỐI THỦ chủ động né về cửa hòa.

Cây riêng cho bot cầm Trắng và cầm Đen, mở dần chỗ dễ gặp nhất:
  - lá: S = v + a * (1 - hòa) + b * (cặp tốt khóa nhau), v = W + 0.5D theo bot (head WDL của v5);
  - nút đối thủ: S = nửa trung bình theo policy (đi quen tay) + nửa nhỏ nhất trong các nước có policy >= 5% (cố né);
  - nút bot: S cao nhất trong các nước có v không kém nước v cao nhất quá --margin.
Nước nào vào sách đều được Stockfish chấm lại (--sf). Thế không có trong cây thì lấy từ --fallback (sách cũ).

  python scripts/build_squeeze_book.py --ckpt ckpt_best_infer.pt --sf stockfish --fallback openings/tcec_sharp_v5.bin --out openings/squeeze_v5.bin --minutes 10
"""
from __future__ import annotations
import argparse
import math
import os
import struct
import sys
import time

import chess
import chess.engine
import chess.polyglot

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def locked(b: chess.Board) -> int:
    black = b.pieces(chess.PAWN, chess.BLACK)
    return sum(1 for s in b.pieces(chess.PAWN, chess.WHITE) if s + 8 in black)


class N:
    __slots__ = ("b", "mine", "p", "kids", "leaf", "S", "v", "d", "reach")

    def __init__(self, b, mine, p):
        self.b, self.mine, self.p, self.kids, self.leaf, self.S, self.v, self.d, self.reach = b, mine, p, None, None, 0.0, 0.0, 0.0, 0.0


def backup(n: N, a) -> None:
    done = [k for k in (n.kids or {}).values() if k.leaf is not None]
    for k in done:
        backup(k, a)
    if not done or (n.mine and len(done) < len(n.kids)):  # nút bot: chỉ so khi mọi ứng viên đã được chấm
        n.S, n.v, n.d = n.leaf
    elif n.mine:
        k = max(ok_moves(n, a), key=lambda k: k.S)
        n.S, n.v, n.d = k.S, k.v, k.d
    else:
        w = sum(k.p for k in done)
        avg = [sum(k.p * getattr(k, f) for k in done) / w for f in ("S", "v", "d")]
        dodge = min((k for k in done if k.p >= 0.05), key=lambda k: k.S, default=None)
        n.S, n.v, n.d = avg if dodge is None else (0.5 * (x + y) for x, y in zip(avg, (dodge.S, dodge.v, dodge.d)))


def ok_moves(n: N, a) -> list:
    top = max(k.v for k in n.kids.values())
    return [k for k in n.kids.values() if k.v >= top - a.margin]


def shares(n: N, a) -> list:
    """[(con, phần)]: bot chia theo S trong 3 nước tốt nhất; đối thủ chia theo policy."""
    ks = list(n.kids.values())
    if n.mine:
        new = [k for k in ks if k.leaf is None]
        if new:
            return [(k, 1.0) for k in new]
        ks = sorted(ok_moves(n, a), key=lambda k: -k.S)[:3]
        w = [math.exp((k.S - ks[0].S) / a.temp) for k in ks]
    else:
        w = [k.p for k in ks]
    return [(k, x / sum(w)) for k, x in zip(ks, w)]


def grow(e, white: bool, minutes: float, a) -> N:
    root, t_end, count = N(chess.Board(), white, 1.0), time.time() + 60 * minutes, 0
    while time.time() < t_end:
        front, stack = [], [(root, 1.0)]
        if root.leaf is not None:
            backup(root, a)
        while stack:
            n, r = stack.pop()
            n.reach = r
            if n.leaf is None:
                front.append(n)
            elif n.kids:
                stack += [(k, r * x) for k, x in shares(n, a)]
        if not front:
            break
        front = sorted(front, key=lambda n: -n.reach)[:32]
        e.wdl.clear()
        out = e.evaluate([n.b for n in front])
        for n, (moves, p, *_), (w, d, l) in zip(front, out, list(e.wdl)):
            v = w + d / 2
            v = v if n.mine else 1 - v
            n.leaf = (v + a.win * (1 - d) + a.lock * locked(n.b), v, d)
            if n.b.ply() >= a.depth:
                continue
            c = sorted(zip(p, moves), key=lambda x: -x[0])
            c = [x for x in c if x[0] >= 0.03][:5 if n.mine else 6] or c[:1]
            n.kids = {}
            for q, m in c:
                b = n.b.copy()
                b.push(m)
                if b.legal_moves.count() > 1:
                    n.kids[m] = N(b, not n.mine, float(q))
        count += len(front)
    backup(root, a)
    print(f"  {'Trắng' if white else 'Đen'}: {count} thế; gốc v {root.v:.3f}, hòa {root.d:.3f}", flush=True)
    return root


def entries(root: N, a) -> dict:
    """{khóa thế: (Board, {nước: trọng số thô})} cho mọi nút bot có đủ ứng viên đã chấm."""
    out, stack = {}, [root]
    while stack:
        n = stack.pop()
        if not n.kids:
            continue
        if not n.mine:
            stack += [k for k in n.kids.values() if k.leaf is not None]
            continue
        if any(k.leaf is None for k in n.kids.values()):
            continue
        ks = sorted(ok_moves(n, a), key=lambda k: -k.S)[:3]
        key = chess.polyglot.zobrist_hash(n.b)
        if key not in out:
            out[key] = (n.b, {k.b.peek(): math.exp((k.S - ks[0].S) / a.temp) for k in ks})
        stack += ks
    return out


def verify(book: dict, a) -> None:
    """Bỏ nước mà Stockfish chấm dưới ngưỡng, hoặc kém nước tốt nhất của SF quá --sf-loss."""
    eng, cut, gone = chess.engine.SimpleEngine.popen_uci(a.sf), 0, 0
    eng.configure({"Threads": a.threads, "Hash": 128})
    lim = chess.engine.Limit(nodes=a.sf_nodes)
    cp = lambda info, c: info["score"].pov(c).score(mate_score=10000)
    for key, (b, ms) in list(book.items()):
        best = cp(eng.analyse(b, lim), b.turn)
        floor = max(-15 if b.turn == chess.WHITE else -65, best - a.sf_loss)
        if best < floor:
            floor = best - 10  # đã kém sẵn (lỡ vào thế xấu): chỉ giữ nước gần tốt nhất
        infos = eng.analyse(b, lim, multipv=len(ms), root_moves=list(ms))
        score = {i["pv"][0]: cp(i, b.turn) for i in infos if i.get("pv")}
        for m in list(ms):
            if score.get(m, -10000) < floor:
                del ms[m]
                cut += 1
        if not ms:
            del book[key]
            gone += 1
    eng.quit()
    print(f"  Stockfish bỏ {cut} nước; {gone} thế không còn nước nào (rơi về sách cũ hoặc tự nghĩ)", flush=True)


def poly_move(b: chess.Board, m: chess.Move) -> int:
    to = m.to_square
    if b.is_castling(m):  # Polyglot: vua ăn xe
        to = chess.square(7 if chess.square_file(to) == 6 else 0, chess.square_rank(to))
    return to | m.from_square << 6 | ((m.promotion - 1) << 12 if m.promotion else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sf", default="", help="đường dẫn Stockfish; bỏ trống = không kiểm")
    ap.add_argument("--fallback", default="", help="sách cũ, dùng cho thế không có trong cây")
    ap.add_argument("--minutes", type=float, default=10, help="tổng thời gian v5 dựng cây (cả hai màu)")
    ap.add_argument("--depth", type=int, default=18, help="nửa nước, khớp --book-depth của bot")
    ap.add_argument("--margin", type=float, default=0.02, help="được kém nước v cao nhất bao nhiêu")
    ap.add_argument("--win", type=float, default=0.15, help="thưởng cho 1 - P(hòa)")
    ap.add_argument("--lock", type=float, default=0.004, help="thưởng mỗi cặp tốt khóa nhau")
    ap.add_argument("--temp", type=float, default=0.01)
    ap.add_argument("--sf-nodes", type=int, default=300_000)
    ap.add_argument("--sf-loss", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    from search_v5 import PUCTv5
    torch.set_num_threads(a.threads)
    e = PUCTv5(a.ckpt)
    e.wdl, run = [], e._run_model

    def keep_wdl(*x):
        out, ext = run(*x)
        e.wdl.extend(torch.softmax(out["wdl_logits"].float(), -1).tolist())
        return out, ext
    e._run_model = keep_wdl
    book = {}
    for white in (True, False):
        for k, x in entries(grow(e, white, a.minutes / 2, a), a).items():
            book.setdefault(k, x)
    print(f"  {len(book)} thế trong cây", flush=True)
    if a.sf:
        verify(book, a)
    rows = []
    for key, (b, ms) in book.items():
        top = max(ms.values())
        rows += [(key, poly_move(b, m), max(1, round(1000 * w / top))) for m, w in ms.items() if w / top >= 0.02]
    if a.fallback:
        with chess.polyglot.open_reader(a.fallback) as r:
            old = [(x.key, x.raw_move, x.weight) for x in r if x.key not in book]
        rows += old
        print(f"  thêm {len(old)} mục từ sách cũ", flush=True)
    rows.sort(key=lambda r: (r[0], -r[2]))
    with open(a.out, "wb") as f:
        for key, m, w in rows:
            f.write(struct.pack(">QHHI", key, m, w, 0))
    with chess.polyglot.open_reader(a.out) as r:  # đọc lại: mọi nước phải hợp lệ
        for b, ms in book.values():
            got = {x.move for x in r.find_all(b)}
            assert got and got <= set(b.legal_moves), b.fen()
    print(f"Đã ghi {a.out}: {len(rows)} mục", flush=True)


if __name__ == "__main__":
    main()
