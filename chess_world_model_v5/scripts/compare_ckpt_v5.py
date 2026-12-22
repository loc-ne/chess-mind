"""So nhanh một checkpoint v5 với v5_main (mốc đã tính sẵn trong scripts/data/compare_v5.npz, không cần file v5_main hay val.npy).

    python scripts/compare_ckpt_v5.py ~/Downloads/ckpt_best.pt --sf /đường/dẫn/stockfish

Phần 1 (val): 4.800 thế t91c. Loss policy, top1, và value so với điểm Leela (nhãn q, KHÔNG phải kết quả ván).
Phần 2 (nuoc): 1.429 thế (1.165 từ ván thật của bot), policy trần không search. Chỗ hai model đi khác nhau thì Stockfish chấm cả hai nước.
Số ± và [..] là khoảng 95%. Âm = checkpoint mới tốt hơn (trừ top1: dương là tốt). Không phải Elo: chốt bằng scripts/duel_v5.py.
"""
import argparse
import os
import sys

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import train_v5 as T  # noqa: E402
from chess_v5.t80 import unpack_ctx  # noqa: E402
from search_v5 import PUCTv5  # noqa: E402


def line(name, unit, old, new):
    d = new - old
    print(f"  {name:34s} n={len(d):5d} | {unit} {old.mean():.4f} -> {new.mean():.4f} | {d.mean():+.4f} ±{1.96 * d.std() / len(d) ** .5:.4f}")


@torch.no_grad()
def part_val(e, D, dev, bs):
    rows, ce, hit, W, pc, gap = D["rows"], [], [], [], [], []
    for i in range(0, len(rows), bs):
        b = T.attach_rust_features(unpack_ctx(torch.from_numpy(rows[i:i + bs]).to(dev), q_mix=1.0), e.cfg)
        o = T.forward_model_from_batch(e.model, b, e.cfg, training=False, return_aux=False)
        lp = F.log_softmax(o["policy_logits"].float(), -1)
        pi = b["pi"] * (b["aids"] >= 0)
        s = pi.sort(1, descending=True)[0]
        ce.append(-(pi * lp.gather(1, b["aids"].clamp(min=0))).sum(1).cpu())
        hit.append((lp.argmax(-1) == b["aids"][:, 0]).float().cpu())
        W.append(torch.softmax(o["wdl_logits"].float(), -1).cpu())
        pc.append((b["board"] > 0).flatten(1).sum(1).cpu())
        gap.append((s[:, 0] - s[:, 1]).cpu())
    ce, hit, W, pc, gap = (torch.cat(x).numpy() for x in (ce, hit, W, pc, gap))
    print("== VAL: policy (loss: âm là tốt; top1: dương là tốt)")
    for n, k in (("tất cả", pc > 0), ("val khó (nước 1 hơn hẳn, >= 8 quân)", (gap >= .4) & (pc >= 8)), ("16-25 quân", (pc >= 16) & (pc <= 25))):
        line(n, "loss", D["old"][k, 0], ce[k])
        line(n, "top1", D["old"][k, 1], hit[k])
    vi = D["vi"]
    y = unpack_ctx(torch.from_numpy(rows[vi]), q_mix=1.0)["wdl"].numpy()
    et = y[:, 0] + y[:, 1] / 2
    err = lambda w: np.abs(w[:, 0] + w[:, 1] / 2 - et)
    mid = (pc[vi] >= 16) & (pc[vi] <= 25)
    print("== VAL: value, lệch so với điểm Leela (âm là tốt)")
    for n, k in (("16-25 quân", mid), ("16-25 quân, đang hơn/kém nhẹ", mid & (np.abs(et - .5) > .05) & (np.abs(et - .5) < .25)), ("còn lại", ~mid)):
        line(n, "lệch", err(D["w_old"])[k], err(W[vi])[k])


def part_moves(e, D, sf_path, threads, nodes, bs):
    B = [chess.Board(str(f)) for f in D["fen"]]
    new = []
    for i in range(0, len(B), bs):
        new += [r[0][int(np.argmax(r[1][:len(r[0])]))] for r in e.evaluate(B[i:i + bs])]
    old = [chess.Move.from_uci(str(m)) for m in D["mv_old"]]
    d, sf = np.zeros(len(B)), chess.engine.SimpleEngine.popen_uci(sf_path)
    try:
        sf.configure({"Threads": threads, "Hash": 256})

        def win(b, m):   # điểm thắng 0..100 sau nước m
            s = sf.analyse(b, chess.engine.Limit(nodes=nodes), root_moves=[m], game=object())["score"]
            return 100 / (1 + np.exp(-s.pov(b.turn).score(mate_score=2000) / 150))
        for i, b in enumerate(B):
            if old[i] != new[i]:
                d[i] = win(b, old[i]) - win(b, new[i])   # > 0: bản mới mất nhiều hơn
    finally:
        sf.quit()
    diff = np.array([a != b for a, b in zip(old, new)])
    print("== NƯỚC ĐI, policy trần, Stockfish chấm (mất điểm: âm là bản mới tốt hơn)")
    for n, k in (("tất cả", D["game"] >= 0), ("thế từ ván thật của bot", D["game"] < 10000)):
        x, g, r = d[k], D["game"][k], np.random.default_rng(0)
        ix = [np.where(g == u)[0] for u in np.unique(g)]   # lấy mẫu lại theo VÁN
        bt = [x[np.concatenate([ix[j] for j in r.integers(0, len(ix), len(ix))])].mean() for _ in range(1000)]
        print(f"  {n}: {len(x)} thế, khác nước {diff[k].sum()} | {x.mean():+.3f} [{np.quantile(bt, .025):+.3f}..{np.quantile(bt, .975):+.3f}]"
              f" | mới hay hơn {(x < -1).sum()}, cũ hay hơn {(x > 1).sum()} | cú sai nặng: cũ {(x <= -8).sum()}, mới {(x >= 8).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--sf", default="stockfish", help="Đường dẫn Stockfish")
    ap.add_argument("--part", choices=("all", "val", "nuoc"), default="all")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--sf-nodes", type=int, default=200_000)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    print(f"{a.ckpt}: bước {c.get('step')} | val lúc train: {c.get('val')} | chạy trên {dev}")
    print("mốc v5_main: ce_policy 1.7581, ce_wdl 0.5706, top1 0.6002")
    del c
    D = dict(np.load(os.path.join(HERE, "data", "compare_v5.npz")))
    e = PUCTv5(a.ckpt, device=dev, vl_batch=4)
    if a.part != "nuoc":
        part_val(e, D, dev, a.bs)
    if a.part != "val":
        part_moves(e, D, a.sf, a.threads, a.sf_nodes, a.bs)


if __name__ == "__main__":
    main()
