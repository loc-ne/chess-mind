"""Chặng 4.2: PuctPool.read(k, 6) trả đúng các bàn cờ trên từng biến (đối chiếu python-chess); bản khởi tạo = nước của search, và học được."""
import os
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.features import build_features  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT, encode_inputs_fast  # noqa: E402
from chess_wm.rethink import Rethinker, base_logits, run_module  # noqa: E402

K, L = 4, 6
FENS = ["r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", "8/5pk1/6p1/8/3P4/5K2/6P1/8 w - - 0 1", "4k3/P6p/8/8/8/8/5PPP/4K2R w K - 0 1"]


def main():
    torch.manual_seed(1)
    cfg = WorldModelConfig(d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, n_dyn_layers=1, n_reason_layers=1, use_wdl=True)
    m = ChessWorldModelV4(cfg).eval().requires_grad_(False)
    s = GroundedPUCT(m, torch.device("cpu"), vl_batch=4, wdl_mix=0.5, c_puct=0.3, backend="rust")
    s.pool.start([(f, []) for f in FENS], 3000)
    s._run_pool()
    a, b = s.pool.read(K), s.pool.read(K, L)
    for k in ("board", "castling", "hist", "ep", "check", "mask"):
        assert np.array_equal(a[k], b[k][:, :1 + 2 * K]), k
    for c, (l, x) in {1: (0, 1), 5: (1, 0), 6: (1, 1)}.items():
        assert np.allclose(a["stat"][..., c], b["line"][:, :, l, x])
    t = {k: torch.from_numpy(v) for k, v in b.items() if k != "moves"}
    deep = 0
    for i, f in enumerate(FENS):
        sq, ru = build_features(*(t[k][i] for k in ("board", "castling", "ep", "check")))
        for j in range(K):
            pos = {chess.Board(f).fen(): chess.Board(f)}      # mọi thế có thể là thế hiện tại của biến
            for l in range(L):
                slot = 1 + l * K + j
                if not b["mask"][i, slot]:
                    assert not b["line"][i, j, l].any()
                    break
                nxt = {}
                for p in pos.values():
                    for mv in p.legal_moves:
                        if l == 0 and mv.uci() != b["moves"][i][j]:
                            continue
                        q = p.copy(stack=False)
                        q.push(mv)
                        x, y = encode_inputs_fast(q)
                        if np.array_equal(sq[slot].numpy(), x) and np.allclose(ru[slot].numpy(), y):
                            nxt[q.fen()] = q
                assert nxt, (f, j, l)
                pos = nxt
                deep += l >= 2
    assert deep > 10, deep
    for kw in ({}, {"depth": L}, {"depth": L, "brain": True}):
        n = Rethinker(d_model=64, k=K, d=32, heads=4, **kw)
        assert torch.allclose(run_module(n, m, t, True, None), base_logits(t["stat"], t["aid"]), atol=1e-4)
        opt, h = torch.optim.Adam(n.parameters(), lr=3e-3), []
        for _ in range(300):
            loss = torch.nn.functional.cross_entropy(run_module(n, m, t, True, None), torch.ones(len(FENS), dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0)
            opt.step()
            h.append(loss.item())
        print(kw, "loss", [round(x, 3) for x in h[::60]], round(h[-1], 3))
        assert h[-1] < 0.3 * h[0], (kw, h[0], h[-1])
        if kw.get("brain"):
            assert n.w_o.weight.abs().sum() > 0
    print(f"{deep} bàn cờ từ nước thứ 3 trở đi khớp python-chess\nPASS")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
