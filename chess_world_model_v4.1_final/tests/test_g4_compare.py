"""Dữ liệu và loss "so nước" (chess_wm/compare.py): đối chiếu với python-chess trên parquet thật. Dùng: test_g4_compare.py [file.parquet]"""
import math
import os
import sys
import tempfile

import chess
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.compare import K_SIB, CompareDataset, compare_loss, family, inputs  # noqa: E402
from chess_wm.grounded_search import encode_inputs_fast, move_to_aid  # noqa: E402

KW = 0.00368208


def sample_parquet() -> str:
    """Vài thế có MultiPV viết tay (đủ: nhập thành, bắt qua đường, chiếu hết, phong cấp, bên Đen)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = [
        ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq -", 20, "e1g1 e8c8 a1e1 c6d4", "e1c1 c5b4 a2a3", -5, "e1g1 e1c1 h2h3"),
        ("rnbqkbnr/ppp1pppp/8/8/3pP3/5N2/PPPP1PPP/RNBQKB1R b KQkq e3", -30, "d4e3 d2e3 g8f6 b1c3", "g8f6 e4e5 f6d5", -60, "d4e3 g8f6 c7c5 b8c6"),
        ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - -", 900, "a1a8", "g2g3 g7g6 a1a8", 500, "a1a8 g2g3"),
        ("8/P5k1/8/8/8/8/6K1/1r6 w - -", 300, "a7a8q b1b2 g2f3 b2b3", "g2f2 b1a1 a7a8q", -300, "a7a8q a7a8n g2f2"),
    ] * 40
    cols = dict(fen=[], pv_eval_cp=[], pv_is_mate=[], pv_moves=[], offpv_moves=[], offpv_eval_cp=[], offpv_is_mate=[], has_offpv_eval=[],
                soft_q_moves=[], soft_q_winp=[])
    for f, cp, pv, off, ocp, sq in rows:
        n = len(sq.split())
        ps = [1 / (1 + math.exp(-KW * (cp + (ocp - cp) * i / max(1, n - 1)))) for i in range(n)]
        for k, v in zip(cols, (f, cp, False, pv, off, ocp, False, True, sq, " ".join(f"{p:.4f}" for p in ps))):
            cols[k].append(v)
    path = os.path.join(tempfile.mkdtemp(), "train_0.parquet")
    t = pa.table(cols)
    for c in ("pv_eval_cp", "offpv_eval_cp"):
        t = t.set_column(t.column_names.index(c), c, t[c].cast(pa.int16()))
    pq.write_table(t, path, compression="zstd")
    return path


def main():
    import pyarrow.parquet as pq
    from chess_wm_loader import load_compare
    path = sys.argv[1] if len(sys.argv) > 1 else sample_parquet()
    src = {r["fen"]: r for r in pq.read_table(path).to_pylist()}
    d = load_compare(path, 0, K_SIB, 5)
    # Tra ngược gốc bằng bàn cờ
    key = {}
    for f, r in src.items():
        sq, ru = encode_inputs_fast(chess.Board(f + " 0 1" if len(f.split()) == 4 else f))
        key[sq.tobytes() + ru.tobytes()] = r
    t = {k: torch.from_numpy(v) for k, v in d.items()}
    n_board = n_deep = 0
    for i in range(min(400, len(d["count"]))):
        sq, ru = inputs({k: t[k][i] for k in ("board", "castling", "ep", "check")})
        r = key[sq[0].numpy().tobytes() + ru[0].numpy().tobytes()]
        root = chess.Board(r["fen"] + " 0 1" if len(r["fen"].split()) == 4 else r["fen"])
        lab = dict(zip(r["soft_q_moves"].split(), map(float, r["soft_q_winp"].split())))
        by = {move_to_aid(chess.Move.from_uci(u), root.turn == chess.BLACK): u for u in lab}

        def same(b, j):
            a, e = encode_inputs_fast(b)
            return np.array_equal(sq[j].numpy(), a) and np.allclose(ru[j].numpy(), e)
        for j in range(K_SIB):
            a = int(d["sib_act"][i, j])
            if a < 0:
                assert not d["mask"][i, 1 + j]
                continue
            u = by[a]
            assert abs(d["sib_p"][i, j] - lab[u]) < 1e-5
            b = root.copy()
            b.push_uci(u)
            over = b.is_checkmate() or b.is_stalemate() or b.is_insufficient_material()
            assert bool(d["mask"][i, 1 + j]) == (not over)
            if not over:
                assert same(b, 1 + j)
                if 0.01 < lab[u] < 0.99:
                    assert abs(1 / (1 + math.exp(-KW * d["cp"][i, 1 + j])) - (1 - lab[u])) < 1e-3
                n_board += 1
        for j, line, cp in ((K_SIB + 1, r["pv_moves"], r["pv_eval_cp"]), (K_SIB + 2, r["offpv_moves"], r["offpv_eval_cp"])):
            if d["mask"][i, j]:
                b, hit = root.copy(), 0
                mv = line.split()
                for x, u in enumerate(mv[:6]):
                    b.push_uci(u)
                    if x >= 1 and same(b, j):
                        sign = 1 if (x + 1) % 2 == 0 else -1
                        nxt = move_to_aid(chess.Move.from_uci(mv[x + 1]), b.turn == chess.BLACK) if x + 1 < len(mv) else -1
                        hit |= d["cp"][i, j] == sign * cp and d["act"][i, j] == nxt
                assert hit
                n_deep += 1
    print(f"dữ liệu: {n_board} thế sau nước ứng viên, {n_deep} thế sâu khớp python-chess")

    ds = CompareDataset([path], 256, [path], 0.25, seed=1)
    it = iter(ds)
    b = next(it)
    R = b["sib_act"].shape[0]
    assert b["board"].shape == (256, 64) and int(((b["w"] > 0) & (b["slot"] == 0)).sum()) == R and int(b["row"].max()) == R - 1
    torch.manual_seed(0)
    cfg = WorldModelConfig(d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, n_dyn_layers=1, n_reason_layers=1, use_wdl=True)
    model = ChessWorldModelV4(cfg)
    # Model chấm đúng hệt Stockfish => loss so nước = 0
    from chess_wm.features import wdl_target
    from chess_wm.losses import cp_to_win_prob
    w = wdl_target(b["cp"], b["mate"], b["board"])
    v = 0.5 * cp_to_win_prob(b["cp"], b["mate"]) + 0.5 * (w[:, 0] + 0.5 * w[:, 1])
    s, tt, ok = family(b, v, 0.5)
    assert torch.allclose(s, tt)
    # Học thuộc một batch: loss so nước phải giảm mạnh
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    h = []
    for _ in range(60):
        out = {k: x[0] for k, x in model.forward_play(*inputs(b), 1).items()}
        loss, log = compare_loss(model, out, b, cfg, kind="kl")
        opt.zero_grad()
        loss.backward()
        opt.step()
        h.append(float(log["so"]))
    assert h[-1] < 0.6 * h[0], (h[0], h[-1])
    print(f"loss so nước khi học thuộc: {h[0]:.3f} -> {h[-1]:.3f}\nPASS")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
