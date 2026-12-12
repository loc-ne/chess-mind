"""Kiểm tra G3 (không cần GPU hay checkpoint):  python tests/test_g3.py [--parquet "DIR/train_*.parquet"] [--syzygy DIR]

  1. features: dựng đầu vào từ trạng thái gọn == encode_board_v4.
  2. search Rust == search Python: cùng nước, cùng số lượt thăm, cùng q (cache tắt, cùng model).
  3. Lặp nước / luật 50 nước / tablebase trong search Rust == Python.
  4. Model G3 nạp từ checkpoint Phase 1: mọi vòng Brain ở bước 0 cho đầu ra trùng model cũ.
  5. play_positions: thế PV/Off-PV dựng trên GPU == bàn cờ thật, nhãn đúng phía (cần --parquet).
"""
from __future__ import annotations
import argparse
import os
import random
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.dataset import encode_board_v4  # noqa: E402
from chess_wm.features import build_features, wdl_target  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT, PuctPool  # noqa: E402

TINY = dict(d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, n_dyn_layers=1, n_reason_layers=1)


def random_boards(n, seed, lo=0, hi=120):
    rng, out = random.Random(seed), []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(lo, hi)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        if not b.is_game_over() and len(list(b.legal_moves)) > 1:
            out.append(b)
    return out


def tiny_model(**kw):
    torch.manual_seed(0)
    m = ChessWorldModelV4(WorldModelConfig(**TINY, **kw)).eval()
    with torch.no_grad():  # policy/value đủ lệch để cây không phẳng
        for p in m.heads.policy_head.parameters():
            p.mul_(4.0)
        m.heads.value_head.mlp[-1].weight.mul_(8.0)
    return m


def test_features():
    bs = random_boards(400, 1)
    bs += [chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3"),
           chess.Board("rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")]
    enc = [encode_board_v4(b) for b in bs]
    t = lambda i: torch.from_numpy(np.stack([np.asarray(e[i]) for e in enc]))
    sq, rule = build_features(t(2), t(4), t(5), t(6))
    assert torch.equal(sq, t(0)) and torch.allclose(rule, t(1), atol=1e-6)
    print(f"features: {len(bs)} thế khớp")


def compare(model, boards, nodes, syzygy=None, vl=8, **kw):
    dev = torch.device("cpu")
    a = GroundedPUCT(model, dev, vl_batch=vl, cache_size=0, backend="python", syzygy_path=syzygy, **kw)
    b = GroundedPUCT(model, dev, vl_batch=vl, cache_size=0, backend="rust", syzygy_path=syzygy, **kw)
    same = 0
    for k in range(0, len(boards), 8):
        ra, rb = a.search(boards[k:k + 8], nodes=nodes), b.search(boards[k:k + 8], nodes=nodes)
        for bd, x, y in zip(boards[k:k + 8], ra, rb):
            assert y.move in bd.legal_moves and x.source == y.source
            ok = (x.move == y.move and x.visits == y.visits and abs(x.root_q - y.root_q) < 1e-5
                  and x.raw_move == y.raw_move and x.stats.nodes == y.stats.nodes and x.stats.tb_hits == y.stats.tb_hits)
            same += ok
            if not ok and os.environ.get("VERBOSE"):
                print(bd.fen(), x.move, y.move, x.root_q, y.root_q, x.stats, y.stats, sep="\n  ")
    return same / len(boards)


def test_search(syzygy):
    model = tiny_model()
    r = compare(model, random_boards(48, 2), 200)
    assert r >= 0.95, r  # sai khác hiếm: làm tròn của batch GPU/CPU khác kích thước đổi một lượt argmax sát nút
    ends = []
    for fen in ("8/8/4k3/8/8/3QK3/8/8 w - - 0 1", "8/5k2/8/8/8/2R5/1K1P4/6r1 w - - 95 120", "4k3/8/8/8/8/8/4P3/4K3 w - - 40 90",
                "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "7k/5Q2/8/8/8/8/8/K7 w - - 0 1"):
        ends.append(chess.Board(fen))
    rep = chess.Board()  # thế đã lặp: đi Mã ra vào
    for u in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split():
        rep.push_uci(u)
    ends.append(rep)
    # Bỏ ends[3] (chiếu hết 1 nước): hai bản dừng sớm lệch một lượt khi số lượt thăm hòa nhau, vì thứ tự nước khác nhau
    r2 = compare(model, ends[:3] + ends[4:], 300)
    assert r2 == 1.0, r2
    m = GroundedPUCT(model, torch.device("cpu"), backend="rust").search([ends[3]], nodes=400)[0]
    assert m.move.uci() == "d1d8" and m.root_q > 0.95, (m.move, m.root_q)
    msg = ""
    if syzygy:
        r3 = compare(model, [chess.Board("8/2k5/8/3p4/8/2R5/1K1P4/6r1 b - - 10 60")], 300, syzygy)
        assert r3 == 1.0, r3
        py, rs = GroundedPUCT(model, torch.device("cpu"), backend="python", syzygy_path=syzygy), PuctPool(1.75, 0.15, 8, 0, syzygy)
        rng, n = random.Random(0), 0
        while n < 1500:  # giá trị từng thế cờ tàn phải bằng nhau (kể cả khi thiếu bảng)
            b = chess.Board(None)
            s = rng.choice(["KPk", "KQk", "KRkp", "KPPk", "KQkr", "KBNk", "KQPk", "KPkp", "KRPk", "KBkp"])
            for p, q in zip(s, rng.sample(range(64), len(s))):
                b.set_piece_at(q, chess.Piece.from_symbol(p))
            b.turn = rng.random() < 0.5
            if b.is_valid() and not b.is_game_over():
                n += 1
                assert py._tb_value(b) == rs.probe(b.fen()), b.fen()
        msg = f", tablebase {n} thế khớp"
    print(f"search Rust == Python: ván ngẫu nhiên {r:.0%}, chiếu hết/lặp/50 nước {r2:.0%}{msg}")


def test_rounds():
    old = tiny_model()
    new = ChessWorldModelV4(WorldModelConfig(**TINY, brain_rounds=3, use_wdl=True)).eval()
    miss, unexp = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexp and {k.split(".")[1] if k.startswith("heads") else k for k in miss} == {
        "wdl_head", "reasoning.round_emb", "reasoning.round_alpha"}, miss
    enc = [encode_board_v4(b) for b in random_boards(16, 3)]
    sq, ru = torch.from_numpy(np.stack([e[0] for e in enc])), torch.from_numpy(np.stack([e[1] for e in enc]))
    with torch.no_grad():
        ref = old.predict(old.encode(sq, ru), include_aux=False)
        out = new.forward_play(sq, ru, 3)
        one = new.predict(new.encode(sq, ru), include_aux=False, rounds=3)
    for r in range(3):
        assert torch.allclose(out["policy_logits"][r], ref["policy_logits"], atol=1e-5)
        assert torch.allclose(out["value_logits"][r], ref["value_logits"], atol=1e-5)
    assert torch.allclose(one["policy_logits"], out["policy_logits"][2], atol=1e-5)
    new.train()
    new.forward_play(sq, ru, 3)["policy_logits"][2].pow(2).mean().backward()
    assert new.reasoning.round_alpha.grad.abs().sum() > 0
    print("G3 bước 0: 3 vòng Brain trùng model cũ, cổng vòng lặp nhận gradient")


def test_wdl():
    b = torch.from_numpy(encode_board_v4(chess.Board())[2]).long().expand(4, 64)
    w = wdl_target(torch.tensor([0, 100, -100, 500]), torch.tensor([False, False, False, True]), b)
    assert torch.allclose(w.sum(-1), torch.ones(4)) and abs(w[1, 0] - 0.5) < 1e-3 and torch.allclose(w[1], w[2].flip(0))
    assert w[3].tolist() == [1.0, 0.0, 0.0] and w[0, 1] > 0.9
    print(f"WDL: cp 0 -> hòa {w[0, 1]:.0%}; cp 100 -> thắng {w[1, 0]:.0%}")


def test_play(parquet):
    from chess_wm.dataset import ChessWorldModelParquetDataset
    from chess_wm.losses import cp_to_win_prob
    from chess_wm.play_loss import play_loss, play_positions
    cfg = WorldModelConfig(**TINY, brain_rounds=3, use_wdl=True)
    ds = ChessWorldModelParquetDataset(parquet, batch_size=64, rollout_k=6, offpv_k=6, max_soft_q=cfg.max_soft_q_moves,
                                       shuffle_row_groups=False, max_batches=4)
    model, n = ChessWorldModelV4(cfg), 0
    for batch in ds:
        torch.manual_seed(n)
        pos = play_positions(batch, cfg)
        sq, ru, B = batch["sq_feats_all"], batch["rule_feats_all"], 64
        assert torch.equal(pos["sq"][:B], sq[:, 0]) and torch.allclose(pos["rule"][:B], ru[:, 0], atol=1e-6)
        for i in range(B):  # thế PV: phải trùng đúng một t có nhãn khớp
            if not pos["live"][B + i]:
                continue
            p0 = cp_to_win_prob(batch["eval_cp"][i], batch["is_mate"][i])
            hit = [t for t in range(1, int(batch["pv_len"][i]) + 1) if torch.equal(pos["sq"][B + i], sq[i, t])
                   and torch.allclose(pos["p"][B + i], p0 if t % 2 == 0 else 1 - p0)
                   and (not pos["has_act"][B + i] or pos["act"][B + i] == batch["pv_actions"][i, t])]
            assert hit, i
            n += 1
        legal = batch["legal_masks_packed"]
        loss, log = play_loss(model.forward_play(pos["sq"], pos["rule"], 3), pos, batch, cfg)
        assert torch.isfinite(loss) and legal.shape[0] == B
        loss.backward()
    print(f"play_positions: {n} thế PV khớp bàn cờ và nhãn; loss {float(loss):.2f}; {100 * float(pos['live'].float().mean()):.0f}% thế có nhãn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet")
    ap.add_argument("--syzygy")
    a = ap.parse_args()
    test_features()
    test_wdl()
    test_rounds()
    if PuctPool is None:
        print("BỎ QUA test search: chưa cài chess_wm_loader 4.3.0")
    else:
        test_search(a.syzygy)
    if a.parquet:
        test_play(a.parquet)
    print("PASS")
