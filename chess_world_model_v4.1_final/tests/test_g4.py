"""G4 chặng 4.1: PuctPool.read / set_root_prior / extend và module nghĩ lại. Model ngẫu nhiên tí hon, chạy được trên CPU."""
import os
import random
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import ChessWorldModelV4, WorldModelConfig  # noqa: E402
from chess_wm.features import build_features  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT, encode_inputs_fast, move_to_aid  # noqa: E402
from chess_wm.rethink import Rethinker, board_latents  # noqa: E402


def positions(n, seed=3):
    rng, out = random.Random(seed), []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(2, 70)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over() and b.legal_moves.count() > 1 and chess.popcount(b.occupied) > 5:
            out.append(b)
    return out


def main():
    torch.manual_seed(0)
    cfg = WorldModelConfig(d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, n_dyn_layers=1, n_reason_layers=1, use_wdl=True) \
        if "n_enc_layers" in WorldModelConfig.__dataclass_fields__ else WorldModelConfig(d_model=64, n_heads=4, d_ff=128, use_wdl=True)
    dev = torch.device("cpu")
    model = ChessWorldModelV4(cfg).eval()
    s = GroundedPUCT(model, dev, vl_batch=8, wdl_mix=0.5, backend="rust")
    bs = positions(24)
    pos = [(b.root().fen(), [m.uci() for m in b.move_stack]) for b in bs]
    K = 4

    # 1) read: bàn cờ, số liệu khớp python-chess và results()
    s.pool.start(pos, 160)
    s._run_pool()
    d, res = s.pool.read(K), s.pool.results()
    n_reply = 0
    for t, b in enumerate(bs):
        v = res[t]["visits"]
        want = sorted(v.values(), reverse=True)[:K]
        assert [int(x) for x in d["stat"][t, :len(want), 0]] == want and d["moves"][t][0] == res[t]["move"]
        for i, u in enumerate([None] + d["moves"][t]):
            c = b.copy()
            if u:
                c.push_uci(u)
                assert d["aid"][t, i - 1] == move_to_aid(chess.Move.from_uci(u), b.turn == chess.BLACK)
                assert int(d["stat"][t, i - 1, 0]) == v[u]
            for slot in ([i, i + K] if u else [0]):
                if slot == i + K:
                    if not d["mask"][t, slot]:
                        continue
                    r = [m for m in c.legal_moves if move_to_aid(m, c.turn == chess.BLACK) == d["reply"][t, i - 1]]
                    assert len(r) == 1
                    c.push(r[0])
                    n_reply += 1
                assert d["mask"][t, slot]
                sq, ru = encode_inputs_fast(c)
                g = [torch.from_numpy(d[x][t, slot][None] if d[x].ndim > 2 else d[x][t, slot:slot + 1]) for x in ("board", "castling", "ep", "check")]
                a, e = build_features(*g)
                assert np.allclose(a[0], sq) and np.allclose(e[0], ru) and abs(d["hist"][t, slot, 0] - min(c.halfmove_clock, 100) / 100) < 1e-6
    assert n_reply > 24
    print(f"read: {len(bs)} cây, {n_reply} nước đáp khớp python-chess")

    # 2) Ghi lại đúng prior cũ rồi search tiếp = search một mạch (ngân sách chia hết vl_batch nên nhịp gom lá giống nhau)
    s.clear_cache()
    s.pool.start(pos, 161)      # 1 nút gốc + 20 lượt 8 lá
    s._run_pool()
    d = s.pool.read(K)
    s.pool.set_root_prior(np.ascontiguousarray(d["stat"][..., 2]))
    s.pool.extend(321)
    s._run_pool()
    a = s.pool.results()
    s.clear_cache()
    s.pool.start(pos, 321)
    s._run_pool()
    same = sum(x["visits"] == y["visits"] for x, y in zip(a, s.pool.results()))
    assert same >= len(bs) - 2, same      # cache/va chạm có thể làm lệch nhịp ở vài cây
    assert all(x["nodes"] == 321 for x in a if x["q"] < 0.99)
    print(f"extend: {same}/{len(bs)} cây y hệt search một mạch")

    # 3) Prior mới có tác dụng và giữ tổng
    s.pool.start(pos, 100)
    s._run_pool()
    d = s.pool.read(K)
    lg = np.where(d["aid"] >= 0, 0.0, -1e9)
    lg[:, 1] = np.where(d["aid"][:, 1] >= 0, 50.0, -1e9)
    p = s.new_prior(d, lg, 1.0)
    assert np.allclose(p.sum(1), d["stat"][..., 2].sum(1), atol=1e-5) and np.isfinite(p).all()
    s.pool.set_root_prior(p)
    s.pool.extend(600)
    s._run_pool()
    got = lambda: np.mean([r["visits"].get(m[1], 0) for r, m in zip(s.pool.results(), d["moves"]) if len(m) > 1])
    pushed = got()
    s.pool.start(pos, 600)
    s._run_pool()
    assert pushed > 1.5 * got(), (pushed, got())
    print(f"set_root_prior: nước được đẩy có {pushed:.0f} lượt thăm, không đẩy {got():.0f}")

    # 4) Module lúc khởi tạo = search; latent khớp tính từng bàn; hoán vị nước trống không NaN
    for latent in (True, False):
        m = Rethinker(d_model=cfg.d_model, k=K, d=32, heads=4, latent=latent).eval()
        l0, l1 = s.rethink_logits(d), s.rethink_logits(d, m)
        assert np.allclose(l0, l1) and (l0.argmax(1) == 0).all() and s.final_choice(d, l1, 0.0) == {}
        with torch.no_grad():
            m.out.weight.normal_()
        assert np.isfinite(s.rethink_logits(d, m)).all()
    t = {k: torch.from_numpy(v[:3]) for k, v in d.items() if k != "moves"}
    z = board_latents(model, t)
    sq, ru = build_features(*(t[x][1, 2:3] for x in ("board", "castling", "ep", "check")))
    with torch.no_grad():
        one = model.reason(model.encode(sq, ru), history_feats=t["hist"][1, 2:3])
    assert torch.allclose(z[1, 2], one[0], atol=1e-4)

    # 5) Qua API chính: hai cách dùng, theo nodes và theo giờ
    tmp = os.path.join(os.environ.get("TEMP", "/tmp"), "g4_test.pt")
    m = Rethinker(d_model=cfg.d_model, k=K, d=32, heads=4)
    with torch.no_grad():
        m.out.weight.normal_()
    for mode in ("mid", "final"):
        for md in (m, None) if mode == "mid" else (m,):
            torch.save({"args": m.args if md else None, "model": md.state_dict() if md else None, "play": {"mode": mode}}, tmp)
            x = GroundedPUCT(model, dev, vl_batch=8, wdl_mix=0.5, rethink=tmp)
            for kw in ({"nodes": 64}, {"movetime": 0.15}):
                for b, r in zip(bs[:4], x.search(bs[:4], **kw)):
                    assert r.move in b.legal_moves and 0 <= r.root_q <= 1
                    assert "nodes" not in kw or r.stats.nodes == 64 or r.root_q > 0.98
            mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
            assert x.search([mate], nodes=200)[0].move.uci() == "a1a8"
    os.remove(tmp)
    print("PASS")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
