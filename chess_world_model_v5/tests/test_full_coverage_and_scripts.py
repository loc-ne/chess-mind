"""Full-coverage unit & integration tests closing all gaps in chess_v5/, train_v5.py, and scripts/."""
from __future__ import annotations
import gzip
import io
import json
import os
import sys
import tarfile
import threading

import chess
import chess.engine
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import (
    ACTION_MIRROR,
    action_id_to_uci,
    idx_to_sq_name,
    mirror_square,
    sq_name_to_idx,
    uci_to_action_id,
)
from chess_v5.chess_ops import (
    extract_all_batch,
    extract_attack_bitmasks,
    extract_concepts,
    extract_legal_move_feats,
    mutate_minimal_pairs,
    probe_syzygy_batch,
)
from chess_v5.config import make_config
from chess_v5.features import build_features, mirror_batch_gpu
from chess_v5.golden import GoldenMultiPVStream, _cp_to_wp, _parse_tokens, encode_fen_canonical
from chess_v5.layers import ChessformerAttackBias, RMSNorm
from chess_v5.losses import bellman_schedule_weight, prune_leela_policy, V5LossSuite
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW, wsd_lr_scale
from chess_v5.t80 import REC, REC_CTX, pack_nibble_boards, unpack_ctx
import train_v5
from scripts import build_minimal_pairs, build_syzygy_shard, build_t80_v5, eval_v5
from tests.test_audit_and_e2e_stress import _board_from_fen, _make_rich_ctx_shard


def test_action_space_roundtrip_and_mirror():
    assert mirror_square(sq_name_to_idx("a1")) == sq_name_to_idx("h1")
    assert mirror_square(sq_name_to_idx("c4")) == sq_name_to_idx("f4")
    assert idx_to_sq_name(sq_name_to_idx("e4")) == "e4"

    # White & Black round-trip including queen promotion and underpromotions
    for uci, blk, is_promo in [
        ("e2e4", False, False),
        ("e7e5", True, False),
        ("d7d8q", False, True),
        ("d7d8n", False, True),
        ("d7d8b", False, True),
        ("d7d8r", False, True),
        ("a2a1n", True, True),
        ("h2h1q", True, True),
    ]:
        aid = uci_to_action_id(uci, is_black_turn=blk)
        back = action_id_to_uci(aid, is_black_turn=blk, is_pawn_promotion=is_promo)
        assert back == uci, f"Roundtrip failed for {uci} (blk={blk}): got {back}"


def test_config_chess_ops_and_t80_140b_paths():
    with pytest.raises(ValueError):
        make_config("nonexistent_preset")

    # Test 140B REC unpack path + invalid width guard
    rec140 = np.zeros(3, dtype=REC)
    arr, fl, ep = _board_from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    for i in range(3):
        rec140["board"][i] = pack_nibble_boards(arr)
        rec140["flags"][i] = fl
        rec140["ep"][i] = ep
        rec140["aids"][i] = -1
        rec140["aids"][i, 0] = uci_to_action_id("e7e5", is_black_turn=True)
        rec140["probs"][i, 0] = 65535
        rec140["q"][i] = 0.0
        rec140["d"][i] = 0.5
        rec140["zq"][i] = 0.0
        rec140["zd"][i] = 0.5
    raw140 = torch.from_numpy(rec140.view(np.uint8).reshape(3, -1))
    u140 = unpack_ctx(raw140)
    assert u140["board"].shape == (3, 64)
    assert u140["hist_boards"].sum() == 0
    assert (u140["nxt"] == -1).all()
    assert not u140["fmask"].any()

    with pytest.raises(ValueError):
        unpack_ctx(torch.zeros((2, 99), dtype=torch.uint8))

    # Exercise standalone chess_ops wrappers with device argument
    dev = torch.device("cpu")
    lm = extract_legal_move_feats(u140["board"], u140["flags"], u140["ep"], device=dev)
    assert lm["move_aid"].shape[0] == 3
    con = extract_concepts(u140["board"], u140["flags"], u140["ep"], device=dev)
    assert con["concepts_global"].shape == (3, 16)
    ab = extract_attack_bitmasks(u140["board"], u140["flags"], u140["ep"], device=dev)
    assert ab.shape == (3, 7, 64)

    # Probe syzygy wrapper on nonexistent dir raises ValueError cleanly
    with pytest.raises(ValueError):
        probe_syzygy_batch("/nonexistent/syzygy_dir_xyz", u140["board"].numpy(), u140["flags"].numpy(), u140["ep"].numpy())


def test_layers_heads_model_all_modes_and_non_mult8_dhead(monkeypatch):
    # Exercise RMSNorm fallback (when _HAS_FUSED_RMS is False)
    import chess_v5.layers as layers_mod
    monkeypatch.setattr(layers_mod, "_HAS_FUSED_RMS", False)
    rn = RMSNorm(16)
    x = torch.randn(2, 4, 16)
    y = rn(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    monkeypatch.setattr(layers_mod, "_HAS_FUSED_RMS", hasattr(torch.nn.functional, "rms_norm"))

    # Exercise all gab_mode variants + gab_per_layer=True + non-mult-8 d_head (d_model=60, n_heads=5 -> d_head=12)
    for gab_mode, gpl, use_atk, threat_mode, use_mr in [
        ("none", False, False, "none", False),
        ("none", False, True, "aux", True),
        ("static", False, True, "feedback", True),
        ("dynamic", False, True, "feedback", True),
        ("dynamic", True, True, "aux", True),
        ("chessformer", True, True, "feedback", True),
    ]:
        cfg = make_config(
            "tiny",
            d_model=60,
            n_heads=5,
            d_ff=120,
            d_move=36,
            n_move_heads=3,
            d_ff_move=72,
            gab_mode=gab_mode,
            gab_per_layer=gpl,
            use_attack_bias=use_atk,
            threat_mode=threat_mode,
            use_move_reasoning=use_mr,
        )
        m = ChessModelV5(cfg)
        sq_cur, sq_hist, rule = build_features(
            torch.zeros(2, 64, dtype=torch.uint8),
            torch.zeros(2, 4, dtype=torch.uint8),
            torch.full((2,), 8, dtype=torch.uint8),
            torch.zeros(2, dtype=torch.uint8),
            hist_boards=torch.zeros(2, 7, 64, dtype=torch.uint8),
            rep_bits=None,  # hit rep_bits is None branch in build_features
            nhist=torch.ones(2, dtype=torch.uint8),
        )
        atk = torch.zeros(2, 7, 64, dtype=torch.int64) if use_atk else None
        out = m(
            sq_cur=sq_cur,
            rule_feats=rule,
            sq_hist=sq_hist,
            atk_bits=atk,
            move_aid=torch.zeros(2, 4, dtype=torch.long) if use_mr else None,
            move_src=torch.zeros(2, 4, dtype=torch.long) if use_mr else None,
            move_dst=torch.ones(2, 4, dtype=torch.long) if use_mr else None,
            move_mask=torch.ones(2, 4, dtype=torch.bool) if use_mr else None,
            move_feats=torch.zeros(2, 4, 31) if use_mr else None,
            return_aux=True,
        )
        assert "policy_logits" in out and torch.isfinite(out["policy_logits"]).all()

    # Exercise explicit flip_mask in mirror_batch_gpu
    rec = _make_rich_ctx_shard(2, castling_zero=True)
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(2, -1)))
    _, mask = mirror_batch_gpu(b, flip_mask=torch.tensor([True, False]))
    assert mask.tolist() == [True, False]


def test_losses_and_optim_edge_cases():
    pi = torch.tensor([[0.5, 0.3, 0.2]])
    assert torch.equal(prune_leela_policy(pi, p_min=0.0, tau_pi=1.0), pi)
    assert bellman_schedule_weight(0, 0, w_max=0.4) == 0.4
    assert wsd_lr_scale(0, 0) == 1.0
    assert wsd_lr_scale(100, 100, min_ratio=0.05) == 0.05

    # V5LossSuite with use_surprise=False
    cfg = make_config("tiny")
    m = ChessModelV5(cfg)
    opt = MuonAdamW(m, width_mult=cfg.width_mult, use_mup=True)
    rec = _make_rich_ctx_shard(2)
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(2, -1)))
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], with_concepts=True))
    crit = V5LossSuite(use_surprise=False)

    def closure():
        opt.zero_grad(set_to_none=True)
        out = train_v5.forward_model_from_batch(m, b, cfg, training=True, return_aux=True)
        loss, _ = crit.compute_leela_loss(out=out, batch=b, step=0, total_steps=10)
        loss.backward()
        return loss

    l = opt.step(closure=closure)
    assert torch.isfinite(l)


def test_golden_npz_and_edge_cases(tmp_path):
    assert _parse_tokens(None) == []
    assert _parse_tokens(["e2e4", " ", "d2d4"]) == ["e2e4", "d2d4"]
    assert _cp_to_wp(100.0, True) == 0.995
    assert _cp_to_wp(-100.0, True) == 0.005
    assert 0.5 < _cp_to_wp(100.0, False) < 1.0
    assert encode_fen_canonical("not a valid fen") is None

    with pytest.raises(FileNotFoundError):
        GoldenMultiPVStream(str(tmp_path / "does_not_exist_*.parquet"))

    # Parquet with bad FEN, missing pv_moves, bad UCI, fallback cnt==0, and NaN winp
    pq_path = str(tmp_path / "edge.parquet")
    pq.write_table(
        pa.table({
            "fen": [
                "invalid_fen",
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            ],
            "eval_cp": [0.0, 20.0, 30.0, 40.0],
            "is_mate": [False, False, False, False],
            "pv_moves": ["e2e4", "", "zzzz", "e2e4"],
            "soft_q_moves": ["e2e4", "", "e2e4", "baduci e2e4"],
            "soft_q_winp": ["0.5", "", "0.5", "nan badfloat"],
        }),
        pq_path,
    )
    st = GoldenMultiPVStream(pq_path, batch_size=2, shuffle=True)
    b1 = st.next_batch(torch.device("cpu"))
    # Fallback cnt==0 populates pv1 with _cp_to_wp
    assert b1["board"].shape == (1, 64)
    assert b1["soft_q_mask"][0, 0].item() is True

    # .npz Golden stream path + wrap-around on next_batch
    arr, fl, ep = _board_from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    e5 = uci_to_action_id("e7e5", is_black_turn=True)
    npz_path = str(tmp_path / "golden.npz")
    np.savez(
        npz_path,
        board=np.stack([arr] * 5),
        flags=np.full(5, fl, dtype=np.uint8),
        ep=np.full(5, ep, dtype=np.uint8),
        eval_cp=np.full(5, 15.0, dtype=np.float32),
        is_mate=np.zeros(5, dtype=np.bool_),
        pv1=np.full(5, e5, dtype=np.int64),
        soft_q_actions=np.full((5, 6), e5, dtype=np.int64),
        soft_q_win_probs=np.full((5, 6), 0.55, dtype=np.float32),
        soft_q_mask=np.array([[True, False, False, False, False, False]] * 5),
    )
    st_npz = GoldenMultiPVStream(npz_path, batch_size=3, shuffle=True)
    nb1 = st_npz.next_batch(torch.device("cpu"))
    nb2 = st_npz.next_batch(torch.device("cpu"))
    nb3 = st_npz.next_batch(torch.device("cpu"))  # triggers StopIteration wrap-around
    assert nb1["board"].shape == (3, 64)
    assert nb2["board"].shape == (2, 64)
    assert nb3["board"].shape == (3, 64)


def _encode_board_to_leela_planes(cb: chess.Board, prev_cb: chess.Board | None = None) -> np.ndarray:
    """Pack a python-chess board into Leela V6/V7 104x8 bitplanes (STM canonical)."""
    planes = np.zeros((104, 8), dtype=np.uint8)
    stm = cb.turn
    for hist_k, b_cur in enumerate([cb, prev_cb]):
        if b_cur is None:
            continue
        bits = np.zeros((13, 64), dtype=np.uint8)
        for sq, p in b_cur.piece_map().items():
            c_sq = (sq ^ 56) if stm == chess.BLACK else sq
            ch = (p.piece_type - 1) + (0 if p.color == stm else 6)
            bits[ch, c_sq] = 1
        planes[hist_k * 13 : hist_k * 13 + 13] = np.packbits(bits, axis=-1)
    return planes


def _make_synthetic_leela_tar(n_std_games: int = 3, n_960_games: int = 2) -> bytes:
    """Build an in-memory .tar containing gzipped Leela V6 (standard + ep + blunder) and V7 (Chess960) games."""
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w") as tf:
        def _add_gz(name: str, arr: np.ndarray):
            raw = gzip.compress(arr.tobytes())
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

        # Standard V6 game with real en passant & a blunder (to exercise _ep, to_chess, deblunder, V6)
        b0 = chess.Board()
        b1 = b0.copy(); b1.push_uci("e2e4")
        b2 = b1.copy(); b2.push_uci("a7a6")
        b3 = b2.copy(); b3.push_uci("e4e5")
        b4 = b3.copy(); b4.push_uci("d7d5")  # Legal en passant e5xd6!
        boards = [b0, b1, b2, b3, b4]
        for gi in range(n_std_games):
            g = np.zeros(len(boards), dtype=build_t80_v5.V6)
            g["version"] = 6
            g["fmt"] = 1
            g["visits"] = 400
            g["pi"] = -1.0
            for ply, cb in enumerate(boards):
                prev = boards[ply - 1] if ply > 0 else None
                g["planes"][ply] = _encode_board_to_leela_planes(cb, prev)
                g["castle"][ply] = [1, 1, 1, 1] if ply == 0 else [0, 0, 0, 0]
                g["pi"][ply, 0] = 0.7
                g["pi"][ply, 1] = 0.3
                g["best_q"][ply] = 0.2
                g["best_d"][ply] = 0.4
                g["played_q"][ply] = -0.3 if ply == 2 else 0.2  # triggers deblunder!
                g["result_q"][ply] = 1.0
                g["result_d"][ply] = 0.0
                g["played_idx"][ply] = 0
            _add_gz(f"game_std_{gi}.gz", g)

        # Chess960 V7 game (King on d1, castling rights set at ply 0 -> is_standard == False; castling==0 at ply 1..3)
        cb960_0 = chess.Board("rkbqnrnb/pppppppp/8/8/8/8/PPPPPPPP/RKBQNRNB w KQkq - 0 1")
        cb960_1 = chess.Board("rkbqnrnb/pppppppp/8/8/4P3/8/PPPP1PPP/RKBQNRNB b - - 0 1")
        for gi in range(n_960_games):
            g = np.zeros(3, dtype=build_t80_v5.V7)
            g["version"] = 7
            g["fmt"] = 1
            g["visits"] = 400
            g["pi"] = -1.0
            for ply in range(3):
                cb = cb960_0 if ply == 0 else cb960_1
                g["planes"][ply] = _encode_board_to_leela_planes(cb)
                g["castle"][ply] = [1, 1, 1, 1] if ply == 0 else [0, 0, 0, 0]
                g["pi"][ply, 0] = 0.6
                g["pi"][ply, 1] = 0.4
                g["best_q"][ply] = 0.1
                g["best_d"][ply] = 0.5
                g["result_q"][ply] = 0.0
                g["result_d"][ply] = 1.0
                g["played_idx"][ply] = 0
            _add_gz(f"game_960_{gi}.gz", g)
    return bio.getvalue()


def test_build_t80_v5_tar_v6_v7_960_and_ep(tmp_path, monkeypatch):
    tar_bytes = _make_synthetic_leela_tar(n_std_games=3, n_960_games=2)
    games = list(build_t80_v5.games_of(io.BytesIO(tar_bytes)))
    assert len(games) == 5

    g_std = build_t80_v5.read_game(games[0])
    assert build_t80_v5.is_standard(g_std)
    board_all, ep_all = build_t80_v5.decode_planes(g_std["planes"])
    # Ply 4 has legal en passant on d-file (file 3)!
    assert int(ep_all[4]) == 3

    g_960 = build_t80_v5.read_game(games[3])
    assert not build_t80_v5.is_standard(g_960)
    r960 = build_t80_v5.extract_960_castling_zero(g_960, 10, np.random.default_rng(0))
    assert len(r960) == 2 and (r960["flags"] & 0x0F == 0).all()

    # Invalid game bytes raise ValueError cleanly
    with pytest.raises(ValueError):
        build_t80_v5.read_game(gzip.compress(b"\x09\x00\x00\x00bad"))

    # Mock HTTP _get to test build_shard end-to-end (including dedup + 960 export)
    monkeypatch.setattr(build_t80_v5, "_get", lambda url: io.BytesIO(tar_bytes))
    out_std = str(tmp_path / "train_0000.npy")
    out_960 = str(tmp_path / "c960" / "train_0000.npy")
    res = build_t80_v5.build_shard("test80/training-000.tar", out_std, out_960, rows=4, per_game=10, seed=1)
    assert res["rows"] == 4
    assert res["rows_960"] >= 1
    assert os.path.exists(out_std) and os.path.exists(out_960)


def test_build_syzygy_shard_cli_and_helpers(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    cb = build_syzygy_shard.sample_random_endgame(rng, "KRkp")
    assert cb is not None and cb.is_valid()
    arr, fl, ep = build_syzygy_shard.board_to_canonical(cb)
    assert arr.shape == (64,) and ep == 8

    # Create a seed shard containing <=5 piece positions
    seed_path = str(tmp_path / "seed.npy")
    seed_rec = np.zeros(6, dtype=REC_CTX)
    for i in range(6):
        b_i = build_syzygy_shard.sample_random_endgame(rng, "KPk")
        a_i, f_i, e_i = build_syzygy_shard.board_to_canonical(b_i)
        seed_rec["board"][i] = pack_nibble_boards(a_i)
        seed_rec["flags"][i] = f_i
        seed_rec["ep"][i] = e_i
    np.save(seed_path, seed_rec)

    def _fake_probe(_dir, b_np, f_np, e_np):
        n = len(b_np)
        aids = np.full((n, 24), -1, dtype=np.int16)
        aids[:, 0] = 0
        probs = np.zeros((n, 24), dtype=np.float32)
        probs[:, 0] = 1.0
        wdl = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n, 1))
        return {
            "valid": np.ones(n, dtype=np.bool_),
            "wdl": wdl,
            "aids": aids,
            "probs": probs,
            "n_moves": np.ones(n, dtype=np.uint8),
        }

    monkeypatch.setattr(build_syzygy_shard, "probe_syzygy_batch", _fake_probe)
    out_syz = str(tmp_path / "syz_out.npy")
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_syzygy_shard.py", "--syzygy", "/fake/syz", "--out", out_syz, "--seed-npy", seed_path, "--count", "10", "--seed", "1"],
    )
    build_syzygy_shard.main()
    loaded = np.load(out_syz)
    assert len(loaded) == 10 and loaded.dtype == REC_CTX


def test_build_minimal_pairs_cli_and_helpers(tmp_path, monkeypatch):
    arr, fl, ep = _board_from_fen("r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
    cb = build_minimal_pairs.canonical_to_board(arr, fl, ep)
    assert cb.is_valid()
    assert build_minimal_pairs.sf_win_prob(chess.engine.PovScore(chess.engine.Mate(+3), chess.WHITE)) == 0.995
    assert build_minimal_pairs.sf_win_prob(chess.engine.PovScore(chess.engine.Mate(-2), chess.WHITE)) == 0.005
    assert abs(build_minimal_pairs.sf_win_prob(chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE)) - 0.5) < 1e-6

    # 20 middlegame positions (all 10..28 pieces) so all 10 target pairs (8 pos + 2 neg) are built + val split
    src_path = str(tmp_path / "src.npy")
    src_rec = np.zeros(20, dtype=REC_CTX)
    mid_arr, mid_fl, mid_ep = _board_from_fen("4rrk1/ppp2ppp/2n5/3p4/3P4/2N2N2/PPP2PPP/R3R1K1 w - - 0 12")
    for i in range(20):
        src_rec["board"][i] = pack_nibble_boards(mid_arr)
        src_rec["flags"][i] = mid_fl
        src_rec["ep"][i] = mid_ep
    np.save(src_path, src_rec)
    out_train = str(tmp_path / "pairs_train.npz")
    out_val = str(tmp_path / "pairs_val.npz")

    class _FakeEngine:
        def __init__(self):
            self.calls = 0

        def analyse(self, board, limit):
            # Alternate large delta (|dV| >= 0.20) and small delta (|dV| <= 0.03) across pairs
            pair_idx, side = divmod(self.calls, 2)
            self.calls += 1
            if pair_idx % 5 == 0:
                cp = 0 if side == 0 else 5  # hard negative
            else:
                cp = 300 if side == 0 else -300  # positive causal pair
            return {"score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)}

        def quit(self):
            pass

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", staticmethod(lambda _path: _FakeEngine()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_minimal_pairs.py",
            "--src", src_path,
            "--out", out_train,
            "--val-out", out_val,
            "--engine", "fake_sf",
            "--target-pairs", "10",
            "--seed", "42",
        ],
    )
    build_minimal_pairs.main()
    d_tr = np.load(out_train)
    d_va = np.load(out_val)
    assert len(d_tr["board1"]) + len(d_va["board1"]) == 10


def test_train_v5_cli_branches_and_eval_v5_main(tmp_path, monkeypatch):
    # parse_flags: bool, int, float, str
    pf = train_v5.parse_flags(["use_attack_bias=0", "use_mup=true", "history_dropout=0.25", "d_model=64", "gab_mode=dynamic"])
    assert pf == {
        "use_attack_bias": False,
        "use_mup": True,
        "history_dropout": 0.25,
        "d_model": 64,
        "gab_mode": "dynamic",
    }

    # discover_shards error cases (missing files, mixed shard width)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(SystemExit):
        train_v5.discover_shards([str(empty_dir)], 100)

    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()
    np.save(mix_dir / "train_0000.npy", np.zeros(4, dtype=REC))
    np.save(mix_dir / "train_0001.npy", np.zeros(4, dtype=REC_CTX))
    with pytest.raises(SystemExit):
        train_v5.discover_shards([str(mix_dir)], 100)

    # RAM batch stream + fp32 training + resume signature mismatch guard + eval_v5.main CLI
    t80_dir = tmp_path / "t80"
    runs_dir = tmp_path / "runs"
    t80_dir.mkdir()
    np.save(t80_dir / "train_0000.npy", _make_rich_ctx_shard(12, seed=11))
    np.save(t80_dir / "val.npy", _make_rich_ctx_shard(6, seed=12))

    train_v5.main([
        "--t80", str(t80_dir),
        "--preset", "tiny",
        "--flag", "gab_mode=static",
        "--flag", "threat_mode=aux",
        "--name", "ram_fp32",
        "--ab-dir", str(runs_dir),
        "--batch-size", "4",
        "--epochs", "1.0",
        "--precision", "fp32",
        "--in-ram-gb", "10.0",
        "--log-every", "1",
        "--max-steps", "2",
    ])
    ckpt_path = str(runs_dir / "ram_fp32" / "ckpt_infer.pt")
    assert os.path.exists(ckpt_path)

    # Attempting to resume with mismatched signature must raise SystemExit
    with pytest.raises(SystemExit):
        train_v5.main([
            "--t80", str(t80_dir),
            "--preset", "tiny",
            "--flag", "gab_mode=chessformer",
            "--name", "ram_fp32",
            "--ab-dir", str(runs_dir),
            "--batch-size", "4",
            "--epochs", "1.0",
            "--precision", "fp32",
        ])

    # Run eval_v5.py CLI main() end-to-end with --val and --out JSON
    assert (runs_dir / "ram_fp32" / "ckpt_best.pt").exists()
    assert (runs_dir / "ram_fp32" / "ckpt_best_infer.pt").exists()
    out_json = str(tmp_path / "eval_out.json")
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_v5.py", ckpt_path, "--val", str(t80_dir / "val.npy"), "--out", out_json],
    )
    eval_v5.main()
    with open(out_json, encoding="utf-8") as f:
        res = json.load(f)
    assert "ce_policy" in res and "ms_per_1024" in res
    assert all(np.isfinite(v) for v in res.values())


def test_h100_preflight_cli_e2e(tmp_path):
    """Run scripts/h100_preflight.py end-to-end across all 5 real-format data sources and verify PASS."""
    from scripts import h100_preflight

    t80_dir = tmp_path / "t80"
    c960_dir = tmp_path / "t80_960"
    t80_dir.mkdir()
    c960_dir.mkdir()
    np.save(t80_dir / "train_0000.npy", _make_rich_ctx_shard(16, castling_zero=False, seed=1))
    np.save(t80_dir / "val.npy", _make_rich_ctx_shard(8, castling_zero=False, seed=2))
    np.save(c960_dir / "train_0000.npy", _make_rich_ctx_shard(10, castling_zero=True, seed=3))

    # Real <=5 piece Syzygy-format shard
    syz_path = str(tmp_path / "syzygy.npy")
    syz_rec = np.zeros(8, dtype=REC_CTX)
    arr_s, fl_s, ep_s = _board_from_fen("8/8/8/4k3/8/8/4P3/4K2R w - - 0 1")
    for i in range(8):
        syz_rec["board"][i] = pack_nibble_boards(arr_s)
        syz_rec["flags"][i] = fl_s
        syz_rec["ep"][i] = ep_s
        syz_rec["aids"][i] = -1
        syz_rec["aids"][i, 0] = uci_to_action_id("h1h5", is_black_turn=False)
        syz_rec["probs"][i, 0] = 65535
        syz_rec["q"][i] = 1.0
        syz_rec["zq"][i] = 1.0
    np.save(syz_path, syz_rec)

    # Minimal Pairs .npz
    pairs_path = str(tmp_path / "pairs.npz")
    b1, f1, e1 = _board_from_fen("r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
    b2, f2, e2 = _board_from_fen("r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP4/PPP2PPP/R1BQ1RK1 w - - 0 7")
    np.savez(
        pairs_path,
        board1=np.stack([b1] * 6),
        flags1=np.full(6, f1, dtype=np.uint8),
        ep1=np.full(6, e1, dtype=np.uint8),
        board2=np.stack([b2] * 6),
        flags2=np.full(6, f2, dtype=np.uint8),
        ep2=np.full(6, e2, dtype=np.uint8),
        v1=np.full(6, 0.55, dtype=np.float32),
        v2=np.full(6, 0.12, dtype=np.float32),
        mut_type=np.ones(6, dtype=np.uint8),
    )

    # Golden MultiPV Parquet
    golden_path = str(tmp_path / "golden.parquet")
    pq.write_table(
        pa.table({
            "fen": ["r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"] * 8,
            "eval_cp": [35.0] * 8,
            "is_mate": [False] * 8,
            "pv_moves": ["f1b5"] * 8,
            "soft_q_moves": ["f1b5 f1c4 d2d4"] * 8,
            "soft_q_winp": ["0.55 0.52 0.44"] * 8,
        }),
        golden_path,
    )

    report_path = str(tmp_path / "preflight_report.json")
    rep = h100_preflight.main([
        "--t80", str(t80_dir),
        "--t80-960", str(c960_dir),
        "--syzygy-shard", syz_path,
        "--pairs", pairs_path,
        "--golden", golden_path,
        "--preset", "tiny",
        "--batch-size", "4",
        "--golden-batch", "4",
        "--pairs-count", "4",
        "--steps", "8",
        "--precision", "bf16",
        "--out", report_path,
    ])
    assert rep["status"] == "PASS"
    assert os.path.exists(report_path)
    assert rep["benchmark"]["pol_end"] < rep["benchmark"]["pol_start"]
    assert rep["data"]["chess960"]["bad_castling_in_sample"] == 0
    assert rep["data"]["syzygy"]["sample_max_pieces"] <= 5
    assert rep["data"]["golden"]["matched_rows"] > 0

