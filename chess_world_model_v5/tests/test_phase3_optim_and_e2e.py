"""Tests for Part 3 (Muon+AdamW [Y], uP Coord Check [AG], Surprise [X], and full E2E train_v5)."""
import os
import sys
import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import uci_to_action_id
from chess_v5.config import make_config
from chess_v5.losses import surprise_weights
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW, partition_parameters
from chess_v5.t80 import REC_CTX, pack_nibble_boards
from scripts.eval_v5 import eval_counterfactuals, eval_leela_val
import train_v5


def test_muon_param_partition():
    m = ChessModelV5(make_config("mini"))
    parts = partition_parameters(m)
    all_named = {n for n, p in m.named_parameters() if p.requires_grad}
    seen = []
    for gname, plist in parts.items():
        for n, p in plist:
            seen.append(n)
            if gname == "muon_hidden":
                assert p.ndim == 2
                assert not n.startswith(("policy_head.", "wdl_head.mlp.2.", "value_head.mlp.2."))
                assert "norm" not in n and not n.endswith(".bias")
    assert len(seen) == len(set(seen))
    assert set(seen) == all_named


def test_mup_coord_check():
    """Verify hidden activations & output logits stay width-invariant across d in {64, 128, 256, 512}."""
    torch.manual_seed(0)
    B = 8
    sq_cur = torch.randn(B, 64, 19)
    sq_hist = torch.randn(B, 64, 92)
    rule = torch.randn(B, 18)
    atk = torch.zeros(B, 7, 64, dtype=torch.int64)
    m_aid = torch.randint(0, 1858, (B, 12))
    m_src = torch.randint(0, 64, (B, 12))
    m_dst = torch.randint(0, 64, (B, 12))
    m_msk = torch.ones(B, 12, dtype=torch.bool)
    m_fts = torch.randn(B, 12, 31)
    y_pol = torch.randint(0, 1858, (B,))
    y_wdl = torch.randint(0, 3, (B,))

    wdl_stds = {}
    pol_stds = {}
    for d in (64, 128, 256, 512):
        torch.manual_seed(0)
        cfg = make_config(
            "mini",
            d_model=d,
            n_sq_layers=2,
            n_heads=d // 32,
            d_ff=2 * d,
            threat_layer_idx=0,
            d_move=d // 2,
            n_move_heads=max(1, (d // 2) // 32),
            d_ff_move=d,
            use_mup=True,
        )
        m = ChessModelV5(cfg)
        opt = MuonAdamW(m, lr_muon=1e-2, lr_adam=1e-3, width_mult=cfg.width_mult, use_mup=True)
        for _ in range(5):
            out = m(
                sq_cur, rule, sq_hist=sq_hist, atk_bits=atk,
                move_aid=m_aid, move_src=m_src, move_dst=m_dst, move_mask=m_msk, move_feats=m_fts,
            )
            loss = (
                torch.nn.functional.cross_entropy(out["policy_logits"], y_pol)
                + torch.nn.functional.cross_entropy(out["wdl_logits"], y_wdl)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            o = m(sq_cur, rule, sq_hist=sq_hist, atk_bits=atk, move_aid=m_aid, move_src=m_src, move_dst=m_dst, move_mask=m_msk, move_feats=m_fts)
            wdl_stds[d] = float(o["wdl_logits"].std())
            pol_stds[d] = float(o["policy_logits"].std())

    wdl_ratio = max(wdl_stds.values()) / min(wdl_stds.values())
    pol_ratio = max(pol_stds[d] for d in (128, 256, 512)) / min(pol_stds[d] for d in (128, 256, 512))
    assert wdl_ratio < 1.5, f"uP WDL coord check failed across widths: {wdl_stds}"
    assert pol_ratio < 2.0, f"uP Policy coord check failed across widths: {pol_stds}"


def test_surprise_weight_bounds():
    pol = torch.tensor([0.1, 0.2, 5.0, 10.0, 0.5, 0.3], requires_grad=True)
    wdl = torch.tensor([0.2, 0.1, 1.0, 3.0, 0.2, 0.1], requires_grad=True)
    w_warm = surprise_weights(pol, wdl, step=0, total_steps=100)
    assert torch.allclose(w_warm, torch.ones(6))

    w = surprise_weights(pol, wdl, step=50, total_steps=100)
    assert not w.requires_grad
    assert abs(float(w.mean()) - 1.0) < 1e-5
    assert float(w.min()) >= 0.49 and float(w.max()) <= 3.0


def test_train_v5_e2e_smoke(tmp_path):
    """Create tiny valid REC_CTX + 960 + Syzygy + Minimal Pairs shards and run full train_v5.py + eval_v5.py."""
    data_dir = tmp_path / "t80"
    dir_960 = tmp_path / "t960"
    ab_dir = tmp_path / "ab"
    data_dir.mkdir()
    dir_960.mkdir()

    # Build valid REC_CTX rows from real chess games
    game_moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"]
    board_obj = chess.Board()
    boards_list, aids_list, flags_list, ep_list = [], [], [], []
    for u in game_moves:
        stm = board_obj.turn
        arr = np.zeros(64, dtype=np.uint8)
        for sq, p in board_obj.piece_map().items():
            c_sq = (sq ^ 56) if stm == chess.BLACK else sq
            arr[c_sq] = p.piece_type + (0 if p.color == stm else 6)
        fl = (
            (1 if board_obj.has_kingside_castling_rights(stm) else 0)
            | (2 if board_obj.has_queenside_castling_rights(stm) else 0)
            | (4 if board_obj.has_kingside_castling_rights(not stm) else 0)
            | (8 if board_obj.has_queenside_castling_rights(not stm) else 0)
            | (16 if board_obj.is_check() else 0)
        )
        ep = chess.square_file(board_obj.ep_square) if board_obj.ep_square is not None else 8
        aid = uci_to_action_id(u, is_black_turn=(stm == chess.BLACK))
        boards_list.append(arr)
        aids_list.append(aid)
        flags_list.append(fl)
        ep_list.append(ep)
        board_obj.push_uci(u)

    def make_rows(n: int, castling_zero: bool = False):
        r = np.zeros(n, dtype=REC_CTX)
        for i in range(n):
            k = i % len(boards_list)
            r["board"][i] = pack_nibble_boards(boards_list[k][None])[0]
            r["aids"][i, 0] = aids_list[k]
            r["aids"][i, 1:] = -1
            r["probs"][i, 0] = 65535
            r["flags"][i] = (flags_list[k] & 16) if castling_zero else flags_list[k]
            r["ep"][i] = ep_list[k]
            r["n"][i] = 1
            r["q"][i], r["d"][i], r["zq"][i], r["zd"][i] = 0.1, 0.5, 0.1, 0.5
            r["hist"][i, 0] = r["board"][i]
            r["nhist"][i] = 1
            r["fut"][i, 0] = r["board"][i]
            r["fmask"][i] = 1
            r["nxt"][i, :] = aids_list[k]
        return r

    np.save(data_dir / "train_0000.npy", make_rows(64))
    np.save(data_dir / "val.npy", make_rows(16))
    np.save(dir_960 / "train_0000.npy", make_rows(32, castling_zero=True))

    syz_path = tmp_path / "syz.npy"
    np.save(syz_path, make_rows(16, castling_zero=True))

    pairs_path = tmp_path / "pairs.npz"
    b_p = np.stack([boards_list[0]] * 8).astype(np.uint8)
    np.savez(
        pairs_path,
        board1=b_p, flags1=np.zeros(8, np.uint8), ep1=np.full(8, 8, np.uint8),
        board2=b_p, flags2=np.zeros(8, np.uint8), ep2=np.full(8, 8, np.uint8),
        v1=np.full(8, 0.6, np.float32), v2=np.full(8, 0.4, np.float32),
    )

    m = train_v5.main([
        "--t80", str(data_dir),
        "--t80-960", str(dir_960),
        "--syzygy-shard", str(syz_path),
        "--pairs", str(pairs_path),
        "--preset", "tiny",
        "--limit", "64",
        "--batch-size", "8",
        "--epochs", "1.0",
        "--w-mirror-cons", "0.1",
        "--pairs-count", "4",
        "--log-every", "2",
        "--save-every", "4",
        "--ab-dir", str(ab_dir),
        "--name", "smoke",
    ])
    assert "ce_policy" in m and os.path.exists(ab_dir / "smoke" / "ckpt.pt")
    assert os.path.exists(ab_dir / "smoke" / "ckpt_infer.pt")
    assert os.path.exists(ab_dir / "KET_QUA.md")

    # Resume check (epochs=1.5 -> 4 more steps)
    m2 = train_v5.main([
        "--t80", str(data_dir),
        "--t80-960", str(dir_960),
        "--syzygy-shard", str(syz_path),
        "--pairs", str(pairs_path),
        "--preset", "tiny",
        "--limit", "64",
        "--batch-size", "8",
        "--epochs", "1.5",
        "--w-mirror-cons", "0.1",
        "--pairs-count", "4",
        "--log-every", "4",
        "--save-every", "4",
        "--ab-dir", str(ab_dir),
        "--name", "smoke",
    ])
    assert np.isfinite(m2["ce_policy"])

    # Eval check
    ck = torch.load(ab_dir / "smoke" / "ckpt.pt", map_location="cpu", weights_only=False)
    from chess_v5.config import V5Config
    model = ChessModelV5(V5Config(**ck["cfg"])).eval()
    model.load_state_dict(ck["model"])
    r_val = eval_leela_val(model, str(data_dir / "val.npy"), model.cfg, torch.device("cpu"))
    r_cf = eval_counterfactuals(model, str(pairs_path), model.cfg, torch.device("cpu"))
    assert np.isfinite(r_val["ce_policy"]) and np.isfinite(r_cf["cf_delta_mae"])


def test_golden_parquet_mmap_and_eval_hot(tmp_path):
    """Test GoldenMultiPVStream (.parquet), multi-dir mmap streaming, grad_accum, and eval_hot_multipv."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.eval_v5 import eval_hot_multipv

    d1 = tmp_path / "t80_1"
    d2 = tmp_path / "t80_2"
    ab = tmp_path / "runs"
    d1.mkdir()
    d2.mkdir()

    b_start = chess.Board()
    arr = np.zeros(64, dtype=np.uint8)
    for sq, p in b_start.piece_map().items():
        arr[sq] = p.piece_type + (0 if p.color == chess.WHITE else 6)
    aid_e4 = uci_to_action_id("e2e4", False)

    r = np.zeros(32, dtype=REC_CTX)
    for i in range(32):
        r["board"][i] = pack_nibble_boards(arr[None])[0]
        r["aids"][i, 0] = aid_e4
        r["aids"][i, 1:] = -1
        r["probs"][i, 0] = 65535
        r["flags"][i] = 15
        r["ep"][i] = 8
        r["n"][i] = 1
        r["q"][i], r["d"][i], r["zq"][i], r["zd"][i] = 0.05, 0.6, 0.05, 0.6
        r["nxt"][i, :] = aid_e4

    np.save(d1 / "train_0000.npy", r)
    np.save(d1 / "val.npy", r[:16])
    np.save(d2 / "train_0000.npy", r)

    pq_path = tmp_path / "golden.parquet"
    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    ] * 4
    tbl = pa.table({
        "fen": fens,
        "eval_cp": [35, -30, 45, 250] * 4,
        "is_mate": [False] * len(fens),
        "pv_moves": ["e2e4", "e7e5", "f1b5", "e2e4"] * 4,
        "soft_q_moves": ["e2e4 d2d4 a2a3", "e7e5 c7c5 a7a6", "f1b5 f1c4 h2h3", "e2e4 e1d2 a1b1"] * 4,
        "soft_q_winp": ["0.54 0.53 0.42", "0.53 0.52 0.41", "0.55 0.53 0.43", "0.75 0.55 0.50"] * 4,
    })
    pq.write_table(tbl, pq_path)

    m = train_v5.main([
        "--t80", str(d1),
        "--t80", str(d2),
        "--golden", str(pq_path),
        "--golden-batch", "4",
        "--in-ram-gb", "0.0",
        "--preset", "tiny",
        "--limit", "64",
        "--batch-size", "8",
        "--grad-accum", "2",
        "--epochs", "1.0",
        "--log-every", "2",
        "--save-every", "2",
        "--ab-dir", str(ab),
        "--name", "golden_mmap",
    ])
    assert np.isfinite(m["ce_policy"])

    ck = torch.load(ab / "golden_mmap" / "ckpt.pt", map_location="cpu", weights_only=False)
    from chess_v5.config import V5Config
    model = ChessModelV5(V5Config(**ck["cfg"])).eval()
    model.load_state_dict(ck["model"])
    hot = eval_hot_multipv(model, str(pq_path), model.cfg, torch.device("cpu"))
    for k in ("regret", "tail05", "tail10", "out_top3", "hot_top1", "val_mae"):
        assert k in hot and np.isfinite(hot[k])


def test_build_t80_v5_logic():
    from scripts.build_t80_v5 import V6, convert_ctx_game, deblunder, extract_960_castling_zero, in_check

    # 1. in_check test: Black Re8 (sq 60) checks White Ke1 (sq 4)
    b = np.zeros((1, 64), dtype=np.uint8)
    b[0, 4] = 6
    b[0, 60] = 10
    assert in_check(b)[0] == 1

    # 2. deblunder & extract_960_castling_zero on synthetic V6 game
    g = np.zeros(6, dtype=V6)
    g["version"] = 6
    g["fmt"] = 1
    g["visits"] = 200
    g["pi"][:, 0] = 0.8
    g["pi"][:, 1] = 0.2
    g["best_q"] = 0.2
    g["best_d"] = 0.5
    g["played_q"] = 0.2
    g["played_q"][2] = -0.5  # blunder at ply 2
    g["result_q"] = -0.9
    g["result_d"] = 0.1
    # Place kings on planes so decode_planes works
    for i in range(6):
        p = np.zeros((104, 64), dtype=np.uint8)
        p[5, 4] = 1   # own king e1
        p[11, 60] = 1  # opp king e8
        g["planes"][i, :104] = np.packbits(p, axis=-1)

    zq, _ = deblunder(g, thr=0.1)
    assert np.isclose(zq[2], 0.2) and np.isclose(zq[1], -0.2)
    r960 = extract_960_castling_zero(g, k=4, rng=np.random.default_rng(0))
    assert len(r960) == 4 and r960.dtype == REC_CTX
    rctx = convert_ctx_game(g, np.array([0, 1]), zq, g["result_d"])
    assert rctx[0]["fmask"] == 0 and rctx[0]["nxt"][1] >= 0


def test_null_move_check_filter():
    from train_v5 import compute_null_move_opp_targets

    cfg = make_config("tiny")
    ema = ChessModelV5(cfg).eval()
    b = {
        "board": torch.zeros(4, 64, dtype=torch.uint8),
        "castling": torch.zeros(4, 4, dtype=torch.uint8),
        "check": torch.ones(4, dtype=torch.uint8),  # ALL in check
    }
    opp_pi, opp_idx = compute_null_move_opp_targets(ema, b, cfg, torch.arange(4))
    assert opp_pi is None and opp_idx is None
