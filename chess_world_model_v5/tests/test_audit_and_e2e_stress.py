"""Comprehensive regression & full E2E stress tests covering every audit finding and all 24 V5 features."""
from __future__ import annotations
import json
import os
import sys
import threading

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import ACTION_MIRROR, uci_to_action_id
from chess_v5.chess_ops import extract_all_batch
from chess_v5.config import make_config
from chess_v5.features import build_features, mirror_batch_gpu, win_prob_to_wdl_target
from chess_v5.losses import (
    V5LossSuite,
    mirror_consistency_loss,
    prophylaxis_loss,
)
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW
from chess_v5.t80 import REC_CTX, pack_nibble_boards, unpack_ctx
import train_v5
from scripts.eval_v5 import eval_counterfactuals, eval_hot_multipv, eval_leela_val, measure_latency


def _board_from_fen(fen: str):
    cb = chess.Board(fen)
    stm = cb.turn
    arr = np.zeros(64, dtype=np.uint8)
    for sq, p in cb.piece_map().items():
        c_sq = (sq ^ 56) if stm == chess.BLACK else sq
        arr[c_sq] = p.piece_type + (0 if p.color == stm else 6)
    fl = (
        int(cb.has_kingside_castling_rights(stm))
        | (int(cb.has_queenside_castling_rights(stm)) << 1)
        | (int(cb.has_kingside_castling_rights(not stm)) << 2)
        | (int(cb.has_queenside_castling_rights(not stm)) << 3)
        | (int(cb.is_check()) << 4)
    )
    ep = chess.square_file(cb.ep_square) if cb.has_legal_en_passant() else 8
    return arr, fl, ep


def _make_rich_ctx_shard(n: int, castling_zero: bool = False, seed: int = 0) -> np.ndarray:
    """Create valid REC_CTX rows from real legal chess positions with history, future boards, and nxt moves."""
    rng = np.random.default_rng(seed)
    fens_std = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "4rrk1/ppp2ppp/2n5/3p4/3P4/2N2N2/PPP2PPP/R3R1K1 w - - 0 12",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 30",
    ]
    fens_nc = [
        "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "4rrk1/ppp2ppp/2n5/3p4/3P4/2N2N2/PPP2PPP/R3R1K1 w - - 0 12",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 30",
        "3r2k1/pp3ppp/2p5/8/8/2P5/PP3PPP/3R2K1 b - - 0 25",
    ]
    pool = fens_nc if castling_zero else fens_std
    rec = np.zeros(n, dtype=REC_CTX)
    for i in range(n):
        fen = pool[i % len(pool)]
        cb = chess.Board(fen)
        arr, fl, ep = _board_from_fen(fen)
        if castling_zero:
            fl &= ~0x0F
        rec["board"][i] = pack_nibble_boards(arr)
        rec["flags"][i] = fl
        rec["ep"][i] = ep

        legals = list(cb.legal_moves)
        is_blk = cb.turn == chess.BLACK
        aids = [uci_to_action_id(m.uci(), is_black_turn=is_blk) for m in legals[:6]]
        rec["aids"][i] = -1
        for j, a in enumerate(aids):
            rec["aids"][i, j] = a
        probs = np.linspace(len(aids), 1, len(aids), dtype=np.float32)
        probs /= probs.sum()
        rec["probs"][i, :len(aids)] = np.round(probs * 65535).astype(np.uint16)
        rec["n"][i] = len(aids)
        q = float(rng.uniform(-0.5, 0.5))
        d = float(rng.uniform(0.1, 0.5))
        rec["q"][i] = q
        rec["d"][i] = d
        rec["zq"][i] = q
        rec["zd"][i] = d

        # History & future boards
        for k in range(7):
            rec["hist"][i, k] = rec["board"][i]
        rec["nhist"][i] = 4
        rec["rep"][i] = 0
        for k in range(3):
            rec["fut"][i, k] = rec["board"][i]
        rec["fmask"][i] = 0b111

        # Play 4 legal half-moves for nxt
        tmp = cb.copy()
        rec["nxt"][i] = -1
        for k in range(4):
            lm = list(tmp.legal_moves)
            if not lm:
                break
            mv = lm[0]
            rec["nxt"][i, k] = uci_to_action_id(mv.uci(), is_black_turn=(tmp.turn == chess.BLACK))
            tmp.push(mv)
    return rec


def test_bf16_autocast_forward_backward_and_muon_step():
    """BUG #3 regression: RMSNorm + SDPA + MoveReasoning + Prophylaxis must run cleanly in bf16 autocast."""
    cfg = make_config("mini")
    model = ChessModelV5(cfg)
    opt = MuonAdamW(model, lr_muon=2e-3, lr_adam=1e-3, width_mult=cfg.width_mult, use_mup=True)
    rec = _make_rich_ctx_shard(4)
    raw = torch.from_numpy(rec.view(np.uint8).reshape(4, -1))
    b = unpack_ctx(raw)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        sq_cur, sq_hist, rule = build_features(
            b["board"], b["castling"], b["ep"], b["check"],
            hist_boards=b["hist_boards"], rep_bits=b["rep_bits"], nhist=b["nhist"],
        )
        out = model(
            sq_cur=sq_cur,
            rule_feats=rule,
            sq_hist=sq_hist,
            atk_bits=b["atk_bits"],
            move_aid=b["move_aid"],
            move_src=b["move_src"],
            move_dst=b["move_dst"],
            move_mask=b["move_mask"],
            move_feats=b["move_feats"],
            return_aux=True,
        )
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite output {k} under bf16 autocast"

    loss = sum(v.float().mean() for v in out.values())
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} received None grad (breaks DDP!)"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    opt.step()
    opt.zero_grad(set_to_none=True)
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight {name} after MuonAdamW step"


def test_zero_unused_parameters_ddp_ready():
    """BUG #15 regression: Layer 0 must not carry a dead v_mix param; every param must be part of graph."""
    cfg = make_config("tiny")
    model = ChessModelV5(cfg)
    assert model.blocks[0].v_mix is None
    assert model.blocks[1].v_mix is not None

    rec = _make_rich_ctx_shard(4)
    raw = torch.from_numpy(rec.view(np.uint8).reshape(4, -1))
    b = unpack_ctx(raw)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))
    out = train_v5.forward_model_from_batch(model, b, cfg, training=True, return_aux=True)

    # Full loss touching every output head
    ema = ChessModelV5(cfg).eval().requires_grad_(False)
    opp_pi, opp_idx = train_v5.compute_null_move_opp_targets(ema, b, cfg, torch.arange(4))
    crit = V5LossSuite()
    loss, _ = crit.compute_leela_loss(
        out=out, batch=b, step=100, total_steps=100, ema_model=ema,
        bellman_sub_frac=1.0, opp_pi_targets=opp_pi, opp_sub_idx=opp_idx,
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Unused parameters (would break DDP): {missing}"


def test_f_prophylaxis_perspective_alignment():
    """BUG #1 regression: opponent threatQd8->h4 (opp canonical d1->h5) must target own squares d8(59) & h4(31)."""
    # In opponent's canonical STM frame, Black playing d8->h4 is sq 3 (d1) -> sq 39 (h5)
    opp_aid = uci_to_action_id("d8h4", is_black_turn=True)
    target_pi_opp = torch.zeros(1, 1858)
    target_pi_opp[0, opp_aid] = 1.0
    chk = torch.zeros(1, dtype=torch.uint8)

    # Correct own-frame squares: d8 = 7*8 + 3 = 59, h4 = 3*8 + 7 = 31
    src_good = torch.full((1, 64), -10.0)
    dst_good = torch.full((1, 64), -10.0)
    src_good[0, 59] = 10.0
    dst_good[0, 31] = 10.0
    l_good = prophylaxis_loss(src_good, dst_good, target_pi_opp, chk)

    # Wrong (unflipped) squares: d1 = 3, h5 = 39
    src_bad = torch.full((1, 64), -10.0)
    dst_bad = torch.full((1, 64), -10.0)
    src_bad[0, 3] = 10.0
    dst_bad[0, 39] = 10.0
    l_bad = prophylaxis_loss(src_bad, dst_bad, target_pi_opp, chk)

    assert float(l_good) < 1e-4, f"Expected ~0 loss on aligned squares, got {float(l_good)}"
    assert float(l_bad) > 15.0, f"Expected large loss on unflipped squares, got {float(l_bad)}"


def test_bellman_and_eval_preserve_action_zero_a1a2(tmp_path):
    """BUG #2 & #6 regression: action_id 0 (a1a2) must NEVER be clobbered by -1 / False padding."""
    # Position where White Rook on a1 can legally play a1a2 (action_id == 0)
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 30"
    a1a2 = uci_to_action_id("a1a2", is_black_turn=False)
    assert a1a2 == 0

    arr, fl, ep = _board_from_fen(fen)
    rec = np.zeros(2, dtype=REC_CTX)
    for i in range(2):
        rec["board"][i] = pack_nibble_boards(arr)
        rec["flags"][i] = fl
        rec["ep"][i] = ep
        rec["aids"][i] = -1  # slots 1..23 are -1 padding!
        rec["aids"][i, 0] = a1a2
        rec["probs"][i, 0] = 65535
        rec["n"][i] = 1
        rec["q"][i] = 0.2
        rec["d"][i] = 0.5
        rec["zq"][i] = 0.2
        rec["zd"][i] = 0.5

    raw = torch.from_numpy(rec.view(np.uint8).reshape(2, -1))
    b = unpack_ctx(raw)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False))

    # Verify scatter_add_ in Bellman preserves prior_1858[:, 0] == 1.0
    prior_1858 = torch.zeros((2, 1858), dtype=torch.float32)
    sa = b["aids"].clamp(min=0)
    va = (b["aids"] >= 0).float()
    prior_1858.scatter_add_(1, sa, b["pi"] * va)
    assert torch.allclose(prior_1858[:, 0], torch.ones(2)), "action 0 (a1a2) was clobbered!"

    # Verify eval_hot_multipv legal mask preserves a1a2 even with padded slots
    hot_path = str(tmp_path / "hot_a1a2.parquet")
    tbl = pa.table({
        "fen": [fen, fen],
        "eval_cp": [100.0, 100.0],
        "is_mate": [False, False],
        "pv_moves": ["a1a2", "a1a2"],
        "soft_q_moves": ["a1a2 a1a3", "a1a2 a1a3"],
        "soft_q_winp": ["0.70 0.50", "0.70 0.50"],
    })
    pq.write_table(tbl, hot_path)
    cfg = make_config("tiny")
    model = ChessModelV5(cfg).eval()
    # Force model policy logits to strongly favor action 0 (a1a2)
    with torch.no_grad():
        model.policy_head.promo_head.bias.zero_()
    # Directly verify legal_cnt scatter_add_ logic used in eval_hot_multipv
    legal_cnt = torch.zeros((2, 1858), dtype=torch.int16)
    legal_cnt.scatter_add_(1, b["move_aid"].clamp(0, 1857), b["move_mask"].to(torch.int16))
    assert legal_cnt[:, 0].all(), "a1a2 legal mask was clobbered by padding!"
    res = eval_hot_multipv(model, hot_path, cfg, torch.device("cpu"))
    assert all(np.isfinite(v) for v in res.values())


def test_leela_hlgauss_value_head_trained():
    """BUG #4 regression: V5LossSuite.compute_leela_loss must supervise HLGaussValueHead on Leela data."""
    cfg = make_config("tiny")
    model = ChessModelV5(cfg)
    rec = _make_rich_ctx_shard(4)
    raw = torch.from_numpy(rec.view(np.uint8).reshape(4, -1))
    b = unpack_ctx(raw)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))
    out = train_v5.forward_model_from_batch(model, b, cfg, training=True, return_aux=True)

    crit = V5LossSuite()
    loss, logs = crit.compute_leela_loss(out=out, batch=b, step=0, total_steps=100)
    assert "val" in logs and logs["val"] > 0.0
    loss.backward()
    val_grad_norm = sum(p.grad.abs().sum().item() for p in model.value_head.parameters() if p.grad is not None)
    assert val_grad_norm > 0.0, "HLGaussValueHead got zero grad on Leela batch!"


def test_stockfish_q_wdl_calibrated_draws():
    """BUG #10 regression: win_prob_to_wdl_target must produce calibrated draws (not D=0) for 2D (B, M) shapes."""
    rec = _make_rich_ctx_shard(2)
    raw = torch.from_numpy(rec.view(np.uint8).reshape(2, -1))
    b = unpack_ctx(raw)
    wp = torch.tensor([[0.50, 0.995, 0.005], [0.50, 0.75, 0.25]], dtype=torch.float32)
    wdl = win_prob_to_wdl_target(wp, b["board"])
    assert wdl.shape == (2, 3, 3)
    assert torch.allclose(wdl.sum(dim=-1), torch.ones(2, 3), atol=1e-5)
    # Equal position (0.50) must have high draw probability
    assert float(wdl[0, 0, 1]) > 0.5
    # Forced mate winning -> [1, 0, 0], losing -> [0, 0, 1]
    assert torch.allclose(wdl[0, 1], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(wdl[0, 2], torch.tensor([0.0, 0.0, 1.0]))


def test_mup_init_covers_all_heads_and_aux():
    """BUG #12 regression: apply_mup_init must scale aux_heads, threat_mod, and bias_net.dyn_mlp.0."""
    torch.manual_seed(0)
    m_base = ChessModelV5(make_config("mini"))    # m_w = 1.0
    torch.manual_seed(0)
    m_wide = ChessModelV5(make_config("pro_v2"))  # m_w = 2.0

    # Output heads should scale std by ~1/m_w = 0.5
    ratio_fut = m_wide.aux_heads["future"].sq_head.weight.std().item() / m_base.aux_heads["future"].sq_head.weight.std().item()
    ratio_con = m_wide.aux_heads["concepts"].spatial_head.weight.std().item() / m_base.aux_heads["concepts"].spatial_head.weight.std().item()
    assert 0.35 <= ratio_fut <= 0.65, f"Unexpected future head init ratio {ratio_fut}"
    assert 0.35 <= ratio_con <= 0.65, f"Unexpected concepts head init ratio {ratio_con}"

    # Zero-init params strictly preserved
    assert m_wide.threat_mod.gate.alpha.abs().max().item() == 0.0
    assert m_wide.move_head.delta_policy.weight.abs().max().item() == 0.0
    assert m_wide.bias_net.dyn_mlp[-1].weight.abs().max().item() == 0.0
    assert m_wide.bias_net.W_atk.abs().max().item() == 0.0


def test_mirror_gpu_includes_pv1_and_exact_equivariance_loss():
    """BUG #14 regression: mirror_batch_gpu must mirror pv1 and mirror_consistency_loss must be 0 when equivariant."""
    rec = _make_rich_ctx_shard(4, castling_zero=True)
    raw = torch.from_numpy(rec.view(np.uint8).reshape(4, -1))
    b = unpack_ctx(raw)
    b["pv1"] = b["aids"][:, 0].clone()
    b_m, mask = mirror_batch_gpu(b, prob=1.0)
    assert mask.all()
    act_m = torch.as_tensor(ACTION_MIRROR, dtype=torch.long)
    assert torch.equal(b_m["pv1"], act_m[b["pv1"]])

    # Exact equivariance -> 0 consistency loss
    lg = torch.randn(4, 1858)
    wdl = torch.randn(4, 3)
    lg_flip = lg[:, act_m]
    l_cons = mirror_consistency_loss(lg, wdl, lg_flip, wdl)
    assert float(l_cons) < 1e-6


def test_mmap_stream_small_shard_no_deadlock(tmp_path):
    """BUG #8 regression: mmap_batch_stream must not deadlock when total_rows < batch_size."""
    rec = _make_rich_ctx_shard(5)
    p = str(tmp_path / "train_0000.npy")
    np.save(p, rec)
    stop = threading.Event()
    stream = train_v5.mmap_batch_stream([(p, 5)], 5, REC_CTX.itemsize, bs=16, start_batch=0, seed=1, pin=False, stop=stop)
    batch1 = next(stream)
    batch2 = next(stream)
    stop.set()
    assert batch1.shape == (5, REC_CTX.itemsize)
    assert batch2.shape == (5, REC_CTX.itemsize)


def test_checkpoint_save_resume_exact_parity(tmp_path):
    """Verify MuonAdamW + model + EMA state save/reload produces bit-identical continuation."""
    torch.manual_seed(42)
    cfg = make_config("tiny")
    m1 = ChessModelV5(cfg)
    opt1 = MuonAdamW(m1, lr_muon=2e-3, lr_adam=1e-3, width_mult=cfg.width_mult, use_mup=True)

    rec = _make_rich_ctx_shard(4)
    raw = torch.from_numpy(rec.view(np.uint8).reshape(4, -1))
    b = unpack_ctx(raw)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))
    crit = V5LossSuite()

    def _one_step(m, opt, step_idx):
        out = train_v5.forward_model_from_batch(m, b, cfg, training=False, return_aux=True)
        loss, _ = crit.compute_leela_loss(out=out, batch=b, step=step_idx, total_steps=20)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    for s in range(3):
        _one_step(m1, opt1, s)

    ck_path = str(tmp_path / "ck.pt")
    torch.save({"model": m1.state_dict(), "opt": opt1.state_dict()}, ck_path)

    # Reload into fresh model + fresh MuonAdamW
    m2 = ChessModelV5(cfg)
    opt2 = MuonAdamW(m2, lr_muon=2e-3, lr_adam=1e-3, width_mult=cfg.width_mult, use_mup=True)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m2.load_state_dict(ck["model"])
    opt2.load_state_dict(ck["opt"])

    # Step both 2 more times and check bit-for-bit parity
    l1_a, l2_a = _one_step(m1, opt1, 3), _one_step(m2, opt2, 3)
    l1_b, l2_b = _one_step(m1, opt1, 4), _one_step(m2, opt2, 4)
    assert abs(l1_a - l2_a) < 1e-6
    assert abs(l1_b - l2_b) < 1e-6
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6), f"Weight mismatch after resume on {n1}"


def test_full_e2e_all_24_features_past_bellman_warmup_and_eval(tmp_path):
    """
    Ultimate E2E stress test:
      - ALL data sources active simultaneously: multi-shard mmap Leela REC_CTX, Chess960 (--t80-960),
        Syzygy (--syzygy-shard), Minimal Pairs (--pairs), Stockfish MultiPV Parquet (--golden)
      - bf16 autocast + grad_accum=2
      - Crosses 5% (Surprise [X]), 15%->25% (Bellman [C] + [AL] + [AJ]), 85% (Chess960 cooldown [I])
      - Mid-run stop at step 5 -> resume to step 10
      - Full eval_v5.py on exported ckpt_infer.pt (with aux_heads stripped)
    """
    t80_dir = tmp_path / "t80"
    c960_dir = tmp_path / "t80_960"
    runs_dir = tmp_path / "runs"
    t80_dir.mkdir()
    c960_dir.mkdir()

    # 2 train shards + val shard (80 total rows -> with bs=4, grad_accum=2 => 10 opt steps/epoch)
    np.save(t80_dir / "train_0000.npy", _make_rich_ctx_shard(40, castling_zero=False, seed=1))
    np.save(t80_dir / "train_0001.npy", _make_rich_ctx_shard(40, castling_zero=False, seed=2))
    np.save(t80_dir / "val.npy", _make_rich_ctx_shard(12, castling_zero=False, seed=3))

    # Chess960 castling == 0 shard
    np.save(c960_dir / "train_0000.npy", _make_rich_ctx_shard(16, castling_zero=True, seed=4))

    # Syzygy shard (<= 5 pieces)
    syz_path = str(tmp_path / "syzygy.npy")
    np.save(syz_path, _make_rich_ctx_shard(12, castling_zero=True, seed=5))

    # Minimal Pairs .npz
    pairs_path = str(tmp_path / "pairs.npz")
    b1, f1, e1 = _board_from_fen("r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
    b2, f2, e2 = _board_from_fen("r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP4/PPP2PPP/R1BQ1RK1 w - - 0 7")
    np.savez(
        pairs_path,
        board1=np.stack([b1] * 8),
        flags1=np.full(8, f1, dtype=np.uint8),
        ep1=np.full(8, e1, dtype=np.uint8),
        board2=np.stack([b2] * 8),
        flags2=np.full(8, f2, dtype=np.uint8),
        ep2=np.full(8, e2, dtype=np.uint8),
        v1=np.full(8, 0.52, dtype=np.float32),
        v2=np.full(8, 0.15, dtype=np.float32),
        mut_type=np.ones(8, dtype=np.uint8),
    )

    # Stockfish MultiPV Golden Parquet
    golden_path = str(tmp_path / "golden.parquet")
    fens_g = [
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    ] * 8
    pq.write_table(
        pa.table({
            "fen": fens_g,
            "eval_cp": [35.0, 20.0] * 8,
            "is_mate": [False] * 16,
            "pv_moves": ["f1b5", "c1g5"] * 8,
            "soft_q_moves": ["f1b5 f1c4 d2d4", "c1g5 h2h3 e1h1"] * 8,
            "soft_q_winp": ["0.55 0.53 0.42", "0.54 0.50 0.30"] * 8,
        }),
        golden_path,
    )

    common_argv = [
        "--t80", str(t80_dir),
        "--t80-960", str(c960_dir),
        "--syzygy-shard", syz_path,
        "--pairs", pairs_path,
        "--golden", golden_path,
        "--golden-batch", "4",
        "--pairs-count", "4",
        "--preset", "tiny",
        "--name", "e2e_full",
        "--ab-dir", str(runs_dir),
        "--batch-size", "4",
        "--grad-accum", "2",
        "--epochs", "1.0",
        "--in-ram-gb", "0.0000001",  # Force mmap streaming path!
        "--precision", "bf16",
        "--log-every", "1",
        "--val-every", "5",
        "--save-every", "5",
    ]

    # Phase A: run steps 0..5 then stop
    train_v5.main(common_argv + ["--max-steps", "5"])
    assert (runs_dir / "e2e_full" / "ckpt_latest.pt").exists()

    # Phase B: resume from step 5 -> step 10 (completes full epoch, crosses 85% 960 cooldown)
    train_v5.main(common_argv)

    run_out = runs_dir / "e2e_full"
    assert (run_out / "ckpt.pt").exists()
    assert (run_out / "ckpt_infer.pt").exists()
    assert (run_out / "metrics.json").exists()
    assert (runs_dir / "KET_QUA.md").exists()

    # Verify every single V5 signal logged and finite across steps 1..10
    with open(run_out / "train_log.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 10
    all_keys = set().union(*(r.keys() for r in rows))
    expected_keys = {
        "pol", "wdl", "val", "e", "q_nxt", "z", "f",
        "c", "al", "aj", "b_cons",
        "sf_pol", "sf_val", "r_q", "al_sf", "aj_sf",
        "syz", "pairs_j",
    }
    missing_keys = expected_keys - all_keys
    assert not missing_keys, f"Missing expected training log keys: {missing_keys}"
    for r in rows:
        for k, v in r.items():
            assert np.isfinite(v), f"Non-finite log value {k}={v} at step {r['step']}"

    # Verify ckpt_infer.pt loads cleanly (0 aux_heads keys) and passes full eval_v5.py suite
    ck_inf = torch.load(run_out / "ckpt_infer.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("aux_heads.") for k in ck_inf["model"])
    cfg_loaded = make_config("tiny")
    eval_model = ChessModelV5(cfg_loaded).eval()
    eval_model.load_state_dict(ck_inf["model"], strict=False)

    dev = torch.device("cpu")
    r_val = eval_leela_val(eval_model, str(t80_dir / "val.npy"), cfg_loaded, dev)
    r_hot = eval_hot_multipv(eval_model, golden_path, cfg_loaded, dev)
    r_cf = eval_counterfactuals(eval_model, pairs_path, cfg_loaded, dev)
    lat = measure_latency(eval_model, cfg_loaded, dev, bs=4, reps=2)

    for d in (r_val, r_hot, r_cf):
        assert all(np.isfinite(v) for v in d.values()), f"Non-finite eval metrics: {d}"
    assert np.isfinite(lat) and lat > 0.0
