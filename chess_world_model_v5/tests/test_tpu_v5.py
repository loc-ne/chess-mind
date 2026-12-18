"""Lightweight CPU-only tests for Kaggle TPU v5e-8 training pipeline (`train_v5_tpu.py`)."""
from __future__ import annotations
import copy
import json
import os
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import MOVE_TO_ACTION_ID
from chess_v5.chess_ops import extract_attack_bitmasks
from chess_v5.config import make_config
from chess_v5.features import unpack_atk_bits_gpu
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW
from chess_v5.t80 import REC_CTX, TOP, pack_nibble_boards
from train_v5_tpu import MuonAdamWXLA, build_static_tpu_batch_cpu, main as tpu_main

_PROMO = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}


def _board_to_canon(b: chess.Board) -> tuple[np.ndarray, int, int]:
    arr = np.zeros(64, dtype=np.uint8)
    stm = b.turn
    for sq, p in b.piece_map().items():
        csq = (sq ^ 56) if stm == chess.BLACK else sq
        arr[csq] = p.piece_type + (0 if p.color == stm else 6)
    c0 = int(b.has_kingside_castling_rights(stm))
    c1 = int(b.has_queenside_castling_rights(stm))
    c2 = int(b.has_kingside_castling_rights(not stm))
    c3 = int(b.has_queenside_castling_rights(not stm))
    flags = c0 | (c1 << 1) | (c2 << 2) | (c3 << 3) | (int(b.is_check()) << 4)
    ep = chess.square_file(b.ep_square) if b.has_legal_en_passant() else 8
    return arr, flags, ep


def _make_synthetic_rec_ctx(n_rows: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = np.zeros(n_rows, dtype=REC_CTX)
    b = chess.Board()
    for i in range(n_rows):
        if b.is_game_over() or b.ply() > 40:
            b = chess.Board()
        leg = list(b.legal_moves)
        arr, flags, ep = _board_to_canon(b)
        rows[i]["board"] = pack_nibble_boards(arr)
        rows[i]["flags"] = flags
        rows[i]["ep"] = ep
        x = 56 if b.turn == chess.BLACK else 0
        aids = np.full(TOP, -1, dtype=np.int16)
        probs = np.zeros(TOP, dtype=np.uint16)
        k = min(len(leg), 4)
        chosen = rng.choice(len(leg), size=k, replace=False)
        for j, ci in enumerate(chosen):
            mv = leg[int(ci)]
            aids[j] = MOVE_TO_ACTION_ID[(mv.from_square ^ x, mv.to_square ^ x, _PROMO[mv.promotion])]
            probs[j] = 1000 // k
        rows[i]["aids"] = aids
        rows[i]["probs"] = probs
        rows[i]["q"] = np.float16(0.2)
        rows[i]["d"] = np.float16(0.5)
        rows[i]["zq"] = np.float16(0.1)
        rows[i]["zd"] = np.float16(0.5)
        rows[i]["nhist"] = 1
        rows[i]["hist"][0] = pack_nibble_boards(arr)
        rows[i]["fmask"] = 1
        rows[i]["fut"][0] = pack_nibble_boards(arr)
        rows[i]["nxt"] = np.array([aids[0], aids[0], aids[0], -1], dtype=np.int16)
        b.push(leg[int(rng.integers(0, len(leg)))])
    return rows


def test_unpack_atk_bits_uint8_4d_equiv():
    rows = _make_synthetic_rec_ctx(8, seed=1)
    raw = torch.from_numpy(rows.view(np.uint8).reshape(8, -1))
    from chess_v5.t80 import unpack_ctx
    b = unpack_ctx(raw)
    atk_i64 = extract_attack_bitmasks(b["board"], b["flags"], b["ep"])
    atk_u8 = torch.from_numpy(np.ascontiguousarray(atk_i64.numpy()).view(np.uint8).reshape(8, 7, 64, 8))
    out_i64 = unpack_atk_bits_gpu(atk_i64, dtype=torch.float32)
    out_u8 = unpack_atk_bits_gpu(atk_u8, dtype=torch.float32)
    assert out_i64.shape == (8, 7, 64, 64)
    assert torch.equal(out_i64, out_u8)


def test_muon_adamw_xla_equiv():
    torch.manual_seed(0)
    m1 = ChessModelV5(make_config("tiny"))
    m2 = copy.deepcopy(m1)
    o1 = MuonAdamW(m1)
    o2 = MuonAdamWXLA(m2)
    for step in range(3):
        scale = 0.5 if step == 2 else 1.0
        o1.set_lr_scale(scale)
        o2.set_lr_scale(scale)
        for m in (m1, m2):
            for p in m.parameters():
                g = torch.Generator().manual_seed(hash(tuple(p.shape)) % 1000 + step)
                p.grad = torch.randn(p.shape, generator=g)
        o1.step()
        o2.step()
    for (n, a), b in zip(m1.named_parameters(), m2.parameters()):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), n
    assert len(o1.state_dict()["param_groups"]) == len(o2.state_dict()["param_groups"])


def test_static_batch_builder_shapes():
    cfg = make_config("tiny")
    shapes_seen = None
    for seed in (2, 3, 4):
        rows = _make_synthetic_rec_ctx(16, seed=seed)
        raw = torch.from_numpy(rows.view(np.uint8).reshape(16, -1))
        b = build_static_tpu_batch_cpu(raw, cfg=cfg, q_mix=0.7, m_fixed=64)
        cur_shapes = {k: (tuple(v.shape), v.dtype) for k, v in sorted(b.items())}
        assert cur_shapes["move_aid"] == ((16, 64), torch.int64)
        assert cur_shapes["atk_u8"] == ((16, 7, 64, 8), torch.uint8)
        assert cur_shapes["f_atk_u8"] == ((3, 7, 64, 8), torch.uint8)
        assert cur_shapes["c_atk_u8"] == ((6, 7, 64, 8), torch.uint8)
        assert cur_shapes["m_atk_u8"] == ((1, 7, 64, 8), torch.uint8)
        if shapes_seen is None:
            shapes_seen = cur_shapes
        else:
            assert cur_shapes == shapes_seen


def test_tpu_cpu_dryrun_init_train_resume(tmp_path):
    data_dir = tmp_path / "t91"
    sub_dir = tmp_path / "subtle"
    ab_dir = tmp_path / "runs"
    data_dir.mkdir()
    sub_dir.mkdir()

    train_rows = _make_synthetic_rec_ctx(32, seed=10)
    val_rows = _make_synthetic_rec_ctx(16, seed=11)
    sub_rows = _make_synthetic_rec_ctx(16, seed=12)
    np.save(data_dir / "train_0000.npy", train_rows)
    np.save(data_dir / "val.npy", val_rows)
    np.save(sub_dir / "train_0000.npy", sub_rows)

    cfg = make_config("tiny")
    init_ckpt = tmp_path / "init_full.pt"
    m0 = ChessModelV5(cfg)
    torch.save({"cfg": m0.config_dict(), "model": m0.state_dict()}, init_ckpt)

    common = [
        "--cpu-test",
        "--t80", str(data_dir),
        "--val-npy", str(data_dir / "val.npy"),
        "--subtle", str(sub_dir),
        "--subtle-frac", "0.25",
        "--init-from", str(init_ckpt),
        "--skip-aux-warmup",
        "--preset", "tiny",
        "--name", "tpu_dry",
        "--ab-dir", str(ab_dir),
        "--per-chip-batch", "8",
        "--max-moves", "64",
        "--limit", "32",
        "--val-every", "1",
        "--save-every", "1",
        "--log-every", "1",
    ]
    tpu_main(common + ["--max-steps", "2"])

    run_dir = ab_dir / "tpu_dry"
    for fn in ("ckpt_latest.pt", "ckpt_best.pt", "ckpt_best_infer.pt", "ckpt.pt", "ckpt_infer.pt", "metrics.json", "train_log.jsonl"):
        assert (run_dir / fn).exists(), f"Missing {fn}"
    c_lat = torch.load(run_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert c_lat["step"] == 2

    # Resume to step 3
    tpu_main(common + ["--max-steps", "3"])
    c_lat2 = torch.load(run_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert c_lat2["step"] == 3
    m_res = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert np.isfinite(m_res["val"]["ce_policy"])

    # Verify inference checkpoint loads cleanly into ChessModelV5
    ck_inf = torch.load(run_dir / "ckpt_best_infer.pt", map_location="cpu", weights_only=False)
    m_test = ChessModelV5(make_config("tiny"))
    missing, unexpected = m_test.load_state_dict(ck_inf["model"], strict=False)
    assert not unexpected
    assert all(k.startswith("aux_heads.") for k in missing)
