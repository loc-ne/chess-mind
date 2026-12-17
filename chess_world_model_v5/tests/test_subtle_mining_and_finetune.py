"""Lightweight CPU unit tests for Subtle Positional Mining & Policy-Only Fine-Tuning."""
from __future__ import annotations
import json
import os
import sys

import chess
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from chess_v5.action_space import uci_to_action_id
from chess_v5.chess_ops import extract_all_batch
from chess_v5.config import make_config
from chess_v5.features import build_features
from chess_v5.losses import V5LossSuite
from chess_v5.model import ChessModelV5
from chess_v5.t80 import REC_CTX, pack_nibble_boards, unpack_ctx
from scripts import mine_subtle_v5
import train_v5


_PIECE_MAP = {
    (chess.PAWN, chess.WHITE): 1, (chess.KNIGHT, chess.WHITE): 2,
    (chess.BISHOP, chess.WHITE): 3, (chess.ROOK, chess.WHITE): 4,
    (chess.QUEEN, chess.WHITE): 5, (chess.KING, chess.WHITE): 6,
    (chess.PAWN, chess.BLACK): 7, (chess.KNIGHT, chess.BLACK): 8,
    (chess.BISHOP, chess.BLACK): 9, (chess.ROOK, chess.BLACK): 10,
    (chess.QUEEN, chess.BLACK): 11, (chess.KING, chess.BLACK): 12,
}


def _make_rec_ctx(fen: str, top1_uci: str, p1: float = 0.70, p2: float = 0.15) -> np.ndarray:
    """Build a single REC_CTX record from a White-to-move FEN."""
    b = chess.Board(fen)
    assert b.turn == chess.WHITE, "Helper expects canonical White-to-move FEN"
    arr = np.zeros(1, dtype=REC_CTX)
    sq_arr = np.zeros(64, dtype=np.uint8)
    for sq, pc in b.piece_map().items():
        sq_arr[sq] = _PIECE_MAP[(pc.piece_type, pc.color)]
    arr["board"][0] = pack_nibble_boards(sq_arr)

    flags = 0
    if b.has_kingside_castling_rights(chess.WHITE):
        flags |= 1
    if b.has_queenside_castling_rights(chess.WHITE):
        flags |= 2
    if b.has_kingside_castling_rights(chess.BLACK):
        flags |= 4
    if b.has_queenside_castling_rights(chess.BLACK):
        flags |= 8
    if b.is_check():
        flags |= 16
    arr["flags"][0] = flags
    arr["ep"][0] = chess.square_file(b.ep_square) if b.ep_square is not None else 8

    aid1 = uci_to_action_id(top1_uci, is_black_turn=False)
    # Pick a second legal move distinct from top1
    other_aids = [
        uci_to_action_id(m.uci(), is_black_turn=False)
        for m in b.legal_moves
        if m.uci() != top1_uci
    ]
    aid2 = other_aids[0] if other_aids else -1

    arr["aids"][0] = -1
    arr["aids"][0, 0] = aid1
    arr["probs"][0, 0] = int(round(p1 * 10000))
    if aid2 >= 0:
        arr["aids"][0, 1] = aid2
        arr["probs"][0, 1] = int(round(p2 * 10000))
        if len(other_aids) > 1 and (1.0 - p1 - p2) > 0:
            arr["aids"][0, 2] = other_aids[1]
            arr["probs"][0, 2] = int(round(max(0.0, 1.0 - p1 - p2) * 10000))
    arr["n"][0] = 2
    arr["q"][0] = np.float16(0.1)
    arr["d"][0] = np.float16(0.4)
    arr["zq"][0] = np.float16(0.0)
    arr["zd"][0] = np.float16(0.5)
    arr["nxt"][0] = -1
    return arr


def _build_7_test_positions() -> np.ndarray:
    """7 hand-crafted positions testing every Layer 5 & Layer 1 condition."""
    # 0. TRUE QUIET POSITIONAL (16 pieces): White plays Re1 (f1e1), Rook on f1 not attacked, no capture/promo/check
    r0 = _make_rec_ctx("r2q1rk1/pp3ppp/2n2n2/8/3PP3/2N2N2/PP3PPP/R2Q1RK1 w - - 0 1", "f1e1", p1=0.70, p2=0.15)
    # 1. CAPTURE (17 pieces): White plays d4xe5
    r1 = _make_rec_ctx("r2q1rk1/pp3ppp/2n2n2/4p3/3PP3/2N2N2/PP3PPP/R2Q1RK1 w - - 0 1", "d4e5", p1=0.70, p2=0.15)
    # 2. PROMOTION (11 pieces): White pawn a7a8q
    r2 = _make_rec_ctx("4r1k1/P4ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "a7a8q", p1=0.80, p2=0.10)
    # 3. QUIET CHECK (14 pieces): White Rook plays Re8+ (e1e8)
    r3 = _make_rec_ctx("5k2/pp3ppp/2n2n2/8/3P4/2N2N2/PP3PPP/4R1K1 w - - 0 1", "e1e8", p1=0.70, p2=0.15)
    # 4. ESCAPING ATTACKED PIECE (17 pieces): White Knight on f3 is attacked by Black Bishop on g4, moves f3d2
    r4 = _make_rec_ctx("r2q1rk1/pp3ppp/2n2n2/8/3PP1b1/2N2N2/PP3PPP/R2Q1RK1 w - - 0 1", "f3d2", p1=0.70, p2=0.15)
    # 5. TOO FEW PIECES (5 pieces < min_pieces=6)
    r5 = _make_rec_ctx("4k3/8/8/8/8/8/4P3/R3K2r w - - 0 1", "a1a2", p1=0.70, p2=0.15)
    # 6. UNCLEAR LEELA MOVE (16 pieces, p1=0.35 < 0.45, margin=0.05 < 0.15)
    r6 = _make_rec_ctx("r2q1rk1/pp3ppp/2n2n2/8/3PP3/2N2N2/PP3PPP/R2Q1RK1 w - - 0 1", "f1e1", p1=0.35, p2=0.30)
    return np.concatenate([r0, r1, r2, r3, r4, r5, r6], axis=0)


def test_layer1_and_layer5_filters_exact():
    chunk = _build_7_test_positions()
    # Stage A: Layer 5 + fast Layer 1 (drops pos 5, 6 by L5; drops pos 1, 2 by fast L1)
    idx_a, b_a, a0_a, n_l5 = mine_subtle_v5.filter_stage_a_numpy(
        chunk, min_pieces=6, max_pieces=28, min_p1=0.45, min_margin=0.15
    )
    assert n_l5 == 5  # pos 0, 1, 2, 3, 4 pass Layer 5
    assert list(idx_a) == [0, 3, 4]  # pos 1 (capture) and pos 2 (promo) rejected

    # Stage B: exact Layer 1 via Rust (drops pos 3 quiet check, drops pos 4 attacked src)
    idx_b, ext_b = mine_subtle_v5.filter_stage_b_rust(
        b_a, chunk["flags"][idx_a], chunk["ep"][idx_a], a0_a, allow_attacked_src=False
    )
    kept_global = idx_a[idx_b]
    assert list(kept_global) == [0], f"Expected only pos 0 to pass Layer 1, got {kept_global}"
    assert ext_b["atk_bits"].shape[0] == 1

    # With allow_attacked_src=True, pos 4 should also pass (still rejecting pos 3 check)
    idx_b_allow, _ = mine_subtle_v5.filter_stage_b_rust(
        b_a, chunk["flags"][idx_a], chunk["ep"][idx_a], a0_a, allow_attacked_src=True
    )
    assert list(idx_a[idx_b_allow]) == [0, 4]


def test_mine_subtle_e2e_stage_c(tmp_path):
    chunk = _build_7_test_positions()
    in_dir = tmp_path / "t80"
    in_dir.mkdir()
    np.save(in_dir / "train_0000.npy", chunk)

    cfg = make_config("tiny", use_history=False)
    torch.manual_seed(0)
    model = ChessModelV5(cfg).eval()
    ckpt = tmp_path / "ckpt_tiny.pt"
    torch.save({"cfg": model.config_dict(), "model": model.export_inference_state_dict()}, ckpt)

    # Case 1: max_v5_prob=0.25 -> random tiny model assigns ~0.03 prob to aid0 -> Layer 4 KEEPS pos 0
    out_keep = tmp_path / "out_keep"
    stats_keep = mine_subtle_v5.main([
        "--ckpt", str(ckpt),
        "--t80", str(in_dir),
        "--out-dir", str(out_keep),
        "--batch-size", "4",
        "--precision", "fp32",
        "--max-v5-prob", "0.25",
    ])
    assert stats_keep["scanned"] == 7
    assert stats_keep["pass_layer5"] == 5
    assert stats_keep["pass_layer1"] == 1
    assert stats_keep["pass_layer4"] == 1
    assert (out_keep / "train_0000.npy").exists()
    assert (out_keep / "mine_stats.json").exists()
    mined = np.load(out_keep / "train_0000.npy")
    assert len(mined) == 1 and mined.dtype == REC_CTX

    # Case 2: max_v5_prob=0.0 -> impossible to satisfy (softmax > 0) -> Layer 4 REJECTS pos 0
    out_drop = tmp_path / "out_drop"
    stats_drop = mine_subtle_v5.main([
        "--ckpt", str(ckpt),
        "--t80", str(in_dir),
        "--out-dir", str(out_drop),
        "--batch-size", "4",
        "--precision", "fp32",
        "--max-v5-prob", "0.0",
    ])
    assert stats_drop["pass_layer1"] == 1
    assert stats_drop["pass_layer4"] == 0
    assert not (out_drop / "train_0000.npy").exists()


def test_subtle_mask_zeroes_value_wdl_gradients():
    """Verify Trap 2 protection: subtle_mask=True zeroes WDL & Value loss and gradients."""
    cfg = make_config(
        "tiny",
        use_history=False,
        use_move_reasoning=False,
        threat_mode="none",
    )
    torch.manual_seed(42)
    model = ChessModelV5(cfg).train()
    crit = V5LossSuite()

    rows = _build_7_test_positions()[:4]
    raw = torch.from_numpy(np.ascontiguousarray(rows.view(np.uint8).reshape(4, -1)))
    b = unpack_ctx(raw)
    ext = extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False)
    b.update(ext)
    sq_cur, _, rule = build_features(b["board"], b["castling"], b["ep"], b["check"])

    # 1. All-subtle batch -> WDL and Value losses must be 0.0 and produce zero grad on wdl_head & value_head
    model.zero_grad()
    out = model(sq_cur, rule, atk_bits=b["atk_bits"])
    loss, logs = crit.compute_leela_loss(
        out=out, batch=b, step=0, total_steps=100,
        subtle_mask=torch.ones(4, dtype=torch.bool),
    )
    assert logs["wdl"] == 0.0
    assert logs["val"] == 0.0
    assert logs["pol"] > 0.0
    loss.backward()
    for p in model.wdl_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0
    for p in model.value_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0
    pol_grad_norm = sum(float(p.grad.abs().sum()) for p in model.policy_head.parameters() if p.grad is not None)
    assert pol_grad_norm > 0.0

    # 2. Mixed batch (1 subtle, 3 standard) -> WDL and Value losses are finite > 0 and train wdl/value heads
    model.zero_grad()
    out2 = model(sq_cur, rule, atk_bits=b["atk_bits"])
    mix_mask = torch.tensor([True, False, False, False], dtype=torch.bool)
    loss2, logs2 = crit.compute_leela_loss(
        out=out2, batch=b, step=0, total_steps=100, subtle_mask=mix_mask,
    )
    assert logs2["wdl"] > 0.0 and np.isfinite(logs2["wdl"])
    assert logs2["val"] > 0.0 and np.isfinite(logs2["val"])
    loss2.backward()
    wdl_grad_norm = sum(float(p.grad.abs().sum()) for p in model.wdl_head.parameters() if p.grad is not None)
    val_grad_norm = sum(float(p.grad.abs().sum()) for p in model.value_head.parameters() if p.grad is not None)
    assert wdl_grad_norm > 0.0 and val_grad_norm > 0.0


def test_train_v5_init_from_and_subtle_mix(tmp_path):
    """End-to-end 2-step CPU fine-tune with --init-from + --subtle + --subtle-frac 0.25."""
    rows = np.concatenate([_build_7_test_positions()[:4]] * 4, axis=0)  # 16 rows
    t80_dir = tmp_path / "t80"
    sub_dir = tmp_path / "subtle"
    ab_dir = tmp_path / "runs"
    t80_dir.mkdir()
    sub_dir.mkdir()
    np.save(t80_dir / "train_0000.npy", rows)
    np.save(t80_dir / "val.npy", rows[:4])
    np.save(sub_dir / "train_0000.npy", rows[:4])

    # Full checkpoint (with aux heads), like ckpt_best.pt
    cfg = make_config("tiny")
    torch.manual_seed(7)
    base_model = ChessModelV5(cfg)
    base_ckpt = tmp_path / "ckpt_base.pt"
    torch.save({"cfg": base_model.config_dict(), "model": base_model.state_dict()}, base_ckpt)

    train_v5.main([
        "--t80", str(t80_dir),
        "--subtle", str(sub_dir),
        "--subtle-frac", "0.25",
        "--init-from", str(base_ckpt),
        "--preset", "tiny",
        "--name", "ft_test",
        "--ab-dir", str(ab_dir),
        "--batch-size", "4",
        "--max-steps", "2",
        "--save-every", "2",
        "--val-every", "2",
        "--log-every", "1",
        "--precision", "fp32",
    ])

    run_out = ab_dir / "ft_test"
    assert (run_out / "ckpt_latest.pt").exists()
    assert (run_out / "ckpt_best_infer.pt").exists()
    ck = torch.load(run_out / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    assert ck["sig"]["init_from"] == "ckpt_base.pt"
    assert ck["sig"]["subtle_frac"] == 0.25


def test_train_v5_init_from_rejects_infer_checkpoint(tmp_path):
    """*_infer.pt has no aux heads: fine-tuning from it would re-init them randomly, so it must be refused."""
    import pytest
    rows = np.concatenate([_build_7_test_positions()[:4]] * 4, axis=0)
    t80_dir = tmp_path / "t80"
    t80_dir.mkdir()
    np.save(t80_dir / "train_0000.npy", rows)
    np.save(t80_dir / "val.npy", rows[:4])
    m = ChessModelV5(make_config("tiny"))
    ck = tmp_path / "ckpt_best_infer.pt"
    torch.save({"cfg": m.config_dict(), "model": m.export_inference_state_dict()}, ck)
    with pytest.raises(SystemExit, match="aux_heads"):
        train_v5.main(["--t80", str(t80_dir), "--init-from", str(ck), "--preset", "tiny", "--name", "x", "--ab-dir", str(tmp_path / "r"),
                       "--batch-size", "4", "--max-steps", "1", "--precision", "fp32"])


def test_discover_shards_skip_rows_skips_whole_shards(tmp_path):
    rows = np.concatenate([_build_7_test_positions()[:4]] * 2, axis=0)  # 8 rows / shard
    for i in range(3):
        np.save(tmp_path / f"train_{i:04d}.npy", rows)
    take, n, _ = train_v5.discover_shards([str(tmp_path)], 100, skip_rows=8)
    assert [os.path.basename(f) for f, _ in take] == ["train_0001.npy", "train_0002.npy"] and n == 16
    take, n, _ = train_v5.discover_shards([str(tmp_path)], 100, skip_rows=9)   # vắt qua mốc => bỏ trọn shard 1
    assert [os.path.basename(f) for f, _ in take] == ["train_0002.npy"] and n == 8
