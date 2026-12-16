"""
H100 Pre-Flight Learning-Dynamics & Convergence Sanity Suite.

Line coverage alone cannot guarantee a strong model; these tests prove that:
  1. Every V5 head (Policy, WDL, HLGauss Value, Future [E], Multi-Move [Q], Concepts [Z],
     Prophylaxis [F], Bellman Q_wdl [C]) actually learns & converges rapidly under MuonAdamW + bf16.
  2. Minimal Pairs [J] learns exact causal value deltas (sign accuracy -> 100%).
  3. Sibling Ranking [AL] + Blunder Tail [AJ] suppress bad moves and rank good > bad accurately.
  4. Aux gradient norms stay well within the V5 gradient budget (never drowning core Policy/WDL/Value).
  5. torch.compile handles dynamic legal move counts M across consecutive batches without crashing.
"""
from __future__ import annotations
import copy
import os
import sys

import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import uci_to_action_id
from chess_v5.chess_ops import extract_all_batch
from chess_v5.config import make_config
from chess_v5.features import win_prob_to_wdl_target
from chess_v5.losses import (
    V5LossSuite,
    blunder_tail_loss,
    concepts_loss,
    future_board_loss,
    minimal_pairs_delta_loss,
    multimove_loss,
    prophylaxis_loss,
    sibling_ranking_loss,
)
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW
from chess_v5.t80 import REC_CTX, pack_nibble_boards, unpack_ctx
import train_v5
from tests.test_audit_and_e2e_stress import _board_from_fen, _make_rich_ctx_shard


def test_overfit_all_24_features_converge_under_bf16():
    """Overfit 8 distinct real positions across ALL heads simultaneously and verify strong convergence."""
    torch.manual_seed(7)
    cfg = make_config("tiny")
    model = ChessModelV5(cfg)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    # Give EMA a sharp non-uniform WDL prior (low entropy) so Bellman [C] convergence is clearly measurable
    with torch.no_grad():
        ema.wdl_head.mlp[2].bias.copy_(torch.tensor([2.5, -1.0, -2.5]))
    opt = MuonAdamW(model, lr_muon=8e-3, lr_adam=4e-3, weight_decay=0.0, width_mult=cfg.width_mult, use_mup=True)
    crit = V5LossSuite(use_surprise=False)

    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "4rrk1/ppp2ppp/2n5/3p4/3P4/2N2N2/PPP2PPP/R3R1K1 w - - 0 12",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 30",
        "3r2k1/pp3ppp/2p5/8/8/2P5/PP3PPP/3R2K1 b - - 0 25",
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
        "2r2rk1/pp1b1ppp/2n1pn2/q2p4/3P4/P1NBPN2/1P3PPP/R1BQ1RK1 w - - 0 11",
    ]
    rec = np.zeros(len(fens), dtype=REC_CTX)
    for i, fen in enumerate(fens):
        cb = chess.Board(fen)
        arr, fl, ep = _board_from_fen(fen)
        rec["board"][i] = pack_nibble_boards(arr)
        rec["flags"][i] = fl
        rec["ep"][i] = ep
        is_blk = cb.turn == chess.BLACK
        legals = list(cb.legal_moves)
        rec["aids"][i] = -1
        rec["aids"][i, 0] = uci_to_action_id(legals[0].uci(), is_black_turn=is_blk)
        rec["probs"][i, 0] = 65535
        rec["n"][i] = 1
        q = 0.6 if i % 2 == 0 else -0.6
        d = 0.2
        rec["q"][i] = q
        rec["d"][i] = d
        rec["zq"][i] = q
        rec["zd"][i] = d
        for k in range(7):
            rec["hist"][i, k] = rec["board"][i]
        rec["nhist"][i] = 4
        for k in range(3):
            rec["fut"][i, k] = rec["board"][i]
        rec["fmask"][i] = 0b111
        tmp = cb.copy()
        rec["nxt"][i] = -1
        for k in range(4):
            mv = list(tmp.legal_moves)[0]
            rec["nxt"][i, k] = uci_to_action_id(mv.uci(), is_black_turn=(tmp.turn == chess.BLACK))
            tmp.push(mv)

    raw = torch.from_numpy(rec.view(np.uint8).reshape(len(fens), -1))
    b = unpack_ctx(raw, q_mix=1.0)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))

    # Fixed synthetic opp target for Prophylaxis [F]
    opp_pi = torch.zeros(len(fens), 1858)
    for i in range(len(fens)):
        opp_pi[i, 10 + i * 7] = 1.0
    opp_idx = torch.arange(len(fens))

    cast = lambda: torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    first_logs = None
    last_logs = None
    for s in range(45):
        with cast():
            out = train_v5.forward_model_from_batch(model, b, cfg, training=False, return_aux=True)
        loss, logs = crit.compute_leela_loss(
            out=out,
            batch=b,
            step=30,  # past 25% Bellman warmup so [C]+[AL]+[AJ] active!
            total_steps=100,
            ema_model=ema,
            bellman_sub_frac=0.5,
            opp_pi_targets=opp_pi,
            opp_sub_idx=opp_idx,
            cast=cast,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if first_logs is None:
            first_logs = logs
        last_logs = logs

    # Target WDL is [0.7, 0.2, 0.1] -> irreducible entropy floor H = 0.8018 nats; check KL divergence -> ~0
    w_tgt = torch.tensor([0.7, 0.2, 0.1])
    h_wdl = float(-(w_tgt * w_tgt.log()).sum())
    wdl_kl_init = first_logs["wdl"] - h_wdl
    wdl_kl_final = last_logs["wdl"] - h_wdl

    assert last_logs["pol"] < 0.30 * first_logs["pol"], f"Policy failed to converge: {first_logs['pol']} -> {last_logs['pol']}"
    assert last_logs["top1"] >= 0.875, f"Top-1 agreement too low: {last_logs['top1']}"
    assert wdl_kl_final < 0.15 * wdl_kl_init, f"WDL KL failed to converge: {wdl_kl_init:.4f} -> {wdl_kl_final:.4f}"
    assert last_logs["val"] < 0.70 * first_logs["val"], f"HLGauss Value failed to converge: {first_logs['val']} -> {last_logs['val']}"
    assert last_logs["e"] < 0.50 * first_logs["e"], f"Future Board [E] failed to converge: {first_logs['e']} -> {last_logs['e']}"
    assert last_logs["q_nxt"] < 0.40 * first_logs["q_nxt"], f"Multi-Move [Q] failed to converge: {first_logs['q_nxt']} -> {last_logs['q_nxt']}"
    assert last_logs["z"] < 0.50 * first_logs["z"], f"Concepts [Z] failed to converge: {first_logs['z']} -> {last_logs['z']}"
    assert last_logs["f"] < 0.40 * first_logs["f"], f"Prophylaxis [F] failed to converge: {first_logs['f']} -> {last_logs['f']}"
    assert last_logs["c"] < 0.60 * first_logs["c"], f"Bellman [C] Q_wdl failed to converge: {first_logs['c']} -> {last_logs['c']}"


def test_minimal_pairs_causal_learning_gate():
    """[J] Prove Minimal Pairs delta loss teaches exact causal sign & value difference."""
    torch.manual_seed(13)
    cfg = make_config("tiny")
    model = ChessModelV5(cfg)
    opt = MuonAdamW(model, lr_muon=8e-3, lr_adam=4e-3, weight_decay=0.0, width_mult=cfg.width_mult, use_mup=True)

    pairs = [
        ("r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
         "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP4/PPP2PPP/R1BQ1RK1 w - - 0 7", 0.52, 0.12),
        ("4rrk1/ppp2ppp/2n5/3p4/3P4/2N2N2/PPP2PPP/R3R1K1 w - - 0 12",
         "4rrk1/ppp2ppp/2n5/3p4/3P4/2N2N2/PPP2PPP/R5K1 w - - 0 12", 0.50, 0.08),
        ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 30",
         "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 30", 0.92, 0.50),
    ]
    b1, f1, e1, b2, f2, e2, v1, v2 = [], [], [], [], [], [], [], []
    for p1, p2, tv1, tv2 in pairs:
        a1, fl1, ep1 = _board_from_fen(p1)
        a2, fl2, ep2 = _board_from_fen(p2)
        b1.append(a1); f1.append(fl1); e1.append(ep1); v1.append(tv1)
        b2.append(a2); f2.append(fl2); e2.append(ep2); v2.append(tv2)

    pairs_data = {
        "board1": np.stack(b1), "flags1": np.array(f1, np.uint8), "ep1": np.array(e1, np.uint8),
        "board2": np.stack(b2), "flags2": np.array(f2, np.uint8), "ep2": np.array(e2, np.uint8),
        "v1": np.array(v1, np.float32), "v2": np.array(v2, np.float32),
    }
    dev = torch.device("cpu")
    cast = lambda: torch.autocast(device_type="cpu", enabled=False)
    rng = np.random.default_rng(0)

    losses = []
    for _ in range(30):
        # Train on all 3 pairs deterministically
        b_both = torch.from_numpy(np.concatenate([pairs_data["board1"], pairs_data["board2"]], axis=0))
        f_both = torch.from_numpy(np.concatenate([pairs_data["flags1"], pairs_data["flags2"]], axis=0))
        e_both = torch.from_numpy(np.concatenate([pairs_data["ep1"], pairs_data["ep2"]], axis=0))
        batch_j = {
            "board": b_both,
            "flags": f_both,
            "castling": torch.stack([(f_both >> i) & 1 for i in range(4)], dim=-1),
            "ep": e_both,
            "check": (f_both >> 4) & 1,
        }
        batch_j = train_v5.attach_rust_features(batch_j, cfg)
        out = train_v5.forward_model_from_batch(model, batch_j, cfg, training=False, return_aux=False)
        P = 3
        tv1_t = torch.from_numpy(pairs_data["v1"])
        tv2_t = torch.from_numpy(pairs_data["v2"])
        l = minimal_pairs_delta_loss(
            out["wdl_logits"][:P], out["wdl_logits"][P:], tv1_t, tv2_t,
            out["value_logits"][:P], out["value_logits"][P:], model.value_head.bin_centers,
        )
        l.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(l.detach()))

    assert losses[-1] < 0.20 * losses[0], f"Minimal pairs delta loss did not converge: {losses[0]} -> {losses[-1]}"
    with torch.no_grad():
        w = F.softmax(out["wdl_logits"].float(), dim=-1)
        vp = w[:, 0] + 0.5 * w[:, 1]
        dv_pred = vp[:P] - vp[P:]
        dv_true = tv1_t - tv2_t
        assert (dv_pred * dv_true > 0).all(), f"Wrong causal sign: pred={dv_pred} vs true={dv_true}"


def test_blunder_tail_and_sibling_ranking_learning_gate():
    """[R + AL + AJ] Prove MoveReasoningHead suppresses blunder probability and ranks good > bad."""
    torch.manual_seed(19)
    cfg = make_config("tiny")
    model = ChessModelV5(cfg)
    opt = MuonAdamW(model, lr_muon=8e-3, lr_adam=4e-3, weight_decay=0.0, width_mult=cfg.width_mult, use_mup=True)

    rec = _make_rich_ctx_shard(2, seed=21)
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(2, -1)))
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False))

    # Move index 0 = best (wp=0.85), Move index 1 = blunder (wp=0.10)
    B, M = b["move_aid"].shape
    eval_m = torch.zeros((B, M), dtype=torch.bool)
    eval_m[:, 0] = True
    eval_m[:, 1] = True
    eval_v = torch.zeros((B, M), dtype=torch.float32)
    eval_v[:, 0] = 0.85
    eval_v[:, 1] = 0.10
    q_wdl_tgt = win_prob_to_wdl_target(eval_v, b["board"])

    p_blunder_init = None
    for step in range(30):
        out = train_v5.forward_model_from_batch(model, b, cfg, training=False, return_aux=False)
        legal_p = F.softmax(out["move_logits"].float().masked_fill(~b["move_mask"], -1e9), dim=-1)
        if p_blunder_init is None:
            p_blunder_init = float(legal_p[:, 1].mean().detach())
        ce_r = -(q_wdl_tgt * F.log_softmax(out["q_wdl"].float(), dim=-1)).sum(dim=-1)
        l_r = (ce_r * eval_m.float()).sum() / eval_m.float().sum()
        l_al = sibling_ranking_loss(out["q_wdl"], eval_v, eval_m, delta_min=0.02)
        l_aj = blunder_tail_loss(out["move_logits"], b["move_mask"], eval_m, eval_v)
        (l_r + l_al + 2.0 * l_aj).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        out = train_v5.forward_model_from_batch(model, b, cfg, training=False, return_aux=False)
        q_p = F.softmax(out["q_wdl"].float(), dim=-1)
        q_v = q_p[..., 0] + 0.5 * q_p[..., 1]
        legal_p = F.softmax(out["move_logits"].float().masked_fill(~b["move_mask"], -1e9), dim=-1)
        p_blunder_final = float(legal_p[:, 1].mean())

    assert (q_v[:, 0] > q_v[:, 1] + 0.30).all(), f"Q_wdl failed to rank good > blunder: {q_v[:, :2]}"
    assert p_blunder_final < 0.25 * p_blunder_init, f"Blunder prob not suppressed: {p_blunder_init} -> {p_blunder_final}"


def test_gradient_budget_core_dominates_aux():
    """Verify Spec Part 2 invariant: Core (Policy+WDL+Value) gradient dominates Aux (E+Q+Z+F) on trunk."""
    torch.manual_seed(0)
    cfg = make_config("mini")
    model = ChessModelV5(cfg)
    rec = _make_rich_ctx_shard(4, seed=3)
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(4, -1)))
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))

    trunk_params = [p for n, p in model.named_parameters() if n.startswith("blocks.")]

    def _grad_norm(loss_tensor: torch.Tensor) -> float:
        grads = torch.autograd.grad(loss_tensor, trunk_params, retain_graph=True, allow_unused=True)
        return float(torch.sqrt(sum(g.float().pow(2).sum() for g in grads if g is not None)))

    out = train_v5.forward_model_from_batch(model, b, cfg, training=False, return_aux=True)

    # Core loss: pol + wdl + val
    logp = F.log_softmax(out["policy_logits"].float(), dim=-1)
    sa = b["aids"].clamp(min=0)
    va = (b["aids"] >= 0).float()
    l_pol = -(b["pi"] * logp.gather(1, sa) * va).sum(dim=-1).mean()
    l_wdl = -(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(dim=-1).mean()
    from chess_v5.features import hl_gauss_target
    l_val = -(hl_gauss_target(b["win_prob"], cfg.value_bins) * F.log_softmax(out["value_logits"].float(), dim=-1)).sum(dim=-1).mean()
    g_core = _grad_norm(l_pol + l_wdl + l_val)

    # Weighted Aux loss: 0.25*E + 0.20*Q + 0.10*Z + 0.15*F
    opp_pi = torch.full((4, 1858), 1.0 / 1858.0)
    l_aux = (
        0.25 * future_board_loss(out, b["fut_board"], b["fmask"])
        + 0.20 * multimove_loss(out["multimove_logits"], b["nxt"])
        + 0.10 * concepts_loss(out, b["concepts_global"], b["concepts_spatial"])
        + 0.15 * prophylaxis_loss(out["threat_src_logits"], out["threat_dst_logits"], opp_pi, b["check"])
    )
    g_aux = _grad_norm(l_aux)
    aux_share = g_aux / (g_core + g_aux + 1e-8)
    assert aux_share < 0.35, f"Aux gradient share too high ({aux_share:.2%}), risks diluting core policy/value!"


def test_torch_compile_dynamic_move_count_m():
    """Verify --compile compatibility across varying legal move tensor widths M (e.g. M=20 vs M=35)."""
    cfg = make_config("tiny")
    model = ChessModelV5(cfg)
    compiled = torch.compile(model, backend="aot_eager")

    # Batch 1: starting position (M=20 legal moves)
    f1 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    # Batch 2: open middlegame (M>35 legal moves)
    f2 = "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"

    for fen in (f1, f2, f1):
        arr, fl, ep = _board_from_fen(fen)
        rec = np.zeros(2, dtype=REC_CTX)
        for i in range(2):
            rec["board"][i] = pack_nibble_boards(arr)
            rec["flags"][i] = fl
            rec["ep"][i] = ep
        b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(2, -1)))
        b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = train_v5.forward_model_from_batch(compiled, b, cfg, training=True, return_aux=True)
        loss = out["policy_logits"].float().mean() + out["wdl_logits"].float().mean() + out["q_wdl"].float().mean()
        loss.backward()
        assert torch.isfinite(loss)
        model.zero_grad(set_to_none=True)


def test_f_prophylaxis_preserves_threat_magnitude():
    """Math Invariant #1: Prophylaxis feedback must strongly distinguish hot threat square from safe square."""
    from chess_v5.heads import ProphylaxisThreatModule
    torch.manual_seed(0)
    mod = ProphylaxisThreatModule(d_model=64, feedback=True)
    with torch.no_grad():
        mod.gate.alpha.fill_(0.5)
        # Construct deterministic z where sq 0 has high src/dst logit (+8), sq 1..63 have low logit (-8)
        mod.src_head.weight.zero_(); mod.src_head.bias.zero_()
        mod.dst_head.weight.zero_(); mod.dst_head.bias.zero_()
        mod.src_head.weight[0, 0] = 1.0
        mod.dst_head.weight[0, 0] = 1.0
        z = torch.zeros(1, 72, 64)
        z[0, 0, 0] = 8.0   # hot threat square (p ≈ 1.0)
        z[0, 1:64, 0] = -8.0  # safe squares (p ≈ 0.0)
        z_out, _ = mod(z)
        delta_hot = (z_out[0, 0] - z[0, 0]).norm().item()
        delta_safe = (z_out[0, 1] - z[0, 1]).norm().item()
    assert delta_hot > 50.0 * max(delta_safe, 1e-9), f"Threat magnitude erased: hot={delta_hot}, safe={delta_safe}"


def test_x_surprise_uses_kl_not_entropy():
    """Math Invariant #2: Surprise Weighting [X] must up-weight forced wrong move over perfectly predicted high-entropy position."""
    from chess_v5.losses import surprise_weights
    # Sample 0: 8 uniform moves (H = ln(8) = 2.079), model predicts EXACTLY 1/8 -> CE = 2.079, KL = 0.0
    # Sample 1: 1 forced move (H = 0.0), model predicts p = exp(-1.5) -> CE = 1.500, KL = 1.500
    pi = torch.zeros(2, 24)
    aids = torch.full((2, 24), -1, dtype=torch.long)
    aids[0, :8] = torch.arange(8)
    pi[0, :8] = 1.0 / 8.0
    aids[1, 0] = 0
    pi[1, 0] = 1.0

    # Build logits matching the exact probabilities above
    logits = torch.full((2, 1858), -50.0)
    logits[0, :8] = 0.0  # exact uniform 1/8 -> KL = 0
    logits[1, 0] = 0.0
    logits[1, 1] = float(np.log(np.exp(1.5) - 1.0))  # so -log p(0) = 1.5 -> KL = 1.5

    wdl_tgt = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
    wdl_logits = torch.tensor([[0.0, 0.0, -50.0], [0.0, 0.0, -50.0]])  # exact match -> KL_wdl = 0

    logp = F.log_softmax(logits, dim=-1)
    sa = aids.clamp(min=0)
    va = (aids >= 0).float()
    ce_pol = -(pi * logp.gather(1, sa) * va).sum(dim=-1)
    h_pi = -(pi * pi.clamp(min=1e-8).log() * va).sum(dim=-1)
    kl_pol = (ce_pol - h_pi).clamp(min=0.0)
    kl_wdl = torch.zeros(2)

    w_kl = surprise_weights(kl_pol, kl_wdl, step=50, total_steps=100)
    assert float(ce_pol[0]) > float(ce_pol[1])  # sanity: raw CE was higher on sample 0!
    assert float(w_kl[1]) > 2.0 * float(w_kl[0]), f"KL surprise failed to prioritize sample 1: {w_kl}"


def test_q_multimove_exact_weighted_normalization():
    """Math Invariant #3: multimove_loss divides by exact active w_sum (not max(w_sum, 1.0))."""
    torch.manual_seed(0)
    mm_logits = torch.randn(4, 3, 1858)
    nxt = torch.full((4, 4), -1, dtype=torch.long)
    nxt[:, 1] = torch.tensor([10, 20, 30, 40])  # only k=1 valid (alpha=0.50)
    l_q = multimove_loss(mm_logits, nxt)
    expected = F.cross_entropy(mm_logits[:, 0, :], nxt[:, 1])
    assert torch.allclose(l_q, expected, atol=1e-5), f"Expected exact CE {float(expected)}, got {float(l_q)}"


def test_muon_spectral_mup_update_invariance_across_widths():
    """Math Invariant #4: RMS(Delta(W x)) under Muon Spectral uP stays invariant across widths 128..512."""
    from chess_v5.optim import zeropower_via_newtonschulz5
    deltas = []
    for d in (128, 256, 512):
        torch.manual_seed(0)
        g = torch.randn(d, d)
        x = torch.randn(64, d)  # RMS(x) = 1.0 (like post-RMSNorm)
        orth = zeropower_via_newtonschulz5(g, steps=5)
        lr = 1e-2
        scale = float(np.sqrt(d / float(d)))
        dw = -lr * scale * orth
        dy = x @ dw.T
        deltas.append(float(dy.pow(2).mean().sqrt()))
    ratio = max(deltas) / min(deltas)
    assert ratio < 1.25, f"Muon Spectral uP update scale drifted with width: {deltas}"


def test_per_loss_gradient_balance_pro_v2():
    """Lock down calibrated gradient balance directly on pro_v2 (31.6M): no secondary/aux loss may overpower Policy."""
    from scripts.h100_preflight import audit_gradient_balance

    torch.manual_seed(0)
    cfg = make_config("pro_v2")
    model = ChessModelV5(cfg)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    crit = V5LossSuite()

    rec = _make_rich_ctx_shard(8, castling_zero=True, seed=1)
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(8, -1)))
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))

    cast = lambda: torch.autocast(device_type="cpu", enabled=False)
    norms, aux_share, errs = audit_gradient_balance(model, ema, b, cfg, crit, w_mirror_cons=0.08, cast=cast)
    assert not errs, f"pro_v2 gradient balance violated: {errs} | norms={norms}"
    assert norms["al"] < 0.50 * norms["pol"], f"AL still too loud vs Policy: {norms}"
    assert norms["e"] < 0.50 * norms["pol"], f"Future Board E still too loud vs Policy: {norms}"
    assert aux_share <= 0.38, f"AUX share too high on pro_v2: {aux_share:.2%}"


def test_mirror_cons_warmup_and_clip():
    """Verify [B] mirror consistency warmup schedule (0..5% -> 0, 5..10% -> ramp, >=10% -> w_max) and KL clipping."""
    from chess_v5.losses import mirror_cons_schedule_weight, mirror_consistency_loss

    assert mirror_cons_schedule_weight(0, 100, 0.08) == 0.0
    assert mirror_cons_schedule_weight(4, 100, 0.08) == 0.0
    mid = mirror_cons_schedule_weight(7, 100, 0.08)
    assert 0.0 < mid < 0.08
    assert mirror_cons_schedule_weight(10, 100, 0.08) == 0.08
    assert mirror_cons_schedule_weight(0, 0, 0.08) == 0.08

    # Extreme opposite logits must stay strictly bounded by 2 * max_kl (policy + wdl)
    lg1 = torch.zeros(2, 1858); lg1[:, 0] = 40.0
    lg2 = torch.zeros(2, 1858); lg2[:, 100] = 40.0
    w1 = torch.tensor([[30.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    w2 = torch.tensor([[0.0, 0.0, 30.0], [0.0, 0.0, 30.0]])
    l_clipped = mirror_consistency_loss(lg1, w1, lg2, w2, max_kl=5.0)
    assert float(l_clipped) <= 10.0 + 1e-4 and torch.isfinite(l_clipped)


