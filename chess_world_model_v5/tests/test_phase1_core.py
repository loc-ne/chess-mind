"""Tests for Part 1 (Core Architecture: W, V, A, AE, AC, AD, F, D, R)."""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.config import make_config
from chess_v5.features import build_features
from chess_v5.model import ChessModelV5


def _base_flags(**overrides):
    base = dict(
        use_history=False,
        gab_mode="static",
        use_attack_bias=False,
        use_gated_attn=False,
        use_value_residual=False,
        threat_mode="none",
        use_move_reasoning=False,
        use_future_head=False,
        use_multimove_head=False,
        use_concepts_head=False,
        use_mup=False,
    )
    base.update(overrides)
    return base


def _dummy_inputs(B=4):
    g = torch.Generator().manual_seed(42)
    sq_cur = torch.rand(B, 64, 19, generator=g)
    sq_hist = torch.rand(B, 64, 92, generator=g)
    rule = torch.rand(B, 18, generator=g)
    atk = torch.randint(-1000, 1000, (B, 7, 64), dtype=torch.int64, generator=g)
    M = 16
    move_aid = torch.randint(0, 1858, (B, M), generator=g)
    move_src = torch.randint(0, 64, (B, M), generator=g)
    move_dst = torch.randint(0, 64, (B, M), generator=g)
    move_mask = torch.ones(B, M, dtype=torch.bool)
    move_mask[:, 10:] = False
    move_feats = torch.rand(B, M, 31, generator=g)
    return sq_cur, sq_hist, rule, atk, move_aid, move_src, move_dst, move_mask, move_feats


def test_step0_exact_identity():
    torch.manual_seed(0)
    base_m = ChessModelV5(make_config("tiny", **_base_flags())).eval()
    base_sd = base_m.state_dict()

    sq_cur, sq_hist, rule, atk, m_aid, m_src, m_dst, m_msk, m_fts = _dummy_inputs()
    with torch.no_grad():
        base_out = base_m(sq_cur, rule)

    flag_sets = [
        {"use_history": True},
        {"gab_mode": "chessformer"},
        {"use_attack_bias": True},
        {"use_gated_attn": True},
        {"use_value_residual": True},
        {"threat_mode": "feedback"},
        {"use_move_reasoning": True},
        {
            "use_history": True,
            "gab_mode": "chessformer",
            "use_attack_bias": True,
            "use_gated_attn": True,
            "use_value_residual": True,
            "threat_mode": "feedback",
            "use_move_reasoning": True,
        },
    ]
    for fs in flag_sets:
        m = ChessModelV5(make_config("tiny", **_base_flags(**fs))).eval()
        missing, unexpected = m.load_state_dict(base_sd, strict=False)
        assert not unexpected, (fs, unexpected)
        with torch.no_grad():
            out = m(
                sq_cur, rule,
                sq_hist=sq_hist if fs.get("use_history") else None,
                atk_bits=atk if fs.get("use_attack_bias") else None,
                move_aid=m_aid if fs.get("use_move_reasoning") else None,
                move_src=m_src if fs.get("use_move_reasoning") else None,
                move_dst=m_dst if fs.get("use_move_reasoning") else None,
                move_mask=m_msk if fs.get("use_move_reasoning") else None,
                move_feats=m_fts if fs.get("use_move_reasoning") else None,
            )
        for key in ("policy_logits", "wdl_logits", "value_logits"):
            assert torch.allclose(base_out[key], out[key], atol=1e-5), (fs, key)


def test_all_new_branches_receive_grad():
    torch.manual_seed(1)
    m = ChessModelV5(make_config("tiny"))
    sq_cur, sq_hist, rule, atk, m_aid, m_src, m_dst, m_msk, m_fts = _dummy_inputs()
    out = m(
        sq_cur, rule,
        sq_hist=sq_hist,
        atk_bits=atk,
        move_aid=m_aid,
        move_src=m_src,
        move_dst=m_dst,
        move_mask=m_msk,
        move_feats=m_fts,
        return_aux=True,
    )
    loss = (
        out["policy_logits"].logsumexp(-1).sum()
        + out["wdl_logits"].sum()
        + out["value_logits"].sum()
        + out["q_wdl"].sum()
        + out["threat_src_logits"].sum()
        + out["threat_dst_logits"].sum()
        + out["fut_sq_logits"].sum()
        + out["multimove_logits"].sum()
        + out["concepts_global"].sum()
        + out["concepts_spatial"].sum()
    )
    loss.backward()

    assert m.sq_proj_hist.weight.grad.abs().sum() > 0
    assert m.bias_net.static_learned_weights.grad.abs().sum() > 0
    assert m.bias_net.dyn_mlp[-1].weight.grad.abs().sum() > 0
    assert m.bias_net.W_atk.grad.abs().sum() > 0
    assert m.blocks[0].gate.weight.grad.abs().sum() > 0
    assert m.blocks[1].v_mix.grad.abs().sum() > 0
    assert m.threat_mod.gate.alpha.grad.abs().sum() > 0
    assert m.move_head.delta_policy.weight.grad.abs().sum() > 0
    assert m.move_head.q_wdl_head.weight.grad.abs().sum() > 0

    # After 1 step, static_learned_weights / dyn_mlp[-1] become non-zero so learned_basis receives grad
    torch.optim.SGD(m.parameters(), lr=1e-2).step()
    m.zero_grad()
    out2 = m(
        sq_cur, rule,
        sq_hist=sq_hist, atk_bits=atk,
        move_aid=m_aid, move_src=m_src, move_dst=m_dst, move_mask=m_msk, move_feats=m_fts,
    )
    (out2["policy_logits"].logsumexp(-1).sum() + out2["wdl_logits"].sum()).backward()
    assert m.bias_net.learned_basis.grad.abs().sum() > 0


def test_param_counts_and_export_inference():
    m_pro = ChessModelV5(make_config("pro_v2"))
    n_total = m_pro.count_parameters(inference_only=False)
    n_infer = m_pro.count_parameters(inference_only=True)
    assert 27_000_000 < n_infer < 34_000_000, f"Unexpected pro_v2 infer params: {n_infer}"
    assert n_total > n_infer

    m_tiny = ChessModelV5(make_config("tiny")).eval()
    infer_sd = m_tiny.export_inference_state_dict()
    assert not any(k.startswith("aux_heads.") for k in infer_sd)

    m_infer = ChessModelV5(
        make_config("tiny", use_future_head=False, use_multimove_head=False, use_concepts_head=False)
    ).eval()
    m_infer.load_state_dict(infer_sd, strict=True)

    sq_cur, sq_hist, rule, atk, m_aid, m_src, m_dst, m_msk, m_fts = _dummy_inputs()
    with torch.no_grad():
        o1 = m_tiny(sq_cur, rule, sq_hist, atk, m_aid, m_src, m_dst, m_msk, m_fts, return_aux=False)
        o2 = m_infer(sq_cur, rule, sq_hist, atk, m_aid, m_src, m_dst, m_msk, m_fts, return_aux=False)
    for k in ("policy_logits", "wdl_logits", "value_logits", "q_wdl"):
        assert torch.allclose(o1[k], o2[k], atol=1e-6)


def test_history_dropout_safety():
    B = 8
    board = torch.zeros(B, 64, dtype=torch.uint8)
    board[:, 4] = 6
    board[:, 60] = 12
    castling = torch.zeros(B, 4, dtype=torch.uint8)
    ep = torch.full((B,), 8, dtype=torch.uint8)
    chk = torch.zeros(B, dtype=torch.uint8)
    hist = torch.ones(B, 7, 64, dtype=torch.uint8)
    rep = torch.ones(B, 8)
    nhist = torch.full((B,), 7, dtype=torch.uint8)

    # Dropout=1.0 zeros history completely and matches nhist=0
    sq1, sh1, r1 = build_features(board, castling, ep, chk, hist, rep, nhist, history_dropout=1.0, training=True)
    sq0, sh0, r0 = build_features(board, castling, ep, chk, None, None, None, history_dropout=0.0, training=False)
    assert torch.allclose(sq1, sq0)
    assert torch.allclose(sh1, sh0)
    assert torch.allclose(r1, r0)


def test_value_only_matches_full_wdl():
    torch.manual_seed(7)
    m = ChessModelV5(make_config("tiny")).eval()
    sq_cur, sq_hist, rule, atk, m_aid, m_src, m_dst, m_msk, m_fts = _dummy_inputs()
    with torch.no_grad():
        o_full = m(sq_cur, rule, sq_hist, atk, m_aid, m_src, m_dst, m_msk, m_fts)
        o_val = m(sq_cur, rule, sq_hist, atk, value_only=True)
    assert torch.allclose(o_full["wdl_logits"], o_val["wdl_logits"], atol=1e-6)
