"""Mắt mở từng tầng (use_bias_refresh) + đồ thị ý định (use_intent): gắn vào model cũ thì đầu ra không đổi, có gradient, tắt thì không thêm tham số."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.config import make_config  # noqa: E402
from chess_v5.model import ChessModelV5  # noqa: E402
from chess_v5.optim import partition_parameters  # noqa: E402


def _inp(cfg, B=3):
    torch.manual_seed(0)
    return dict(sq_cur=torch.randn(B, 64, cfg.in_square_dim), rule_feats=torch.randn(B, cfg.in_rule_dim), sq_hist=torch.randn(B, 64, cfg.in_hist_dim))


@pytest.mark.parametrize("flags", [dict(use_bias_refresh=True), dict(use_intent=True), dict(use_bias_refresh=True, use_intent=True)])
def test_giong_het_luc_dau_va_co_gradient(flags):
    kw = dict(d_model=64, n_sq_layers=4, n_heads=2, intent_layer=2)
    a = ChessModelV5(make_config("tiny", **kw))
    b = ChessModelV5(make_config("tiny", **kw, **flags))
    miss, unexp = b.load_state_dict(a.state_dict(), strict=False)
    assert not unexp and miss and all(k.startswith(("refresh.", "intent.")) for k in miss)
    x = _inp(a.cfg)
    a.eval(), b.eval()
    oa, ob = a(**x, return_aux=True), b(**x, return_aux=True)
    for k in oa:
        assert torch.equal(oa[k], ob[k]), k
    (ob["policy_logits"].square().mean() + ob["wdl_logits"].square().mean()).backward()
    if b.refresh is not None:
        assert all(r.dyn_mlp[2].weight.grad.abs().sum() > 0 for r in b.refresh)
    if b.intent is not None:
        assert b.intent.W_int.grad.abs().sum() > 0
        with torch.no_grad():
            b.intent.W_int.fill_(0.5)
        assert not torch.equal(b(**x)["wdl_logits"], oa["wdl_logits"])


def test_tham_so_vao_dung_nhom():
    m = ChessModelV5(make_config("tiny", use_bias_refresh=True, use_intent=True, n_sq_layers=4, intent_layer=2))
    g = {n: k for k, v in partition_parameters(m).items() for n, _ in v}
    assert g["refresh.0.dyn_mlp.0.weight"] == "muon_hidden" and g["bias_net.dyn_mlp.0.weight"] == "muon_hidden"
    assert g["intent.W_int"] == "adamw_input_nodc" and g["intent.me.q_src.weight"] == "adamw_head_decay"
    assert set(g) == {n for n, _ in m.named_parameters()}


def test_canh_dich_dung_huong():
    """Nước địch đáp ở góc nhìn địch (đã lật hàng) phải thành cạnh đúng trên bàn cờ của mình."""
    from chess_v5.action_space import ACTION_DST, ACTION_SRC
    m = ChessModelV5(make_config("tiny", use_intent=True, n_sq_layers=4, intent_layer=2)).intent
    i = 100
    lg = torch.full((1, 1858), -50.0)
    lg[0, i] = 50.0
    m.me.forward = m.opp.forward = lambda *_: lg
    e, _ = m(torch.zeros(1, 72, 64))
    s, t = int(ACTION_SRC[i]), int(ACTION_DST[i])
    assert e[0, 0].argmax() == s * 64 + t and e[0, 1].argmax() == t * 64 + s
    assert e[0, 2].argmax() == (s ^ 56) * 64 + (t ^ 56)
