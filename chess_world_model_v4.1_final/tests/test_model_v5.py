"""model_v5: chạy đúng, cờ khởi tạo 0 ra y hệt bản gốc ở bước 0, đếm tham số các preset. Chạy CPU, preset tiny."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from chess_wm.model_v5 import ChessModelV5, make_config, PRESETS, V5Config


def _inputs(B=4):
    g = torch.Generator().manual_seed(0)
    return torch.rand(B, 64, 19, generator=g), torch.rand(B, 16, generator=g)


def _out(**flags):
    torch.manual_seed(1)
    base = ChessModelV5(make_config("tiny")).state_dict()
    m = ChessModelV5(make_config("tiny", **flags)).eval()
    missing, unexpected = m.load_state_dict(base, strict=False)   # cùng trọng số gốc; chỉ phần của cờ giữ khởi tạo riêng
    assert not unexpected, unexpected
    with torch.no_grad():
        return m(*_inputs()), m


def test_shapes():
    out, _ = _out()
    assert out["policy_logits"].shape == (4, 1858)
    assert out["wdl_logits"].shape == (4, 3)
    assert out["value_logits"].shape == (4, 64)


def test_zero_init_flags_match_base():
    base, _ = _out()
    for flags in ({"use_gated_attn": True}, {"use_value_residual": True},
                  {"use_gated_attn": True, "use_value_residual": True}):
        out, _ = _out(**flags)
        for k in base:
            assert torch.allclose(base[k], out[k], atol=1e-6), (flags, k)


def test_static_gab_matches_dynamic_at_init():
    # MLP động khởi tạo 0 => GAB động lúc đầu = GAB tĩnh
    base, _ = _out()
    out, _ = _out(gab_mode="static")
    for k in base:
        assert torch.allclose(base[k], out[k], atol=1e-6), k


def test_flags_get_gradients():
    torch.manual_seed(1)
    m = ChessModelV5(make_config("tiny", use_gated_attn=True, use_value_residual=True, gab_mode="none"))
    out = m(*_inputs())
    (out["policy_logits"].logsumexp(-1).sum() + out["wdl_logits"].sum()).backward()
    assert m.blocks[0].gate.weight.grad.abs().sum() > 0
    assert m.blocks[1].v_mix.grad.abs().sum() > 0


def test_param_counts():
    for name in ("mini", "pro_v2"):
        n = sum(p.numel() for p in ChessModelV5(V5Config(**PRESETS[name])).parameters())
        print(name, f"{n / 1e6:.2f}M")
        assert {"mini": (2e6, 8e6), "pro_v2": (20e6, 40e6)}[name][0] < n < {"mini": (2e6, 8e6), "pro_v2": (20e6, 40e6)}[name][1]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ĐẠT", k)
