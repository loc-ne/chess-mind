"""Head moves-left: tắt thì model y như cũ; bật thì học được nhãn, vào đúng nhóm optimizer, checkpoint cũ nạp được."""
import numpy as np
import torch

from chess_v5.config import V5Config, make_config
from chess_v5.losses import V5LossSuite
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW, partition_parameters
from chess_v5.t80 import REC_CTX, unpack_ctx


def test_off_by_default_and_old_ckpt_cfg():
    m = ChessModelV5(make_config("tiny"))
    assert m.mlh_head is None and not any("mlh" in k for k in m.state_dict())
    old = m.config_dict()
    old.pop("use_moves_left")               # cfg của checkpoint trước 24/12/2026
    assert V5Config(**old).use_moves_left is False


def test_only_adds_mlh_params_and_exports_for_inference():
    a, b = ChessModelV5(make_config("tiny")), ChessModelV5(make_config("tiny", use_moves_left=True))
    new = set(b.state_dict()) - set(a.state_dict())
    assert new and all(k.startswith("mlh_head.") for k in new)
    assert new <= set(b.export_inference_state_dict())
    r = b.load_state_dict(a.state_dict(), strict=False)
    assert set(r.missing_keys) == new and not r.unexpected_keys


def test_partition_covers_head_once():
    p = partition_parameters(ChessModelV5(make_config("tiny", use_moves_left=True)))
    where = {n: g for g, xs in p.items() for n, _ in xs if n.startswith("mlh_head.")}
    assert where["mlh_head.mlp.0.weight"] == "muon_hidden" and where["mlh_head.mlp.2.weight"] == "adamw_head_decay"
    assert sum(n.startswith("mlh_head.") for xs in p.values() for n, _ in xs) == len(where) == 5


def test_unpack_and_loss_learns_and_ignores_bad_labels():
    rec = np.zeros(4, REC_CTX)
    rec["plies_left"] = [0, 140, 300, 7]
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(4, -1).copy()))
    assert b["plies_left"].tolist() == [0, 140, 300, 7]

    torch.manual_seed(0)
    head = ChessModelV5(make_config("tiny", use_moves_left=True)).mlh_head
    z = torch.randn(64, 72, 64)
    y = torch.where(z[:, 64, 0] > 0, 200.0, 20.0)
    y[0] = float("nan")
    crit, B = V5LossSuite(use_surprise=False), 64
    base = {"policy_logits": torch.zeros(B, 1858), "wdl_logits": torch.zeros(B, 3)}
    batch = {"board": torch.zeros(B, 64), "pi": torch.ones(B, 1), "aids": torch.zeros(B, 1, dtype=torch.long), "wdl": torch.full((B, 3), 1 / 3), "plies_left": y}
    opt = torch.optim.Adam(head.parameters(), 1e-2)
    hist = []
    for _ in range(60):
        loss, logs = crit.compute_leela_loss({**base, "moves_left": head(z)}, batch, 0, 100)
        assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(logs["mlh"])
    assert hist[-1] < 0.3 * hist[0]


def test_optimizer_step_runs():
    m = ChessModelV5(make_config("tiny", use_moves_left=True))
    opt = MuonAdamW(m)
    for p in m.parameters():
        p.grad = torch.ones_like(p) * 1e-3
    w = m.mlh_head.mlp[2].weight.clone()
    opt.step()
    assert not torch.equal(w, m.mlh_head.mlp[2].weight)


def test_soft_policy_train_only_and_prefers_order_of_small_moves():
    m = ChessModelV5(make_config("tiny", use_soft_policy=True))
    assert any(k.startswith("aux_heads.soft_policy.") for k in m.state_dict())
    assert not any("soft_policy" in k for k in m.export_inference_state_dict())
    g = {n: k for k, xs in partition_parameters(m).items() for n, _ in xs if "soft_policy" in n}
    assert g and all(k.startswith("adamw_head") for k in g.values())

    pi = torch.tensor([[0.90, 0.08, 0.012, 0.008, 0.0]])
    aids = torch.tensor([[5, 9, 20, 31, -1]])
    x = torch.zeros(1, 1858, requires_grad=True)
    batch = {"board": torch.zeros(1, 64), "pi": pi, "aids": aids, "wdl": torch.full((1, 3), 1 / 3)}
    crit, opt = V5LossSuite(use_surprise=False, w_soft=1.0), torch.optim.Adam([x], 0.3)
    for _ in range(300):
        loss, logs = crit.compute_leela_loss({"policy_logits": torch.zeros(1, 1858), "wdl_logits": torch.zeros(1, 3), "soft_policy_logits": x}, batch, 50, 100)
        opt.zero_grad(); loss.backward(); opt.step()
    assert logs["soft"] < 0.01                                  # KL về 0: khớp đúng nhãn mềm
    p = torch.softmax(x, -1)[0, aids[0, :4]]
    assert p[0] > p[1] > p[2] > p[3] and abs(p[2] / p[3] - (0.012 / 0.008) ** 0.25) < 0.05     # giữ thứ tự cả hai nước nhỏ


def test_soft_policy_weight_ramp_and_truncated_labels():
    base = {"policy_logits": torch.zeros(1, 1858), "wdl_logits": torch.zeros(1, 3)}
    crit = V5LossSuite(use_surprise=False)
    assert (crit.w_soft, crit.tau_soft) == (8.0, 4.0)

    def g(n, step):
        b = {"board": torch.zeros(1, 64), "pi": torch.full((1, 24), 1.0 / n) * (torch.arange(24) < n), "aids": torch.where(torch.arange(24) < n, torch.arange(24), -1)[None],
             "wdl": torch.full((1, 3), 1 / 3)}
        x = torch.randn(1, 1858, generator=torch.Generator().manual_seed(1)).requires_grad_()
        crit.compute_leela_loss({**base, "soft_policy_logits": x}, b, step, 1000)[0].backward()
        assert torch.isfinite(x.grad).all()
        return x.grad[0]

    assert torch.allclose(g(10, 25) * 2, g(10, 50), atol=1e-6) and torch.allclose(g(10, 50), g(10, 900))   # tăng dần rồi giữ
    assert g(10, 900)[24:].abs().sum() > 0          # nhãn đủ: nước không có trong nhãn bị đẩy xuống
    assert g(24, 900)[24:].abs().sum() < 1e-5       # nhãn kín 24 ô: không phạt nước có thể đã bị cắt


def test_optimistic_starts_equal_exports_and_weights_surprises():
    from chess_v5.features import unpack_atk_bits_gpu  # noqa: F401
    m = ChessModelV5(make_config("tiny", use_optimistic=True))
    z = torch.randn(2, 64, 64)
    assert m.opt_head(z).abs().max() == 0
    keys = m.export_inference_state_dict()
    assert any(k.startswith("opt_head.") for k in keys) and not any(".st." in k for k in keys)
    where = {n: g for g, xs in partition_parameters(m).items() for n, _ in xs}
    assert where["opt_head.k_dst.weight"] == "adamw_head_decay" and where["aux_heads.st.mlp.0.weight"] == "muon_hidden"

    n = 4
    x = torch.zeros(n, 1858, requires_grad=True)
    st = torch.zeros(n, requires_grad=True)
    out = {"policy_logits": torch.zeros(n, 1858), "wdl_logits": torch.zeros(n, 3), "opt_policy_logits": x, "st_q": st, "st_logvar": torch.full((n,), -4.0)}
    batch = {"board": torch.zeros(n, 64), "pi": torch.ones(n, 1), "aids": torch.zeros(n, 1, dtype=torch.long), "wdl": torch.full((n, 3), 1 / 3),
             "q_st": torch.tensor([0.6, 0.0, -0.6, 0.6]), "has_st": torch.tensor([True, True, True, False])}
    loss, logs = V5LossSuite(use_surprise=False).compute_leela_loss(out, batch, 50, 100)
    loss.backward()
    g = x.grad.abs().sum(1)
    assert g[0] > 50 * g[1] > 0 and g[1] > 10 * g[2] and g[3] == 0 and st.grad[3] == 0     # bất ngờ tốt >> thường >> xấu; thiếu nhãn = 0
    batch["has_st"] = torch.zeros(n, dtype=torch.bool)                                      # cả lô là shard cũ
    assert torch.isfinite(V5LossSuite(use_surprise=False).compute_leela_loss(out, batch, 50, 100)[0])


def test_short_term_label_roundtrip():
    import os
    import sys
    sys.path.insert(1, os.path.join(os.path.dirname(__file__), "..", "..", "chess_world_model_v4.1_final"))
    from chess_wm.t80 import short_term_q, st_code
    g = np.zeros(4, [("best_q", "<f4"), ("played_q", "<f4")])
    g["best_q"] = g["played_q"] = [0.1, -0.1, 0.1, -0.1]
    assert np.allclose(short_term_q(g), g["best_q"])                       # điểm đứng yên => không lệch
    g["best_q"] = g["played_q"] = [0.0, 0.0, 0.9, -0.9]
    s = short_term_q(g)
    assert s[0] > 0.5 and s[1] < -0.6                                      # về sau tốt cho bên đi ở thế 0, xấu cho đối thủ
    g["played_q"][1] = -0.5                                                # đối thủ đi hớ ngẫu nhiên ở thế 1: không tính là mình giỏi
    assert abs(short_term_q(g)[0]) < 1e-6
    q = np.array([0.0, 0.2, -0.5, 0.9, 0.3], np.float32)
    st = np.array([0.0, 0.31, 0.4, -0.9, np.nan], np.float32)
    rec = np.zeros(5, REC_CTX)
    rec["q"], rec["pad"] = q, st_code(st, q)
    b = unpack_ctx(torch.from_numpy(rec.view(np.uint8).reshape(5, -1).copy()))
    assert b["has_st"].tolist() == [True] * 4 + [False] and np.abs(b["q_st"].numpy()[:4] - st[:4]).max() < 0.02


def test_lr_decay_shapes():
    from chess_v5.optim import wsd_lr_scale as f
    new = [f(s, 1000, decay_frac=0.2, min_ratio=0.01, shape="sqrt") for s in range(1001)]
    assert new[50] == new[799] == 1.0 and abs(new[850] - (0.01 + 0.99 * 0.5)) < 1e-9 and new[1000] == 0.01
    assert all(a >= b for a, b in zip(new[800:], new[801:]))
    assert f(849, 1000) == 1.0 and abs(f(925, 1000) - 0.525) < 1e-9          # mặc định y như các lượt cũ
