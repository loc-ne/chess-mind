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
