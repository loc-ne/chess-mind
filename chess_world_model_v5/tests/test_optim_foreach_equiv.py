"""MuonAdamW bản gộp (foreach + Newton-Schulz theo lô) phải ra ĐÚNG như bản vòng-từng-tham-số cũ."""
import copy, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from chess_v5.config import make_config
from chess_v5.model import ChessModelV5
from chess_v5.optim import MuonAdamW, zeropower_via_newtonschulz5


def _ref_step(opt):
    for group in opt.param_groups:
        lr, wd = group["lr"], group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            st = opt.state[p]
            if group["kind"] == "muon":
                buf = st.setdefault("momentum_buffer", torch.zeros_like(p.grad))
                buf.mul_(group["momentum"]).add_(p.grad)
                orth = zeropower_via_newtonschulz5(p.grad.add(buf, alpha=group["momentum"]), steps=group["ns_steps"])
                if wd > 0:
                    p.mul_(1 - lr * wd)
                p.add_(orth, alpha=-lr * math.sqrt(p.shape[0] / p.shape[1]))
            else:
                b1, b2 = group["betas"]
                if not st:
                    st.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                st["step"] += 1
                t, m, v, g = st["step"], st["exp_avg"], st["exp_avg_sq"], p.grad.float()
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                if wd > 0:
                    p.mul_(1 - lr * wd)
                p.add_((m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + group["eps"]), alpha=-lr)


def test_foreach_matches_reference():
    torch.manual_seed(0)
    m1 = ChessModelV5(make_config("tiny"))
    m2 = copy.deepcopy(m1)
    o1, o2 = MuonAdamW(m1), MuonAdamW(m2)
    for step in range(3):
        torch.manual_seed(10 + step)
        for m in (m1, m2):
            for p in m.parameters():
                g = torch.Generator().manual_seed(hash(tuple(p.shape)) % 1000 + step)
                p.grad = torch.randn(p.shape, generator=g)
        o1.step()
        with torch.no_grad():
            _ref_step(o2)
    for (n, a), b in zip(m1.named_parameters(), m2.parameters()):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), n
