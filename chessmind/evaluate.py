"""Raw-network evaluation: one forward pass per position, no search.

python -m chessmind.evaluate --checkpoint runs/base/ckpt_best_infer.pt --data data/val.npy
"""

from __future__ import annotations

import argparse
import contextlib
import json

import torch
import torch.nn.functional as F

from .checkpoint import load_model
from .chess_ops import extract_all_batch
from .data import load_rows
from .features import build_features
from .pipeline import MOVE_KEYS
from .t80 import unpack_ctx


@torch.no_grad()
def evaluate(
    model, rows: torch.Tensor, device, cast=contextlib.nullcontext, q_mix: float = 0.7, batch_size: int = 512
) -> dict[str, float]:
    """Cross-entropy to Leela's search policy, WDL cross-entropy, and top-1 agreement with the search's best move."""
    was_training = model.training
    model.eval()
    total = torch.zeros(3, dtype=torch.float64)
    for i in range(0, len(rows), batch_size):
        b = unpack_ctx(rows[i : i + batch_size].to(device), q_mix=q_mix)
        x = extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False, device=device)
        sq_cur, sq_hist, rule = build_features(
            b["board"],
            b["castling"],
            b["ep"],
            b["check"],
            hist_boards=b["hist_boards"],
            rep_bits=b["rep_bits"],
            nhist=b["nhist"],
            history_dropout=0.0,
            training=False,
        )
        with cast():
            out = model(sq_cur, rule, sq_hist, x["atk_bits"], **{k: x[k] for k in MOVE_KEYS})
        logp = F.log_softmax(out["policy_logits"].float(), dim=-1).gather(1, b["aids"].clamp(min=0))
        ce_policy = -(b["pi"] * logp * (b["aids"] >= 0)).sum(-1)
        ce_wdl = -(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), dim=-1)).sum(-1)
        top1 = (out["policy_logits"].argmax(-1) == b["aids"][:, 0]).float()
        total += torch.stack([ce_policy.sum(), ce_wdl.sum(), top1.sum()]).double().cpu()
    model.train(was_training)
    return dict(zip(("ce_policy", "ce_wdl", "top1"), (total / max(1, len(rows))).tolist()))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True, help="packed validation shard (.npy)")
    p.add_argument("--positions", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument(
        "--q-mix", type=float, default=0.7, help="value target: q_mix * search value + (1 - q_mix) * game result"
    )
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.checkpoint, device)
    cast = (lambda: torch.autocast("cuda", torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext
    rows = torch.from_numpy(load_rows(a.data, a.positions))
    print(json.dumps({"positions": len(rows), **evaluate(model, rows, device, cast, a.q_mix, a.batch_size)}, indent=2))


if __name__ == "__main__":
    main()
