"""
So nhiều checkpoint trên cùng thế cờ có nhãn Stockfish, theo cặp từng thế => nhạy hơn arena nhiều lần.

  python scripts/eval_offline.py CKPT_GỐC CKPT_MỚI --data golden="/content/data_gold_v4/val_*.parquet" \\
      --data hot="DIR/parquet_val/val_*.parquet"

  regret : nước policy chọn (argmax trên nước hợp lệ, không search) kém nước tốt nhất bao nhiêu xác suất thắng.
           Nước ngoài danh sách Multi-PV tính bằng nước tệ nhất trong danh sách (cận dưới).
  val_mae: |value - nhãn Stockfish|.        top1: trùng nước PV1.
Dòng "Δ" là (checkpoint - checkpoint đầu tiên) ± 95%. regret và val_mae: âm = tốt hơn.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import ChessWorldModelV4, WorldModelConfig, cp_to_win_prob, unpack_legal_mask_torch  # noqa: E402
from chess_wm.dataset import ChessWorldModelParquetDataset  # noqa: E402


@torch.no_grad()
def score(model, batch, device, rounds: int = 1) -> torch.Tensor:
    """(B, 3): regret, |sai số value|, trùng PV1."""
    b = {k: batch[k].to(device) for k in ("legal_masks_packed", "soft_q_actions", "soft_q_win_probs", "soft_q_mask",
                                          "pv_actions", "eval_cp", "is_mate")}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        z = model.encode(batch["sq_feats_all"][:, 0].to(device), batch["rule_feats_all"][:, 0].to(device))
        pred = model.predict(z, include_policy_value=True, include_voc=False, include_aux=False, rounds=rounds)
    legal = unpack_legal_mask_torch(b["legal_masks_packed"][:, 0]) > 0
    a = pred["policy_logits"].float().masked_fill(~legal, -1e9).argmax(-1)
    mask, p = b["soft_q_mask"].bool(), b["soft_q_win_probs"].float()
    best = p.masked_fill(~mask, -1.0).max(-1).values
    worst = p.masked_fill(~mask, 2.0).min(-1).values
    hit = (b["soft_q_actions"] == a[:, None]) & mask
    mine = torch.where(hit.any(-1), (p * hit).sum(-1), worst)
    v = model.heads.value_head.expected_win_prob(pred["value_logits"]).float()
    return torch.stack([best - mine, (v - cp_to_win_prob(b["eval_cp"], b["is_mate"])).abs(),
                        (a == b["pv_actions"][:, 0]).float()], -1).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", action="append", required=True, help="tên=glob parquet (lặp lại được)")
    ap.add_argument("--max-positions", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--no-rust", action="store_true")
    ap.add_argument("--out", default=None, help="Ghi kết quả JSON")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, rounds = [], []
    for c in args.ckpts:  # "đường/dẫn.pt@2" = chạy Brain 2 vòng
        c, _, r = c.partition("@")
        rounds.append(int(r or 1))
        ck = torch.load(c, map_location="cpu", weights_only=False, mmap=True)
        m = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
        m.load_state_dict(ck["model"])
        models.append(m.to(device).eval())
    result = {}
    for spec in args.data:
        name, path = spec.split("=", 1)
        ds = ChessWorldModelParquetDataset(path, batch_size=args.batch_size, shuffle_row_groups=True, seed=123,
                                           use_rust=not args.no_rust, max_batches=max(1, args.max_positions // args.batch_size))
        rows = [[] for _ in models]
        for batch in ds:
            for i, m in enumerate(models):
                rows[i].append(score(m, batch, device, rounds[i]))
        if not rows[0]:
            print(f"\n{name}: không đủ 1 batch, bỏ qua")
            continue
        s = [torch.cat(r) for r in rows]
        n = s[0].shape[0]
        print(f"\n=== {name} ({n:,} thế) ===\n  {'checkpoint':<38} {'regret':>16} {'val_mae':>16} {'top1':>16}")
        for i, c in enumerate(args.ckpts):
            m = s[i].mean(0)
            print(f"  {os.path.basename(c)[:38]:<38} {m[0]:>16.4f} {m[1]:>16.4f} {m[2]:>16.2%}")
            if i > 0:
                d = s[i] - s[0]
                mu, ci = d.mean(0), 1.96 * d.std(0) / math.sqrt(n)
                print(f"  {'  Δ':<38} {mu[0]:>+8.4f}±{ci[0]:.4f} {mu[1]:>+9.4f}±{ci[1]:.4f} {mu[2]:>+8.2%}±{ci[2]:.2%}")
                result[f"{name}/{i}"] = {"n": n, "delta": mu.tolist(), "ci": ci.tolist()}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
