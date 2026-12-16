"""
Thước đo A/B (QUY_TRINH_KIEN_TRUC.md, bước 0c) cho checkpoint model_v5 (ab/<tên>/ckpt.pt), so theo cặp từng thế với checkpoint ĐẦU TIÊN.

  python scripts/ab_eval.py ab/goc_s1/ckpt.pt ab/AC/ckpt.pt --hot "/content/drive/MyDrive/ckpt_v4_1_pro/g2/round1/parquet_val/val_*.parquet"

Trên tập nóng (nhãn Stockfish Multi-PV), policy chọn argmax trên nước hợp lệ, KHÔNG search:
  regret     : xác suất thắng mất so với nước tốt nhất (nước ngoài Multi-PV tính bằng nước tệ nhất trong danh sách).
  tail05/10  : % thế regret >= 0.05 / >= 0.10 (ý AJ).
  out_top3   : % thế nước tốt nhất của Stockfish nằm ngoài top-3 của policy (ý AK).
  top1       : trùng nước PV1.
Không đo sai số value: train_ab.py chưa dạy head value (nhãn thang Stockfish).
Thêm: ms / 1024 thế (một lượt suy luận, đo trên GPU đang chạy). Kết quả ghi vào ab/<tên>/eval.json của từng checkpoint.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import unpack_legal_mask_torch  # noqa: E402
from chess_wm.model_v5 import ChessModelV5, V5Config  # noqa: E402

COLS = ("regret", "tail05", "tail10", "out_top3", "top1")


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ChessModelV5(V5Config(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def score_logits(logits, legal, actions, win_probs, mask, pv1) -> torch.Tensor:
    """(B, 5) theo COLS. logits (B,1858); legal (B,1858) bool; actions/win_probs/mask (B,K) Multi-PV; pv1 (B,)."""
    lg = logits.float().masked_fill(~legal, -1e9)
    a = lg.argmax(-1)
    mask, p = mask.bool(), win_probs.float()
    best = p.masked_fill(~mask, -1.0).max(-1).values
    worst = p.masked_fill(~mask, 2.0).min(-1).values
    hit = (actions == a[:, None]) & mask
    reg = best - torch.where(hit.any(-1), (p * hit).sum(-1), worst)
    best_a = actions.gather(1, p.masked_fill(~mask, -1.0).argmax(-1, keepdim=True))
    out3 = ~(lg.topk(3, -1).indices == best_a).any(-1)
    return torch.stack([reg, (reg >= 0.05).float(), (reg >= 0.10).float(), out3.float(), (a == pv1).float()], -1)


@torch.no_grad()
def score(model, batch, dev, cast) -> torch.Tensor:
    with cast():
        out = model(batch["sq_feats_all"][:, 0].to(dev), batch["rule_feats_all"][:, 0].to(dev))
    legal = unpack_legal_mask_torch(batch["legal_masks_packed"][:, 0].to(dev)) > 0
    return score_logits(out["policy_logits"], legal, batch["soft_q_actions"].to(dev), batch["soft_q_win_probs"].to(dev),
                        batch["soft_q_mask"].to(dev), batch["pv_actions"][:, 0].to(dev)).cpu()


@torch.no_grad()
def speed(model, dev, cast, bs=1024, reps=20) -> float:
    sq, rule = torch.rand(bs, 64, 19, device=dev), torch.rand(bs, 16, device=dev)
    for _ in range(3):
        with cast():
            model(sq, rule)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        with cast():
            model(sq, rule)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--hot", required=True, help="glob parquet tập nóng")
    ap.add_argument("--max-positions", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--no-rust", action="store_true")
    args = ap.parse_args()
    from chess_wm.dataset import ChessWorldModelParquetDataset
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dt = torch.bfloat16 if bf16 else torch.float16
    cast = lambda: torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda")
    models = [load(c, dev) for c in args.ckpts]
    ds = ChessWorldModelParquetDataset(args.hot, batch_size=args.batch_size, shuffle_row_groups=True, seed=123,
                                       use_rust=not args.no_rust, max_batches=max(1, args.max_positions // args.batch_size))
    rows = [[] for _ in models]
    for batch in ds:                                  # cùng batch cho mọi model => so theo cặp
        for i, m in enumerate(models):
            rows[i].append(score(m, batch, dev, cast))
    if not rows[0]:
        raise SystemExit(f"LỖI: {args.hot} không đủ một batch")
    s = [torch.cat(r) for r in rows]
    n = len(s[0])
    print(f"Tập nóng: {n:,} thế | " + " | ".join(COLS) + " | ms/1024")
    for i, c in enumerate(args.ckpts):
        mean = s[i].mean(0)
        ms = speed(models[i], dev, cast)
        res = {"hot": dict(zip(COLS, mean.tolist())), "hot_n": n, "ms_per_1024": ms, "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
        line = " | ".join(f"{v:.4f}" for v in mean.tolist())
        if i:
            d = s[i] - s[0]
            mu, ci = d.mean(0), 1.96 * d.std(0) / math.sqrt(n)
            res["delta_vs_first"] = dict(zip(COLS, mu.tolist()))
            res["ci95"] = dict(zip(COLS, ci.tolist()))
            line += "\n    Δ so với đầu: " + " | ".join(f"{a:+.4f}±{b:.4f}" for a, b in zip(mu.tolist(), ci.tolist()))
        print(f"  {c}: {line} | {ms:.1f}", flush=True)
        with open(os.path.join(os.path.dirname(c) or ".", "eval.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
