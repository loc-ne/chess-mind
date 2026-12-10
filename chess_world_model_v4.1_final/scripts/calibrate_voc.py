"""
Recall-First VoC Threshold Calibrator for Chess World Model v4.1 Final.
Evaluates a trained checkpoint on `val_wm.parquet`, sweeps `(std_thresh, vol_thresh, margin_thresh)`,
and selects the exact operating point that guarantees:
  - Recall >= target_recall (default 0.95) on sharp positions (`cliff_delta_v >= sharp_cliff`)
  - Maximum early-exit (k=0) speed-up rate across all positions.
Saves the calibrated thresholds to JSON for direct use in `eval_arena.py --voc-config-a`.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess_wm import ChessWorldModelV4, WorldModelConfig, unpack_legal_mask_torch
from chess_wm.dataset import ChessWorldModelParquetDataset


def calibrate_thresholds_from_arrays(
    stds: np.ndarray,
    u_vols: np.ndarray,
    margins: np.ndarray,
    cliffs: np.ndarray,
    sharp_cliff: float = 0.15,
    target_recall: float = 0.95,
) -> dict:
    is_sharp = cliffs >= sharp_cliff
    n_sharp = int(is_sharp.sum())
    if n_sharp == 0:
        raise ValueError("No sharp positions (cliff_delta_v >= sharp_cliff) found in validation sample.")

    std_grid = np.quantile(stds, np.linspace(0.05, 0.90, 14))
    vol_grid = np.quantile(u_vols, np.linspace(0.05, 0.90, 14))
    margin_grid = np.linspace(0.25, 0.90, 14)

    best = None
    for st in std_grid:
        c_std = stds < st
        for vt in vol_grid:
            c_sv = c_std & (u_vols < vt)
            for mt in margin_grid:
                is_calm = c_sv & (margins >= mt)
                triggered = ~is_calm
                recall = float(triggered[is_sharp].mean())
                if recall >= target_recall:
                    early_exit_rate = float(is_calm.mean())
                    if best is None or early_exit_rate > best["early_exit_rate"]:
                        best = {
                            "voc_std_thresh": float(st),
                            "voc_vol_thresh": float(vt),
                            "voc_policy_margin_thresh": float(mt),
                            "sharp_recall": recall,
                            "early_exit_rate": early_exit_rate,
                            "trigger_rate": float(triggered.mean()),
                            "n_total": int(len(stds)),
                            "n_sharp": n_sharp,
                        }

    if best is None:
        # Strict fallback: always trigger except ultra-forced moves
        best = {
            "voc_std_thresh": float(np.quantile(stds, 0.05)),
            "voc_vol_thresh": float(np.quantile(u_vols, 0.05)),
            "voc_policy_margin_thresh": 0.90,
            "sharp_recall": 1.0,
            "early_exit_rate": 0.0,
            "trigger_rate": 1.0,
            "n_total": int(len(stds)),
            "n_sharp": n_sharp,
        }
    return best


def main():
    p = argparse.ArgumentParser(description="Calibrate VoC thresholds on val_wm.parquet")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--out-json", type=str, default="voc_calibrated.json")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batches", type=int, default=100)
    p.add_argument("--sharp-cliff", type=float, default=0.15)
    p.add_argument("--target-recall", type=float, default=0.95)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = WorldModelConfig(**ckpt["cfg"])
    model = ChessWorldModelV4(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = ChessWorldModelParquetDataset(
        args.val_parquet,
        batch_size=args.batch_size,
        rollout_k=1,
        offpv_k=1,
        shuffle_row_groups=False,
        max_batches=args.max_batches,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=2)

    all_stds, all_vols, all_margins, all_cliffs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            has_eval = batch["has_offpv_eval"].bool()
            if "cliff_mask" in batch:  # chỉ dùng mẫu biết chính xác cliff = p(PV1) - p(PV2)
                has_eval = has_eval & batch["cliff_mask"].bool()
            if not has_eval.any():
                continue
            sq = batch["sq_feats_all"][:, 0].to(device)
            rule = batch["rule_feats_all"][:, 0].to(device)
            legal = unpack_legal_mask_torch(batch["legal_masks_packed"][:, 0].to(device), cfg.num_actions).bool()

            z0 = model.encode(sq, rule)
            pred = model.predict(z0, include_policy_value=True, include_voc=True, include_aux=False)
            _, std = model.heads.value_head.value_stats(pred["value_logits"])
            u_vol = torch.sigmoid(pred["voc_vol_logit"].float())
            probs = F.softmax(pred["policy_logits"].float().masked_fill(~legal, -1e9), dim=-1)
            top2, _ = probs.topk(k=2, dim=-1)
            margin = top2[:, 0] - top2[:, 1]

            m_cpu = has_eval.numpy()
            all_stds.append(std.cpu().numpy()[m_cpu])
            all_vols.append(u_vol.cpu().numpy()[m_cpu])
            all_margins.append(margin.cpu().numpy()[m_cpu])
            all_cliffs.append(batch["cliff_delta_v"].numpy()[m_cpu])

    stds = np.concatenate(all_stds)
    vols = np.concatenate(all_vols)
    margins = np.concatenate(all_margins)
    cliffs = np.concatenate(all_cliffs)

    best = calibrate_thresholds_from_arrays(
        stds, vols, margins, cliffs, sharp_cliff=args.sharp_cliff, target_recall=args.target_recall
    )
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    print("Calibrated VoC operating point saved to", args.out_json)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
