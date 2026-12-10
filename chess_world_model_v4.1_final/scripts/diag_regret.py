"""
Chẩn đoán regret từ checkpoint (chạy SONG SONG với train trên cùng GPU, batch nhỏ, không đụng checkpoint):
  python scripts/diag_regret.py /content/drive/MyDrive/ckpt_v4_1_pro/ckpt_latest.pt /content/data_gold_v4 [n_batches=40]

Regret dự đoán = V(gốc) - (1 - V(sau nước Off-PV)), nên sai số regret bị chặn bởi sai số của HAI value.
Script tách riêng: value gốc, value Off-PV, regret, và so với các mốc ngây thơ.
"""
from __future__ import annotations
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm.config import WorldModelConfig  # noqa: E402
from chess_wm.dataset import ChessWorldModelParquetDataset  # noqa: E402
from chess_wm.losses import cp_to_win_prob, regret_target  # noqa: E402
from chess_wm.model import ChessWorldModelV4  # noqa: E402


def main():
    ckpt_path, data_dir = sys.argv[1], sys.argv[2]
    n_batches = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = WorldModelConfig(**ck["cfg"])
    model = ChessWorldModelV4(cfg)
    model.load_state_dict(ck["model"])
    model = model.cuda().eval()
    print(f"Checkpoint step {ck['step']}")

    f = sorted(glob.glob(os.path.join(data_dir, "val_*.parquet")))[0]
    ds = ChessWorldModelParquetDataset(f, batch_size=64, shuffle_row_groups=False, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k)
    rows = {k: [] for k in ["p0", "v0", "poff_opp", "voff", "reg_t", "reg_h", "he"]}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, b in enumerate(ds):
            if i >= n_batches:
                break
            b = {k: torch.as_tensor(v).cuda() for k, v in b.items()}
            out = model.forward_phase1(b["sq_feats_all"][:, 0], b["rule_feats_all"][:, 0], b["pv_actions"],
                                       off_pv_actions=b["off_pv_actions"])
            vh = model.heads.value_head
            v0 = vh.expected_win_prob(out["preds"][0]["value_logits"])
            voff = vh.expected_win_prob(out["off_pv_preds"][0]["value_logits"])
            p0 = cp_to_win_prob(b["eval_cp"], b["is_mate"])
            poff = cp_to_win_prob(b["off_eval_cp"], b["off_is_mate"])
            for k, v in [("p0", p0), ("v0", v0), ("poff_opp", 1.0 - poff), ("voff", voff),
                         ("reg_t", regret_target(b, p0, poff)), ("reg_h", v0 - (1.0 - voff)),
                         ("he", b["has_offpv_eval"].bool())]:
                rows[k].append(v.float().cpu().numpy())
    r = {k: np.concatenate(v) for k, v in rows.items()}
    he = r["he"].astype(bool)
    mae = lambda a, b, m=he: float(np.abs(a[m] - b[m]).mean())
    print(f"Mẫu: {he.sum()}")
    print(f"Value gốc      MAE {mae(r['v0'], r['p0']):.4f}   (đoán 0.5: {mae(np.full_like(r['p0'], .5), r['p0']):.4f})")
    print(f"Value Off-PV   MAE {mae(r['voff'], r['poff_opp']):.4f}   (đoán 0.5: {mae(np.full_like(r['p0'], .5), r['poff_opp']):.4f})")
    print(f"Regret         MAE {mae(r['reg_h'], r['reg_t']):.4f}   (đoán 0: {float(np.abs(r['reg_t'][he]).mean()):.4f})")
    print(f"Regret TB dự đoán {r['reg_h'][he].mean():+.4f} | TB thật {r['reg_t'][he].mean():+.4f} | "
          f"tương quan {np.corrcoef(r['reg_h'][he], r['reg_t'][he])[0, 1]:.3f}")
    trap = he & (r["reg_t"] >= 0.10)
    calm = he & (r["reg_t"] < 0.03)
    print(f"Bẫy (ΔV>=0.10, {trap.sum()} mẫu): dự đoán TB {r['reg_h'][trap].mean():+.3f} vs thật {r['reg_t'][trap].mean():+.3f}")
    print(f"Êm  (ΔV<0.03, {calm.sum()} mẫu): dự đoán TB {r['reg_h'][calm].mean():+.3f} vs thật {r['reg_t'][calm].mean():+.3f}")
    err0 = r["v0"] - r["p0"]
    erro = r["voff"] - r["poff_opp"]
    print(f"Tương quan sai số 2 value: {np.corrcoef(err0[he], erro[he])[0, 1]:+.3f} "
          f"(dương: sai số cộng dồn vào regret; âm: triệt tiêu)")


if __name__ == "__main__":
    main()
