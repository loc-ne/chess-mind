"""
Chẩn đoán ReasoningBrain: Brain có thật sự đóng góp không, đóng góp bao nhiêu.
Chạy được SONG SONG với train trên cùng GPU (batch 64, chỉ đọc checkpoint):
  python scripts/diag_brain.py <ckpt.pt> [<ckpt2.pt> ...] --data /content/data_gold_v4 [--batches 40]

Với mỗi checkpoint:
  1. Cổng Brain: |tanh(alpha)| (trộn bao nhiêu output Brain vào latent) và tỉ lệ độ lớn phần Brain cộng thêm
     so với latent gốc ||tanh(a)*proj(h)|| / ||z||.
  2. Ablation: chạy VAL hai lần, Brain BẬT và Brain TẮT (alpha = 0 => head nhận thẳng latent của Encoder/Dynamics).
     Chỉ số tụt càng nhiều khi tắt => model càng dựa vào Brain. Tụt ~0 => Brain gần như vô dụng.
     Lưu ý: head được train cùng Brain nên tắt Brain luôn làm tụt phần nào; đây là thước đo mức PHỤ THUỘC,
     không phải "Brain cộng bao nhiêu Elo". So giữa các checkpoint (ep1 vs đang train) mới là điều đáng xem.
"""
from __future__ import annotations
import argparse
import glob
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm.config import WorldModelConfig  # noqa: E402
from chess_wm.dataset import ChessWorldModelParquetDataset  # noqa: E402
from chess_wm.ema import EMAEncoder  # noqa: E402
from chess_wm.losses import Phase1LossV4  # noqa: E402
from chess_wm.model import ChessWorldModelV4  # noqa: E402
from train_phase1 import evaluate  # noqa: E402

KEYS = [
    ("val_total", "Tổng loss VAL", "thấp"),
    ("val_policy_top1_t0", "Policy top-1", "cao"),
    ("val_regret_mae", "Regret MAE", "thấp"),
    ("val_voc_mae", "VoC MAE", "thấp"),
    ("val_exact_board_t6", "Dynamics exact t6", "cao"),
]


def gate_stats(model, loader, device, n=4):
    gate = model.reasoning.zero_gate
    a = torch.tanh(gate.alpha.detach().float()).abs()
    ratios = []

    def hook(mod, inp, out):
        z = inp[0].float()
        ratios.append(((out.float() - z).norm(dim=-1) / z.norm(dim=-1).clamp(min=1e-6)).mean().item())

    h = gate.register_forward_hook(hook)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i, b in enumerate(loader):
            if i >= n:
                break
            b = {k: v.to(device) for k, v in b.items()}
            z0 = model.encode(b["sq_feats_all"][:, 0], b["rule_feats_all"][:, 0])
            model.reason(z0)
    h.remove()
    return a.mean().item(), a.max().item(), sum(ratios) / max(1, len(ratios))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="/content/data_gold_v4")
    ap.add_argument("--batches", type=int, default=40)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_files = sorted(glob.glob(os.path.join(args.data, "val_*.parquet")))
    assert val_files, f"Không thấy val_*.parquet trong {args.data}"

    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = WorldModelConfig(**ck["cfg"])
        model = ChessWorldModelV4(cfg)
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        ema = EMAEncoder(model.encoder).to(device)
        if "ema_encoder" in ck:
            ema.load_state_dict(ck["ema_encoder"])
        crit = Phase1LossV4(cfg).to(device)
        del ck

        def loader():
            ds = ChessWorldModelParquetDataset(
                val_files[0], batch_size=64, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k,
                max_soft_q=cfg.max_soft_q_moves, shuffle_row_groups=False, max_batches=args.batches)
            return DataLoader(ds, batch_size=None, num_workers=2)

        a_mean, a_max, ratio = gate_stats(model, loader(), device)
        run = lambda: evaluate(model, ema, crit, loader(), device, torch.bfloat16, device.type == "cuda",
                               cfg.rollout_k, args.batches)
        on = run()
        alpha = model.reasoning.zero_gate.alpha
        saved = alpha.data.clone()
        alpha.data.zero_()
        off = run()
        alpha.data.copy_(saved)

        print(f"\n=== {os.path.basename(path)} (step {torch.load(path, map_location='cpu', mmap=True, weights_only=False)['step']}) ===")
        print(f"Cổng Brain |tanh(alpha)|: TB {a_mean:.3f}, max {a_max:.3f} | phần Brain cộng thêm = {ratio:.0%} độ lớn latent")
        print(f"  {'Chỉ số':<20}{'Brain BẬT':>12}{'Brain TẮT':>12}{'Chênh':>12}")
        for k, name, better in KEYS:
            if k in on and k in off:
                pct = k in ("val_policy_top1_t0", "val_exact_board_t6")
                f = (lambda x: f"{x * 100:.2f}%") if pct else (lambda x: f"{x:.4f}")
                d = on[k] - off[k]
                print(f"  {name:<20}{f(on[k]):>12}{f(off[k]):>12}{(f'{d * 100:+.2f}đ' if pct else f'{d:+.4f}'):>12}")
        drop = (on["val_policy_top1_t0"] - off["val_policy_top1_t0"]) * 100
        verdict = ("Brain đóng góp LỚN" if drop > 5 else "Brain đóng góp vừa" if drop > 1.5 else
                   "Brain đóng góp NHỎ — đáng xem lại thiết kế/khởi tạo")
        print(f"  => Tắt Brain làm policy top-1 tụt {drop:.1f} điểm: {verdict}")
        del model, ema
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
