"""Đo học vẹt trên máy AMD: top1 trên thế ĐÃ HỌC so với thế ĐỂ RIÊNG của cùng đợt cào (t91d). Chỉ chạy khi KHÔNG có lượt train nào.

  ~/v5work/venv/bin/python hoc_vet.py v5_b3 v5_b4 [--n 100000]

Cần ~/v5work/hs4/vd/val.npy (rclone copy drive:ckpt_v4_1_pro/t91d/data/val.npy ~/v5work/hs4/vd). ~13.5% val này trùng train.
b3 đo 25/12: đã học 61.7% (3.3M thế), để riêng 63.55 ±0.62% (23.040 thế). Nhìn "đã học trừ để riêng" của b4 có tăng hẳn so với b3 không.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

W = os.path.expanduser("~/v5work")
ap = argparse.ArgumentParser()
ap.add_argument("luot", nargs="+")
ap.add_argument("--n", type=int, default=100_000)
ap.add_argument("--code", default=os.path.expanduser("~/chessmind/chess_world_model_v5"))
a = ap.parse_args()
sys.path.insert(0, a.code)
from chess_v5.config import V5Config  # noqa: E402
from chess_v5.model import ChessModelV5  # noqa: E402
from chess_v5.t80 import unpack_ctx  # noqa: E402
from train_v5 import attach_rust_features, forward_model_from_batch  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
r = np.random.default_rng(5)


def lay(files, n):
    o = []
    for f in files:
        x = np.load(f, mmap_mode="r")
        j = np.sort(r.choice(len(x), min(len(x), -(-n // len(files))), replace=False))
        o.append(np.asarray(x[j]).view(np.uint8).reshape(len(j), -1))
    o = np.concatenate(o)
    return o[r.permutation(len(o))[:n]].copy()


fs = sorted(glob.glob(f"{W}/data/train_*.npy"))
bo = {"đã học": lay([fs[i] for i in r.choice(len(fs), 60, replace=False)], a.n), "để riêng": lay([f"{W}/hs4/vd/val.npy"], a.n)}


@torch.inference_mode()
def cham(m, cfg, raw):
    o = []
    for i in range(0, len(raw), 2048):
        b = attach_rust_features(unpack_ctx(torch.from_numpy(raw[i:i + 2048]).to(dev), q_mix=1.0), cfg)
        with torch.autocast(dev.type, torch.bfloat16):
            g = forward_model_from_batch(m, b, cfg, training=False, return_aux=False)["policy_logits"].float().argmax(-1)
        x, p = b["aids"], b["pi"]
        o.append(torch.stack([(g == x[:, 0]).float(), ((p * (x == g[:, None])).sum(1) < 0.5 * p[:, 0]).float()], 1).cpu().numpy())
    return 100 * np.concatenate(o)


for t in a.luot:
    c = torch.load(f"{W}/runs/{t}/ckpt_infer.pt", map_location="cpu", weights_only=False)
    cfg = V5Config(**c["cfg"])
    m = ChessModelV5(cfg)
    k = m.load_state_dict(c["model"], strict=False)
    assert not k.unexpected_keys and all(x.startswith("aux_heads.") for x in k.missing_keys), k
    m = m.to(dev).eval()
    z = {n: cham(m, cfg, raw) for n, raw in bo.items()}
    for n, x in z.items():
        print(f"{t} | {n:9s} {len(x):7d} thế | top1 {x[:, 0].mean():.2f} ±{1.96 * x[:, 0].std() / len(x) ** 0.5:.2f} | sai thật {x[:, 1].mean():.2f}", flush=True)
    print(f"{t} | đã học trừ để riêng: top1 {z['đã học'][:, 0].mean() - z['để riêng'][:, 0].mean():+.2f}")
