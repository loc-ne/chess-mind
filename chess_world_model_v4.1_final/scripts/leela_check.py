"""Chuẩn bị mạng Leela cho kaggle_night.py: thử fp16, so với fp32 trên các thế thật, đo tốc độ trên GPU. Ghi DIR/pick.json {onnx, speed}.
  python scripts/leela_check.py DIR          (DIR/fp32.onnx, DIR/policy_index.py)"""
import json
import os
import random
import sys
import time

import chess
import numpy as np
import torch  # noqa: F401  nạp thư viện CUDA trước onnxruntime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chess_wm_loader import PuctPool  # noqa: E402
from chess_wm.leela import LeelaNet  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, gpu = sys.argv[1], os.environ.get("LEELA_CPU") != "1"
    rng, pos = random.Random(0), []
    while len(pos) < 256:
        b = chess.Board()
        for _ in range(rng.randint(2, 60)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over() and b.legal_moves.count() > 1:
            pos.append((b.fen(), []))
    pool = PuctPool(1.75, 0.15, 32, 1000, None)
    pool.start(pos, 1)
    x = pool.collect()

    def run(path):
        net = LeelaNet(path, f"{d}/policy_index.py", need_gpu=gpu)
        out = net.evaluate(x)
        n, t = 0, time.time()
        while time.time() - t < 4:
            net.evaluate(x)
            n += len(pos)
        return out, n / (time.time() - t)
    (v, p), speed = run(f"{d}/fp32.onnx")
    print(f"Leela fp32: {speed:.0f} bàn cờ/s")
    pick = {"onnx": f"{d}/fp32.onnx", "speed": speed}
    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
        onnx.save(convert_float_to_float16(onnx.load(f"{d}/fp32.onnx"), keep_io_types=False), f"{d}/fp16.onnx")
        (v2, p2), s2 = run(f"{d}/fp16.onnx")
        dv, dp = float(np.abs(v - v2).max()), float(np.abs(p - p2).max())
        print(f"Leela fp16: {s2:.0f} bàn cờ/s, lệch tối đa value {dv:.4f}, policy {dp:.4f}")
        if dv < 0.02 and dp < 0.05 and s2 > speed:          # NaN => giữ fp32
            pick = {"onnx": f"{d}/fp16.onnx", "speed": s2}
    except Exception as e:
        print(f"Không đổi được sang fp16, giữ fp32: {e!r}")
    with open(f"{d}/pick.json", "w") as f:
        json.dump(pick, f)


main()
