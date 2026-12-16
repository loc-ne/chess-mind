"""
Bot Lichess cho v5: dùng lại nguyên phần Lichess API + Bot của v4.1 (`../chess_world_model_v4.1_final/lichess_bot.py`),
chỉ thay Engine bằng PUCTv5 (search theo WDL, Q khởi tạo từ q_wdl).

Chuẩn bị token / nâng tài khoản BOT: xem đầu file lichess_bot.py của v4.1.
Cần module Rust chess_v5_rust đã build (README: maturin develop --release).

Chạy:  python lichess_bot_v5.py --ckpt ckpt_best_infer.pt [--tc 300+3] [--syzygy DIR] [--q-init 0.5] [--compile]
"""
from __future__ import annotations
import os
import sys
import threading
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "chess_world_model_v4.1_final"))
import lichess_bot as lb  # noqa: E402  (v4.1: Lichess, Bot, main)
from search_v5 import PUCTv5  # noqa: E402


class EngineV5:
    def __init__(self, args):
        self.lock = threading.Lock()
        self.s = PUCTv5(args.ckpt, vl_batch=args.vl_batch, c_puct=args.c_puct, policy_temp=args.policy_temp,
                        q_init=args.q_init, fpu=args.fpu, syzygy_path=args.syzygy, compile_model=args.compile,
                        cuda_graphs=args.cuda_graphs)
        lb.log("Làm nóng model" + (" (compile + ghi CUDA graphs, vài phút)" if args.compile or args.cuda_graphs else ""))
        self.s.warmup(log=lb.log)
        self.s.search(chess.Board(), 1.0)
        import torch
        gpu = torch.cuda.get_device_name(self.s.dev) if self.s.dev.type == "cuda" else "cpu"
        lb.log(f"Model v5 sẵn sàng trên {gpu} ({self.s.amp}), vl_batch {self.s.vl_batch}")

    def search(self, board: chess.Board, seconds: float):
        t = time.time()
        with self.lock:
            r = self.s.search(board, movetime=max(0.03, seconds - (time.time() - t)))
        if r.source == "search":
            lb.log(f"    search: {r.stats.timing()}")
        return r


if __name__ == "__main__":
    # Thêm tham số riêng của v5 vào parser của v4.1, rồi thay Engine.
    _orig = lb.argparse.ArgumentParser.parse_args

    def _parse(self, *a, **k):
        self.add_argument("--q-init", type=float, default=0.5, help="Trọng số q_wdl cho nước chưa thăm (0 = FPU kiểu cũ)")
        self.add_argument("--compile", action="store_true", help="torch.compile model (chậm lúc đầu, nhanh về sau)")
        self.add_argument("--cuda-graphs", action="store_true", help="torch.compile + CUDA graphs (nhanh nhất với batch nhỏ)")
        return _orig(self, *a, **k)

    lb.argparse.ArgumentParser.parse_args = _parse
    lb.Engine = EngineV5
    lb.main()
