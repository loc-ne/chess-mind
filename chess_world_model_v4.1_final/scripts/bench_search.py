"""
G1 benchmark: thời gian/nước và nodes/s của các chế độ search trên cùng tập thế cờ (spec §13 "Hiệu năng search").
Dùng kết quả để quy đổi ngân sách công bằng, vd. "puct 800 nodes ≈ bao nhiêu giây ≈ voc".

  python scripts/bench_search.py /content/drive/MyDrive/ckpt_v4_1_pro/ckpt_v4_phase1_final.pt
  python scripts/bench_search.py CKPT --nodes 200,800,1600 --vl-batch 16,32,64 --trees 1,8,32 --positions 24

In ra:
  * 0-search / voc / latent mcts-N: ms/nước (1 thế mỗi lần).
  * puct: với mỗi (vl_batch, số cây song song) — nodes/s tổng, ms/nước quy đổi, độ sâu TB, tỉ lệ GPU/cache/chính xác.
"""
from __future__ import annotations
import argparse
import os
import random
import sys
import time

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import ChessWorldModelV4, LatentMCTS, WorldModelConfig  # noqa: E402
from chess_wm.dataset import build_history_tensor, build_legal_mask_tensor, encode_board_v4  # noqa: E402
from chess_wm.grounded_search import GroundedPUCT, SearchStats  # noqa: E402


def make_positions(n: int, seed: int = 0):
    """Thế cờ trung cuộc đa dạng: 8–50 nửa nước ngẫu nhiên từ thế đầu (bỏ thế đã kết thúc)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(8, 50)):
            legal = list(b.legal_moves)
            if not legal:
                break
            b.push(rng.choice(legal))
        if not b.is_game_over() and len(list(b.legal_moves)) > 1:
            out.append(b)
    return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def bench_simple(model, positions, mode, device, sims=32):
    mcts = LatentMCTS(model, num_simulations=sims) if mode == "mcts" else None
    times = []
    for b in positions:
        enc = encode_board_v4(b)
        sq = torch.from_numpy(enc[0]).unsqueeze(0).to(device)
        ru = torch.from_numpy(enc[1]).unsqueeze(0).to(device)
        legal = build_legal_mask_tensor(b, device)
        hist = build_history_tensor(b.halfmove_clock, 0, device)
        sync()
        t = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if mode == "0-search":
                z = model.encode(sq, ru)
                pred = model.predict(z, history_feats=hist, include_policy_value=True, include_voc=False, include_aux=False)
                int(pred["policy_logits"].float().masked_fill(~legal, -1e9).argmax())
            elif mode == "voc":
                int(model.infer_voc(sq, ru, legal, history_feats=hist)["action_id"].item())
            else:
                mcts.search_batch(sq, ru, legal, history_feats=hist)
        sync()
        times.append(time.perf_counter() - t)
    return 1000 * float(np.mean(times[1:] if len(times) > 1 else times))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--positions", type=int, default=16)
    p.add_argument("--nodes", type=str, default="200,800,1600")
    p.add_argument("--vl-batch", type=str, default="16,32,64")
    p.add_argument("--trees", type=str, default="1,16")
    p.add_argument("--mcts-sims", type=str, default="32,64")
    p.add_argument("--syzygy", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    del ck
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Thiết bị: {gpu} | CPU: {os.cpu_count()} lõi | {args.positions} thế cờ", flush=True)
    positions = make_positions(args.positions)

    print("\n== Không search / latent ==")
    bench_simple(model, positions[:2], "0-search", device)  # warmup
    print(f"  0-search        : {bench_simple(model, positions, '0-search', device):7.1f} ms/nước")
    print(f"  voc             : {bench_simple(model, positions, 'voc', device):7.1f} ms/nước")
    for sims in [int(x) for x in args.mcts_sims.split(",") if x]:
        print(f"  mcts-{sims:<10d}: {bench_simple(model, positions, 'mcts', device, sims):7.1f} ms/nước")

    print("\n== Grounded PUCT (tái neo Encoder mỗi lá) ==")
    print(f"  {'vl':>4} {'cây':>4} {'nodes':>6} | {'nodes/s':>8} {'ms/nước*':>9} {'sâu TB':>7} {'max':>4} {'GPU':>5} {'cache':>6} {'chính xác':>9}")
    for vl in [int(x) for x in args.vl_batch.split(",") if x]:
        for n_trees in [int(x) for x in args.trees.split(",") if x]:
            for nodes in [int(x) for x in args.nodes.split(",") if x]:
                srch = GroundedPUCT(model, device, vl_batch=vl, syzygy_path=args.syzygy)
                srch.search(positions[:1], nodes=64)  # warmup
                srch.cache.clear()
                tot = SearchStats()
                n_moves = 0
                sync()
                t = time.perf_counter()
                for i in range(0, len(positions), n_trees):
                    group = positions[i:i + n_trees]
                    srch.cache.clear()  # mỗi nhóm là thế cờ "mới" (không ăn cache của lần đo trước)
                    for rr in srch.search(group, nodes=nodes):
                        tot.merge(rr.stats)
                        n_moves += 1
                sync()
                dt = time.perf_counter() - t
                nn = max(1, tot.nodes)
                print(f"  {vl:>4} {n_trees:>4} {nodes:>6} | {tot.nodes / dt:>8.0f} {1000 * dt / n_moves:>9.1f} "
                      f"{tot.depth_sum / nn:>7.2f} {tot.max_depth:>4} {tot.gpu_evals / nn:>5.0%} {tot.cache_hits / nn:>6.0%} "
                      f"{tot.terminal_hits / nn:>9.0%}", flush=True)
    print("\n* ms/nước với nhiều cây song song = thời gian chia đều cho mỗi ván; với 1 cây = thời gian thật của một nước.")


if __name__ == "__main__":
    main()
