"""
Fair Arena Evaluator for Chess World Model v4.1 Final.
Supports swapped-color matches across 3 modes: `0-search`, `voc` (with optional calibrated
thresholds JSON from `scripts/calibrate_voc.py`), and `mcts`.
"""
from __future__ import annotations
import argparse
import json
import math
import random
from typing import Dict, Optional, Tuple

import chess
import torch

from chess_wm import (
    ChessWorldModelV4,
    LatentMCTS,
    WorldModelConfig,
    action_id_to_uci,
)
from chess_wm.dataset import encode_board_v4, build_legal_mask_tensor, build_history_tensor


def load_model(path: str, device: torch.device, voc_json: Optional[str] = None) -> ChessWorldModelV4:
    ckpt = torch.load(path, map_location=device)
    cfg = WorldModelConfig(**ckpt["cfg"])
    if voc_json is not None:
        with open(voc_json, "r", encoding="utf-8") as f:
            vc = json.load(f)
        cfg.voc_std_thresh = float(vc.get("voc_std_thresh", cfg.voc_std_thresh))
        cfg.voc_vol_thresh = float(vc.get("voc_vol_thresh", cfg.voc_vol_thresh))
        cfg.voc_policy_margin_thresh = float(vc.get("voc_policy_margin_thresh", cfg.voc_policy_margin_thresh))
    model = ChessWorldModelV4(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def select_move(
    model: ChessWorldModelV4,
    board: chess.Board,
    rep_count: int,
    mode: str,
    device: torch.device,
    mcts: Optional[LatentMCTS] = None,
) -> Tuple[chess.Move, int]:
    res = encode_board_v4(board)
    sq_t = torch.from_numpy(res[0]).unsqueeze(0).to(device)
    rule_t = torch.from_numpy(res[1]).unsqueeze(0).to(device)
    legal_mask = build_legal_mask_tensor(board, device)
    hist_t = build_history_tensor(board.halfmove_clock, rep_count, device)

    depth_used = 0
    if mode == "0-search":
        z_0 = model.encode(sq_t, rule_t)
        pred = model.predict(z_0, history_feats=hist_t, include_policy_value=True, include_voc=False, include_aux=False)
        logits = pred["policy_logits"].float().masked_fill(~legal_mask, -1e9)
        aid = int(logits.argmax(dim=-1).item())
    elif mode == "voc":
        out = model.infer_voc(sq_t, rule_t, legal_mask, history_feats=hist_t)
        aid = int(out["action_id"].item())
        depth_used = int(out["depth_used"].item())
    elif mode == "mcts":
        assert mcts is not None
        aid, _, _ = mcts.search(sq_t, rule_t, legal_mask, history_feats=hist_t, add_noise=False, temperature=0.0)
        depth_used = mcts.num_simulations
    else:
        raise ValueError(f"Unknown mode: {mode}")

    is_black = not board.turn
    uci = action_id_to_uci(aid, is_black_turn=is_black, is_pawn_promotion=False)
    mv = chess.Move.from_uci(uci)
    if mv not in board.legal_moves:
        mv_q = chess.Move.from_uci(uci + "q")
        mv = mv_q if mv_q in board.legal_moves else random.choice(list(board.legal_moves))
    return mv, depth_used


def elo_diff(w: int, d: int, l: int) -> Tuple[float, float]:
    n = max(1, w + d + l)
    score = (w + 0.5 * d) / n
    score_c = min(max(score, 1e-4), 1.0 - 1e-4)
    elo = -400.0 * math.log10(1.0 / score_c - 1.0)
    var = (w * (1.0 - score) ** 2 + d * (0.5 - score) ** 2 + l * (0.0 - score) ** 2) / n
    se = math.sqrt(max(var, 1e-6) / n)
    lo = min(max(score - 1.96 * se, 1e-4), 1.0 - 1e-4)
    hi = min(max(score + 1.96 * se, 1e-4), 1.0 - 1e-4)
    elo_lo = -400.0 * math.log10(1.0 / lo - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / hi - 1.0)
    return elo, 0.5 * (elo_hi - elo_lo)


def play_match(
    model_a: ChessWorldModelV4,
    model_b: ChessWorldModelV4,
    mode_a: str,
    mode_b: str,
    games: int,
    sims_a: int,
    sims_b: int,
    device: torch.device,
):
    mcts_a = LatentMCTS(model_a, num_simulations=sims_a) if mode_a == "mcts" else None
    mcts_b = LatentMCTS(model_b, num_simulations=sims_b) if mode_b == "mcts" else None

    w = d = l = 0
    voc_depths = []

    for g in range(games):
        board = chess.Board()
        rng = random.Random(1000 + (g // 2))
        for _ in range(4):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))

        a_is_white = (g % 2 == 0)
        pos_counts: Dict[str, int] = {}

        for _ in range(180):
            if board.is_game_over(claim_draw=True):
                break
            key = " ".join(board.fen().split()[:4])
            rep = pos_counts.get(key, 0)
            pos_counts[key] = rep + 1

            is_a_turn = (board.turn == chess.WHITE) == a_is_white
            if is_a_turn:
                mv, depth = select_move(model_a, board, rep, mode_a, device, mcts_a)
                if mode_a == "voc":
                    voc_depths.append(depth)
            else:
                mv, _ = select_move(model_b, board, rep, mode_b, device, mcts_b)
            board.push(mv)

        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            d += 1
        elif (outcome.winner == chess.WHITE) == a_is_white:
            w += 1
        else:
            l += 1

    elo, ci = elo_diff(w, d, l)
    extra = f" | avg_voc_depth={sum(voc_depths)/max(1,len(voc_depths)):.2f}" if voc_depths else ""
    print(f"[{mode_a} vs {mode_b}] ModelA vs ModelB: W={w} D={d} L={l} | Elo = {elo:+.1f} +/- {ci:.1f}{extra}")


def main():
    p = argparse.ArgumentParser(description="Chess World Model v4.1 Arena")
    p.add_argument("--ckpt-a", type=str, required=True)
    p.add_argument("--ckpt-b", type=str, required=True)
    p.add_argument("--mode-a", type=str, default="voc", choices=["0-search", "voc", "mcts"])
    p.add_argument("--mode-b", type=str, default="0-search", choices=["0-search", "voc", "mcts"])
    p.add_argument("--voc-config-a", type=str, default=None)
    p.add_argument("--voc-config-b", type=str, default=None)
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--sims-a", type=int, default=32)
    p.add_argument("--sims-b", type=int, default=32)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a = load_model(args.ckpt_a, device, voc_json=args.voc_config_a)
    model_b = load_model(args.ckpt_b, device, voc_json=args.voc_config_b)
    play_match(model_a, model_b, args.mode_a, args.mode_b, args.games, args.sims_a, args.sims_b, device)


if __name__ == "__main__":
    main()
