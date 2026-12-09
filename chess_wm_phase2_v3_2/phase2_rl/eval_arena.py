"""
Standardized Phase 2 Elo & Gate Verification Arena (v3.2).
Opening Suite + Swapped Colors + 95% CI Elo for both 0-Search and Full MCTS.
"""
from __future__ import annotations
import argparse
import math
from typing import Tuple
import torch

try:
    import chess
except ImportError:
    chess = None

from chess_wm import ChessWorldModelV3
from .config import Phase2Config
from .utils import load_phase1_checkpoint, ActionCodec, BoardFeatureEncoder, GPUZobristHasher
from .mcts_arena import StaticTensorGumbelMCTS


STANDARD_OPENINGS_UCI = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
    ["g1f3", "d7d5", "d2d4", "g8f6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["e2e4", "c7c6", "d2d4", "d7d5"],
]


def elo_diff_and_ci(wins: float, draws: float, losses: float) -> Tuple[float, float]:
    n = wins + draws + losses
    if n <= 0:
        return 0.0, 0.0
    score = (wins + 0.5 * draws) / n
    score_c = max(1e-4, min(1.0 - 1e-4, score))
    elo = -400.0 * math.log10(1.0 / score_c - 1.0)
    var = (wins * (1.0 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * (0.0 - score) ** 2) / max(1.0, n - 1.0)
    se = math.sqrt(var / n)
    lo = max(1e-4, score - 1.96 * se)
    hi = min(1.0 - 1e-4, score + 1.96 * se)
    return elo, 0.5 * (-400.0 * math.log10(1.0 / hi - 1.0) - (-400.0 * math.log10(1.0 / lo - 1.0)))


@torch.no_grad()
def select_move(
    model: ChessWorldModelV3,
    board: "chess.Board",
    feat_enc: BoardFeatureEncoder,
    codec: ActionCodec,
    device: torch.device,
    mcts: StaticTensorGumbelMCTS = None,
) -> "chess.Move":
    sq, ru = feat_enc.encode_python_board(board)
    z0 = model.encode(sq.unsqueeze(0).to(device), ru.unsqueeze(0).to(device))
    legal_mask = torch.zeros((1, 1858), device=device, dtype=torch.bool)
    for aid in codec.legal_action_ids(board):
        legal_mask[0, aid] = True

    if mcts is not None:
        out = mcts.search(z0, root_legal_mask_override=legal_mask, add_gumbel_noise=False)
        best_aid = int(out.pi_mcts[0].masked_fill(~legal_mask[0], -1e9).argmax().item())
    else:
        preds = model.predict(z0, include_policy_value=True, include_aux=False)
        best_aid = int(preds["policy_logits"][0].float().masked_fill(~legal_mask[0], -1e9).argmax().item())
    return codec.action_id_to_move(best_aid, board)


def play_match(
    model_a: ChessWorldModelV3,
    model_b: ChessWorldModelV3,
    device: torch.device,
    mcts_a: StaticTensorGumbelMCTS = None,
    mcts_b: StaticTensorGumbelMCTS = None,
    num_pairs: int = 8,
    max_plies: int = 160,
):
    if chess is None:
        raise ImportError("python-chess is required for eval_arena.")
    feat_enc = BoardFeatureEncoder(model_a.cfg.in_square_dim, model_a.cfg.in_rule_dim)
    codec = ActionCodec()
    wins = draws = losses = 0.0

    for i in range(num_pairs):
        opening = STANDARD_OPENINGS_UCI[i % len(STANDARD_OPENINGS_UCI)]
        for a_is_white in (True, False):
            board = chess.Board()
            for uci in opening:
                board.push(chess.Move.from_uci(uci))
            while not board.is_game_over() and board.ply() < max_plies:
                turn_a = (board.turn == chess.WHITE) == a_is_white
                mv = select_move(
                    model_a if turn_a else model_b,
                    board, feat_enc, codec, device,
                    mcts=mcts_a if turn_a else mcts_b,
                )
                board.push(mv)

            res = board.result(claim_draw=True)
            if res == "1-0":
                wins += 1 if a_is_white else 0
                losses += 0 if a_is_white else 1
            elif res == "0-1":
                losses += 1 if a_is_white else 0
                wins += 0 if a_is_white else 1
            else:
                draws += 1

    elo, ci = elo_diff_and_ci(wins, draws, losses)
    return {"wins": wins, "draws": draws, "losses": losses, "elo_diff": elo, "ci95": ci}


def main():
    p = argparse.ArgumentParser(description="Phase 2 vs Phase 1 Standardized Elo Arena")
    p.add_argument("--phase1-ckpt", type=str, required=True)
    p.add_argument("--phase2-ckpt", type=str, required=True)
    p.add_argument("--preset", type=str, default="compact")
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--mcts-sims", type=int, default=32)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1, wm_cfg, _ = load_phase1_checkpoint(args.phase1_ckpt, device, args.preset)
    m2, _, _ = load_phase1_checkpoint(args.phase2_ckpt, device, args.preset)
    m1.eval()
    m2.eval()

    print(f"Running 0-Search Match ({args.pairs * 2} games, swapped colors)...")
    res_0 = play_match(m2, m1, device, num_pairs=args.pairs)
    print(
        f"  [0-Search] Phase2 vs Phase1: W={res_0['wins']:.0f} D={res_0['draws']:.0f} L={res_0['losses']:.0f} | "
        f"Elo = {res_0['elo_diff']:+.1f} +/- {res_0['ci95']:.1f} (Gate >= +85 Elo)"
    )

    p2_cfg = Phase2Config(num_simulations=args.mcts_sims)
    feat_enc = BoardFeatureEncoder(wm_cfg.in_square_dim, wm_cfg.in_rule_dim)
    zobrist = GPUZobristHasher().to(device)
    mcts_2 = StaticTensorGumbelMCTS(m2, p2_cfg, feat_enc, zobrist)

    print(f"Running Full MCTS ({args.mcts_sims} sims) vs Phase 1 0-Search ({args.pairs * 2} games)...")
    res_m = play_match(m2, m1, device, mcts_a=mcts_2, num_pairs=args.pairs)
    print(
        f"  [MCTS-{args.mcts_sims}] Phase2 vs Phase1: W={res_m['wins']:.0f} D={res_m['draws']:.0f} L={res_m['losses']:.0f} | "
        f"Elo = {res_m['elo_diff']:+.1f} +/- {res_m['ci95']:.1f}"
    )


if __name__ == "__main__":
    main()
