"""
K=1 Overfit Sanity Test for Special Chess Rules (Pure Action Injection).
Verifies that ActionLocalizedDynamics conditioned ONLY on canonical (u, v, promo)
can learn 100% Exact 64/64 Board State transitions for:
  - White & Black Kingside / Queenside Castling (must move BOTH King and Rook!)
  - White & Black En Passant captures (must remove the 3rd-square victim pawn!)
  - Queen Promotion & Knight/Rook Underpromotions
  - In-Check Evasion & Pinned-Piece positions

Usage:
    python scripts/sanity_test_special_rules.py --steps 150
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chess_wm import ChessWorldModelV3, WorldModelConfig, Phase1Loss
from chess_wm.dataset import process_batch_py


SPECIAL_CASES = [
    # (label, fen, single_move_uci, eval_cp)
    ("White O-O",       "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "e1g1",  25.0),
    ("White O-O-O",     "r3kbnr/pppqpppp/2n5/3p4/3P4/2N1BN2/PPPQPPPP/R3KB1R w KQkq - 6 6",     "e1c1",  30.0),
    ("Black O-O",       "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",  "e8g8", -20.0),
    ("Black O-O-O",     "r3kbnr/pppqpppp/2n5/3p4/3P4/2N1BN2/PPPQPPPP/2KR1B1R b kq - 7 6",      "e8c8", -15.0),
    ("White EP left",   "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",        "e5d6",  40.0),
    ("White EP right",  "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 3",        "d5e6",  40.0),
    ("Black EP left",   "rnbqkbnr/ppp1pppp/8/8/2Pp4/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 3",        "d4c3", -35.0),
    ("Black EP right",  "rnbqkbnr/pppp1ppp/8/8/4pP2/8/PPPPP1PP/RNBQKBNR b KQkq f3 0 3",        "e4f3", -35.0),
    ("White Promo Q",   "8/P6k/8/8/8/8/7p/4K3 w - - 0 50",                                     "a7a8q", 500.0),
    ("White Promo N",   "5r2/4P1k1/8/8/8/8/8/4K3 w - - 0 50",                                  "e7e8n", 300.0),
    ("Black Promo R",   "4k3/8/8/8/8/8/1p6/R3K3 b - - 0 50",                                   "b2a1r",-450.0),
    ("In-Check Evade",  "rnb1kbnr/pppp1ppp/8/4p3/5P1q/8/PPPPP1PP/RNBQKBNR w KQkq - 1 3",        "g2g3",  -50.0),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device(args.device)

    labels = [c[0] for c in SPECIAL_CASES]
    fens = [c[1] for c in SPECIAL_CASES]
    moves = [c[2] for c in SPECIAL_CASES]
    cps = np.array([c[3] for c in SPECIAL_CASES], dtype=np.float32)
    mates = np.zeros(len(SPECIAL_CASES), dtype=np.uint8)

    np_batch = process_batch_py(fens, moves, cps, mates, rollout_k=1)
    batch = {k: torch.from_numpy(v).to(device) for k, v in np_batch.items()}

    # Lightweight model for rapid CPU/GPU sanity verification
    cfg = WorldModelConfig(
        d_model=128, n_heads=4, d_ff=256, n_enc_layers=2, n_dyn_layers=2,
        rollout_k=1, jitter_sigma=0.0,
    )
    model = ChessWorldModelV3(cfg).to(device)
    criterion = Phase1Loss(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        out = model.forward_phase1(
            batch["sq_feats_all"][:, 0],
            batch["rule_feats_all"][:, 0],
            batch["pv_actions"],
            off_pv_action=batch["off_pv_action"],
        )
        losses = criterion(out, batch)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1, 25, 50, 100, args.steps):
            with torch.no_grad():
                sq1_pred = out["preds"][1]["square_logits"].argmax(dim=-1)
                sq1_tgt = batch["square_targets"][:, 1]
                exact = (sq1_pred == sq1_tgt).all(dim=-1)
                per_sq = (sq1_pred == sq1_tgt).float().mean().item() * 100.0
                print(
                    f"[Step {step:3d}/{args.steps}] tot={losses['total'].item():.4f} "
                    f"sq_loss={losses['square'].item():.5f} | "
                    f"Exact64={int(exact.sum().item())}/{len(labels)} ({exact.float().mean().item()*100:.1f}%) | "
                    f"PerSq={per_sq:.2f}%"
                )

    model.eval()
    with torch.no_grad():
        out = model.forward_phase1(
            batch["sq_feats_all"][:, 0],
            batch["rule_feats_all"][:, 0],
            batch["pv_actions"],
            off_pv_action=batch["off_pv_action"],
        )
        sq1_pred = out["preds"][1]["square_logits"].argmax(dim=-1)
        sq1_tgt = batch["square_targets"][:, 1]

    print(f"\n=== K=1 SPECIAL-RULE SANITY TEST RESULTS ({time.time()-t0:.1f}s on {device}) ===")
    all_pass = True
    for i, lbl in enumerate(labels):
        ok_sq = int((sq1_pred[i] == sq1_tgt[i]).sum().item())
        status = "PASS" if ok_sq == 64 else "FAIL"
        if ok_sq != 64:
            all_pass = False
        print(f"  [{status}] {lbl:<16} ({moves[i]:<5}): {ok_sq:2d}/64 squares exact")
    print("=================================================================")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
