"""Tests for Part 2 (E, Q, Z, C, AL, AJ, AM, F Losses & Perspective Alignment)."""
import os
import sys
import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import SQ_FLIP_RANK, uci_to_action_id
from chess_v5.config import make_config
from chess_v5.heads import MultiMoveHead
from chess_v5.losses import (
    bellman_schedule_weight,
    blunder_tail_loss,
    compute_bellman_topk_targets,
    future_board_loss,
    prophylaxis_loss,
    prune_leela_policy,
    sibling_ranking_loss,
)
from chess_v5.model import ChessModelV5


def test_q_nxt_perspective_alignment():
    torch.manual_seed(0)
    mm = MultiMoveHead(d_model=32, d_proj=16).eval()
    z = torch.zeros(1, 64, 32)
    # Place distinct markers on e2 (sq 12) and e4 (sq 28) in own perspective,
    # and on e7 (sq 52 -> flipped = 12) and e5 (sq 36 -> flipped = 28)
    z[0, 52] = torch.randn(32)
    z[0, 36] = torch.randn(32)
    out = mm(z)  # (1, 3, 1858)
    # For k=1 (index 0, opponent turn), z_opp flips rank (52->12, 36->28), so e7e5 in opponent
    # canonical frame corresponds to aid(12, 28, 0) == uci_to_action_id("e7e5", is_black_turn=True)
    aid_opp = uci_to_action_id("e7e5", is_black_turn=True)
    # Verify that placing the exact same vectors at 12, 28 for k=2 (index 1, own turn) gives identical logit!
    z_own = torch.zeros(1, 64, 32)
    z_own[0, 12] = z[0, 52]
    z_own[0, 28] = z[0, 36]
    # Copy head 0 weights to head 1 to verify exact rank-flip alignment
    mm.heads[1].load_state_dict(mm.heads[0].state_dict())
    out_own = mm(z_own)
    assert torch.allclose(out[0, 0, aid_opp], out_own[0, 1, aid_opp], atol=1e-6)


def test_e_fmask_zero_leak():
    B = 4
    out = {
        "fut_sq_logits": torch.randn(B, 3, 64, 13, requires_grad=True),
        "fut_kp_logits": torch.randn(B, 3, 64, 4, requires_grad=True),
        "fut_surv_preds": torch.randn(B, 3, 12, requires_grad=True),
    }
    fut_board = torch.zeros(B, 3, 64, dtype=torch.uint8)
    fmask = torch.zeros(B, 3, dtype=torch.bool)
    loss = future_board_loss(out, fut_board, fmask)
    assert loss.item() == 0.0
    loss.backward()
    assert out["fut_sq_logits"].grad.abs().sum() == 0.0


def test_c_warmup_and_terminal_override():
    assert bellman_schedule_weight(0, 1000) == 0.0
    assert bellman_schedule_weight(149, 1000) == 0.0
    assert 0.0 < bellman_schedule_weight(200, 1000) < 0.40
    assert bellman_schedule_weight(300, 1000) == 0.40

    # Test terminal override: Fool's mate (mate) and stalemate
    def to_arr(fen):
        b = chess.Board(fen)
        arr = torch.zeros(64, dtype=torch.uint8)
        stm = b.turn
        for sq, p in b.piece_map().items():
            c_sq = (sq ^ 56) if stm == chess.BLACK else sq
            arr[c_sq] = p.piece_type + (0 if p.color == stm else 6)
        return arr

    b1 = to_arr("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    a1 = uci_to_action_id("d8h4", is_black_turn=True)
    b2 = to_arr("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1")
    a2 = uci_to_action_id("g5g6", is_black_turn=False)

    ema = ChessModelV5(make_config("tiny")).eval()
    batch = {
        "board": torch.stack([b1, b2]),
        "flags": torch.zeros(2, dtype=torch.uint8),
        "ep": torch.full((2,), 8, dtype=torch.uint8),
        "hist_boards": torch.zeros(2, 7, 64, dtype=torch.uint8),
        "rep_byte": torch.zeros(2, dtype=torch.uint8),
        "nhist": torch.zeros(2, dtype=torch.uint8),
        "move_aid": torch.tensor([[a1], [a2]], dtype=torch.long),
        "move_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    q_tgt, valid = compute_bellman_topk_targets(
        ema, batch, torch.tensor([0, 1]), torch.zeros(2, 1, dtype=torch.long)
    )
    assert valid.all()
    assert torch.allclose(q_tgt[0, 0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(q_tgt[1, 0], torch.tensor([0.0, 1.0, 0.0]))


def test_aj_al_monotonicity():
    # AL: wrong ordering of two moves with winp [0.8, 0.2] gives higher loss than right ordering
    q_bad = torch.tensor([[[0.0, 0.0, 3.0], [3.0, 0.0, 0.0]]])   # move 0 loses, move 1 wins
    q_good = torch.tensor([[[3.0, 0.0, 0.0], [0.0, 0.0, 3.0]]])  # move 0 wins, move 1 loses
    winp = torch.tensor([[0.8, 0.2]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    assert sibling_ranking_loss(q_bad, winp, mask) > sibling_ranking_loss(q_good, winp, mask)

    # AJ: putting higher probability on blunder increases penalty strictly
    logits_safe = torch.tensor([[4.0, -4.0]])
    logits_blunder = torch.tensor([[-4.0, 4.0]])
    assert blunder_tail_loss(logits_blunder, mask, mask, winp) > blunder_tail_loss(logits_safe, mask, mask, winp)


def test_am_preserves_top3():
    pi = torch.tensor([[0.50, 0.30, 0.005, 0.005, 0.19]])  # unsorted! top3 are idx 0, 1, 4
    pruned = prune_leela_policy(pi, p_min=0.02, tau_pi=0.90, keep_top_k=3)
    assert pruned[0, 0] > 0 and pruned[0, 1] > 0 and pruned[0, 4] > 0
    assert pruned[0, 2] == 0.0 and pruned[0, 3] == 0.0
    assert torch.allclose(pruned.sum(-1), torch.tensor([1.0]))


def test_f_check_masking():
    src_lg = torch.randn(4, 64, requires_grad=True)
    dst_lg = torch.randn(4, 64, requires_grad=True)
    pi_opp = F.softmax(torch.randn(4, 1858), dim=-1)
    chk = torch.ones(4, dtype=torch.uint8)  # all in check -> masked to 0
    loss = prophylaxis_loss(src_lg, dst_lg, pi_opp, chk)
    assert loss.item() == 0.0


def test_blunder_tail_does_not_reward_unevaluated_moves():
    """[AJ] Legal moves without an evaluation must never be pulled up (they inherit the worst evaluated regret)."""
    logits = torch.tensor([[2.0, 1.0, 0.5, 0.0, 0.0]], requires_grad=True)
    mask = torch.ones(1, 5, dtype=torch.bool)
    ev = torch.tensor([[True, True, True, False, False]])
    v = torch.tensor([[0.60, 0.50, 0.40, 0.0, 0.0]])
    blunder_tail_loss(logits, mask, ev, v).backward()
    g = logits.grad[0]
    assert g[0] < 0, "best evaluated move must be pulled up"
    assert g[3] > 0 and g[4] > 0, "unevaluated moves must be pushed down, not up"
    # A single evaluated move gives no ranking signal: no gradient at all.
    logits2 = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
    blunder_tail_loss(logits2, torch.ones(1, 3, dtype=torch.bool), torch.tensor([[True, False, False]]),
                      torch.tensor([[0.5, 0.0, 0.0]])).backward()
    assert logits2.grad.abs().max() < 1e-9
