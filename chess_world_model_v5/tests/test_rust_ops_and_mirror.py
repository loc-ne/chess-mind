"""Tests for Rust backend (SEE, Attack Graph, Concepts, Step, Minimal Pairs) & exact GPU Mirror [B]."""
import os
import sys
import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import SQ_MIRROR, uci_to_action_id
from chess_v5.chess_ops import (
    extract_all_batch,
    extract_attack_bitmasks,
    extract_concepts,
    extract_legal_move_feats,
    mutate_minimal_pairs,
    step_batch_positions,
)
from chess_v5.features import mirror_atk_bits_gpu, mirror_batch_gpu, unpack_atk_bits_gpu


def _fen_to_canonical(fen: str):
    b = chess.Board(fen)
    arr = np.zeros(64, dtype=np.uint8)
    stm = b.turn
    for sq, p in b.piece_map().items():
        c_sq = (sq ^ 56) if stm == chess.BLACK else sq
        arr[c_sq] = p.piece_type + (0 if p.color == stm else 6)
    flags = 0
    if b.has_kingside_castling_rights(stm): flags |= 1
    if b.has_queenside_castling_rights(stm): flags |= 2
    if b.has_kingside_castling_rights(not stm): flags |= 4
    if b.has_queenside_castling_rights(not stm): flags |= 8
    if b.is_check(): flags |= 16
    ep = chess.square_file(b.ep_square) if b.ep_square is not None else 8
    return arr, flags, ep


def _get_see(fen: str, uci: str) -> float:
    arr, fl, ep = _fen_to_canonical(fen)
    b = chess.Board(fen)
    aid = uci_to_action_id(uci, is_black_turn=(b.turn == chess.BLACK))
    res = extract_legal_move_feats(arr[None], np.array([fl], np.uint8), np.array([ep], np.uint8))
    aids = res["move_aid"][0].numpy()
    pos = int(np.where(aids == aid)[0][0])
    # feat[30] = clamp(see / 9.0, -1, 1)
    return float(res["move_feats"][0, pos, 30]) * 9.0


def test_see_golden_cases():
    cases = [
        # Pawn takes undefended Queen (+9)
        ("4k3/8/8/4q3/3P4/8/8/4K3 w - - 0 1", "d4e5", 9.0),
        # Pawn takes Queen defended by Pawn (9 - 1 = +8)
        ("4k3/8/3p4/4q3/3P4/8/8/4K3 w - - 0 1", "d4e5", 8.0),
        # Queen takes Pawn defended by Pawn (1 - 9 = -8)
        ("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1", "d2d5", -8.0),
        # Equal Rook trade defended by Rook (5 - 5 = 0)
        ("3rk3/8/8/3r4/8/8/3R4/4K3 w - - 0 1", "d2d5", 0.0),
        # Bishop takes Knight undefended (+3)
        ("4k3/8/8/3n4/8/1B6/8/4K3 w - - 0 1", "b3d5", 3.0),
        # Knight takes Pawn defended by Bishop (1 - 3 = -2)
        ("4k3/1b6/8/3p4/8/2N5/8/4K3 w - - 0 1", "c3d5", -2.0),
        # Battery: R front, Q back vs single R (1 - 5 + 5 = +1)
        ("3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1", "d2d5", 1.0),
        # Battery: Q front, R back vs B + R (1 - 9 = -8)
        ("3rk3/8/4b3/3p4/8/8/3Q4/3RK3 w - - 0 1", "d2d5", -8.0),
        # En passant capture undefended (+1)
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 1.0),
        # Promotion to Queen on empty square (+8)
        ("k7/3P4/8/8/8/8/8/4K3 w - - 0 1", "d7d8q", 8.0),
        # Promotion capture Rook (+5 + 8 = +13 -> clamped 9.0)
        ("k1r5/3P4/8/8/8/8/8/4K3 w - - 0 1", "d7c8q", 9.0),
        # Promotion defended by Rook (+8 - 9 = -1)
        ("k6r/3P4/8/8/8/8/8/4K3 w - - 0 1", "d7d8q", -1.0),
        # Underpromotion to Knight undefended (+2)
        ("k7/3P4/8/8/8/8/8/4K3 w - - 0 1", "d7d8n", 2.0),
        # Underpromotion to Knight defended by Rook (+2 - 3 = -1)
        ("k6r/3P4/8/8/8/8/8/4K3 w - - 0 1", "d7d8n", -1.0),
        # Pawn takes Pawn defended by Pawn (1 - 1 = 0)
        ("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0.0),
        # Rook takes Knight defended by Bishop (3 - 5 = -2)
        ("4k3/1b6/8/3n4/8/8/3R4/4K3 w - - 0 1", "d2d5", -2.0),
        # Rook takes Rook defended by Queen (5 - 5 = 0)
        ("4k3/3q4/8/3r4/8/8/3R4/4K3 w - - 0 1", "d2d5", 0.0),
        # Bishop takes Rook undefended (+5)
        ("4k3/8/8/3r4/8/1B6/8/4K3 w - - 0 1", "b3d5", 5.0),
        # Queen takes Knight defended by Rook + Bishop (3 - 9 = -6)
        ("3rk3/1b6/8/3n4/8/8/3Q4/4K3 w - - 0 1", "d2d5", -6.0),
        # Diagonal battery: White Bc4 + Qb3 vs Black Ne6 defended by d7 pawn: Bxe6(+3), dxe6(-3+3=0), Qxe6(+1) => +1
        ("4k3/3p4/4n3/8/2B5/1Q6/8/4K3 w - - 0 1", "c4e6", 1.0),
    ]
    for fen, uci, expected in cases:
        got = _get_see(fen, uci)
        assert abs(got - expected) < 1e-4, f"{fen} {uci}: expected {expected}, got {got}"


def test_attack_bitmasks_exact():
    # White Ke1(4), Bd2(11), Ra1(0), Ra3(16); Black Bb4(25) pins d2->e1, Ra8(56) x-rayed by Ra1
    arr, fl, ep = _fen_to_canonical("r3k3/8/8/8/1b6/R7/3B4/R3K3 w - - 0 1")
    atk = extract_attack_bitmasks(arr[None], np.array([fl], np.uint8), np.array([ep], np.uint8))
    adj = unpack_atk_bits_gpu(atk)[0]  # (7, 64, 64)
    assert adj[0, 0, 16] == 1.0  # own_attack includes squares controlled/defended by own piece
    assert adj[2, 0, 16] == 1.0  # own_defend Ra1 -> Ra3
    assert adj[4, 0, 56] == 1.0  # xray_1 Ra1 -> Ra8 through Ra3
    assert adj[5, 25, 11] == 1.0 and adj[5, 11, 4] == 1.0  # pin_ray Bb4 <-> Bd2 <-> Ke1


def test_mirror_full_consistency():
    fens = [
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w - - 0 6",
        "4k3/2p2pp1/1p2r2p/pP6/P2P1B2/4P3/5PPP/3R2K1 w - - 0 25",
        "3rk2r/pp2bp1p/2p1p1p1/4P3/2P1NP2/1P6/P5PP/3R1RK1 b - - 0 18",
    ]
    boards, flags, eps = zip(*[_fen_to_canonical(f) for f in fens])
    b_np = np.stack(boards).astype(np.uint8)
    f_np = np.array(flags, dtype=np.uint8)
    e_np = np.array(eps, dtype=np.uint8)

    # All have castling == 0
    assert (f_np & 0x0F).sum() == 0

    b_t = torch.from_numpy(b_np)
    f_t = torch.from_numpy(f_np)
    e_t = torch.from_numpy(e_np)
    ext = extract_all_batch(b_t, f_t, e_t, with_concepts=True)

    batch = {
        "board": b_t,
        "flags": f_t,
        "castling": torch.zeros(len(fens), 4, dtype=torch.uint8),
        "ep": e_t,
        "hist_boards": b_t.unsqueeze(1).repeat(1, 7, 1),
        "fut_board": b_t.unsqueeze(1).repeat(1, 3, 1),
        "aids": ext["move_aid"][:, :24],
        "nxt": ext["move_aid"][:, :4],
        "atk_bits": ext["atk_bits"],
        "move_aid": ext["move_aid"],
        "move_src": ext["move_src"],
        "move_dst": ext["move_dst"],
        "move_mask": ext["move_mask"],
        "move_feats": ext["move_feats"],
        "concepts_global": ext["concepts_global"],
        "concepts_spatial": ext["concepts_spatial"],
    }
    mir_batch, flipped = mirror_batch_gpu(batch, prob=1.0)
    assert flipped.all()

    # Run Rust directly on the mirrored boards and compare bit-for-bit!
    ext_rust_mir = extract_all_batch(mir_batch["board"], mir_batch["flags"], mir_batch["ep"], with_concepts=True)

    assert torch.equal(mir_batch["atk_bits"], ext_rust_mir["atk_bits"])
    assert torch.allclose(mir_batch["concepts_global"], ext_rust_mir["concepts_global"], atol=1e-6)
    assert torch.allclose(mir_batch["concepts_spatial"], ext_rust_mir["concepts_spatial"], atol=1e-6)

    # Check every legal move (aid -> 31-dim feat) matches identically
    for i in range(len(fens)):
        m1 = mir_batch["move_mask"][i]
        m2 = ext_rust_mir["move_mask"][i]
        d1 = {int(a): mir_batch["move_feats"][i, j] for j, a in enumerate(mir_batch["move_aid"][i]) if m1[j]}
        d2 = {int(a): ext_rust_mir["move_feats"][i, j] for j, a in enumerate(ext_rust_mir["move_aid"][i]) if m2[j]}
        assert set(d1.keys()) == set(d2.keys())
        for aid in d1:
            assert torch.allclose(d1[aid], d2[aid], atol=1e-6)


def test_concepts_exact():
    # White has passed pawn on a5, bishop pair, and Rook on h1 attacking undefended Black Knight on h5
    arr, fl, ep = _fen_to_canonical("4k3/8/8/P6n/8/8/8/2B1KB1R w - - 0 1")
    c = extract_concepts(arr[None], np.array([fl], np.uint8), np.array([ep], np.uint8))
    cg = c["concepts_global"][0].numpy()
    cs = c["concepts_spatial"][0].numpy()
    assert cg[4] == 1.0  # own bishop pair
    assert cg[6] > 0.0   # own passed pawn count > 0
    assert cs[32, 0] == 1.0  # a5 (sq 32) is own passed pawn
    assert cs[39, 5] == 1.0  # h5 (sq 39) black knight attacked by Rh1 and undefended


def test_step_batch_positions_and_terminals():
    # Fool's mate & stalemate
    arr1, fl1, ep1 = _fen_to_canonical("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    aid1 = uci_to_action_id("d8h4", is_black_turn=True)
    arr2, fl2, ep2 = _fen_to_canonical("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    aid2 = uci_to_action_id("f7f8", is_black_turn=False)  # Wait: Qf7-g7 is mate, Qf7-f8? No, Kh8-g8 legal. Let's use Qa7-b6? Actually K on h8, Q on d6 -> Qb6 stalemate:
    arr2, fl2, ep2 = _fen_to_canonical("7k/8/3Q2K1/8/8/8/8/8 w - - 0 1")
    aid2 = uci_to_action_id("d6f6", is_black_turn=False)  # Kf6? No, Kg6 blocks g7,h7,f7; Qf6? Wait: Kg8 legal! Qd6-f8? Kh7 legal! Wait: Qa1-g7? No, simple stalemate: Ka8, White Kb6, Qc7-c6? Ka8, Kb6, Qd8->Qb6? Let's use Kh8, Kf7, Qg5 -> Qg6 stalemate!
    arr2, fl2, ep2 = _fen_to_canonical("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1")
    aid2 = uci_to_action_id("g5g6", is_black_turn=False)

    boards = np.stack([arr1, arr2]).astype(np.uint8)
    flags = np.array([fl1, fl2], dtype=np.uint8)
    eps = np.array([ep1, ep2], dtype=np.uint8)
    hist = np.zeros((2, 7, 64), dtype=np.uint8)
    rep = np.zeros(2, dtype=np.uint8)
    nhist = np.zeros(2, dtype=np.uint8)
    aids = np.array([aid1, aid2], dtype=np.int64)

    res = step_batch_positions(boards, flags, eps, hist, rep, nhist, aids)
    assert res["term_flag"][0].item() == 1  # checkmate
    assert res["term_flag"][1].item() == 2  # stalemate
    assert res["nhist"][0].item() == 1


def test_minimal_pairs_mutation_legality():
    arr, fl, ep = _fen_to_canonical("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    res = mutate_minimal_pairs(np.repeat(arr[None], 16, axis=0), np.full(16, fl, np.uint8), np.full(16, ep, np.uint8), seed=99)
    assert res["valid"].sum() >= 12
    for i in np.flatnonzero(res["valid"]):
        b2 = res["board2"][i]
        # Must still have exactly 1 White King (6) and 1 Black King (12)
        assert (b2 == 6).sum() == 1 and (b2 == 12).sum() == 1
