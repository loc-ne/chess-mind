"""
High-throughput streaming Parquet Dataset for Chess World Model v3 Phase 1.
- Automatically uses compiled Rust PyO3 extension (`chess_wm_loader`) if installed (10x-30x faster).
- Seamlessly falls back to `python-chess` if Rust extension is not yet built.
- Enforces canonical perspective (flips board + swaps colors + negates eval_cp when Black to move).
- Generates:
    * 7 canonical board states (t=0..6): square_feats (64x18), rule_feats (16),
      square_targets (64,), tactical_maps (64x4), castling (4,), ep (scalar 0..8),
      check (scalar 0/1), term (scalar 0..3), legal_masks_packed (233 bytes)
    * 6 canonical PV action IDs
    * 1 Off-PV counterfactual random legal move from root + its exact next-state targets
"""
from __future__ import annotations
import random
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import IterableDataset

from .action_space import (
    NUM_ACTIONS,
    LEGAL_MASK_BYTES,
    uci_to_action_id,
    flip_square,
)

try:
    import chess_wm_loader as _rust_loader
    HAS_RUST_LOADER = True
except ImportError:
    _rust_loader = None
    HAS_RUST_LOADER = False

try:
    import chess
except ImportError:
    chess = None

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


# Piece values for hanging/threat map calculation
_PIECE_VALUES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 100}  # P, N, B, R, Q, K


def extract_board_state_py(board: "chess.Board") -> Dict[str, np.ndarray]:
    """
    Pure-Python reference extractor matching `rust_loader/src/features.rs` 1-to-1.
    Always orients to side-to-move (Canonical Perspective).
    """
    turn = board.turn  # True = White, False = Black
    opp = not turn
    flip = not turn

    sq_feats = np.zeros((64, 18), dtype=np.float32)
    sq_targets = np.zeros((64,), dtype=np.uint8)
    tac_map = np.zeros((64, 4), dtype=np.float32)

    # Castling rights in canonical perspective: [own_K, own_Q, opp_K, opp_Q]
    c_own_k = float(board.has_kingside_castling_rights(turn))
    c_own_q = float(board.has_queenside_castling_rights(turn))
    c_opp_k = float(board.has_kingside_castling_rights(opp))
    c_opp_q = float(board.has_queenside_castling_rights(opp))
    castling = np.array([c_own_k, c_own_q, c_opp_k, c_opp_q], dtype=np.float32)

    in_check = float(board.is_check())
    ep_sq_raw = board.ep_square
    ep_sq_canon = flip_square(ep_sq_raw) if (ep_sq_raw is not None and flip) else ep_sq_raw
    ep_file_class = (ep_sq_canon % 8) if ep_sq_canon is not None else 8

    # Broadcast global flags onto squares (channels 12..17)
    sq_feats[:, 12] = c_own_k
    sq_feats[:, 13] = c_own_q
    sq_feats[:, 14] = c_opp_k
    sq_feats[:, 15] = c_opp_q
    if ep_sq_canon is not None:
        sq_feats[ep_sq_canon, 16] = 1.0
    sq_feats[:, 17] = in_check

    # Piece placement + tactical maps
    piece_count = 0
    for sq_raw in range(64):
        sq_c = flip_square(sq_raw) if flip else sq_raw
        piece = board.piece_at(sq_raw)
        if piece is not None:
            piece_count += 1
            pt = piece.piece_type  # 1..6 (P,N,B,R,Q,K)
            is_own = (piece.color == turn)
            cls_id = pt if is_own else (pt + 6)  # 1..6 own, 7..12 opp
            sq_targets[sq_c] = cls_id
            sq_feats[sq_c, cls_id - 1] = 1.0

        # Attack counts (clamped to 4.0 and scaled by 0.25 -> [0, 1])
        own_atks = board.attackers(turn, sq_raw)
        opp_atks = board.attackers(opp, sq_raw)
        n_own = len(own_atks)
        n_opp = len(opp_atks)
        tac_map[sq_c, 0] = min(n_own, 4) * 0.25
        tac_map[sq_c, 1] = min(n_opp, 4) * 0.25

        # Pin mask (for either side's king)
        if piece is not None:
            if board.is_pinned(piece.color, sq_raw):
                tac_map[sq_c, 2] = 1.0

            # Hanging / lower-value threat map
            my_val = _PIECE_VALUES[piece.piece_type]
            defenders = own_atks if piece.color == turn else opp_atks
            attackers = opp_atks if piece.color == turn else own_atks
            if len(attackers) > 0:
                if len(defenders) == 0:
                    tac_map[sq_c, 3] = 1.0
                else:
                    min_atk_val = min(
                        _PIECE_VALUES[board.piece_at(a_sq).piece_type]
                        for a_sq in attackers
                    )
                    if min_atk_val < my_val:
                        tac_map[sq_c, 3] = 1.0

    # Global [RULE] input features (16 dims)
    rule_feats = np.zeros((16,), dtype=np.float32)
    rule_feats[0:4] = castling
    rule_feats[4 + ep_file_class] = 1.0  # 4..12 (9 classes)
    rule_feats[13] = min(board.halfmove_clock, 100) / 100.0
    rule_feats[14] = in_check
    rule_feats[15] = piece_count / 32.0

    # Termination class: 0=ongoing, 1=checkmate, 2=stalemate, 3=insufficient/other draw
    if board.is_checkmate():
        term = 1
    elif board.is_stalemate():
        term = 2
    elif board.is_insufficient_material() or board.halfmove_clock >= 100:
        term = 3
    else:
        term = 0

    # Bitpacked legal mask (233 uint8 bytes, little-endian bitorder)
    legal_bits = np.zeros((LEGAL_MASK_BYTES * 8,), dtype=np.uint8)
    for mv in board.legal_moves:
        aid = uci_to_action_id(mv.uci(), is_black_turn=flip)
        legal_bits[aid] = 1
    legal_packed = np.packbits(legal_bits, bitorder="little")

    return {
        "sq_feats": sq_feats,
        "rule_feats": rule_feats,
        "sq_target": sq_targets,
        "tac_map": tac_map,
        "castling": castling,
        "ep": np.int64(ep_file_class),
        "check": np.float32(in_check),
        "term": np.int64(term),
        "legal_packed": legal_packed,
    }


def process_batch_py(
    fens: List[str],
    moves_list: List[str],
    eval_cps: np.ndarray,
    is_mates: np.ndarray,
    rollout_k: int = 6,
    rng: Optional[random.Random] = None,
) -> Dict[str, np.ndarray]:
    """Process a batch of raw Parquet rows into Phase 1 numpy tensors (pure Python fallback)."""
    assert chess is not None, "Install python-chess or build rust_loader."
    if rng is None:
        rng = random.Random()

    B = len(fens)
    K = rollout_k

    sq_feats_all = np.zeros((B, K + 1, 64, 18), dtype=np.float32)
    rule_feats_all = np.zeros((B, K + 1, 16), dtype=np.float32)
    sq_targets = np.zeros((B, K + 1, 64), dtype=np.uint8)
    tac_maps = np.zeros((B, K + 1, 64, 4), dtype=np.float32)
    castling_t = np.zeros((B, K + 1, 4), dtype=np.float32)
    ep_t = np.zeros((B, K + 1), dtype=np.int64)
    check_t = np.zeros((B, K + 1), dtype=np.float32)
    term_t = np.zeros((B, K + 1), dtype=np.int64)
    legal_packed = np.zeros((B, K + 1, LEGAL_MASK_BYTES), dtype=np.uint8)
    pv_actions = np.zeros((B, K), dtype=np.int64)

    # Off-PV counterfactual targets
    off_action = np.zeros((B,), dtype=np.int64)
    off_sq_target = np.zeros((B, 64), dtype=np.uint8)
    off_tac_map = np.zeros((B, 64, 4), dtype=np.float32)
    off_castling = np.zeros((B, 4), dtype=np.float32)
    off_ep = np.zeros((B,), dtype=np.int64)
    off_check = np.zeros((B,), dtype=np.float32)
    off_term = np.zeros((B,), dtype=np.int64)
    off_legal = np.zeros((B, LEGAL_MASK_BYTES), dtype=np.uint8)

    canon_eval_cp = np.zeros((B,), dtype=np.float32)
    canon_is_mate = np.zeros((B,), dtype=np.uint8)

    for b in range(B):
        board = chess.Board(fens[b])
        is_black_root = (board.turn == chess.BLACK)
        # Parquet eval_cp is already Side-to-Move (STM) oriented in chess_wm_shards_gold
        canon_eval_cp[b] = float(eval_cps[b])
        canon_is_mate[b] = int(bool(is_mates[b]))

        moves_uci = moves_list[b].strip().split()
        assert len(moves_uci) >= K, f"Row {b} has fewer than {K} moves: {moves_list[b]}"

        # Extract root t=0
        st0 = extract_board_state_py(board)
        sq_feats_all[b, 0] = st0["sq_feats"]
        rule_feats_all[b, 0] = st0["rule_feats"]
        sq_targets[b, 0] = st0["sq_target"]
        tac_maps[b, 0] = st0["tac_map"]
        castling_t[b, 0] = st0["castling"]
        ep_t[b, 0] = st0["ep"]
        check_t[b, 0] = st0["check"]
        term_t[b, 0] = st0["term"]
        legal_packed[b, 0] = st0["legal_packed"]

        # Off-PV counterfactual move from root (prefer non-PV legal moves)
        pv0_uci = moves_uci[0]
        legal_mvs = list(board.legal_moves)
        non_pv = [m for m in legal_mvs if m.uci() != pv0_uci]
        chosen_off = rng.choice(non_pv) if non_pv else legal_mvs[0]
        off_action[b] = uci_to_action_id(chosen_off.uci(), is_black_turn=is_black_root)

        board_off = board.copy(stack=False)
        board_off.push(chosen_off)
        st_off = extract_board_state_py(board_off)
        off_sq_target[b] = st_off["sq_target"]
        off_tac_map[b] = st_off["tac_map"]
        off_castling[b] = st_off["castling"]
        off_ep[b] = st_off["ep"]
        off_check[b] = st_off["check"]
        off_term[b] = st_off["term"]
        off_legal[b] = st_off["legal_packed"]

        # Unroll K PV moves
        for t in range(K):
            mv_uci = moves_uci[t]
            pv_actions[b, t] = uci_to_action_id(mv_uci, is_black_turn=(board.turn == chess.BLACK))
            board.push_uci(mv_uci)
            st = extract_board_state_py(board)
            sq_feats_all[b, t + 1] = st["sq_feats"]
            rule_feats_all[b, t + 1] = st["rule_feats"]
            sq_targets[b, t + 1] = st["sq_target"]
            tac_maps[b, t + 1] = st["tac_map"]
            castling_t[b, t + 1] = st["castling"]
            ep_t[b, t + 1] = st["ep"]
            check_t[b, t + 1] = st["check"]
            term_t[b, t + 1] = st["term"]
            legal_packed[b, t + 1] = st["legal_packed"]

    return {
        "sq_feats_all": sq_feats_all,
        "rule_feats_all": rule_feats_all,
        "pv_actions": pv_actions,
        "eval_cp": canon_eval_cp,
        "is_mate": canon_is_mate,
        "square_targets": sq_targets,
        "tactical_maps": tac_maps,
        "castling_targets": castling_t,
        "ep_targets": ep_t,
        "check_targets": check_t,
        "term_targets": term_t,
        "legal_masks_packed": legal_packed,
        "off_pv_action": off_action,
        "off_square_target": off_sq_target,
        "off_tactical_map": off_tac_map,
        "off_castling_target": off_castling,
        "off_ep_target": off_ep,
        "off_check_target": off_check,
        "off_term_target": off_term,
        "off_legal_mask_packed": off_legal,
    }


def process_batch(
    fens: List[str],
    moves_list: List[str],
    eval_cps: np.ndarray,
    is_mates: np.ndarray,
    rollout_k: int = 6,
    seed: int = 42,
    use_rust: bool = True,
) -> Dict[str, np.ndarray]:
    if use_rust and HAS_RUST_LOADER:
        return _rust_loader.process_batch(
            fens,
            moves_list,
            np.asarray(eval_cps, dtype=np.float32),
            np.asarray(is_mates, dtype=np.uint8),
            int(rollout_k),
            int(seed),
        )
    return process_batch_py(
        fens, moves_list, eval_cps, is_mates, rollout_k=rollout_k, rng=random.Random(seed)
    )


class ChessWorldModelParquetDataset(IterableDataset):
    """
    Streams pre-shuffled Parquet files (e.g., train_wm.parquet / val_wm.parquet) directly
    in batches. Supports multi-worker PyTorch DataLoader via row-group sharding.
    Drops unused columns (`alt_move`, `alt_cp`) at Parquet read time for zero overhead.
    """
    def __init__(
        self,
        parquet_path: str,
        batch_size: int = 128,
        rollout_k: int = 6,
        shuffle_row_groups: bool = True,
        seed: int = 42,
        use_rust: bool = True,
        max_batches: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        skip_batches: int = 0,
    ):
        super().__init__()
        assert pq is not None, "pyarrow is required to read Parquet files."
        self.parquet_path = parquet_path
        self.batch_size = batch_size
        self.rollout_k = rollout_k
        self.shuffle_row_groups = shuffle_row_groups
        self.seed = seed
        self.use_rust = use_rust and HAS_RUST_LOADER
        self.max_batches = max_batches
        self.rank = max(0, int(rank))
        self.world_size = max(1, int(world_size))
        self.skip_batches = max(0, int(skip_batches))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        pf = pq.ParquetFile(self.parquet_path)
        num_rgs = pf.num_row_groups
        rg_indices = list(range(num_rgs))

        rng = random.Random(self.seed + self.epoch * 1009)
        if self.shuffle_row_groups:
            rng.shuffle(rg_indices)

        if self.world_size > 1 and len(rg_indices) >= self.world_size:
            usable = (len(rg_indices) // self.world_size) * self.world_size
            rg_indices = rg_indices[:usable][self.rank :: self.world_size]

        if worker_info is not None:
            rg_indices = rg_indices[worker_info.id :: worker_info.num_workers]
            global_worker_id = self.rank * worker_info.num_workers + worker_info.id
            worker_seed = self.seed + self.epoch * 1009 + global_worker_id * 9973
            worker_skip = self.skip_batches // worker_info.num_workers
        else:
            worker_seed = self.seed + self.epoch * 1009 + self.rank * 9973
            worker_skip = self.skip_batches

        cols = ["fen", "moves_uci", "eval_cp", "is_mate"]
        batch_counter = 0
        yielded_batches = 0

        for rg_idx in rg_indices:
            if batch_counter < worker_skip:
                rg_batches = pf.metadata.row_group(rg_idx).num_rows // self.batch_size
                if batch_counter + rg_batches <= worker_skip:
                    batch_counter += rg_batches
                    continue

            table = pf.read_row_group(rg_idx, columns=cols)
            fens_col = table.column("fen").to_pylist()
            moves_col = table.column("moves_uci").to_pylist()
            cp_col = table.column("eval_cp").to_numpy(zero_copy_only=False).astype(np.float32)
            mate_col = table.column("is_mate").to_numpy(zero_copy_only=False).astype(np.uint8)

            n = len(fens_col)
            for start in range(0, n - self.batch_size + 1, self.batch_size):
                if batch_counter < worker_skip:
                    batch_counter += 1
                    continue
                end = start + self.batch_size
                np_batch = process_batch(
                    fens_col[start:end],
                    moves_col[start:end],
                    cp_col[start:end],
                    mate_col[start:end],
                    rollout_k=self.rollout_k,
                    seed=worker_seed + batch_counter,
                    use_rust=self.use_rust,
                )
                yield {k: torch.from_numpy(v) for k, v in np_batch.items()}
                batch_counter += 1
                yielded_batches += 1
                if self.max_batches is not None and yielded_batches >= self.max_batches:
                    return
