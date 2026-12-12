"""
Streaming Parquet DataLoader for Chess World Model v4.1 Final (20M Multi-PV Schema).
Features:
  - Uses high-speed compiled Rust PyO3 + Rayon extension (`chess_wm_loader`) when installed.
  - Pure-Python (`pyarrow` + `python-chess`) fallback matches the exact same tensor schema.
  - Clean 19-ch square & 16-ch [RULE] features (zero dead channels in Phase 1).
  - Supports variable `pv_len` (keeps short Mate-in-1..5), full Multi-PV Off-PV refutation,
    and Multi-PV Soft-Q candidate vectors (`soft_q_actions`, `soft_q_win_probs`, `soft_q_mask`).
"""
from __future__ import annotations
import glob
import os
import random
import zlib
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import IterableDataset

from .action_space import NUM_ACTIONS, flip_square, uci_to_action_id

try:
    import chess_wm_loader  # compiled via `cd rust/chess_wm_loader && maturin develop --release`
    HAS_RUST_LOADER = True
except ImportError:
    chess_wm_loader = None
    HAS_RUST_LOADER = False


def encode_board_v4(
    board,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, np.ndarray]:
    """
    Encode a `python-chess` Board into canonical v4.1 tensors (side-to-move perspective).
    Returns:
      sq_feats:        (64, 19) float32
      rule_feats:      (16,)    float32
      square_target:   (64,)    uint8   [0=empty, 1..6=own P..K, 7..12=opp P..K]
      tactical_map:    (64, 4)  float32 [own_atk, opp_atk, pin_xray, hanging]
      castling_target: (4,)     float32 [own_K, own_Q, opp_K, opp_Q]
      ep_target:       int      [0..7=file, 8=none]
      check_target:    int      [0, 1]
      term_target:     int      [0=ongoing, 1=checkmate, 2=stalemate, 3=draw_rule]
      legal_packed:    (233,)   uint8   bitpacked 1,858-bit legal move mask (LSB first)
    """
    import chess

    turn = board.turn
    is_black = not turn
    opp = not turn

    sq_feats = np.zeros((64, 19), dtype=np.float32)
    square_target = np.zeros((64,), dtype=np.uint8)
    tactical_map = np.zeros((64, 4), dtype=np.float32)

    piece_values = {
        chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.25,
        chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0,
    }
    own_mat = 0.0
    opp_mat = 0.0
    non_pawn_mat = 0.0

    for sq in range(64):
        c_sq = flip_square(sq) if is_black else sq
        p = board.piece_at(sq)
        if p is None:
            sq_feats[c_sq, 12] = 1.0
            square_target[c_sq] = 0
        else:
            pt_idx = p.piece_type - 1
            if p.color == turn:
                sq_feats[c_sq, pt_idx] = 1.0
                square_target[c_sq] = pt_idx + 1
                own_mat += piece_values[p.piece_type]
            else:
                sq_feats[c_sq, 6 + pt_idx] = 1.0
                square_target[c_sq] = 7 + pt_idx
                opp_mat += piece_values[p.piece_type]
            if p.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                non_pawn_mat += piece_values[p.piece_type]

        own_atk = len(board.attackers(turn, sq))
        opp_atk = len(board.attackers(opp, sq))
        tactical_map[c_sq, 0] = min(own_atk, 4) / 4.0
        tactical_map[c_sq, 1] = min(opp_atk, 4) / 4.0
        if p is not None:
            tactical_map[c_sq, 2] = 1.0 if board.is_pinned(p.color, sq) else 0.0
            if p.piece_type != chess.KING:
                if (p.color == turn and opp_atk > 0 and own_atk == 0) or (
                    p.color == opp and own_atk > 0 and opp_atk == 0
                ):
                    tactical_map[c_sq, 3] = 1.0

    own_k = float(board.has_kingside_castling_rights(turn))
    own_q = float(board.has_queenside_castling_rights(turn))
    opp_k = float(board.has_kingside_castling_rights(opp))
    opp_q = float(board.has_queenside_castling_rights(opp))
    castling_target = np.array([own_k, own_q, opp_k, opp_q], dtype=np.float32)

    sq_feats[:, 13] = own_k
    sq_feats[:, 14] = own_q
    sq_feats[:, 15] = opp_k
    sq_feats[:, 16] = opp_q

    ep_target = 8
    # Chỉ bật EP khi có nước bắt tốt qua đường HỢP LỆ (= shakmaty EnPassantMode::Legal, cùng quy ước FEN của dataset)
    if board.ep_square is not None and board.has_legal_en_passant():
        c_ep = flip_square(board.ep_square) if is_black else board.ep_square
        sq_feats[c_ep, 17] = 1.0
        ep_target = chess.square_file(board.ep_square)

    in_check = 1 if board.is_check() else 0
    sq_feats[:, 18] = float(in_check)

    rule_feats = np.zeros((16,), dtype=np.float32)
    rule_feats[0:4] = castling_target
    rule_feats[4 + ep_target] = 1.0
    rule_feats[13] = float(in_check)
    rule_feats[14] = float(np.clip((own_mat - opp_mat) / 39.0, -1.0, 1.0))
    rule_feats[15] = float(np.clip(non_pawn_mat / 62.0, 0.0, 1.0))

    if board.is_checkmate():
        term_target = 1
    elif board.is_stalemate():
        term_target = 2
    elif board.is_insufficient_material():
        term_target = 3
    else:
        term_target = 0

    legal_bits = np.zeros((NUM_ACTIONS,), dtype=np.uint8)
    for mv in board.legal_moves:
        legal_bits[uci_to_action_id(mv.uci(), is_black_turn=is_black)] = 1
    legal_packed = np.packbits(legal_bits, bitorder="little")

    return (
        sq_feats, rule_feats, square_target, tactical_map,
        castling_target, ep_target, in_check, term_target, legal_packed
    )


def build_history_tensor(halfmove_clock: int, rep_count: int, device: torch.device) -> torch.Tensor:
    """Optional Phase 2 (1, 3) history vector for Tier 3 ReasoningBrain."""
    return torch.tensor(
        [[min(halfmove_clock, 100) / 100.0, 1.0 if rep_count >= 1 else 0.0, 1.0 if rep_count >= 2 else 0.0]],
        dtype=torch.float32,
        device=device,
    )


def build_legal_mask_tensor(board, device: torch.device) -> torch.Tensor:
    is_black = not board.turn
    mask = torch.zeros((1, NUM_ACTIONS), dtype=torch.bool, device=device)
    for mv in board.legal_moves:
        mask[0, uci_to_action_id(mv.uci(), is_black_turn=is_black)] = True
    return mask


class ChessWorldModelParquetDataset(IterableDataset):
    """
    Streams v4.1 Final Multi-PV Parquet files or shard directories.
    Parquet Schema v4.1 Final:
      - fen:            string
      - eval_cp:        int32
      - is_mate:        bool
      - pv_moves:       string (space-separated UCI, length 1..6; short mates preserved!)
      - pv_len:         int8
      - offpv_moves:    string (space-separated UCI, length 1..6)
      - offpv_len:      int8
      - offpv_eval_cp:  int32
      - offpv_is_mate:  bool
      - has_offpv_eval: bool
      - cliff_delta_v:  float32
      - soft_q_moves:   string (space-separated UCI, up to 6 candidates: pvs[0..4] + mined blunder)
      - soft_q_winp:    string (space-separated float32 win probs in [0,1] matching soft_q_moves)
    """
    def __init__(
        self,
        parquet_path: str,
        batch_size: int = 64,
        rollout_k: int = 6,
        offpv_k: int = 6,
        max_soft_q: int = 6,
        shuffle_row_groups: bool = True,
        seed: int = 42,
        use_rust: bool = True,
        rank: int = 0,
        world_size: int = 1,
        skip_batches: int = 0,
        max_batches: int = 0,
        rows_per_call: int = 4096,
        shard_by_worker: bool = True,
    ):
        super().__init__()
        self.parquet_path = parquet_path
        self.batch_size = batch_size
        self.rollout_k = rollout_k
        self.offpv_k = offpv_k
        self.max_soft_q = max_soft_q
        self.shuffle_row_groups = shuffle_row_groups
        self.seed = seed
        self.use_rust = use_rust and HAS_RUST_LOADER
        self.rank = rank
        self.world_size = max(1, world_size)
        self.skip_batches = skip_batches
        self.max_batches = max_batches
        self.rows_per_call = max(batch_size, rows_per_call)
        self.shard_by_worker = shard_by_worker  # False: mỗi worker đọc TOÀN BỘ dữ liệu (tập nhỏ, xem MixedParquetDataset)
        self.epoch = 0

        if os.path.isdir(parquet_path):
            self.files = sorted(glob.glob(os.path.join(parquet_path, "*.parquet")))
        elif "*" in parquet_path:
            self.files = sorted(glob.glob(parquet_path))
        else:
            self.files = [parquet_path]

        if len(self.files) == 0:
            raise FileNotFoundError(f"No parquet files found matching: {parquet_path}")

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _rg_seed(self, fp: str, rg: int) -> int:
        """Seed tất định (giống nhau ở mọi worker/tiến trình) cho hoán vị của 1 row group trong 1 epoch."""
        key = f"{self.seed}|{self.epoch}|{os.path.basename(fp)}|{rg}".encode()
        return zlib.crc32(key) & 0x7FFFFFFF

    def _parse_moves(self, val) -> List[str]:
        if val is None:
            return []
        if isinstance(val, str):
            return [m for m in val.strip().split() if m]
        return list(val)

    def _process_sample_python(self, row: dict) -> Optional[Dict[str, np.ndarray]]:
        import chess

        fen = row["fen"]
        try:
            root_board = chess.Board(fen)
        except Exception:
            return None

        pv_uci = self._parse_moves(row.get("pv_moves", ""))
        if len(pv_uci) == 0:
            return None

        K = self.rollout_k
        K_off = self.offpv_k
        M_sq = self.max_soft_q

        sq_all = np.zeros((K + 1, 64, 19), dtype=np.float32)
        rule_all = np.zeros((K + 1, 16), dtype=np.float32)
        sq_tgt = np.zeros((K + 1, 64), dtype=np.uint8)
        tac_all = np.zeros((K + 1, 64, 4), dtype=np.float32)
        cas_all = np.zeros((K + 1, 4), dtype=np.float32)
        ep_all = np.full((K + 1,), 8, dtype=np.int64)  # 8 = không có EP (giống Rust)
        chk_all = np.zeros((K + 1,), dtype=np.float32)
        term_all = np.zeros((K + 1,), dtype=np.int64)
        leg_all = np.zeros((K + 1, 233), dtype=np.uint8)
        pv_acts = np.zeros((K,), dtype=np.int64)

        b = root_board.copy()
        valid_pv_len = 0
        for t in range(K + 1):
            res = encode_board_v4(b)
            sq_all[t], rule_all[t], sq_tgt[t], tac_all[t] = res[0], res[1], res[2], res[3]
            cas_all[t], ep_all[t], chk_all[t], term_all[t], leg_all[t] = res[4], res[5], res[6], res[7], res[8]
            if t < K and t < len(pv_uci):
                try:
                    mv = chess.Move.from_uci(pv_uci[t])
                except Exception:
                    break
                if mv not in b.legal_moves:
                    break
                pv_acts[t] = uci_to_action_id(pv_uci[t], is_black_turn=(not b.turn))
                b.push(mv)
                valid_pv_len += 1
            else:
                break

        if valid_pv_len == 0:
            return None

        # Multi-PV Soft-Q vectors at root
        soft_q_acts = np.zeros((M_sq,), dtype=np.int64)
        soft_q_winp = np.zeros((M_sq,), dtype=np.float32)
        soft_q_mask = np.zeros((M_sq,), dtype=np.bool_)

        sq_moves_raw = self._parse_moves(row.get("soft_q_moves", ""))
        sq_winp_raw = self._parse_moves(row.get("soft_q_winp", ""))
        root_is_black = not root_board.turn
        cnt_sq = 0
        for u_str, w_str in zip(sq_moves_raw, sq_winp_raw):
            if cnt_sq >= M_sq:
                break
            try:
                mv = chess.Move.from_uci(u_str)
                if mv in root_board.legal_moves:
                    soft_q_acts[cnt_sq] = uci_to_action_id(u_str, is_black_turn=root_is_black)
                    soft_q_winp[cnt_sq] = float(w_str)
                    soft_q_mask[cnt_sq] = True
                    cnt_sq += 1
            except Exception:
                continue

        if cnt_sq == 0:
            # Always fall back to exact PV1 one-hot target
            soft_q_acts[0] = pv_acts[0]
            soft_q_winp[0] = 0.5
            soft_q_mask[0] = True

        # Multi-PV / Mined-Blunder Off-PV Refutation sequence
        off_uci = self._parse_moves(row.get("offpv_moves", ""))
        has_eval = bool(row.get("has_offpv_eval", True))
        off_eval_cp = int(row.get("offpv_eval_cp", 0))
        off_is_mate = bool(row.get("offpv_is_mate", False))
        delta_v = float(row["delta_v"]) if row.get("delta_v") is not None else -1.0
        # cliff = p(PV1) - p(PV2): có cột thì dùng; không có thì chỉ biết chính xác khi biến phụ là PV2 (offpv_rank == 1)
        if row.get("cliff_delta_v") is not None:
            cliff_dv, cliff_known = float(row["cliff_delta_v"]), True
        elif row.get("offpv_rank") == 1 and delta_v >= 0.0:
            cliff_dv, cliff_known = delta_v, True
        else:
            cliff_dv, cliff_known = 0.0, False

        if len(off_uci) == 0:
            pv0_mv = chess.Move.from_uci(pv_uci[0])
            others = [m for m in root_board.legal_moves if m != pv0_mv]
            off_uci = [random.choice(others).uci()] if len(others) > 0 else [pv_uci[0]]
            has_eval = False

        off_acts = np.zeros((K_off,), dtype=np.int64)
        off_sq_tgt = np.zeros((K_off, 64), dtype=np.uint8)
        off_tac = np.zeros((K_off, 64, 4), dtype=np.float32)
        off_cas = np.zeros((K_off, 4), dtype=np.float32)
        off_ep = np.full((K_off,), 8, dtype=np.int64)
        off_chk = np.zeros((K_off,), dtype=np.float32)
        off_term = np.zeros((K_off,), dtype=np.int64)
        off_leg = np.zeros((K_off, 233), dtype=np.uint8)

        b_off = root_board.copy()
        valid_off_len = 0
        for m in range(min(K_off, len(off_uci))):
            try:
                mv = chess.Move.from_uci(off_uci[m])
            except Exception:
                break
            if mv not in b_off.legal_moves:
                break
            off_acts[m] = uci_to_action_id(off_uci[m], is_black_turn=(not b_off.turn))
            b_off.push(mv)
            res = encode_board_v4(b_off)
            off_sq_tgt[m], off_tac[m] = res[2], res[3]
            off_cas[m], off_ep[m], off_chk[m], off_term[m], off_leg[m] = res[4], res[5], res[6], res[7], res[8]
            valid_off_len += 1

        if valid_off_len == 0:
            has_eval = False

        return {
            "sq_feats_all": sq_all,
            "rule_feats_all": rule_all,
            "pv_actions": pv_acts,
            "pv_len": np.int64(valid_pv_len),
            "eval_cp": np.int32(row["pv_eval_cp"] if "pv_eval_cp" in row else row["eval_cp"]),
            "is_mate": np.bool_(row["pv_is_mate"] if "pv_is_mate" in row else row["is_mate"]),
            "square_targets": sq_tgt,
            "tactical_maps": tac_all,
            "castling_targets": cas_all,
            "ep_targets": ep_all,
            "check_targets": chk_all,
            "term_targets": term_all,
            "legal_masks_packed": leg_all,
            "soft_q_actions": soft_q_acts,
            "soft_q_win_probs": soft_q_winp,
            "soft_q_mask": soft_q_mask,
            "off_pv_actions": off_acts,
            "off_pv_len": np.int64(valid_off_len),
            "off_eval_cp": np.int32(off_eval_cp),
            "off_is_mate": np.bool_(off_is_mate),
            "has_offpv_eval": np.bool_(has_eval),
            "cliff_delta_v": np.float32(cliff_dv),
            "cliff_mask": np.bool_(has_eval and cliff_known),
            "delta_v": np.float32(delta_v),
            "off_square_targets": off_sq_tgt,
            "off_tactical_maps": off_tac,
            "off_castling_targets": off_cas,
            "off_ep_targets": off_ep,
            "off_check_targets": off_chk,
            "off_term_targets": off_term,
            "off_legal_masks_packed": off_leg,
        }

    def __iter__(self):
        import pyarrow.parquet as pq

        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        global_worker_id = self.rank * num_workers + worker_id
        total_workers = self.world_size * num_workers
        if not self.shard_by_worker:
            worker_id, num_workers, global_worker_id, total_workers = 0, 1, 0, 1
        # Thứ tự task PHẢI giống nhau ở mọi worker/rank (rồi mỗi worker lấy theo bước nhảy), nếu không các worker
        # sẽ lấy trùng/bỏ sót task. Vì vậy seed KHÔNG chứa worker id.
        rng = random.Random(self.seed + self.epoch * 10007)

        # Mỗi task = 1 lát (rows_per_call dòng) của 1 row group: giới hạn RAM ~0.25 GB/lần gọi thay vì ~2.7 GB/row group
        tasks = []
        for fp in self.files:
            md = pq.ParquetFile(fp).metadata
            for rg in range(md.num_row_groups):
                n = md.row_group(rg).num_rows
                for off in range(0, n, self.rows_per_call):
                    tasks.append((fp, rg, off, min(self.rows_per_call, n - off)))

        if self.shuffle_row_groups:
            rng.shuffle(tasks)

        my_tasks = tasks[global_worker_id::total_workers]
        batches_yielded = 0
        batches_skipped = 0

        # Resume: skip_batches là của cả rank; chia đều cho các worker và bỏ qua NGUYÊN task (không mã hóa lại)
        worker_skip = self.skip_batches // num_workers
        while my_tasks and worker_skip >= my_tasks[0][3] // self.batch_size > 0:
            worker_skip -= my_tasks[0][3] // self.batch_size
            my_tasks = my_tasks[1:]
        skip_left = worker_skip

        # Fast path: Compiled Rust PyO3 + Rayon loader (zero CPU bottleneck on 20M shards!)
        if self.use_rust and chess_wm_loader is not None:
            for fp, rg, off, _n in my_tasks:
                # Cùng seed cho mọi lát của 1 row group => cùng hoán vị => các lát không chồng nhau
                rg_seed = self._rg_seed(fp, rg)
                rust_batches = chess_wm_loader.load_row_group_v4(
                    fp,
                    rg,
                    self.batch_size,
                    self.rollout_k,
                    self.offpv_k,
                    self.max_soft_q,
                    self.shuffle_row_groups,
                    rg_seed,
                    off,
                    self.rows_per_call,
                )
                for rb in rust_batches:
                    if batches_skipped < skip_left:
                        batches_skipped += 1
                        continue
                    yield {k: torch.from_numpy(v) for k, v in rb.items()}
                    batches_yielded += 1
                    if self.max_batches > 0 and batches_yielded >= self.max_batches:
                        return
            return

        # Pure-Python fallback
        buf: List[Dict[str, np.ndarray]] = []
        for fp, rg, off, _n in my_tasks:
            pf = pq.ParquetFile(fp)
            rows = pf.read_row_group(rg).to_pylist()
            if self.shuffle_row_groups:
                random.Random(self._rg_seed(fp, rg)).shuffle(rows)
            rows = rows[off: off + self.rows_per_call]

            for row in rows:
                sample = self._process_sample_python(row)
                if sample is None:
                    continue
                buf.append(sample)
                if len(buf) == self.batch_size:
                    if batches_skipped < skip_left:
                        batches_skipped += 1
                        buf.clear()
                        continue
                    batch = {
                        k: torch.from_numpy(np.stack([s[k] for s in buf], axis=0))
                        for k in buf[0].keys()
                    }
                    buf.clear()
                    yield batch
                    batches_yielded += 1
                    if self.max_batches > 0 and batches_yielded >= self.max_batches:
                        return


class MixedParquetDataset(IterableDataset):
    """G2: mỗi batch = (batch_size - hot_per_batch) mẫu golden + hot_per_batch mẫu dữ liệu nóng (kích thước cố định,
    nên torch.compile không phải biên dịch lại).

    Golden được chia cho các worker như thường. Tập nóng nhỏ hơn hàng trăm lần (có thể ít row group hơn số worker), nên
    mỗi worker duyệt toàn bộ tập nóng theo thứ tự xáo trộn riêng và lặp lại vô hạn; tính trên cả lượt train mọi mẫu nóng
    được thấy số lần gần bằng nhau. Dừng khi golden hết epoch."""

    def __init__(self, golden: ChessWorldModelParquetDataset, hot: ChessWorldModelParquetDataset, hot_seed: int = 0):
        super().__init__()
        assert not hot.shard_by_worker, "tập nóng phải dùng shard_by_worker=False"
        self.golden = golden
        self.hot = hot
        self.hot_seed = hot_seed

    @property
    def skip_batches(self) -> int:
        return self.golden.skip_batches

    @skip_batches.setter
    def skip_batches(self, n: int):
        self.golden.skip_batches = n

    def set_epoch(self, epoch: int):
        self.golden.set_epoch(epoch)

    def _hot_forever(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        pass_idx = 0
        while True:
            # (seed, rank, worker, lượt) khác nhau => thứ tự khác nhau
            self.hot.set_epoch(self.hot_seed * 1_000_003 + self.golden.rank * 10_007 + wid * 101 + pass_idx * 7_919)
            n = 0
            for b in self.hot:
                n += 1
                yield b
            if n == 0:
                raise RuntimeError(f"Tập nóng không đủ 1 batch ({self.hot.batch_size} mẫu): {self.hot.parquet_path}")
            pass_idx += 1

    def __iter__(self):
        hot = self._hot_forever()
        for g in self.golden:
            h = next(hot)
            yield {k: torch.cat([g[k], h[k].to(g[k].dtype)], 0) for k in g}
