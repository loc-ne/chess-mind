"""
[R, AL, AJ, AK] Stockfish MultiPV Golden Streamer & Evaluator Helper (.parquet / .npz).
Reads v4.1 Parquet schema (fen, eval_cp, is_mate, pv_moves, soft_q_moves, soft_q_winp)
or pre-packed .npz, and yields canonical STM batches ready for V5.
"""
from __future__ import annotations
import glob
import math
import os
from typing import Dict, Iterator, List, Optional, Tuple

import chess
import numpy as np
import pyarrow.parquet as pq
import torch

from .action_space import uci_to_action_id


def _parse_tokens(val) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    return s.split() if s else []


def _cp_to_wp(cp: float, is_mate: bool) -> float:
    if is_mate:
        return 0.995 if cp >= 0 else 0.005
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def encode_fen_canonical(fen: str) -> Optional[Tuple[np.ndarray, int, np.ndarray, int, int, bool]]:
    try:
        b = chess.Board(fen)
    except Exception:
        return None
    stm = b.turn
    is_black = stm == chess.BLACK
    arr = np.zeros(64, dtype=np.uint8)
    for sq, p in b.piece_map().items():
        c_sq = (sq ^ 56) if is_black else sq
        arr[c_sq] = p.piece_type + (0 if p.color == stm else 6)
    c_vec = np.array([
        int(b.has_kingside_castling_rights(stm)),
        int(b.has_queenside_castling_rights(stm)),
        int(b.has_kingside_castling_rights(not stm)),
        int(b.has_queenside_castling_rights(not stm)),
    ], dtype=np.uint8)
    chk = int(b.is_check())
    flags = int(c_vec[0] | (c_vec[1] << 1) | (c_vec[2] << 2) | (c_vec[3] << 3) | (chk << 4))
    ep = chess.square_file(b.ep_square) if b.has_legal_en_passant() else 8
    return arr, flags, c_vec, ep, chk, is_black


class GoldenMultiPVStream:
    """Infinite shuffled stream (and finite evaluation iterator) over Stockfish MultiPV .parquet / .npz."""

    def __init__(
        self,
        pattern: str,
        batch_size: int = 80,
        seed: int = 123,
        max_soft_q: int = 6,
        shuffle: bool = True,
    ):
        self.pattern = pattern
        self.batch_size = batch_size
        self.max_soft_q = max_soft_q
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

        files = sorted(glob.glob(pattern))
        if not files and os.path.exists(pattern):
            files = [pattern]
        if not files:
            raise FileNotFoundError(f"No golden files matched pattern: {pattern}")
        self.files = files
        self._iter: Optional[Iterator[Dict[str, torch.Tensor]]] = None

    def _encode_row(self, row: dict) -> Optional[dict]:
        enc = encode_fen_canonical(row["fen"])
        if enc is None:
            return None
        arr, flags, c_vec, ep, chk, is_black = enc
        pv_toks = _parse_tokens(row.get("pv_moves"))
        if not pv_toks:
            return None
        try:
            pv1 = uci_to_action_id(pv_toks[0], is_black_turn=is_black)
        except Exception:
            return None

        # tập nóng v4.1 (g2/round1/parquet_val) lưu là pv_eval_cp / pv_is_mate
        cp = row.get("pv_eval_cp", row.get("eval_cp"))
        mate = row.get("pv_is_mate", row.get("is_mate"))
        if cp is None:
            return None
        cp, is_mate = float(cp), bool(mate)

        M = self.max_soft_q
        sq_acts = np.zeros(M, dtype=np.int64)
        sq_winp = np.zeros(M, dtype=np.float32)
        sq_mask = np.zeros(M, dtype=np.bool_)

        m_raw = _parse_tokens(row.get("soft_q_moves"))
        w_raw = _parse_tokens(row.get("soft_q_winp"))
        cnt = 0
        for u_s, w_s in zip(m_raw, w_raw):
            if cnt >= M:
                break
            try:
                w_f = float(w_s)
                if not math.isfinite(w_f):
                    continue
                aid = uci_to_action_id(u_s, is_black_turn=is_black)
                sq_acts[cnt] = aid
                sq_winp[cnt] = min(max(w_f, 0.0), 1.0)
                sq_mask[cnt] = True
                cnt += 1
            except Exception:
                continue
        if cnt == 0:
            sq_acts[0] = pv1
            sq_winp[0] = _cp_to_wp(cp, is_mate)
            sq_mask[0] = True

        return {
            "board": arr,
            "flags": flags,
            "castling": c_vec,
            "ep": ep,
            "check": chk,
            "eval_cp": cp,
            "is_mate": is_mate,
            "pv1": pv1,
            "soft_q_actions": sq_acts,
            "soft_q_win_probs": sq_winp,
            "soft_q_mask": sq_mask,
        }

    def _collate(self, items: List[dict]) -> Dict[str, torch.Tensor]:
        return {
            "board": torch.from_numpy(np.stack([x["board"] for x in items]).astype(np.uint8)),
            "flags": torch.tensor([x["flags"] for x in items], dtype=torch.uint8),
            "castling": torch.from_numpy(np.stack([x["castling"] for x in items]).astype(np.uint8)),
            "ep": torch.tensor([x["ep"] for x in items], dtype=torch.uint8),
            "check": torch.tensor([x["check"] for x in items], dtype=torch.uint8),
            "eval_cp": torch.tensor([x["eval_cp"] for x in items], dtype=torch.float32),
            "is_mate": torch.tensor([x["is_mate"] for x in items], dtype=torch.bool),
            "pv1": torch.tensor([x["pv1"] for x in items], dtype=torch.long),
            "soft_q_actions": torch.from_numpy(np.stack([x["soft_q_actions"] for x in items]).astype(np.int64)),
            "soft_q_win_probs": torch.from_numpy(np.stack([x["soft_q_win_probs"] for x in items]).astype(np.float32)),
            "soft_q_mask": torch.from_numpy(np.stack([x["soft_q_mask"] for x in items]).astype(np.bool_)),
        }

    def iter_batches(self, max_positions: Optional[int] = None) -> Iterator[Dict[str, torch.Tensor]]:
        files = list(self.files)
        if self.shuffle:
            self.rng.shuffle(files)

        buf: List[dict] = []
        emitted = 0
        for fp in files:
            if fp.endswith(".npz"):
                d = dict(np.load(fp))
                n = len(d["board"])
                order = self.rng.permutation(n) if self.shuffle else np.arange(n)
                for idx in order:
                    if max_positions is not None and emitted >= max_positions:
                        break
                    b_arr = d["board"][idx]
                    fl = int(d["flags"][idx])
                    item = {
                        "board": b_arr,
                        "flags": fl,
                        "castling": np.array([(fl >> k) & 1 for k in range(4)], dtype=np.uint8),
                        "ep": int(d["ep"][idx]),
                        "check": int((fl >> 4) & 1),
                        "eval_cp": float(d["eval_cp"][idx]),
                        "is_mate": bool(d["is_mate"][idx]),
                        "pv1": int(d["pv1"][idx]),
                        "soft_q_actions": d["soft_q_actions"][idx],
                        "soft_q_win_probs": d["soft_q_win_probs"][idx],
                        "soft_q_mask": d["soft_q_mask"][idx],
                    }
                    buf.append(item)
                    emitted += 1
                    if len(buf) >= self.batch_size:
                        yield self._collate(buf[:self.batch_size])
                        buf = buf[self.batch_size:]
            else:
                pf = pq.ParquetFile(fp)
                cols = [c for c in ("fen", "eval_cp", "is_mate", "pv_eval_cp", "pv_is_mate", "pv_moves", "soft_q_moves", "soft_q_winp") if c in pf.schema_arrow.names]
                rg_order = list(range(pf.num_row_groups))
                if self.shuffle:
                    self.rng.shuffle(rg_order)
                for rg in rg_order:
                    tbl = pf.read_row_group(rg, columns=cols)
                    py_rows = tbl.to_pylist()
                    if self.shuffle and len(py_rows) > 1:
                        order = self.rng.permutation(len(py_rows))
                        py_rows = [py_rows[i] for i in order]
                    for r in py_rows:
                        if max_positions is not None and emitted >= max_positions:
                            break
                        enc = self._encode_row(r)
                        if enc is None:
                            continue
                        buf.append(enc)
                        emitted += 1
                        if len(buf) >= self.batch_size:
                            yield self._collate(buf[:self.batch_size])
                            buf = buf[self.batch_size:]
                    if max_positions is not None and emitted >= max_positions:
                        break
            if max_positions is not None and emitted >= max_positions:
                break
        if buf and (max_positions is None or len(buf) > 0):
            yield self._collate(buf)

    def next_batch(self, device: torch.device) -> Dict[str, torch.Tensor]:
        if self._iter is None:
            self._iter = self.iter_batches()
        try:
            b = next(self._iter)
        except StopIteration:
            self._iter = self.iter_batches()
            b = next(self._iter)
        return {k: v.to(device, non_blocking=True) for k, v in b.items()}
