from __future__ import annotations
import random
from typing import Dict, Iterator, List, Optional
import numpy as np
import torch
from torch.utils.data import IterableDataset

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

from chess_wm.dataset import process_batch, HAS_RUST_LOADER
from chess_wm.action_space import unpack_legal_mask


class Phase2RootParquetDataset(IterableDataset):
    """
    High-throughput Phase 2 root streamer:
      - Reuses your compiled Rust PyO3 extension (`chess_wm_loader`) at 150k-300k pos/s.
      - Yields BOTH GPU-ready root tensors (`sq_feats`, `rule_feats`, `legal_mask`, `pv0`, `eval_cp`, `is_mate`)
        AND the exact raw `fens` list so `AsyncStockfishOracle` can ground top-8% high-variance
        and Illusion Trap positions on CPU without any reconstruction overhead.
    """
    def __init__(
        self,
        parquet_path: str,
        batch_size: int = 128,
        shuffle_row_groups: bool = True,
        seed: int = 42,
        use_rust: bool = True,
        max_batches: Optional[int] = None,
    ):
        super().__init__()
        assert pq is not None, "pyarrow is required to read Parquet files."
        self.parquet_path = parquet_path
        self.batch_size = batch_size
        self.shuffle_row_groups = shuffle_row_groups
        self.seed = seed
        self.use_rust = use_rust and HAS_RUST_LOADER
        self.max_batches = max_batches
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[Dict[str, object]]:
        worker_info = torch.utils.data.get_worker_info()
        pf = pq.ParquetFile(self.parquet_path)
        rg_indices = list(range(pf.num_row_groups))

        rng = random.Random(self.seed + self.epoch * 1009)
        if self.shuffle_row_groups:
            rng.shuffle(rg_indices)

        if worker_info is not None:
            rg_indices = rg_indices[worker_info.id :: worker_info.num_workers]
            worker_seed = self.seed + self.epoch * 1009 + worker_info.id * 9973
        else:
            worker_seed = self.seed + self.epoch * 1009

        cols = ["fen", "moves_uci", "eval_cp", "is_mate"]
        batch_counter = 0

        for rg_idx in rg_indices:
            table = pf.read_row_group(rg_idx, columns=cols)
            fens_col = table.column("fen").to_pylist()
            moves_col = table.column("moves_uci").to_pylist()
            cp_col = table.column("eval_cp").to_numpy(zero_copy_only=False).astype(np.float32)
            mate_col = table.column("is_mate").to_numpy(zero_copy_only=False).astype(np.uint8)

            n = len(fens_col)
            for start in range(0, n - self.batch_size + 1, self.batch_size):
                end = start + self.batch_size
                batch_fens = fens_col[start:end]
                np_batch = process_batch(
                    batch_fens,
                    moves_col[start:end],
                    cp_col[start:end],
                    mate_col[start:end],
                    rollout_k=1,
                    seed=worker_seed + batch_counter,
                    use_rust=self.use_rust,
                )
                legal_root = unpack_legal_mask(np_batch["legal_masks_packed"][:, 0]).astype(np.bool_)
                yield {
                    "fens": batch_fens,
                    "sq_feats": torch.from_numpy(np_batch["sq_feats_all"][:, 0]),
                    "rule_feats": torch.from_numpy(np_batch["rule_feats_all"][:, 0]),
                    "legal_mask": torch.from_numpy(legal_root),
                    "pv0_action": torch.from_numpy(np_batch["pv_actions"][:, 0]),
                    "eval_cp": torch.from_numpy(np_batch["eval_cp"]),
                    "is_mate": torch.from_numpy(np_batch["is_mate"]),
                }
                batch_counter += 1
                if self.max_batches is not None and batch_counter >= self.max_batches:
                    return
