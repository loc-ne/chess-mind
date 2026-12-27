"""Shard discovery and shuffled batch streams over packed Leela records (see `t80.py` for the record layout)."""

from __future__ import annotations

import glob
import queue
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ShardSet:
    files: list[tuple[str, int]]  # (path, rows used)
    rows: int
    width: int  # bytes per record

    @property
    def bytes(self) -> int:
        return self.rows * self.width


def discover_shards(dirs: Sequence[str], limit: int) -> ShardSet:
    """Collect train_*.npy across directories, in order, up to `limit` positions."""
    files = [f for d in dirs for f in sorted(glob.glob(f"{d}/train_*.npy"))]
    if not files:
        raise SystemExit(f"no train_*.npy shards found in {list(dirs)}")
    take, rows, width = [], 0, None
    for f in files:
        if rows >= limit:
            break
        arr = np.load(f, mmap_mode="r")
        if width not in (None, arr.dtype.itemsize):
            raise SystemExit(f"mixed record sizes: {width} and {arr.dtype.itemsize} bytes in {f}")
        width, n = arr.dtype.itemsize, min(len(arr), limit - rows)
        take.append((f, n))
        rows += n
    return ShardSet(take, rows, int(width or 0))


def load_rows(path: str, n: int | None = None) -> np.ndarray:
    x = np.load(path, mmap_mode="r")[:n]
    return np.array(x.view(np.uint8).reshape(len(x), -1))


def _in_ram(shards: ShardSet, bs: int, start: int, seed: int) -> Iterator[np.ndarray]:
    """Global shuffle; the order is a function of (seed, epoch), so any batch index can be resumed exactly."""
    rows, at = np.empty((shards.rows, shards.width), np.uint8), 0
    for f, n in shards.files:
        rows[at : at + n] = load_rows(f, n)
        at += n
    per_epoch, k, epoch, perm = max(1, len(rows) // bs), start, -1, None
    while True:
        e, i = divmod(k, per_epoch)
        if e != epoch:
            perm, epoch = np.random.default_rng([seed, e]).permutation(len(rows)), e
        yield rows[perm[i * bs : (i + 1) * bs]]
        k += 1


def _streaming(shards: ShardSet, bs: int, start: int, seed: int) -> Iterator[np.ndarray]:
    """For sets larger than memory: shuffle the shard order, then the rows inside each shard."""
    per_epoch = max(1, shards.rows // bs)
    epoch, skip = divmod(start, per_epoch)
    while True:
        rng, carry, emitted = np.random.default_rng([seed, epoch]), None, 0
        for s in rng.permutation(len(shards.files)):
            f, n = shards.files[s]
            rows = load_rows(f, n)[rng.permutation(n)]
            if carry is not None and len(carry):
                rows = np.concatenate([carry, rows], axis=0)
            full = len(rows) // bs * bs
            carry = rows[full:]
            for off in range(0, full, bs):
                emitted += 1
                if emitted > skip:
                    yield rows[off : off + bs]
        if emitted == 0:
            raise SystemExit(f"fewer than one batch of {bs} positions in the training set")
        skip, epoch = 0, epoch + 1


def batch_stream(
    shards: ShardSet, batch_size: int, start: int, seed: int, stop: threading.Event, in_ram_gb: float
) -> Iterator[torch.Tensor]:
    """Yields uint8 tensors (batch_size, width) from a background reader thread."""
    source = _in_ram if shards.bytes <= in_ram_gb * 1024**3 else _streaming
    q: queue.Queue = queue.Queue(8)

    def put(item) -> None:
        while not stop.is_set():
            try:
                return q.put(item, timeout=0.5)
            except queue.Full:
                pass

    def work() -> None:
        try:
            for rows in source(shards, batch_size, start, seed):
                if stop.is_set():
                    return
                put(torch.from_numpy(np.ascontiguousarray(rows)))
        except BaseException as e:  # surfaced in the consumer
            put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if isinstance(item, BaseException):
            raise item
        yield item
