"""The network as a player: raw policy, or a compact batched PUCT search on top of it.

All values are expected scores in [0, 1] for the side to move at the node they belong to.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field

import chess
import numpy as np
import torch

from .checkpoint import load_model
from .encode import action_ids, collate, encode_board


class Node:
    __slots__ = ("children", "moves", "prior", "q_init", "value", "visits", "total")

    def __init__(self, moves, prior, q_init, value):
        self.moves, self.prior, self.q_init, self.value = moves, prior, q_init, value
        self.visits, self.total = np.zeros(len(moves)), np.zeros(len(moves))
        self.children: list[Node | None] = [None] * len(moves)


@dataclass
class Result:
    move: chess.Move
    score: float  # expected score in [0, 1]
    pv: list[chess.Move] = field(default_factory=list)
    nodes: int = 0
    seconds: float = 0.0


class Player:
    def __init__(self, model, device=None, batch_size: int = 32, c_puct: float = 1.75):
        self.model, self.batch_size, self.c_puct = model, batch_size, c_puct
        self.device = torch.device(device or next(model.parameters()).device)

    @classmethod
    def from_checkpoint(cls, path: str, device=None, **kw) -> Player:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(load_model(path, device), device, **kw)

    @torch.inference_mode()
    def evaluate(self, boards: list[chess.Board]) -> list[Node]:
        """One forward pass. Every board needs at least one legal move."""
        cast = torch.autocast("cuda", torch.bfloat16) if self.device.type == "cuda" else contextlib.nullcontext()
        with cast:
            out = self.model(**collate([encode_board(b) for b in boards], self.device))
        policy = out["policy_logits"].float().cpu().numpy()
        wdl = out["wdl_logits"].float().softmax(-1).cpu().numpy()
        nodes = []
        for i, b in enumerate(boards):
            moves = list(b.legal_moves)
            logits = policy[i, action_ids(b, moves)]
            prior = np.exp(logits - logits.max())
            value = float(wdl[i, 0] + 0.5 * wdl[i, 1])
            nodes.append(Node(moves, prior / prior.sum(), max(0.0, value - 0.1), value))
        return nodes

    def best_move(self, board: chess.Board) -> Result:
        """A single look: the move the network likes most, no search."""
        start = time.perf_counter()
        n = self.evaluate([board])[0]
        move = n.moves[int(n.prior.argmax())]
        return Result(move, n.value, [move], 1, time.perf_counter() - start)

    def search(self, board: chess.Board, nodes: int = 400, seconds: float | None = None) -> Result:
        """PUCT. Leaves are gathered in batches; pending visits count as losses so that the batch spreads out."""
        start = time.perf_counter()
        root, done = self.evaluate([board])[0], 1
        while done < nodes and (seconds is None or time.perf_counter() - start < seconds):
            leaves, paths, waiting = [], [], set()
            for _ in range(min(self.batch_size, nodes - done)):
                b, node, path = board.copy(), root, []
                while True:
                    i = self._select(node)
                    path.append((node, i))
                    node.visits[i] += 1
                    b.push(node.moves[i])
                    result = _terminal(b)
                    if result is not None or node.children[i] is None:
                        break
                    node = node.children[i]
                key = (id(path[-1][0]), path[-1][1])
                if result is not None:
                    self._backup(path, result)
                    done += 1
                elif key in waiting:  # the batch already holds this leaf: undo and evaluate what we have
                    for n, j in path:
                        n.visits[j] -= 1
                    break
                else:
                    waiting.add(key)
                    leaves.append(b)
                    paths.append(path)
            for path, leaf in zip(paths, self.evaluate(leaves) if leaves else []):
                parent, i = path[-1]
                parent.children[i] = leaf
                self._backup(path, leaf.value)
            done += len(leaves)
        best = self._best(root)
        score = root.total[best] / root.visits[best] if root.visits[best] else root.value
        return Result(root.moves[best], float(score), self._pv(root), done, time.perf_counter() - start)

    def _select(self, n: Node) -> int:
        q = np.where(n.visits > 0, n.total / np.maximum(n.visits, 1), n.q_init)
        return int((q + self.c_puct * n.prior * math.sqrt(n.visits.sum() + 1) / (1 + n.visits)).argmax())

    @staticmethod
    def _backup(path, value: float) -> None:
        for node, i in reversed(path):
            value = 1.0 - value
            node.total[i] += value

    @staticmethod
    def _best(n: Node) -> int:
        return int(np.lexsort((n.prior, n.visits))[-1])

    def _pv(self, node: Node | None) -> list[chess.Move]:
        pv = []
        while node is not None:
            i = self._best(node)
            pv.append(node.moves[i])
            node = node.children[i]
        return pv


def _terminal(b: chess.Board) -> float | None:
    if b.is_checkmate():
        return 0.0
    if b.is_stalemate() or b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(2):
        return 0.5
    return None
