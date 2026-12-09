from __future__ import annotations
import multiprocessing as mp
import queue
from dataclasses import dataclass
from typing import List

try:
    import chess
    import chess.engine
except ImportError:
    chess = None

from .utils import cp_to_win_prob


@dataclass
class OracleResult:
    slot_id: int
    win_prob_sf: float
    eval_cp: float
    is_mate: bool
    pv_uci: List[str]


def _stockfish_worker(stockfish_path: str, depth: int, task_q: mp.Queue, result_q: mp.Queue):
    if chess is None:
        return
    try:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": 1, "Hash": 64})
    except Exception:
        return

    try:
        while True:
            item = task_q.get()
            if item is None:
                break
            slot_id, fen = item
            try:
                board = chess.Board(fen)
                info = engine.analyse(board, chess.engine.Limit(depth=depth))
                score = info["score"].relative
                is_mate = score.is_mate()
                if is_mate:
                    mate_val = score.mate()
                    cp = 10000.0 if (mate_val is not None and mate_val > 0) else -10000.0
                else:
                    cp = float(score.score(mate_score=10000) or 0.0)
                w_sf = cp_to_win_prob(cp, is_mate=is_mate)
                pv_uci = [m.uci() for m in info.get("pv", [])[:6]]
                result_q.put(OracleResult(slot_id, w_sf, cp, is_mate, pv_uci))
            except Exception:
                continue
    finally:
        try:
            engine.quit()
        except Exception:
            pass


class AsyncStockfishOracle:
    def __init__(self, stockfish_path: str, num_workers: int = 4, depth: int = 14, max_queue: int = 4096):
        self.stockfish_path = stockfish_path
        self.num_workers = num_workers
        self.depth = depth
        self.ctx = mp.get_context("spawn")
        self.task_q = self.ctx.Queue(maxsize=max_queue)
        self.result_q = self.ctx.Queue(maxsize=max_queue)
        self.workers: List[mp.Process] = []
        self._started = False

    def start(self) -> None:
        if self._started or self.num_workers <= 0 or chess is None:
            return
        for _ in range(self.num_workers):
            p = self.ctx.Process(
                target=_stockfish_worker,
                args=(self.stockfish_path, self.depth, self.task_q, self.result_q),
                daemon=True,
            )
            p.start()
            self.workers.append(p)
        self._started = True

    def submit_nonblocking(self, slot_id: int, fen: str) -> bool:
        if not self._started:
            return False
        try:
            self.task_q.put_nowait((slot_id, fen))
            return True
        except queue.Full:
            return False

    def drain_results(self, max_items: int = 512) -> List[OracleResult]:
        out: List[OracleResult] = []
        if not self._started:
            return out
        for _ in range(max_items):
            try:
                out.append(self.result_q.get_nowait())
            except queue.Empty:
                break
        return out

    def close(self) -> None:
        if not self._started:
            return
        for _ in self.workers:
            try:
                self.task_q.put_nowait(None)
            except Exception:
                pass
        for p in self.workers:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        self.workers.clear()
        self._started = False
