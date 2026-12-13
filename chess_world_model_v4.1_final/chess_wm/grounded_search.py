"""
G1 — Grounded MCTS-PUCT (spec phase_2_og_dwm_v6_0.md §3.1, §3.4 "đối chứng", §3.4c).

Cây search đi trên BÀN CỜ THẬT (python-chess, O0): mỗi lá được mã hóa lại bằng Encoder từ bàn cờ thật
("tái neo"), nên không tích lũy sai số Dynamics; chiếu hết / pat / lặp / 50 nước / thiếu quân được chấm chính xác;
lá ≤ 5 quân dùng tablebase Syzygy (O1) nếu có.

Hiệu năng:
  * Virtual loss: mỗi cây gom tới `vl_batch` lá rồi mới gọi GPU; nhiều cây (nhiều ván) gộp chung một batch GPU.
  * Eval cache theo khóa transposition (vị trí + lượt + nhập thành + EP hợp lệ) + bucket luật 50 nước;
    không cache khi luật 50 nước >= 80 (tránh Graph History Interaction). Lá lặp lại đã là hòa (terminal) nên
    không bao giờ vào cache.
  * Mã hóa đầu vào nhanh bằng bitboard (`encode_inputs_fast`), cho kết quả y hệt `encode_board_v4` (đã test).

Quy ước giá trị: mọi value ∈ [0, 1] = xác suất thắng (hòa = 0.5). Thống kê cạnh (N, W) của một nút lưu theo góc nhìn
của BÊN ĐI NƯỚC tại nút đó, nên PUCT luôn chọn argmax(Q + U).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch

from .action_space import MOVE_TO_ACTION_ID, NUM_ACTIONS
from .features import build_features

try:
    from chess_wm_loader import PuctPool  # search bằng Rust (G3); thiếu thì dùng bản Python bên dưới
except ImportError:
    PuctPool = None

# --------------------------------------------------------------------------------------------------
# Mã hóa đầu vào nhanh (khớp 1-1 với dataset.encode_board_v4 cho sq_feats (64,19) và rule_feats (16,))
# --------------------------------------------------------------------------------------------------
_SHIFTS = np.arange(64, dtype=np.uint64)
_PIECE_VAL = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.25, chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0}
_PROMO_CODE = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}


_PT_VALS = (1.0, 3.0, 3.25, 5.0, 9.0, 0.0)  # P N B R Q K


def encode_inputs_fast(board: chess.Board) -> Tuple[np.ndarray, np.ndarray]:
    """sq_feats (64,19), rule_feats (16,) theo góc nhìn bên đi (Đen: lật dọc bàn cờ)."""
    turn = board.turn
    opp = not turn
    flip = turn == chess.BLACK
    pieces = board.pieces_mask
    bbs = [pieces(pt, turn) for pt in range(1, 7)] + [pieces(pt, opp) for pt in range(1, 7)]
    bbs.append(~board.occupied & chess.BB_ALL)
    if flip:
        bbs = [chess.flip_vertical(x) for x in bbs]
    sq = np.zeros((64, 19), dtype=np.float32)
    sq[:, :13] = ((np.array(bbs, dtype=np.uint64)[:, None] >> _SHIFTS) & np.uint64(1)).T
    own_mat = opp_mat = non_pawn = 0.0
    for i in range(6):
        n_own, n_opp = chess.popcount(bbs[i]), chess.popcount(bbs[6 + i])
        own_mat += _PT_VALS[i] * n_own
        opp_mat += _PT_VALS[i] * n_opp
        if 1 <= i <= 4:
            non_pawn += _PT_VALS[i] * (n_own + n_opp)

    cast = (
        float(board.has_kingside_castling_rights(turn)),
        float(board.has_queenside_castling_rights(turn)),
        float(board.has_kingside_castling_rights(opp)),
        float(board.has_queenside_castling_rights(opp)),
    )
    sq[:, 13], sq[:, 14], sq[:, 15], sq[:, 16] = cast

    ep_target = 8
    if board.ep_square is not None and board.has_legal_en_passant():
        ep_c = board.ep_square ^ 56 if flip else board.ep_square
        sq[ep_c, 17] = 1.0
        ep_target = chess.square_file(board.ep_square)
    in_check = float(board.is_check())
    sq[:, 18] = in_check

    rule = np.zeros((16,), dtype=np.float32)
    rule[0:4] = cast
    rule[4 + ep_target] = 1.0
    rule[13] = in_check
    rule[14] = min(max((own_mat - opp_mat) / 39.0, -1.0), 1.0)
    rule[15] = min(max(non_pawn / 62.0, 0.0), 1.0)
    return sq, rule


def move_to_aid(move: chess.Move, is_black: bool) -> int:
    u, v = move.from_square, move.to_square
    if is_black:
        u ^= 56
        v ^= 56
    return MOVE_TO_ACTION_ID[(u, v, _PROMO_CODE[move.promotion])]


# --------------------------------------------------------------------------------------------------
# Phân loại lá yên tĩnh (cho đo MAE value lá yên tĩnh vs không yên tĩnh, spec §3.4b)
# --------------------------------------------------------------------------------------------------
def is_quiet(board: chess.Board, legal: Sequence[chess.Move]) -> bool:
    """Không yên tĩnh = đang bị chiếu, hoặc có nước ăn quân 'có lợi' xấp xỉ SEE > 0:
    quân bị ăn đắt hơn quân ăn, hoặc quân bị ăn không được bảo vệ."""
    if board.is_check():
        return False
    for m in legal:
        if not board.is_capture(m):
            continue
        attacker = board.piece_type_at(m.from_square)
        victim = chess.PAWN if board.is_en_passant(m) else board.piece_type_at(m.to_square)
        if victim is None or attacker is None:
            continue
        if _PIECE_VAL[victim] > _PIECE_VAL[attacker] or not board.is_attacked_by(not board.turn, m.to_square):
            return False
    return True


# --------------------------------------------------------------------------------------------------
# Cây
# --------------------------------------------------------------------------------------------------
class Node:
    __slots__ = ("moves", "P", "N", "W", "children", "v", "terminal", "pending")

    def __init__(self):
        self.moves: Optional[List[chess.Move]] = None
        self.P: Optional[np.ndarray] = None
        self.N: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.children: Optional[List[Optional["Node"]]] = None
        self.v: float = 0.5          # value của nút, góc nhìn bên đi tại nút
        self.terminal: bool = False  # chiếu hết/hòa/tablebase: v là chính xác, không mở rộng
        self.pending: bool = False   # đang chờ GPU trong batch hiện tại

    @property
    def expanded(self) -> bool:
        return self.moves is not None

    def set_children(self, moves: List[chess.Move], priors: np.ndarray):
        self.moves = moves
        self.P = priors.astype(np.float64)
        self.N = np.zeros(len(moves), dtype=np.float64)
        self.W = np.zeros(len(moves), dtype=np.float64)
        self.children = [None] * len(moves)


@dataclass
class SearchStats:
    nodes: int = 0            # số lần chấm lá (GPU + terminal + cache + tablebase)
    gpu_evals: int = 0
    cache_hits: int = 0
    tb_hits: int = 0
    terminal_hits: int = 0
    collisions: int = 0
    depth_sum: int = 0
    max_depth: int = 0
    seconds: float = 0.0

    def merge(self, o: "SearchStats"):
        for k in ("nodes", "gpu_evals", "cache_hits", "tb_hits", "terminal_hits", "collisions", "depth_sum"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.max_depth = max(self.max_depth, o.max_depth)
        self.seconds += o.seconds


@dataclass
class SearchResult:
    move: chess.Move
    root_q: float                 # xác suất thắng của bên đi tại gốc sau search
    root_v_raw: float             # value thô của model tại gốc (không search)
    visits: Dict[str, int]
    pv: List[str]
    stats: SearchStats = field(default_factory=SearchStats)
    source: str = "search"        # search | tablebase | only_move
    raw_move: Optional[chess.Move] = None  # nước trực giác: argmax prior ở gốc (chỉ có khi source == "search")


class _Tree:
    """Một cây search cho một thế cờ gốc (giữ nguyên lịch sử ván để chấm lặp nước chính xác)."""

    def __init__(self, board: chess.Board, budget_nodes: Optional[int]):
        self.board = board
        self.root = Node()
        self.budget = budget_nodes
        self.stats = SearchStats()
        self.done = False
        self.root_v_raw = 0.5


def half_copy(model):
    """Bản sao fp16 trọn vẹn của model để suy luận: khỏi ép kiểu ở từng lớp như autocast (RTX 2050: 887 -> 1335 bàn cờ/s). Dùng chung giữa các bộ search."""
    h = model.__dict__.get("_half_copy")
    if h is None:
        import copy
        from .layers import RMSNorm
        h = copy.deepcopy(model).half().eval().requires_grad_(False)
        for x in h.modules():
            if isinstance(x, RMSNorm):
                x.native = True
        model.__dict__["_half_copy"] = h
    return h


class GroundedPUCT:
    def __init__(
        self,
        model,
        device: torch.device,
        c_puct: float = 1.75,
        fpu_reduction: float = 0.15,
        vl_batch: int = 32,
        policy_temp: float = 1.0,
        syzygy_path: Optional[str] = None,
        cache_size: int = 400_000,
        amp: bool = True,
        use_history: bool = True,
        leaf_logger=None,
        rounds: int = 1,
        wdl_mix: float = 0.0,
        backend: str = "auto",
        compile_model: str = "",
        rethink: str = "",
    ):
        """rounds: số vòng Brain ở mọi nút. wdl_mix: value = (1 - mix) * HL-Gauss + mix * (W + D/2) của head WDL.
        backend: auto (Rust nếu có) | rust | python. compile_model: mode của torch.compile cho phần
        chạy GPU ("default" | "reduce-overhead"; "" = không), batch làm tròn lên lũy thừa 2. Gọi warmup() trước khi bấm giờ.
        rethink: checkpoint G4 chặng 4.1 (chess_wm/rethink.py), chỉ chạy với search Rust."""
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.vl_batch = max(1, vl_batch)
        self.policy_temp = policy_temp
        self.amp = amp and device.type == "cuda"
        self.amp_dtype = torch.bfloat16
        self.fast = None  # bản sao fp16, do pick_precision() bật
        self.use_history = use_history
        self.cache: Dict[tuple, Tuple[float, np.ndarray]] = {}
        self.cache_size = cache_size
        self.rounds = rounds
        self.wdl_mix = wdl_mix
        if wdl_mix > 0 and not getattr(model.cfg, "use_wdl", False):
            raise ValueError("wdl_mix > 0 nhưng model không có head WDL")
        if backend == "rust" and PuctPool is None:
            raise RuntimeError("Thiếu PuctPool: build lại rust/chess_wm_loader (>= 4.3.0)")
        self.pool = None
        if backend != "python" and PuctPool is not None and leaf_logger is None:
            self.pool = PuctPool(c_puct, fpu_reduction, self.vl_batch, cache_size, syzygy_path or None)
        self.rethinker, self.rethink_play, self.rethink_sec = None, None, 0.0  # sec: thời gian một lần nghĩ lại, đo lúc chạy
        if rethink:
            from .rethink import load_rethinker
            if self.pool is None or not hasattr(self.pool, "read"):
                raise RuntimeError("rethink cần search Rust: build lại rust/chess_wm_loader (>= 4.4.0)")
            self.rethinker, self.rethink_play = load_rethinker(rethink, device)
        self.max_gpu_batch = 2048
        self.fixed_batch = bool(compile_model)
        self._net = self._forward
        if compile_model:
            kw = {"backend": "aot_eager"} if compile_model == "aot_eager" else {"mode": compile_model}  # aot_eager: để test
            self._net = torch.compile(self._forward, dynamic=False, **kw)
        self.leaf_logger = leaf_logger  # có .sample() -> bool và __call__((fen, quiet, moves), value) — đo MAE lá
        self.tb = None
        if syzygy_path:
            import chess.syzygy
            self.tb = chess.syzygy.open_tablebase(syzygy_path)
            self.tb_max = 5
            try:
                self.tb_max = max(5, int(self.tb.largest_wdl()))  # chỉ có ở python-chess mới
            except Exception:
                pass

    def pick_precision(self) -> str:
        """Chọn kiểu số nhanh nhất mà đầu ra vẫn gần trùng fp32: bản sao fp16 trọn vẹn; không đạt thì autocast (bf16, GPU không có bf16
        thật như T4 thì fp16); không đạt nữa thì fp32. Trả câu thông báo."""
        if self.device.type != "cuda" or not self.amp:
            return ""
        import random
        from .dataset import encode_board_v4
        rng, enc = random.Random(0), []
        while len(enc) < 64:
            b = chess.Board()
            for _ in range(rng.randint(0, 80)):
                if b.is_game_over():
                    break
                b.push(rng.choice(list(b.legal_moves)))
            if not b.is_game_over():
                enc.append(encode_board_v4(b))
        sq, ru = (torch.stack([torch.as_tensor(e[i]) for e in enc]).to(self.device) for i in (0, 1))
        out = []
        with torch.inference_mode():
            for kind in ("fp32", "fp16", "autocast"):
                self.fast = half_copy(self.model) if kind == "fp16" else None
                with torch.autocast("cuda", dtype=torch.float16, enabled=kind == "autocast"):
                    v, logits = self._forward(sq, ru, None)
                out.append((v.float(), torch.softmax(logits.float(), -1)))
        gap = lambda o: tuple(float((out[0][i] - o[i]).abs().max()) for i in (0, 1))
        dv, dp = gap(out[1])
        if torch.cuda.get_device_capability(self.device)[0] < 8:
            a, b = gap(out[2])
            self.amp, self.amp_dtype = a < 0.02 and b < 0.05, torch.float16  # NaN => fp32
        if dv < 0.02 and dp < 0.05:
            self.fast = half_copy(self.model)
            return f"Suy luận fp16 trọn vẹn (lệch fp32 tối đa: value {dv:.4f}, policy {dp:.4f})"
        self.fast, self.model.__dict__["_half_copy"] = None, None
        if torch.cuda.get_device_capability(self.device)[0] >= 8:
            return ""
        dv, dp = a, b
        return f"GPU không có bf16: dùng {'fp16' if self.amp else 'fp32'} (lệch value tối đa {dv:.4f}, policy {dp:.4f})"

    def warmup(self):
        """Chạy thử mọi kích thước batch mà một cây có thể gửi (torch.compile biên dịch xong trước khi bấm giờ)."""
        n = 16
        while True:
            for _ in range(3):
                self._evaluate_chunk({
                    "aids": np.zeros((n, 1), np.int16), "board": np.zeros((n, 64), np.uint8), "castling": np.zeros((n, 4), np.uint8),
                    "hist": np.zeros((n, 3), np.float32), "ep": np.full(n, 8, np.uint8), "check": np.zeros(n, np.uint8)})
            if n >= self.vl_batch:
                return
            n *= 2

    def clear_cache(self):
        self.cache.clear()
        if self.pool is not None:
            self.pool.clear_cache()

    # ------------------------------------------------------------------ GPU
    def _forward(self, sq_t, rule_t, hist_t):
        """(value [B] ∈ [0,1], policy logits [B, 1858]) — fp32."""
        if self.fast is not None:
            with torch.autocast(sq_t.device.type, enabled=False):
                return self._heads(self.fast, sq_t.half(), rule_t.half(), None if hist_t is None else hist_t.half())
        return self._heads(self.model, sq_t, rule_t, hist_t)

    def _heads(self, model, sq_t, rule_t, hist_t):
        z = model.encode(sq_t, rule_t)
        pred = model.predict(z, history_feats=hist_t, include_policy_value=True, include_voc=False,
                                  include_aux=False, rounds=self.rounds, include_wdl=self.wdl_mix > 0)
        v = model.heads.value_head.expected_win_prob(pred["value_logits"]).float()
        if self.wdl_mix > 0:
            v = (1.0 - self.wdl_mix) * v + self.wdl_mix * model.heads.wdl_head.expected_score(pred["wdl_logits"])
        return v, pred["policy_logits"].float()

    def _evaluate_compact(self, d: dict):
        """Chia nhỏ lượt GPU: nhiều ván song song có thể gom hàng chục nghìn lá một lần."""
        n = d["board"].shape[0]
        if n <= self.max_gpu_batch:
            return self._evaluate_chunk(d)
        parts = [self._evaluate_chunk({k: v[i:i + self.max_gpu_batch] for k, v in d.items()})
                 for i in range(0, n, self.max_gpu_batch)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    @torch.inference_mode()
    def _evaluate_chunk(self, d: dict):
        """Lá từ PuctPool: trạng thái gọn -> (values [N], priors [N, L]) numpy float32. Cột thừa của priors = 0."""
        dev = self.device
        up = lambda k: torch.from_numpy(d[k]).to(dev, non_blocking=True)
        n = d["board"].shape[0]
        sq_t, rule_t = build_features(up("board"), up("castling"), up("ep"), up("check"))
        hist_t = up("hist") if self.use_history else None
        if self.fixed_batch:  # đệm lên lũy thừa 2: torch.compile chỉ phải biên dịch vài kích thước
            m = max(16, 1 << (n - 1).bit_length())
            pad = lambda x: None if x is None else torch.nn.functional.pad(x, (0, 0) * (x.ndim - 1) + (0, m - n))
            sq_t, rule_t, hist_t = pad(sq_t), pad(rule_t), pad(hist_t)
        with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.amp):
            v, logits = self._net(sq_t, rule_t, hist_t)
        aids = up("aids").long()
        ok = aids >= 0
        pri = torch.softmax((logits[:n].gather(1, aids.clamp(min=0)) / self.policy_temp).masked_fill(~ok, -1e9), -1)
        return v[:n].float().cpu().numpy(), (pri * ok).cpu().numpy()

    def _search_rust(self, trees: List["_Tree"], idx: List[int], nodes, deadline, t0, results):
        pos = [(trees[i].board.root().fen(), [m.uci() for m in trees[i].board.move_stack]) for i in idx]
        play = self.rethink_play
        mid = play is not None and play["mode"] == "mid"
        half = max(1, int(nodes * play["frac"])) if mid and nodes else nodes
        half_t = t0 + (deadline - t0) * play["frac"] if mid and deadline is not None else deadline
        if play is not None and play["mode"] == "final" and deadline is not None:
            half_t = deadline - self.rethink_sec  # chừa giờ cho module chạy sau cùng
        self.pool.start(pos, half)
        self._run_pool(half_t)
        if mid:
            d = self.pool.read(self.rethink_k, self.rethinker.depth if self.rethinker is not None else 2)
            self.pool.set_root_prior(self.new_prior(d, self.rethink_logits(d)))
            self.pool.extend(nodes)
            self._run_pool(deadline)
        change = self.rethink_final() if play is not None and play["mode"] == "final" else {}
        sec = time.time() - t0
        for i, r in zip(idx, self.pool.results()):
            st = SearchStats(seconds=sec, **{k: r[k] for k in ("nodes", "gpu_evals", "cache_hits", "tb_hits",
                                                               "terminal_hits", "collisions", "depth_sum", "max_depth")})
            results[i] = SearchResult(chess.Move.from_uci(r["move"]), r["q"], r["v_raw"], r["visits"], r["pv"], st,
                                      raw_move=chess.Move.from_uci(r["raw_move"]))
        for t, (u, q) in change.items():
            results[idx[t]].move, results[idx[t]].root_q = chess.Move.from_uci(u), q

    def _run_pool(self, deadline=None):
        """Chạy các cây trong pool tới hết ngân sách nodes của chúng hoặc tới deadline."""
        while True:
            d = self.pool.collect()
            if d is None:
                return
            if d["board"].shape[0]:
                self.pool.apply(*self._evaluate_compact(d))
            if deadline is not None and time.time() >= deadline:
                return

    # ------------------------------------------------------------------ G4: nghĩ lại sau khi tính (chess_wm/rethink.py)
    @property
    def rethink_k(self) -> int:
        return self.rethinker.k if self.rethinker is not None else 4

    @torch.inference_mode()
    def rethink_logits(self, d: dict, module=None) -> np.ndarray:
        """Logit (T,K) của các nước trong pool.read(K). module None và không có self.rethinker => log tỉ lệ lượt thăm."""
        from .rethink import base_logits, run_module
        module = module or self.rethinker
        out = []
        for i in range(0, len(d["moves"]), 64):
            t = {k: torch.from_numpy(v[i:i + 64]).to(self.device) for k, v in d.items() if k != "moves"}
            if module is None:
                out.append(base_logits(t["stat"], t["aid"]))
                continue
            out.append(run_module(module, self.model, t, self.use_history, self.amp_dtype if self.amp else None))
        return torch.cat(out).float().cpu().numpy()

    def new_prior(self, d: dict, logits: np.ndarray, mix: Optional[float] = None) -> np.ndarray:
        """Pha phân phối của module vào prior của K nước, giữ nguyên tổng prior của nhóm đó (các nước khác không đổi)."""
        mix = self.rethink_play["mix"] if mix is None else mix
        p, ok = d["stat"][..., 2], d["aid"] >= 0
        e = np.exp(logits - logits.max(1, keepdims=True)) * ok
        pi = e / np.maximum(e.sum(1, keepdims=True), 1e-9)
        return np.ascontiguousarray((1 - mix) * p + mix * pi * p.sum(1, keepdims=True), dtype=np.float32)

    @staticmethod
    def final_choice(d: dict, logits: np.ndarray, margin: float) -> Dict[int, Tuple[str, float]]:
        """Cây nào nên đổi nước: {số cây: (uci, q)}. Cột 0 là nước search chọn."""
        out = {}
        for t, mv in enumerate(d["moves"]):
            if len(mv) > 1:
                i = int(np.argmax(logits[t, :len(mv)]))
                # Không bỏ nước đã thắng chắc (chiếu hết / tablebase)
                if i and logits[t, i] - logits[t, 0] > margin and d["stat"][t, 0, 1] < 0.99:
                    out[t] = (mv[i], float(d["stat"][t, i, 1]))
        return out

    def rethink_final(self) -> Dict[int, Tuple[str, float]]:
        t = time.time()
        d = self.pool.read(self.rethink_k, self.rethinker.depth if self.rethinker is not None else 2)
        out = self.final_choice(d, self.rethink_logits(d), self.rethink_play["margin"])
        self.rethink_sec = min(0.1, time.time() - t)
        return out

    @torch.no_grad()
    def _evaluate(self, sq: np.ndarray, rule: np.ndarray, hist: np.ndarray, aids: List[np.ndarray]):
        """Trả (values [B], priors list[np.ndarray]) — priors softmax trên các nước hợp lệ."""
        B = sq.shape[0]
        sq_t = torch.from_numpy(sq).to(self.device, non_blocking=True)
        rule_t = torch.from_numpy(rule).to(self.device, non_blocking=True)
        hist_t = torch.from_numpy(hist).to(self.device, non_blocking=True) if self.use_history else None
        L = max(1, max(len(a) for a in aids))
        idx = np.zeros((B, L), dtype=np.int64)
        valid = np.zeros((B, L), dtype=bool)
        for i, a in enumerate(aids):
            idx[i, : len(a)] = a
            valid[i, : len(a)] = True
        idx_t = torch.from_numpy(idx).to(self.device, non_blocking=True)
        valid_t = torch.from_numpy(valid).to(self.device, non_blocking=True)
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp):
            vals, logits_all = self._forward(sq_t, rule_t, hist_t)
        logits = logits_all.gather(1, idx_t) / self.policy_temp
        pri = torch.softmax(logits.masked_fill(~valid_t, -1e9), dim=-1)
        vals_np = vals.float().cpu().numpy()
        pri_np = pri.cpu().numpy()
        return vals_np, [pri_np[i, : len(a)] for i, a in enumerate(aids)]

    # ------------------------------------------------------------------ O0 / O1 tại một nút
    def _terminal_value(self, board: chess.Board, legal: List[chess.Move], is_root: bool) -> Optional[float]:
        if not legal:
            return 0.0 if board.is_check() else 0.5
        if is_root:
            return None
        if board.is_insufficient_material() or board.halfmove_clock >= 100:
            return 0.5
        if board.is_repetition(2):  # lặp lại một lần trong (lịch sử ván + đường đi) => coi như hòa (kiểu Lc0)
            return 0.5
        return None

    def _tb_value(self, board: chess.Board) -> Optional[float]:
        if self.tb is None or chess.popcount(board.occupied) > self.tb_max or board.castling_rights:
            return None
        try:
            wdl = self.tb.probe_wdl(board)
        except (KeyError, IndexError, ValueError):
            return None
        # 2 = thắng, -2 = thua, ±1 = thắng/thua bị luật 50 nước biến thành hòa
        return {2: 1.0, 1: 0.5, 0: 0.5, -1: 0.5, -2: 0.0}[wdl]

    def _cache_key(self, board: chess.Board) -> Optional[tuple]:
        if board.halfmove_clock >= 80:
            return None
        return (board._transposition_key(), board.halfmove_clock // 10)

    @staticmethod
    def _hist(board: chess.Board, rep: int) -> np.ndarray:
        return np.array([min(board.halfmove_clock, 100) / 100.0, float(rep >= 1), float(rep >= 2)], dtype=np.float32)

    # ------------------------------------------------------------------ chọn nước trong cây
    def _select_child(self, node: Node) -> int:
        n_sum = node.N.sum()
        visited = node.N > 0
        fpu = node.v - self.fpu_reduction * math.sqrt(float(node.P[visited].sum())) if visited.any() else node.v
        q = np.where(visited, node.W / np.maximum(node.N, 1.0), fpu)
        u = self.c_puct * node.P * (math.sqrt(max(n_sum, 1.0)) / (1.0 + node.N))
        return int(np.argmax(q + u))

    @staticmethod
    def _backup(path: List[Tuple[Node, int]], leaf_value: float, virtual: bool):
        """leaf_value: góc nhìn bên đi tại lá. virtual=True: N đã được cộng lúc chọn (virtual loss)."""
        v = 1.0 - leaf_value  # góc nhìn bên vừa đi nước vào lá
        for node, i in reversed(path):
            if not virtual:
                node.N[i] += 1.0
            node.W[i] += v
            v = 1.0 - v

    @staticmethod
    def _revert_virtual(path: List[Tuple[Node, int]]):
        for node, i in path:
            node.N[i] -= 1.0

    # ------------------------------------------------------------------ API
    def search(self, boards: Sequence[chess.Board], nodes: Optional[int] = None,
               movetime: Optional[float] = None) -> List[SearchResult]:
        """Search đồng thời nhiều thế cờ (mỗi thế một cây). Dừng khi mỗi cây đạt `nodes` lá,
        hoặc hết `movetime` giây (tính chung cho cả lượt). Cần ít nhất một trong hai."""
        assert nodes or movetime, "cần nodes hoặc movetime"
        t0 = time.time()
        deadline = t0 + movetime if movetime else None
        trees = [_Tree(b.copy(), nodes) for b in boards]
        results: List[Optional[SearchResult]] = [None] * len(trees)

        # Gốc: nước duy nhất / tablebase / mở rộng gốc
        root_jobs = []
        for ti, tr in enumerate(trees):
            b = tr.board
            legal = list(b.legal_moves)
            if len(legal) == 1:
                results[ti] = SearchResult(legal[0], 0.5, 0.5, {legal[0].uci(): 0}, [legal[0].uci()], source="only_move")
                tr.done = True
                continue
            tb_move = self._tb_root_move(b, legal)
            if tb_move is not None:
                mv, q = tb_move
                results[ti] = SearchResult(mv, q, q, {mv.uci(): 0}, [mv.uci()], source="tablebase")
                tr.done = True
                continue
            sq, rule = encode_inputs_fast(b)
            rep = 1 if b.is_repetition(2) else 0
            if self.pool is not None:
                continue
            root_jobs.append((ti, legal, sq, rule, self._hist(b, rep), np.array([move_to_aid(m, b.turn == chess.BLACK) for m in legal])))
        if self.pool is not None:
            idx = [i for i, tr in enumerate(trees) if not tr.done]
            if idx:
                self._search_rust(trees, idx, nodes, deadline, t0, results)
            return results
        if root_jobs:
            vals, pris = self._evaluate(
                np.stack([j[2] for j in root_jobs]), np.stack([j[3] for j in root_jobs]),
                np.stack([j[4] for j in root_jobs]), [j[5] for j in root_jobs],
            )
            for (ti, legal, *_), v, p in zip(root_jobs, vals, pris):
                trees[ti].root.v = float(v)
                trees[ti].root_v_raw = float(v)
                trees[ti].root.set_children(legal, p)
                trees[ti].stats.nodes += 1
                trees[ti].stats.gpu_evals += 1

        # Vòng search: mỗi lượt, mỗi cây gom tối đa vl_batch lá (virtual loss), rồi MỘT lượt GPU cho mọi cây
        idle_rounds = {id(tr): 0 for tr in trees}
        while True:
            live = [tr for tr in trees if not tr.done]
            if not live:
                break
            if deadline is not None and time.time() >= deadline:
                break
            jobs = []  # (tree, path, leaf_node, legal, aids, sq, rule, hist, cache_key, log_info)
            for tr in live:
                if tr.budget is not None and tr.stats.nodes >= tr.budget:
                    tr.done = True
                    continue
                want = self.vl_batch if tr.budget is None else min(self.vl_batch, tr.budget - tr.stats.nodes)
                n_new = 0
                for _ in range(want):
                    r = self._descend(tr)
                    if r is None:  # va chạm với lá đang chờ GPU: dừng gom cho cây này ở lượt này
                        tr.stats.collisions += 1
                        break
                    if r == "revisit":
                        continue
                    n_new += 1
                    if r != "new":
                        jobs.append(r)
                # Nhiều lượt liền chỉ thăm lại lá chính xác đã biết VÀ nước tốt nhất đã là thắng chắc
                # (vd. chiếu hết bắt buộc) => thôi search. Lá hòa lặp nước thì vẫn search tiếp tìm nước hơn.
                idle_rounds[id(tr)] = idle_rounds[id(tr)] + 1 if n_new == 0 else 0
                if idle_rounds[id(tr)] >= 4:
                    rt = tr.root
                    i_best = int(np.argmax(rt.N))
                    if rt.N[i_best] > 0 and rt.W[i_best] / rt.N[i_best] >= 0.99:
                        tr.done = True
            if jobs:
                vals, pris = self._evaluate(
                    np.stack([j[5] for j in jobs]), np.stack([j[6] for j in jobs]),
                    np.stack([j[7] for j in jobs]), [j[4] for j in jobs],
                )
                for (tr, path, leaf, legal, aids, _sq, _rule, _h, ck, logb), v, p in zip(jobs, vals, pris):
                    v = float(v)
                    leaf.v = v
                    leaf.set_children(legal, p)
                    leaf.pending = False
                    if ck is not None and self.cache_size > 0:
                        if len(self.cache) >= self.cache_size:
                            self.cache.clear()
                        self.cache[ck] = (v, p)
                    self._backup(path, v, virtual=True)
                    tr.stats.nodes += 1
                    tr.stats.gpu_evals += 1
                    if self.leaf_logger is not None and logb is not None:
                        self.leaf_logger(logb, v)

        for ti, tr in enumerate(trees):
            if results[ti] is None:
                tr.stats.seconds = time.time() - t0
                results[ti] = self._result(tr)
        return results

    def _descend(self, tr: _Tree):
        """Đi từ gốc xuống một lá. Trả: job cần GPU | 'new' (lá mới chấm ngay: terminal/tablebase/cache, đã backup)
        | 'revisit' (thăm lại lá chính xác đã có, đã backup) | None (va chạm)."""
        node = tr.root
        board = tr.board
        path: List[Tuple[Node, int]] = []
        pushed = 0
        try:
            while True:
                i = self._select_child(node)
                child = node.children[i]
                node.N[i] += 1.0  # virtual loss (N trước, W sau khi có giá trị)
                path.append((node, i))
                board.push(node.moves[i])
                pushed += 1
                if child is None:
                    child = Node()
                    node.children[i] = child
                    break
                if child.pending:
                    self._revert_virtual(path)
                    return None
                if child.terminal:
                    tr.stats.nodes += 1
                    tr.stats.terminal_hits += 1
                    self._record_depth(tr, pushed)
                    self._backup(path, child.v, virtual=True)
                    return "revisit"
                node = child
            # Lá mới: chấm O0 / O1 / cache, nếu không thì xếp vào batch GPU
            self._record_depth(tr, pushed)
            legal = list(board.legal_moves)
            tv = self._terminal_value(board, legal, is_root=False)
            if tv is None:
                tv = self._tb_value(board)
                if tv is not None:
                    tr.stats.tb_hits += 1
            if tv is not None:
                child.terminal = True
                child.v = tv
                tr.stats.nodes += 1
                tr.stats.terminal_hits += 1
                self._backup(path, tv, virtual=True)
                return "new"
            ck = self._cache_key(board)
            hit = self.cache.get(ck) if ck is not None else None
            if hit is not None:
                v, p = hit
                child.v = v
                child.set_children(legal, p)
                tr.stats.nodes += 1
                tr.stats.cache_hits += 1
                self._backup(path, v, virtual=True)
                return "new"
            child.pending = True
            sq, rule = encode_inputs_fast(board)
            is_black = board.turn == chess.BLACK
            aids = np.fromiter((move_to_aid(m, is_black) for m in legal), dtype=np.int64, count=len(legal))
            logb = None
            if self.leaf_logger is not None and self.leaf_logger.sample():
                logb = (board.fen(), is_quiet(board, legal), [m.uci() for m in board.move_stack])
            return (tr, path, child, legal, aids, sq, rule, self._hist(board, 0), ck, logb)
        finally:
            for _ in range(pushed):
                board.pop()

    @staticmethod
    def _record_depth(tr: _Tree, d: int):
        tr.stats.depth_sum += d
        if d > tr.stats.max_depth:
            tr.stats.max_depth = d

    def _tb_root_move(self, board: chess.Board, legal: List[chess.Move]) -> Optional[Tuple[chess.Move, float]]:
        """Gốc ≤ 5 quân: chọn nước theo WDL rồi DTZ (thắng nhanh nhất / thua chậm nhất)."""
        if self.tb is None or chess.popcount(board.occupied) > self.tb_max or board.castling_rights:
            return None
        best = None
        try:
            for m in legal:
                zeroing = board.is_zeroing(m)
                board.push(m)
                try:
                    if board.is_checkmate():
                        key = (3, 0, 0)
                    else:
                        wdl = -self.tb.probe_wdl(board)
                        dtz = abs(self.tb.probe_dtz(board))
                        # DTZ tính TẠI GỐC. Nước đẩy tốt/ăn quân chính là lần "về 0" nên = 1; DTZ của thế sau nó thuộc giai
                        # đoạn kế và thường lớn. So thẳng DTZ thế con thì Vua đi qua lại mãi thay vì phong hậu => hòa lặp.
                        d = 1 if zeroing else dtz + 1
                        # thắng: DTZ giảm đều nên không thể lặp thế; thua: kéo dài nhất
                        key = (wdl, -d, -dtz) if wdl > 0 else (wdl, d, dtz)
                finally:
                    board.pop()
                if best is None or key > best[0]:
                    best = (key, m)
        except (KeyError, IndexError, ValueError):
            return None
        wdl = best[0][0]
        q = 1.0 if wdl >= 2 else (0.0 if wdl <= -2 else 0.5)
        return best[1], q

    def _result(self, tr: _Tree) -> SearchResult:
        root = tr.root
        N = root.N
        best = int(np.lexsort((-(root.W / np.maximum(N, 1.0)), -N))[0]) if N.sum() > 0 else int(np.argmax(root.P))
        q = float(root.W[best] / N[best]) if N[best] > 0 else root.v
        visits = {m.uci(): int(n) for m, n in zip(root.moves, N) if n > 0}
        pv = []
        node = root
        while node is not None and node.expanded and node.N.sum() > 0 and len(pv) < 12:
            i = int(np.argmax(node.N))
            pv.append(node.moves[i].uci())
            node = node.children[i]
        return SearchResult(root.moves[best], q, tr.root_v_raw, visits, pv, tr.stats,
                            raw_move=root.moves[int(np.argmax(root.P))])
