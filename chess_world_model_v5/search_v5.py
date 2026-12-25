"""
PUCT search cho v5. Giá trị lá = W + 0.5*D từ head WDL (không dùng HL-Gauss value_head).
Nước con chưa thăm: Q khởi tạo từ q_wdl(s, a) của move head [R] (góc nhìn bên đi tại nút cha), thay cho FPU.
Mọi giá trị là xác suất thắng trong [0, 1] theo góc nhìn bên đi tại nút đó.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chess_v5.action_space import MOVE_TO_ACTION_ID  # noqa: E402
from chess_v5.chess_ops import extract_all_batch  # noqa: E402
from chess_v5.config import V5Config  # noqa: E402
from chess_v5.features import build_features  # noqa: E402
from chess_v5.model import ChessModelV5  # noqa: E402


# ---------------------------------------------------------------- mã hóa thế cờ (giống golden.py + build_t80_v5.py)
def _canon(b: chess.Board, stm: bool) -> np.ndarray:
    """64 ô theo góc nhìn `stm` (Đen: lật dọc). 1..6 = quân của stm, 7..12 = quân đối thủ."""
    arr = np.zeros(64, dtype=np.uint8)
    flip = stm == chess.BLACK
    for sq, p in b.piece_map().items():
        arr[sq ^ 56 if flip else sq] = p.piece_type + (0 if p.color == stm else 6)
    return arr


def encode_board(board: chess.Board, with_history: bool = True) -> dict:
    stm = board.turn
    cast = np.array([
        board.has_kingside_castling_rights(stm), board.has_queenside_castling_rights(stm),
        board.has_kingside_castling_rights(not stm), board.has_queenside_castling_rights(not stm),
    ], dtype=np.uint8)
    chk = int(board.is_check())
    flags = int(cast[0] | (cast[1] << 1) | (cast[2] << 2) | (cast[3] << 3) | (chk << 4))
    ep = chess.square_file(board.ep_square) if board.has_legal_en_passant() else 8

    # Lịch sử 7 nửa nước (kiểu Leela: mọi thế cũ đều nhìn theo bên đi HIỆN TẠI), bit lặp lại cho 8 thế.
    hist = np.zeros((7, 64), dtype=np.uint8)
    rep = np.zeros(8, dtype=np.float32)
    rep[0] = float(board.is_repetition(2)) if with_history else 0.0
    nhist = min(len(board.move_stack), 7) if with_history else 0
    if nhist:
        b = board.copy()
        for k in range(1, nhist + 1):
            b.pop()
            hist[k - 1] = _canon(b, stm)
            rep[k] = float(b.is_repetition(2))
    return {"board": _canon(board, stm), "flags": flags, "cast": cast, "ep": ep, "chk": chk,
            "hist": hist, "rep": rep, "nhist": nhist}


_FLIP_CODE = np.array([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=np.uint8)
_PROMO = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}


def _flip(a: np.ndarray) -> np.ndarray:
    """Đổi góc nhìn sang bên kia: lật dọc + đổi quân mình/đối thủ."""
    return _FLIP_CODE[a.reshape(-1, 8, 8)[:, ::-1].reshape(a.shape)]


def encode_child(parent: dict, b: chess.Board) -> dict:
    """Mã hóa thế `b` (đi 1 nước từ thế cha) từ mã hóa của cha, không cần lịch sử ván.
    Lá không phải điểm kết thúc thì chưa lặp lại (lặp = hòa, đã xử lý trước) => rep[0] = 0."""
    e = encode_board(b, with_history=False)
    e["hist"] = _flip(np.concatenate([parent["board"][None], parent["hist"][:6]], 0))
    e["rep"] = np.concatenate([[0.0], parent["rep"][:7]]).astype(np.float32)
    e["nhist"] = min(parent["nhist"] + 1, 7)
    return e


def move_aids(moves: List[chess.Move], black: bool) -> np.ndarray:
    x = 56 if black else 0
    return np.array([MOVE_TO_ACTION_ID[(m.from_square ^ x, m.to_square ^ x, _PROMO[m.promotion])] for m in moves], dtype=np.int64)


B_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
M_BUCKETS = (32, 48, 64, 96, 128, 256)


def _bucket(n: int, buckets) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


# ---------------------------------------------------------------- cây
class Node:
    __slots__ = ("moves", "P", "N", "W", "Qi", "children", "v", "enc")

    def __init__(self, moves: List[chess.Move], P: np.ndarray, Qi: np.ndarray, v: float, enc: dict):
        self.moves, self.P, self.Qi, self.v, self.enc = moves, P, Qi, v, enc
        self.N = np.zeros(len(moves), dtype=np.float64)
        self.W = np.zeros(len(moves), dtype=np.float64)
        self.children: Dict[int, "Node"] = {}


@dataclass
class SearchStats:
    nodes: int = 0
    gpu_evals: int = 0
    cache_hits: int = 0
    tb_hits: int = 0
    terminal_hits: int = 0
    collisions: int = 0
    depth_sum: int = 0
    max_depth: int = 0
    seconds: float = 0.0
    trees: int = 1
    reused: int = 0           # lượt thăm giữ lại từ cây của nước trước
    early_stop: bool = False  # dừng trước hạn vì nước dẫn đầu không thể bị vượt
    extended: bool = False    # nghĩ quá hạn mềm vì search chưa ổn định
    t_tree: float = 0.0       # chọn nước, đi xuống cây, luật, backup (CPU)
    t_enc: float = 0.0        # mã hóa thế + sinh nước python-chess (CPU)
    t_rust: float = 0.0       # extract_all_batch (Rust, CPU) + chép lên GPU
    t_gpu: float = 0.0        # forward model (đã đồng bộ GPU) + chép kết quả về
    t_post: float = 0.0       # ghép prior / q_wdl theo nước (CPU)
    batches: int = 0
    mem_hits: int = 0         # trí nhớ: số lá được sửa điểm
    mem_shift: float = 0.0    # trí nhớ: |phần sửa| trung bình
    mem_keys: int = 0         # trí nhớ: số kiểu thế (tốt + chất quân + bên đi) đang nhớ

    def timing(self) -> str:
        tot = max(self.seconds, 1e-9)
        parts = [("tree", self.t_tree), ("enc", self.t_enc), ("rust", self.t_rust), ("gpu", self.t_gpu), ("post", self.t_post)]
        return (f"{self.nodes / tot:.0f} nodes/s, {self.gpu_evals / max(self.batches, 1):.0f} thế/batch, giữ lại {self.reused}"
                + (", dừng sớm" if self.early_stop else "") + (", nghĩ thêm" if self.extended else "")
                + (f", trí nhớ {self.mem_keys} kiểu / sửa {self.mem_hits} lá, TB {self.mem_shift:.3f}" if self.mem_hits else "") + " | "
                + " ".join(f"{k} {100 * v / tot:.0f}%" for k, v in parts))


@dataclass
class SearchResult:
    move: chess.Move
    root_q: float                  # xác suất thắng của bên đi tại gốc sau search
    root_v_raw: float              # W + 0.5D thô tại gốc
    visits: Dict[str, int]
    pv: List[str]
    stats: SearchStats = field(default_factory=SearchStats)
    source: str = "search"         # search | tablebase | only_move
    raw_move: Optional[chess.Move] = None


# Đèn soi góc chết: mức mặc định (chủ repo chốt 21/12/2026 theo tactics_v5.py: góc chết 34.5% -> 69.0%; CHƯA có Elo). 0 = tắt.
LIGHT = 2.0
# Quên nước dở + phản xạ: chủ repo chốt bật 21/12/2026 theo tự đấu bằng model ĐỒ CHƠI; CHƯA đo với v5_main. 0 = tắt.
FORGET = 8.0
REFLEX = 5.0


class PUCTv5:
    def __init__(self, ckpt: str, device: Optional[torch.device] = None, vl_batch: int = 32, c_puct: float = 1.75,
                 policy_temp: float = 1.0, q_init: float = 0.5, fpu: float = 0.15, syzygy_path: Optional[str] = None,
                 compile_model: bool = False, cuda_graphs: bool = False, memory: float = 0.0, light: float = LIGHT,
                 reflex: float = REFLEX, forget: float = FORGET,
                 anchor: float = 1.0, root_c: float = 1.0, fog: float = 0.0, sweep: float = 0.0,
                 live: float = 0.0, grow: float = 0.0, tilt: float = 0.0,
                 duel: float = 0.0, sharp: float = 0.0, crowd: float = 0.0, optim: float = 0.0,
                 haste: float = 0.0, haste_q: float = 0.8, trap: float = 0.0, scl: float = 0.0, vloss: float = 1.0):
        self.dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.cfg = V5Config(**ck["cfg"])
        m = ChessModelV5(self.cfg)
        missing, unexpected = m.load_state_dict(ck["model"], strict=False)
        bad = [k for k in missing if not k.startswith("aux_heads.")]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint không khớp model: thiếu {bad[:5]}, thừa {list(unexpected)[:5]}")
        if optim and not self.cfg.use_optimistic:
            raise ValueError("optim > 0 nhưng model này không có optimistic policy")
        self.model = m.to(self.dev).eval()
        # Độn batch / số nước lên vài cỡ cố định khi compile: ít lần biên dịch lại, và CUDA graphs ghi được mỗi cỡ một lần.
        # Hằng số GPU mà model tạo lười (features._dev_tensor, vd bit_shifts_8 trong unpack_atk_bits_gpu) phải có sẵn
        # TRƯỚC khi compile: tạo bên trong CUDA graph thì vùng nhớ của nó bị lần chạy sau ghi đè.
        from chess_v5.features import unpack_atk_bits_gpu
        unpack_atk_bits_gpu(torch.zeros((1, 7, 64), dtype=torch.int64, device=self.dev))
        self.cuda_graphs = bool(cuda_graphs) and self.dev.type == "cuda"
        self.pad = bool(compile_model) or self.cuda_graphs
        self._min_m = 0  # làm nóng: ép số cột nước tối thiểu để ghi graph cho mọi cỡ M
        self.graphs: Dict[tuple, tuple] = {}
        if self.cuda_graphs:
            # CUDA graphs tự ghi trên model thường (không qua torch.compile, không cần Triton): mỗi cỡ (batch, số nước) một graph,
            # chạy lại bằng một lệnh thay cho hàng trăm kernel nhỏ. Mọi graph dùng chung một vùng nhớ (chạy lần lượt).
            self.graph_pool = torch.cuda.graph_pool_handle()
        elif compile_model:
            self.model = torch.compile(self.model, dynamic=True)
        self.amp = None
        if self.dev.type == "cuda":
            # bf16 chỉ có phần cứng từ Ampere (8.x); T4 (7.5) giả lập bf16 rất chậm => fp16
            self.amp = torch.bfloat16 if torch.cuda.get_device_capability(self.dev)[0] >= 8 else torch.float16
        self.vl_batch, self.c_puct, self.temp, self.q_init, self.fpu = vl_batch, c_puct, policy_temp, q_init, fpu
        self.cache: Dict[tuple, tuple] = {}
        self.stop = threading.Event()
        self.optim = optim  # 0 = policy thường, 1 = optimistic policy (model phải có opt_head)
        self.keep = 1.0  # trọng lượng lượt thăm giữ lại từ nước trước (1 = như mới); < 1 thì ý kiến cũ dễ bị lật
        self.contempt = 0.0  # hòa kém hơn bao nhiêu với bên mình (bot); đặt từ ngoài   # đặt từ luồng khác để dừng search đang chạy (ponder)
        self.pool = None
        try:
            import chess_v5_rust
            if hasattr(chess_v5_rust, "PuctPoolV5"):
                self.pool = chess_v5_rust.PuctPoolV5(c_puct, fpu, q_init, vl_batch, 400_000, syzygy_path)
        except ImportError:
            pass
        self.set_memory(memory)
        self.set_light(light)
        self.set_reflex(reflex)
        self.set_forget(forget)
        self.set_focus(anchor, root_c)
        self.set_extra(fog, sweep, live, grow, duel, sharp, crowd)
        self.set_haste(haste, haste_q)
        self.set_vloss(vloss)
        self.set_trap(trap)
        self.set_scl(scl)
        # "Nghiêng": prior P' ~ P * exp(clamp(tilt * (q_wdl - sum(P q_wdl)), -3, 3)): nước mà chính model chấm điểm cao thì được xét sớm hơn.
        # v5_main, tilt 4: puzzle >= 2000 top1 63.1% -> 68.5%, thế thường 53.0% -> 53.1%. 0 = tắt; CHƯA có Elo.
        self.tilt = tilt
        self.tb, self.tb_max = None, 0
        if syzygy_path:
            import chess.syzygy
            self.tb = chess.syzygy.open_tablebase(syzygy_path)
            self.tb_max = 7 if any(f.endswith(".rtbw") and len(f) >= 12 for f in os.listdir(syzygy_path)) else 5

    def set_memory(self, lam: float, kappa: float = 30.0, alpha: float = 0.5, decay: float = 0.7) -> None:
        """"Trí nhớ ảo tưởng" (search.rs): lam = 0 tắt; 0.4 = mức thử đầu tiên. Chỉ có trong search Rust."""
        self.memory = lam
        if self.pool is not None and hasattr(self.pool, "set_memory"):
            self.pool.set_memory(lam, kappa, alpha, decay)
        elif lam:
            raise RuntimeError("Trí nhớ cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_light(self, scale: float, sigma: float = 0.1, tau: float = 3.0, beta: float = 1.0) -> None:
        """"Đèn soi góc chết" (search.rs): thêm prior cho nước cưỡng bức. scale = 0 tắt; 1 = eps0 0.03, eps1 0.12."""
        self.light = scale
        if self.pool is not None and hasattr(self.pool, "set_light"):
            self.pool.set_light(0.03 * scale, 0.12 * scale, sigma, tau, beta)
        elif self.pool is None:
            self.light = 0.0  # search Python dự phòng không có đèn soi
        elif scale:
            raise RuntimeError("Đèn soi cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_reflex(self, beta: float, kappa: float = 20.0, decay: float = 0.5) -> None:
        """"Phản xạ" (search.rs): search sửa prior ngay trong ván. beta = 0 tắt; 5 = mức thử đầu tiên. Chỉ có trong search Rust."""
        self.reflex = beta if self.pool is not None else 0.0  # search Python dự phòng không có
        if self.pool is not None and hasattr(self.pool, "set_reflex"):
            self.pool.set_reflex(beta, kappa, decay)
        elif beta and self.pool is not None:
            raise RuntimeError("Phản xạ cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_forget(self, gamma: float) -> None:
        """"Quên nước dở" (search.rs): bớt trọng số lượt thăm đã phí vào nước dở. 0 tắt; 8 = mức thử đầu tiên. Chỉ có trong search Rust."""
        self.forget = gamma if self.pool is not None else 0.0  # search Python dự phòng không có
        if self.pool is not None and hasattr(self.pool, "set_forget"):
            self.pool.set_forget(gamma)
        elif gamma and self.pool is not None:
            raise RuntimeError("Quên nước dở cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_focus(self, anchor: float = 1.0, root_c: float = 1.0) -> None:
        """"Neo + dồn gốc" (search.rs): (1, 1) = như cũ; (3, 0.6) = mức thắng ở đồ chơi. anchor cần forget > 0. Chỉ có trong search Rust."""
        self.anchor, self.root_c = anchor, root_c
        if self.pool is not None and hasattr(self.pool, "set_focus"):
            self.pool.set_focus(anchor, root_c)
        elif (anchor, root_c) != (1.0, 1.0):
            raise RuntimeError("Neo + dồn gốc cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_extra(self, fog: float = 0.0, sweep: float = 0.0, live: float = 0.0, grow: float = 0.0,
                  duel: float = 0.0, sharp: float = 0.0, crowd: float = 0.0) -> None:
        """"Sương mù" (fog, cần forget > 0), "tổng kiểm" (sweep), nhịp search (live, grow),
        "đấu tay đôi" (duel), "rát" (sharp), "giữ quân" (crowd): xem search.rs. Tất cả 0 = như cũ. Chỉ có trong search Rust."""
        self.fog, self.sweep, self.live, self.grow, self.duel, self.sharp, self.crowd = fog, sweep, live, grow, duel, sharp, crowd
        if self.pool is not None and hasattr(self.pool, "set_crowd"):
            self.pool.set_fog(fog)
            self.pool.set_sweep(sweep)
            self.pool.set_pace(bool(live), grow)
            self.pool.set_duel(duel)
            self.pool.set_sharp(sharp)
            self.pool.set_crowd(crowd)
        elif any((fog, sweep, live, grow, duel, sharp, crowd)):
            raise RuntimeError("fog / sweep / live / grow / duel / sharp / crowd cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_trap(self, trap: float) -> None:
        """"Gài bẫy" (search.rs): coi đối thủ có thể đi theo bản năng, ưu tiên thế mà họ dễ sai. 0 = tắt; cần forget > 0. Không dùng khi ponder."""
        if trap and not self.forget:
            raise ValueError("trap cần forget > 0")
        self.trap = trap
        if self.pool is not None and hasattr(self.pool, "set_trap"):
            self.pool.set_trap(trap)
        elif trap:
            raise RuntimeError("trap cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_scl(self, scl: float) -> None:
        """"Đóng băng địch" (search.rs, search-contempt): 0 = tắt; nhỏ = coi đối thủ càng yếu. Không dùng khi ponder."""
        self.scl = scl
        if self.pool is not None and hasattr(self.pool, "set_scl"):
            self.pool.set_scl(scl)
        elif scl:
            raise RuntimeError("scl cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_vloss(self, vloss: float) -> None:
        """Lá đang chờ GPU: 1 = tính là thua (cách cũ), 0 = không đụng tới điểm, chỉ giảm tò mò (như lc0)."""
        self.vloss = vloss
        if self.pool is not None and hasattr(self.pool, "set_vloss"):
            self.pool.set_vloss(vloss)
        elif vloss != 1.0:
            raise RuntimeError("vloss cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    def set_haste(self, haste: float, haste_q: float = 0.8) -> None:
        """"Dứt điểm" (search.rs): đang hơn thì thích đường ngắn, đang kém thì kéo dài, theo head moves-left. 0 = tắt; (1, 0.8) = như lc0."""
        if haste and not self.cfg.use_moves_left:
            raise ValueError("haste > 0 nhưng model này không có head moves-left")
        self.haste, self.haste_q = haste, haste_q
        if self.pool is not None and hasattr(self.pool, "set_haste"):
            self.pool.set_haste(haste, haste_q)
        elif haste:
            raise RuntimeError("haste cần chess_v5_rust bản mới: build lại crate rust/chess_v5_rust")

    # ------------------------------------------------------------ model
    @torch.no_grad()
    def _forward(self, bd, fl, ep, cast, chk, hist, rep, nhist, st: SearchStats):
        """Mảng numpy (đã mã hóa) -> (out của model, ext Rust). Cập nhật t_rust / t_gpu (phần trước .cpu())."""
        dev = self.dev
        c1 = time.perf_counter()
        ext = extract_all_batch(bd, fl, ep, max_moves=256, with_concepts=False, device=dev)
        c2 = time.perf_counter()
        st.t_rust += c2 - c1
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dev, dt)
        uh = self.cfg.use_history
        sq_cur, sq_hist, rule = build_features(
            t(bd, torch.uint8), t(cast, torch.uint8), t(ep, torch.uint8), t(chk, torch.uint8),
            hist_boards=t(hist, torch.uint8) if uh else None,
            rep_bits=t(rep, torch.float32) if uh else None,
            nhist=t(nhist, torch.long) if uh else None,
        )
        return self._run_model(sq_cur, sq_hist, rule, ext)

    def _eager(self, inp: dict) -> dict:
        with torch.autocast(self.dev.type, dtype=self.amp, enabled=self.amp is not None):
            return self.model(**inp)

    def _graph_run(self, inp: dict) -> dict:
        """Chạy model qua CUDA graph của đúng cỡ đầu vào (ghi lần đầu gặp cỡ đó). Kết quả nằm trong bộ nhớ của graph:
        lần chạy sau ghi đè, nên phải dùng (hoặc tính tiếp ra tensor khác) trước lần chạy kế."""
        key = tuple((k, tuple(v.shape)) for k, v in inp.items() if v is not None)
        g = self.graphs.get(key)
        if g is None:
            static = {k: (v.clone() if v is not None else None) for k, v in inp.items()}
            side = torch.cuda.Stream(self.dev)
            side.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(side):  # chạy thử trên stream phụ trước khi ghi (theo hướng dẫn của PyTorch)
                for _ in range(2):
                    self._eager(static)
            torch.cuda.current_stream(self.dev).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.graph_pool):
                out = self._eager(static)
            g = (graph, static, out)
            self.graphs[key] = g
        graph, static, out = g
        for k, v in inp.items():
            if v is not None:
                static[k].copy_(v)
        graph.replay()
        return out

    def _run_model(self, sq_cur, sq_hist, rule, ext):
        """Gọi model; khi self.pad thì độn batch (lặp hàng đầu) và số nước (nước rỗng, mask = False) lên cỡ cố định,
        rồi cắt kết quả về đúng số thế thật. ext trả về đã cắt về số thế thật (cột nước có thể còn đệm, mask = False)."""
        mr = self.cfg.use_move_reasoning
        uh = self.cfg.use_history
        n = sq_cur.shape[0]
        mv_keys = ("move_aid", "move_src", "move_dst", "move_mask", "move_feats")
        if self.pad:
            M = ext["move_aid"].shape[1]
            Mp = _bucket(max(M, self._min_m), M_BUCKETS)
            if Mp > M:
                for k in mv_keys:
                    x = ext[k]
                    ext[k] = F.pad(x, (0, 0, 0, Mp - M)) if x.dim() == 3 else F.pad(x, (0, Mp - M))
            Bp = _bucket(n, B_BUCKETS)
            if Bp > n:
                pb = lambda x: torch.cat([x, x[:1].expand(Bp - n, *x.shape[1:])], 0)
                sq_cur, rule = pb(sq_cur), pb(rule)
                sq_hist = pb(sq_hist) if sq_hist is not None else None
                ext = {k: pb(v) for k, v in ext.items()}
        inp = {"sq_cur": sq_cur, "rule_feats": rule, "sq_hist": sq_hist if uh else None,
               "atk_bits": ext.get("atk_bits") if self.cfg.use_attack_bias else None}
        for k in mv_keys:
            inp[k] = ext[k] if mr else None
        out = self._graph_run(inp) if self.cuda_graphs else self._eager(inp)
        if self.pad and out["wdl_logits"].shape[0] > n:
            out = {k: v[:n] for k, v in out.items()}
            ext = {k: v[:n] for k, v in ext.items()}
        return out, ext

    @torch.no_grad()
    def eval_jobs(self, d: dict, st: SearchStats):
        """Lá từ PuctPoolV5.collect() -> (values (N,), priors (N,L), qinit (N,L) NaN = không có, draws (N,)[, sd value head (N,) khi fog hoặc haste > 0[, số nửa nước còn lại (N,) khi haste > 0]]), numpy float32."""
        return self.finish(self.launch(d, st), st)

    @torch.no_grad()
    def launch(self, d: dict, st: SearchStats):
        """Đưa lượt lá lên GPU (không chờ): trả tensor GPU (v, p, q). finish() mới chép về CPU."""
        c0 = time.perf_counter()
        bd, fl, ep = d["board"], d["flags"], d["ep"]
        cast = ((fl[:, None] >> np.arange(4, dtype=np.uint8)) & 1).astype(np.uint8)
        chk = (fl >> 4) & 1
        rep = ((d["rep"][:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
        c1 = time.perf_counter()
        st.t_enc += c1 - c0
        r0 = st.t_rust
        out, ext = self._forward(bd, fl, ep, cast, chk, d["hist"], rep, d["nhist"], st)
        c2 = c1 + (st.t_rust - r0)              # gpu = từ sau Rust tới khi kết quả về CPU
        dev = self.dev
        aids = torch.from_numpy(d["aids"]).to(dev)
        valid = aids >= 0
        a = aids.clamp(min=0)
        wdl = F.softmax(out["wdl_logits"].float(), -1)
        v = wdl[:, 0] + 0.5 * wdl[:, 1]
        lg = (self._policy(out).gather(1, a) / self.temp).masked_fill(~valid, -1e9)
        p = F.softmax(lg, -1) * valid
        if "q_wdl" in out:
            qw = F.softmax(out["q_wdl"].float(), -1)
            qv = qw[..., 0] + 0.5 * qw[..., 1]
            B = qv.shape[0]
            idx = torch.where(ext["move_mask"].bool(), ext["move_aid"].clamp(0, 1857), torch.full_like(ext["move_aid"], 1858))
            qfull = torch.full((B, 1859), float("nan"), device=dev).scatter_(1, idx, qv)
            q = qfull.gather(1, a)
        else:
            q = torch.full_like(p, float("nan"))
        if self.tilt:
            q0 = torch.where(q.isnan(), v[:, None], q)
            p = p * (self.tilt * (q0 - (p * q0).sum(-1, keepdim=True))).clamp(-3.0, 3.0).exp()
            p = p / p.sum(-1, keepdim=True).clamp(min=1e-9)
        st.t_gpu += time.perf_counter() - c2
        if not self.fog and not self.haste:
            return v, p, q, wdl[:, 1]
        pv = F.softmax(out["value_logits"].float(), -1)  # độ bè của value head = model mơ hồ cỡ nào
        x = (torch.arange(pv.shape[1], device=dev, dtype=pv.dtype) + 0.5) / pv.shape[1]
        sd = ((pv * x * x).sum(-1) - (pv * x).sum(-1) ** 2).clamp(min=0.0).sqrt()
        if not self.haste:
            return v, p, q, wdl[:, 1], sd
        return v, p, q, wdl[:, 1], sd, torch.expm1(out["moves_left"].float()).clamp(0.0, 400.0)

    def _policy(self, out) -> torch.Tensor:
        lg = out["policy_logits"].float()
        if not self.optim:
            return lg
        if "opt_policy_logits" not in out:
            raise ValueError("optim > 0 nhưng model này không có optimistic policy")
        return lg + self.optim * (out["opt_policy_logits"].float() - lg)

    def finish(self, h, st: SearchStats):
        c = time.perf_counter()
        res = tuple(x.contiguous().float().cpu().numpy() for x in h)
        st.t_gpu += time.perf_counter() - c
        return res

    @torch.no_grad()
    def evaluate(self, boards: List[chess.Board], enc: Optional[List[dict]] = None, st: Optional[SearchStats] = None):
        """Mỗi thế: (nước hợp lệ, prior, q_init từng nước [win prob của bên đi], v = W + 0.5D, mã hóa)."""
        st = st or SearchStats()
        c0 = time.perf_counter()
        if enc is None:
            enc = [encode_board(b) for b in boards]
        legal = [list(b.legal_moves) for b in boards]
        aids_l = [move_aids(mv, b.turn == chess.BLACK) for mv, b in zip(legal, boards)]
        c1 = time.perf_counter()
        st.t_enc += c1 - c0
        dev = self.dev
        bd = np.stack([e["board"] for e in enc])
        fl = np.array([e["flags"] for e in enc], dtype=np.uint8)
        ep = np.array([e["ep"] for e in enc], dtype=np.uint8)
        ext = extract_all_batch(bd, fl, ep, max_moves=256, with_concepts=False, device=dev)
        # cắt bớt cột đệm của move token (nước xếp đầu hàng)
        msk = ext["move_mask"].bool()
        M = int(msk.sum(1).max().item())
        if M and bool(msk[:, :M].sum() == msk.sum()):
            for k in ("move_aid", "move_src", "move_dst", "move_mask", "move_feats"):
                ext[k] = ext[k][:, :M]
        c2 = time.perf_counter()
        st.t_rust += c2 - c1
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dev, dt)
        sq_cur, sq_hist, rule = build_features(
            t(bd, torch.uint8), t(np.stack([e["cast"] for e in enc]), torch.uint8), t(ep, torch.uint8),
            t(np.array([e["chk"] for e in enc]), torch.uint8),
            hist_boards=t(np.stack([e["hist"] for e in enc]), torch.uint8) if self.cfg.use_history else None,
            rep_bits=t(np.stack([e["rep"] for e in enc]), torch.float32) if self.cfg.use_history else None,
            nhist=t(np.array([e["nhist"] for e in enc]), torch.long) if self.cfg.use_history else None,
        )
        out, ext = self._run_model(sq_cur, sq_hist, rule, ext)
        wdl = F.softmax(out["wdl_logits"].float(), -1).cpu().numpy()
        logits = self._policy(out).cpu().numpy()
        has_q = "q_wdl" in out
        if has_q:
            qw = F.softmax(out["q_wdl"].float(), -1)
            qv = (qw[..., 0] + 0.5 * qw[..., 1]).cpu().numpy()
            maid = ext["move_aid"].cpu().numpy()
            mm = ext["move_mask"].bool().cpu().numpy()
        c3 = time.perf_counter()
        st.t_gpu += c3 - c2

        res = []
        for i, b in enumerate(boards):
            moves, aids = legal[i], aids_l[i]
            lg = logits[i, aids] / self.temp
            p = np.exp(lg - lg.max())
            p /= p.sum()
            v = float(wdl[i, 0] + 0.5 * wdl[i, 1])
            qi = np.full(len(moves), np.nan)
            if has_q:
                pos = {int(a): j for j, a in enumerate(maid[i]) if mm[i, j]}
                for k, a in enumerate(aids):
                    j = pos.get(int(a))
                    if j is not None:
                        qi[k] = qv[i, j]
            res.append((moves, p, qi, v, enc[i]))
        st.t_post += time.perf_counter() - c3
        st.batches += 1
        return res

    def warmup(self, log=print, max_rounds: int = 6, max_batch: Optional[int] = None) -> None:
        """Chạy model với nhiều cỡ batch / số nước để torch.compile biên dịch xong TRƯỚC ván (tránh đứng 30 s giữa ván)."""
        fens = [chess.STARTING_FEN,
                "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9",
                "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 9",
                "8/5k2/8/3K4/8/8/4P3/8 w - - 0 1",
                "1k6/8/8/8/3Q4/8/8/4K2R w K - 0 1"]
        top = max_batch or self.vl_batch
        if self.pad:  # mỗi cỡ batch đã độn một lần (CUDA graphs: ghi graph cho từng cỡ trước ván)
            sizes = [b for b in B_BUCKETS if b <= _bucket(top, B_BUCKETS)]
        else:
            sizes = sorted({1, 2, 5, 13, 31, top // 2 + 3, top})
        ms = M_BUCKETS if self.pad else (0,)
        for r in range(max_rounds):
            t, worst = time.time(), 0.0
            for m in ms:
                self._min_m = m
                for n in sizes:
                    bs = [chess.Board(fens[(i + n) % len(fens)]) for i in range(n)]
                    c = time.time()
                    try:
                        self.evaluate(bs)
                    finally:
                        self._min_m = 0
                    self._min_m = m
                    worst = max(worst, time.time() - c)
            self._min_m = 0
            log(f"  làm nóng lượt {r + 1}: {time.time() - t:.1f}s (lần gọi chậm nhất {worst:.2f}s)")
            if worst < 0.5:
                return

    # ------------------------------------------------------------ luật
    def _terminal(self, b: chess.Board) -> Optional[float]:
        if b.is_checkmate():
            return 0.0
        if b.is_stalemate() or b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(2):
            return 0.5
        return None

    def _tb(self, b: chess.Board) -> Optional[float]:
        if self.tb is None or chess.popcount(b.occupied) > self.tb_max or b.castling_rights:
            return None
        try:
            w = self.tb.probe_wdl(b)
        except (KeyError, IndexError, ValueError):
            return None
        return {2: 1.0, 1: 0.5, 0: 0.5, -1: 0.5, -2: 0.0}[w]

    def _key(self, b: chess.Board):
        # lịch sử là input của model: khóa theo 2 nước gần nhất + thế hiện tại (cache chỉ là xấp xỉ)
        if b.halfmove_clock >= 80:
            return None
        return (b._transposition_key(), b.halfmove_clock // 10, tuple(m.uci() for m in b.move_stack[-2:]))

    def _select(self, n: Node) -> int:
        ns = n.N.sum()
        vis = n.N > 0
        fpu = n.v - self.fpu * math.sqrt(float(n.P[vis].sum())) if vis.any() else n.v
        qi = np.where(np.isnan(n.Qi), fpu, self.q_init * n.Qi + (1 - self.q_init) * fpu)
        q = np.where(vis, n.W / np.maximum(n.N, 1.0), qi)
        u = self.c_puct * n.P * math.sqrt(max(ns, 1.0)) / (1.0 + n.N)
        return int(np.argmax(q + u))

    @staticmethod
    def _backup(path: List[Tuple[Node, int]], leaf_v: float):
        v = 1.0 - leaf_v
        for node, i in reversed(path):
            node.W[i] += v
            v = 1.0 - v

    # ------------------------------------------------------------ search
    def search(self, board: chess.Board, movetime: float = 1.0, nodes: Optional[int] = None, hard: Optional[float] = None,
               prev_q: Optional[float] = None, ponder: bool = False, min_time: float = 0.0) -> SearchResult:
        """movetime = hạn mềm (giây). hard > movetime: quá hạn mềm mà search chưa ổn định (nước nhiều lượt thăm nhất khác
        nước q cao nhất, hoặc q tụt > 0.04 so với prev_q của nước trước) thì nghĩ tiếp tới hard.
        ponder: nghĩ trong giờ đối thủ: không dừng sớm, chạy tới khi self.stop được đặt (hoặc hết movetime / nodes)."""
        t0 = time.time()
        st = SearchStats()
        r = self._root_special(board, t0, st)
        if r is not None:
            return r
        if self.pool is not None:
            # ponder: gốc là lượt đối thủ => contempt đổi dấu (hòa với đối thủ "tốt hơn")
            self.pool.set_contempt(-self.contempt if ponder else self.contempt)
            st.reused = self.pool.start([(board.root().fen(), [m.uci() for m in board.move_stack])], nodes, **self._keep(ponder))
            self._run_pool(None if nodes is not None and not ponder else t0 + movetime, st, budget=nodes,
                           hard=t0 + hard if hard and hard > movetime else None, prev_q=prev_q, early=not ponder,
                           no_stop_before=t0 + min_time)
            return self._result(self.pool.results()[0], time.time() - t0, st)
        return self._search_py(board, movetime, nodes, t0, st)

    def search_many(self, boards: List[chess.Board], nodes: Optional[int] = None, movetime: Optional[float] = None) -> List[SearchResult]:
        """Nhiều ván cùng lúc (mỗi ván một cây Rust, lá của mọi cây chung một batch GPU). Dùng cho arena."""
        t0 = time.time()
        out: List[Optional[SearchResult]] = [None] * len(boards)
        todo = []
        for i, b in enumerate(boards):
            out[i] = self._root_special(b, t0, SearchStats())
            if out[i] is None:
                todo.append(i)
        if not todo:
            return out
        if self.pool is None:
            for i in todo:
                out[i] = self._search_py(boards[i], movetime or 1.0, nodes, t0, SearchStats())
            return out
        st = SearchStats()
        st.reused = self.pool.start([(boards[i].root().fen(), [m.uci() for m in boards[i].move_stack]) for i in todo], nodes, **self._keep(False))
        self._run_pool(t0 + movetime if movetime else None, st, budget=nodes * len(todo) if nodes else None)
        sec = time.time() - t0
        for i, r in zip(todo, self.pool.results()):
            out[i] = self._result(r, sec, st, len(todo))
        return out

    def _keep(self, ponder: bool) -> dict:
        # ponder nối tiếp cây vừa nghĩ xong: không giảm (nếu không thì mỗi nước bị giảm hai lần)
        return {} if ponder or self.keep == 1.0 else {"keep": self.keep}

    def _unstable(self, prev_q: Optional[float]) -> bool:
        rs = self.pool.root_status()
        if rs is None:
            return True
        best, q, best_q, _ = rs
        return best != best_q or (prev_q is not None and q < prev_q - 0.04)

    def _run_pool(self, deadline: Optional[float], st: SearchStats, budget: Optional[int] = None,
                  hard: Optional[float] = None, prev_q: Optional[float] = None, early: bool = True,
                  no_stop_before: float = 0.0) -> None:
        """Vòng search Rust. Hai lượt gối nhau: CPU gom lượt sau trong lúc GPU chấm lượt trước.
        Dừng sớm khi nước dẫn đầu không thể bị vượt trong số lượt thăm còn lại (theo budget, hoặc ước theo tốc độ tới deadline)."""
        pend = []
        t_start, n0 = time.time(), self.pool.total_nodes()

        def apply_oldest():
            res = self.finish(pend.pop(0), st)
            c = time.perf_counter()
            self.pool.apply(*res)
            st.t_tree += time.perf_counter() - c
            st.batches += 1

        while True:
            c0 = time.perf_counter()
            d = self.pool.collect()
            st.t_tree += time.perf_counter() - c0
            if d is None:
                break
            h = self.launch(d, st) if d["board"].shape[0] else None
            if pend:
                apply_oldest()
            if h is not None:
                pend.append(h)
            if self.stop.is_set():
                break
            now = time.time()
            end = deadline
            if deadline is not None and now >= deadline:
                if hard is None or now >= hard or not self._unstable(prev_q):
                    break
                st.extended = True
                end = hard
            done_n = self.pool.total_nodes()
            if budget is not None:
                rem = budget - done_n
            elif end is not None:
                rem = (done_n - n0) / max(now - t_start, 1e-3) * (end - now)
            else:
                rem = float("inf")
            if early and done_n > 0 and now >= no_stop_before and self.pool.can_stop(rem):
                st.early_stop = True
                break
        while pend:
            apply_oldest()

    @staticmethod
    def _result(r: dict, sec: float, st: SearchStats, n_trees: int = 1) -> SearchResult:
        s = SearchStats(**{k: getattr(st, k) for k in ("t_tree", "t_enc", "t_rust", "t_gpu", "t_post", "batches", "early_stop", "extended")})
        s.reused = int(r.get("reused", 0))
        for k in ("nodes", "gpu_evals", "cache_hits", "tb_hits", "terminal_hits", "collisions", "depth_sum", "max_depth"):
            setattr(s, k, int(r[k]))
        s.mem_hits, s.mem_shift, s.mem_keys = int(r.get("mem_hits", 0)), float(r.get("mem_shift", 0.0)), int(r.get("mem_keys", 0))
        s.seconds = sec
        s.trees = n_trees
        return SearchResult(chess.Move.from_uci(r["move"]), float(r["q"]), float(r["v_raw"]), dict(r["visits"]), list(r["pv"]),
                            s, "search", chess.Move.from_uci(r["raw_move"]))

    def _root_special(self, board: chess.Board, t0: float, st: SearchStats) -> Optional[SearchResult]:
        """Gốc chỉ có 1 nước, hoặc tra được tablebase: không cần search."""
        legal = list(board.legal_moves)
        if len(legal) == 1:
            st.seconds = time.time() - t0
            return SearchResult(legal[0], 0.5, 0.5, {legal[0].uci(): 1}, [legal[0].uci()], st, "only_move")
        if self.tb is not None and chess.popcount(board.occupied) <= self.tb_max and not board.castling_rights:
            try:
                best, bk = None, None
                for m in legal:
                    zeroing = board.is_zeroing(m)          # ăn quân / đi tốt: đồng hồ 50 nước về 0
                    board.push(m)
                    try:
                        if board.is_checkmate():
                            key = (3, 0, 0)                # chiếu hết ngay
                        else:
                            w = -self.tb.probe_wdl(board)  # góc nhìn bên mình
                            d = abs(self.tb.probe_dtz(board))
                            rep = board.is_repetition(2)
                            if w > 0:
                                # DTZ của thế CON sau nước ăn/đi tốt là của giai đoạn MỚI (thường lớn) => trước đây bị né,
                                # bot đi vua qua lại (Kf4 Kg4 Kf4...) rồi hòa lặp. Nước zeroing còn thắng = tiến triển tốt nhất.
                                key = (w, 2 if zeroing else 0 if rep else 1, 0 if zeroing else -d)
                            elif w < 0:
                                key = (w, 0, d)            # thua: kéo dài nhất
                            else:
                                key = (0, 0, 0)
                    finally:
                        board.pop()
                    if bk is None or key > bk:
                        best, bk = m, key
                q = {3: 1.0, 2: 1.0, 1: 0.5, 0: 0.5, -1: 0.5, -2: 0.0}[bk[0]]
                st.tb_hits, st.seconds = 1, time.time() - t0
                return SearchResult(best, q, q, {best.uci(): 1}, [best.uci()], st, "tablebase")
            except (KeyError, IndexError, ValueError):
                pass
        return None

    def _search_py(self, board: chess.Board, movetime: float, nodes: Optional[int], t0: float, st: SearchStats) -> SearchResult:
        if len(self.cache) > 400_000:
            self.cache.clear()
        root = Node(*self.evaluate([board], st=st)[0])
        root_v = root.v
        st.gpu_evals += 1
        deadline = t0 + movetime
        b = board.copy()                                   # bàn làm việc: push/pop, không copy cả ván mỗi lần
        while True:
            if nodes is not None and root.N.sum() >= nodes:
                break
            if nodes is None and time.time() >= deadline:
                break
            c0 = time.perf_counter()
            pend: List[Tuple[List[Tuple[Node, int]], chess.Board, Optional[tuple]]] = []
            seen = set()
            for _ in range(self.vl_batch):
                node, path = root, []
                while True:
                    i = self._select(node)
                    path.append((node, i))
                    node.N[i] += 1.0                     # virtual loss: thăm với W = 0
                    b.push(node.moves[i])
                    ch = node.children.get(i)
                    if ch is None:
                        break
                    node = ch
                st.max_depth = max(st.max_depth, len(path))
                try:
                    self._leaf(b, path, pend, seen, st)
                finally:
                    for _ in path:
                        b.pop()
                if nodes is not None and root.N.sum() >= nodes:
                    break
            c1 = time.perf_counter()
            st.t_tree += c1 - c0
            if pend:
                encs = [encode_child(p[-1][0].enc, lb) for p, lb, _ in pend]
                st.t_enc += time.perf_counter() - c1
                outs = self.evaluate([lb for _, lb, _ in pend], encs, st)
                c2 = time.perf_counter()
                st.gpu_evals += len(pend)
                for (path, _, k), o in zip(pend, outs):
                    if k is not None:
                        self.cache[k] = o[:4]
                    nd, i = path[-1]
                    if i not in nd.children:
                        nd.children[i] = Node(*o)
                    self._backup(path, o[3])
                    st.nodes += 1
                st.t_tree += time.perf_counter() - c2

        best = int(np.argmax(root.N + 1e-6 * root.P))
        pv, n = [root.moves[best].uci()], root.children.get(best)
        while n is not None and n.N.sum() > 0 and len(pv) < 12:
            j = int(np.argmax(n.N))
            pv.append(n.moves[j].uci())
            n = n.children.get(j)
        st.seconds = time.time() - t0
        q = float(root.W[best] / max(root.N[best], 1.0))
        return SearchResult(root.moves[best], q, root_v, {m.uci(): int(c) for m, c in zip(root.moves, root.N) if c},
                            pv, st, "search", root.moves[int(np.argmax(root.P))])

    def _leaf(self, b: chess.Board, path, pend, seen, st: SearchStats):
        """Xử lý lá vừa tới (b đang ở lá): luật/tablebase/cache thì backup ngay, còn lại đưa vào hàng chờ GPU."""
        val = self._terminal(b)
        if val is None:
            val = self._tb(b)
            if val is not None:
                st.tb_hits += 1
        if val is not None:
            self._backup(path, val)
            st.nodes += 1
            return None
        k = self._key(b)
        if k is not None and k in self.cache:
            nd, i = path[-1]
            o = self.cache[k]
            nd.children[i] = Node(*o, encode_child(nd.enc, b))
            self._backup(path, o[3])
            st.nodes += 1
            st.cache_hits += 1
            return None
        sk = k if k is not None else b.fen()
        if sk in seen:                             # đụng lá đang chờ: bỏ, trả virtual loss
            for nd, j in path:
                nd.N[j] -= 1.0
            return None
        seen.add(sk)
        pend.append((path, b.copy(stack=False), k))
        return None

    def _search_rust(self, board: chess.Board, movetime: float, nodes: Optional[int], t0: float, st: SearchStats) -> SearchResult:
        st.reused = self.pool.start([(board.root().fen(), [m.uci() for m in board.move_stack])], nodes)
        self._run_pool(None if nodes is not None else t0 + movetime, st, budget=nodes)
        return self._result(self.pool.results()[0], time.time() - t0, st)
