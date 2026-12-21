"""
Fair Arena Evaluator for Chess World Model v4.1 Final.
Supports swapped-color matches across 4 modes: `0-search`, `voc` (with optional calibrated
thresholds JSON from `scripts/calibrate_voc.py`), `mcts` (latent MCTS qua Dynamics) and
`puct` (G1 — grounded MCTS-PUCT trên bàn cờ thật, xem chess_wm/grounded_search.py):
    python eval_arena.py --ckpt-a A.pt --mode-a puct --nodes-a 800 --ckpt-b A.pt --mode-b voc --games 100
    python eval_arena.py --ckpt-a A.pt --mode-a puct --movetime-a 1 --parallel-games 1 --stockfish-elo 2600,2900 --sf-movetime 1

Cross-version play: either side may be a v3.1 checkpoint (`ChessWorldModelV3`, 0-search only).
The architecture is auto-detected from the checkpoint (override with --arch-a / --arch-b).
Default run = v4 (ckpt_v4_phase1_final) vs v3 (ckpt_k6_final):
    python eval_arena.py --games 50
"""
from __future__ import annotations
import argparse
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import chess
import chess.pgn
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
V3_PKG_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "chess_world_model_v3.1", "chess_wm")

DEFAULT_CKPT_V4 = "/content/drive/MyDrive/ckpt_v4_1_pro/ckpt_v4_phase1_final.pt"
DEFAULT_CKPT_V3 = "/content/drive/MyDrive/chess_wm_a100_9m/ckpt_k6/ckpt_k6_final.pt"

from chess_wm import (
    ChessWorldModelV4,
    LatentMCTS,
    WorldModelConfig,
    action_id_to_uci,
)
from chess_wm.dataset import encode_board_v4, build_legal_mask_tensor, build_history_tensor
from chess_wm.grounded_search import GroundedPUCT, SearchStats, is_quiet


_V3_PKG = None


def _import_v3_pkg():
    """Import chess_world_model_v3.1/chess_wm as `chess_wm_v3` so it doesn't clash with v4's `chess_wm`."""
    global _V3_PKG
    if _V3_PKG is None:
        init_py = os.path.join(V3_PKG_DIR, "__init__.py")
        if not os.path.isfile(init_py):
            raise FileNotFoundError(f"v3 package not found at {V3_PKG_DIR}")
        spec = importlib.util.spec_from_file_location("chess_wm_v3", init_py, submodule_search_locations=[V3_PKG_DIR])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["chess_wm_v3"] = pkg
        spec.loader.exec_module(pkg)
        importlib.import_module("chess_wm_v3.dataset")
        _V3_PKG = pkg
    return _V3_PKG


class V3Player:
    """Wraps a v3.1 ChessWorldModelV3 checkpoint (policy argmax over legal moves, no search)."""

    def __init__(self, ckpt: dict, device: torch.device):
        v3 = _import_v3_pkg()
        cfg = v3.get_config("compact")
        if isinstance(ckpt.get("cfg"), dict):
            for k, v in ckpt["cfg"].items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        self.model = v3.ChessWorldModelV3(cfg).to(device)
        self.model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        self.model.eval()
        self.extract = sys.modules["chess_wm_v3.dataset"].extract_board_state_py
        self.uci_to_aid = v3.uci_to_action_id
        self.device = device

    @torch.no_grad()
    def select_move(self, board: chess.Board) -> chess.Move:
        st = self.extract(board)
        sq = torch.from_numpy(st["sq_feats"]).unsqueeze(0).to(self.device)
        ru = torch.from_numpy(st["rule_feats"]).unsqueeze(0).to(self.device)
        z0 = self.model.encode(sq, ru)
        logits = self.model.predict(z0, include_policy_value=True, include_aux=False)["policy_logits"][0].float()
        is_black = board.turn == chess.BLACK
        moves = list(board.legal_moves)
        scores = [float(logits[self.uci_to_aid(mv.uci(), is_black_turn=is_black)]) for mv in moves]
        return moves[max(range(len(moves)), key=scores.__getitem__)]


class V5Player:
    """Checkpoint v5 (chess_world_model_v5): chỉ chơi bằng search (PUCTv5, Rust), tạo trong make_search."""

    def __init__(self, path: str, n_params: int):
        self.path, self.n_params = path, n_params


class V5Searcher:
    """Vỏ của PUCTv5 cho play_match: cùng giao diện GroundedPUCT.search(boards, nodes, movetime)."""

    leaf_logger = None

    def __init__(self, path: str, device, vl_batch: int, syzygy: Optional[str], prm: dict, max_batch: Optional[int] = None):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chess_world_model_v5"))
        from search_v5 import PUCTv5
        graphs = os.environ.get("V5_CUDA_GRAPHS", "0") == "1"
        self.s = PUCTv5(path, device=device, vl_batch=vl_batch, syzygy_path=syzygy, cuda_graphs=graphs, **prm)
        self.pool = self.s.pool
        self.max_batch = max_batch
        self.s.warmup(log=lambda m: print(m, flush=True), max_batch=max_batch)

    def search(self, boards, nodes=None, movetime=None):
        res = self.s.search_many(list(boards), nodes=nodes, movetime=movetime)
        for rr in res:  # thống kê kiểu grounded_search để PuctStats cộng dồn
            st = SearchStats(**{k: getattr(rr.stats, k) for k in ("nodes", "gpu_evals", "cache_hits", "tb_hits", "terminal_hits",
                                                                 "collisions", "depth_sum", "max_depth")})
            st.seconds = rr.stats.seconds
            rr.v5_stats, rr.stats = rr.stats, st
        done = [rr for rr in res if getattr(rr, "v5_stats", None) is not None]
        if done and random.random() < 0.05:  # thỉnh thoảng in phân bổ thời gian của search v5
            print(f"    v5: {done[0].v5_stats.timing()}", flush=True)
        return res


def detect_arch(ckpt: dict) -> str:
    cfg = ckpt.get("cfg") if isinstance(ckpt, dict) else None
    if isinstance(cfg, dict) and "use_move_reasoning" in cfg:
        return "v5"
    if isinstance(cfg, dict) and "voc_std_thresh" in cfg:
        return "v4"
    return "v3"


def load_model(
    path: str,
    device: torch.device,
    voc_json: Optional[str] = None,
    ckpt: Optional[dict] = None,
) -> ChessWorldModelV4:
    if ckpt is None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = WorldModelConfig(**ckpt["cfg"])
    if voc_json is not None:
        with open(voc_json, "r", encoding="utf-8") as f:
            vc = json.load(f)
        cfg.voc_std_thresh = float(vc.get("voc_std_thresh", cfg.voc_std_thresh))
        cfg.voc_vol_thresh = float(vc.get("voc_vol_thresh", cfg.voc_vol_thresh))
        cfg.voc_policy_margin_thresh = float(vc.get("voc_policy_margin_thresh", cfg.voc_policy_margin_thresh))
    model = ChessWorldModelV4(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_player(path: str, arch: str, device: torch.device, voc_json: Optional[str] = None):
    """Load a v3 or v4 checkpoint. Returns (player, resolved_arch)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # không đưa moment Adam lên GPU
    if arch == "auto":
        arch = detect_arch(ckpt)
    step = ckpt.get("step", "?") if isinstance(ckpt, dict) else "?"
    if arch == "v5":
        player = V5Player(path, sum(v.numel() for v in ckpt["model"].values()))
        n_params = player.n_params
    elif arch == "v3":
        player = V3Player(ckpt, device)
        n_params = sum(p.numel() for p in player.model.parameters())
    else:
        player = load_model(path, device, voc_json=voc_json, ckpt=ckpt)
        n_params = sum(p.numel() for p in player.parameters())
    del ckpt
    print(f"Loaded {arch} from {path} (step={step}, params={n_params / 1e6:.1f}M)", flush=True)
    return player, arch


class StockfishPlayer:
    """Stockfish giới hạn Elo (UCI_LimitStrength + UCI_Elo). Nhiều engine chạy song song trên CPU,
    mỗi engine 1 luồng, để theo kịp arena chạy song song mọi ván."""

    def __init__(self, path: str, elo: int, movetime: float, workers: int):
        import chess.engine
        import queue
        from concurrent.futures import ThreadPoolExecutor
        self.movetime = movetime
        self.engines = []
        self.pool: "queue.Queue" = queue.Queue()
        for _ in range(max(1, workers)):
            eng = chess.engine.SimpleEngine.popen_uci(path)
            opt = eng.options.get("UCI_Elo")
            lo, hi = (opt.min, opt.max) if opt is not None else (elo, elo)
            self.elo = int(min(max(elo, lo), hi))
            eng.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": self.elo})
            self.engines.append(eng)
            self.pool.put(eng)
        if self.elo != elo:
            print(f"Lưu ý: Stockfish chỉ hỗ trợ UCI_Elo trong [{lo}, {hi}] => dùng {self.elo}", flush=True)
        self.executor = ThreadPoolExecutor(max_workers=len(self.engines))

    def _one(self, board: chess.Board) -> chess.Move:
        import chess.engine
        eng = self.pool.get()
        try:
            return eng.play(board, chess.engine.Limit(time=self.movetime)).move
        finally:
            self.pool.put(eng)

    def select_moves(self, boards):
        return list(self.executor.map(self._one, [b.copy(stack=False) for b in boards]))

    def select_move(self, board: chess.Board) -> chess.Move:
        return self._one(board)

    def close(self):
        self.executor.shutdown()
        for eng in self.engines:
            try:
                eng.quit()
            except Exception:
                pass


@torch.no_grad()
def select_move(
    model,
    board: chess.Board,
    rep_count: int,
    mode: str,
    device: torch.device,
    mcts: Optional[LatentMCTS] = None,
) -> Tuple[chess.Move, int]:
    if isinstance(model, V3Player):
        return model.select_move(board), 0

    res = encode_board_v4(board)
    sq_t = torch.from_numpy(res[0]).unsqueeze(0).to(device)
    rule_t = torch.from_numpy(res[1]).unsqueeze(0).to(device)
    legal_mask = build_legal_mask_tensor(board, device)
    hist_t = build_history_tensor(board.halfmove_clock, rep_count, device)

    depth_used = 0
    if mode == "0-search":
        z_0 = model.encode(sq_t, rule_t)
        pred = model.predict(z_0, history_feats=hist_t, include_policy_value=True, include_voc=False, include_aux=False)
        logits = pred["policy_logits"].float().masked_fill(~legal_mask, -1e9)
        aid = int(logits.argmax(dim=-1).item())
    elif mode == "voc":
        out = model.infer_voc(sq_t, rule_t, legal_mask, history_feats=hist_t)
        aid = int(out["action_id"].item())
        depth_used = int(out["depth_used"].item())
    elif mode == "mcts":
        assert mcts is not None
        aid, _, _ = mcts.search(sq_t, rule_t, legal_mask, history_feats=hist_t, add_noise=False, temperature=0.0)
        depth_used = mcts.num_simulations
    else:
        raise ValueError(f"Unknown mode: {mode}")

    is_black = not board.turn
    uci = action_id_to_uci(aid, is_black_turn=is_black, is_pawn_promotion=False)
    mv = chess.Move.from_uci(uci)
    if mv not in board.legal_moves:
        mv_q = chess.Move.from_uci(uci + "q")
        mv = mv_q if mv_q in board.legal_moves else random.choice(list(board.legal_moves))
    mv = apply_contempt(model, board, mv, device)
    return mv, depth_used


# Phase 1 chưa học lịch sử ván (history_proj zero-init, chỉ mở ở Phase 2) nên model không biết lặp 3 lần /
# luật 50 nước: đang thắng vẫn có thể đi vòng tròn và bị xử hòa. Các luật dưới đây chỉ can thiệp ở các tình huống đó,
# chấm nước thay thế bằng value trên BÀN CỜ THẬT sau nước đi (không qua Dynamics).
CONTEMPT = True
CONTEMPT_WIN = 0.55      # chỉ né hòa khi model tự đánh giá đang hơn
FIFTY_CLOCK = 70         # nửa nước không ăn quân/đi tốt


@torch.no_grad()
def _our_values_after(model, board: chess.Board, moves, device) -> list:
    """Xác suất thắng của bên đang đi sau mỗi nước (đánh giá trên bàn cờ thật)."""
    sq, rule, fixed = [], [], []
    for m in moves:
        board.push(m)
        if board.is_checkmate():
            fixed.append(1.0)
        elif board.is_stalemate() or board.is_insufficient_material():
            fixed.append(0.5)
        else:
            fixed.append(None)
        r = encode_board_v4(board)
        board.pop()
        sq.append(torch.from_numpy(r[0]))
        rule.append(torch.from_numpy(r[1]))
    z = model.encode(torch.stack(sq).to(device), torch.stack(rule).to(device))
    pred = model.predict(z, include_policy_value=True, include_voc=False, include_aux=False)
    v_opp = model.heads.value_head.expected_win_prob(pred["value_logits"]).tolist()
    return [f if f is not None else 1.0 - v for f, v in zip(fixed, v_opp)]


def _repeats(board: chess.Board, m: chess.Move) -> bool:
    board.push(m)
    r = board.is_repetition(2)
    board.pop()
    return r


def apply_contempt(model, board: chess.Board, mv: chess.Move, device) -> chess.Move:
    if not CONTEMPT:
        return mv
    legal = list(board.legal_moves)
    for m in legal:  # chiếu hết 1 nước: luôn đi
        board.push(m)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return m
    board.push(mv)  # nước gây pat: hòa ngay => đổi sang nước tốt nhất không pat nếu nó hơn hòa
    stalemate = board.is_stalemate()
    board.pop()
    if stalemate and len(legal) > 1:
        vals = _our_values_after(model, board, legal, device)  # nước pat được gán cố định 0.5
        best_v, best_m = max(zip(vals, legal), key=lambda x: x[0])
        return best_m if best_v > 0.5 else mv
    rep = _repeats(board, mv)
    stale_clock = (board.halfmove_clock >= FIFTY_CLOCK and not board.is_capture(mv)
                   and board.piece_type_at(mv.from_square) != chess.PAWN)
    if not (rep or stale_clock) or len(legal) < 2:
        return mv
    vals = _our_values_after(model, board, legal, device)
    v_of = dict(zip(legal, vals))
    v_cur = v_of[mv]
    if v_cur < CONTEMPT_WIN:
        return mv  # không hơn thì hòa là chấp nhận được
    if rep:
        cands = [m for m in legal if not _repeats(board, m) and v_of[m] >= max(0.5, v_cur - 0.10)]
    else:
        cands = [m for m in legal if (board.is_capture(m) or board.piece_type_at(m.from_square) == chess.PAWN)
                 and v_of[m] >= v_cur - 0.05]
    return max(cands, key=lambda m: v_of[m]) if cands else mv


def elo_diff(w: int, d: int, l: int) -> Tuple[float, float]:
    n = max(1, w + d + l)
    score = (w + 0.5 * d) / n
    score_c = min(max(score, 1e-4), 1.0 - 1e-4)
    elo = -400.0 * math.log10(1.0 / score_c - 1.0)
    var = (w * (1.0 - score) ** 2 + d * (0.5 - score) ** 2 + l * (0.0 - score) ** 2) / n
    se = math.sqrt(max(var, 1e-6) / n)
    lo = min(max(score - 1.96 * se, 1e-4), 1.0 - 1e-4)
    hi = min(max(score + 1.96 * se, 1e-4), 1.0 - 1e-4)
    elo_lo = -400.0 * math.log10(1.0 / lo - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / hi - 1.0)
    return elo, 0.5 * (elo_hi - elo_lo)


def pair_ci(pair_scores) -> float:
    """±95% Elo tính trên CẶP ván (cùng khai cuộc, đổi màu): hai ván của một cặp không độc lập, và cặp khử phần lớn
    nhiễu do khai cuộc lệch. pair_scores: điểm TB (0..1) của từng cặp."""
    n = len(pair_scores)
    if n < 2:
        return float("inf")
    mean = sum(pair_scores) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in pair_scores) / (n - 1) / n)
    to_elo = lambda x: -400.0 * math.log10(1.0 / min(max(x, 1e-4), 1.0 - 1e-4) - 1.0)
    return 0.5 * (to_elo(mean + 1.96 * se) - to_elo(mean - 1.96 * se))


def _aid_to_move(board: chess.Board, aid: int) -> chess.Move:
    uci = action_id_to_uci(aid, is_black_turn=not board.turn, is_pawn_promotion=False)
    mv = chess.Move.from_uci(uci)
    if mv not in board.legal_moves:
        mv_q = chess.Move.from_uci(uci + "q")
        mv = mv_q if mv_q in board.legal_moves else random.choice(list(board.legal_moves))
    return mv


@torch.no_grad()
def select_moves_batch(model, boards, reps, mode: str, device: torch.device, mcts=None):
    """Chọn nước cho NHIỀU ván cùng lúc trong 1 lượt GPU (0-search / voc / mcts). Trả [(move, depth)]."""
    if isinstance(model, StockfishPlayer):
        return [(m, 0) for m in model.select_moves(boards)]
    if isinstance(model, V3Player):
        return [(model.select_move(b), 0) for b in boards]
    if mode == "puct":
        searcher, budget = mcts  # (GroundedPUCT, {"nodes": int|None, "movetime": float|None})
        res = searcher.search(boards, nodes=budget["nodes"], movetime=budget["movetime"])
        budget["stats"].merge_all(res)
        if searcher.leaf_logger is not None:
            for b, rr in zip(boards, res):
                searcher.leaf_logger.log_root(b, rr)
        return [(rr.move, rr.stats.nodes) for rr in res]
    enc = [encode_board_v4(b) for b in boards]
    sq_t = torch.from_numpy(np.stack([e[0] for e in enc])).to(device)
    rule_t = torch.from_numpy(np.stack([e[1] for e in enc])).to(device)
    legal = torch.cat([build_legal_mask_tensor(b, device) for b in boards], 0)
    hist = torch.cat([build_history_tensor(b.halfmove_clock, r, device) for b, r in zip(boards, reps)], 0)
    depths = [0] * len(boards)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if mode == "0-search":
            z_0 = model.encode(sq_t, rule_t)
            pred = model.predict(z_0, history_feats=hist, include_policy_value=True, include_voc=False, include_aux=False,
                                 rounds=getattr(model, "play_rounds", 1))
            aids = pred["policy_logits"].float().masked_fill(~legal, -1e9).argmax(dim=-1).tolist()
        elif mode == "voc":
            out = model.infer_voc(sq_t, rule_t, legal, history_feats=hist)
            aids = out["action_id"].tolist()
            depths = out["depth_used"].tolist()
        elif mode == "mcts":
            aids, _, _ = mcts.search_batch(sq_t, rule_t, legal, history_feats=hist, add_noise=False)
            depths = [mcts.num_simulations] * len(boards)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return [(apply_contempt(model, b, _aid_to_move(b, int(a)), device), dd) for b, a, dd in zip(boards, aids, depths)]


def play_match(
    model_a,
    model_b,
    mode_a: str,
    mode_b: str,
    games: int,
    sims_a: int,
    sims_b: int,
    device: torch.device,
    name_a: str = "ModelA",
    name_b: str = "ModelB",
    pgn_out: Optional[str] = None,
    max_plies: int = 400,
    search_a=None,
    search_b=None,
    parallel_games: int = 0,
    openings=None,
    shard: Tuple[int, int] = (0, 1),
):
    """Mọi ván chạy SONG SONG: mỗi lượt gom mọi thế cờ cần đi của cùng một bên vào 1 batch GPU.
    search_a/search_b: (GroundedPUCT, budget dict) cho mode 'puct'. parallel_games > 0: chỉ chạy tối đa ngần ấy ván
    cùng lúc (=1 để mỗi nước được trọn GPU/CPU trong --movetime, tức thời gian công bằng thật).
    openings: danh sách FEN, cặp ván (2k, 2k+1) chơi cùng khai cuộc k đổi màu (None = 4 nửa nước ngẫu nhiên).
    shard=(i, N): chỉ chơi các cặp k với k % N == i (--workers)."""
    mcts_a = LatentMCTS(model_a, num_simulations=sims_a) if mode_a == "mcts" else search_a
    mcts_b = LatentMCTS(model_b, num_simulations=sims_b) if mode_b == "mcts" else search_b

    states = []
    total_games = games
    game_ids = [g for g in range(games) if (g // 2) % shard[1] == shard[0]]
    games = len(game_ids)
    for g in game_ids:
        if openings:
            board = chess.Board(openings[(g // 2) % len(openings)])
        else:
            board = chess.Board()
            rng = random.Random(1000 + (g // 2))
            for _ in range(4):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))
        states.append({"g": g, "board": board, "a_white": (g % 2 == 0), "pos": {}, "plies": 0, "done": False})

    voc_depths = []
    t0 = time.time()
    rounds = 0
    spent = {"A": 0.0, "B": 0.0}
    print(f"Chạy song song {games} ván (mỗi lượt = mỗi bên đi 1 nước ở mọi ván còn dở)...", flush=True)
    while True:
        active = [st for st in states if not st["done"]]
        if not active:
            break
        if parallel_games > 0:
            active = active[:parallel_games]
        turn_a, turn_b = [], []
        for st in active:
            b = st["board"]
            if b.is_game_over(claim_draw=True) or st["plies"] >= max_plies:
                st["done"] = True
                continue
            key = " ".join(b.fen().split()[:4])
            st["rep"] = st["pos"].get(key, 0)
            st["pos"][key] = st["rep"] + 1
            (turn_a if (b.turn == chess.WHITE) == st["a_white"] else turn_b).append(st)
        for group, model, mode, mcts, is_a in ((turn_a, model_a, mode_a, mcts_a, True),
                                               (turn_b, model_b, mode_b, mcts_b, False)):
            if not group:
                continue
            t_sel = time.time()
            res = select_moves_batch(model, [st["board"] for st in group], [st["rep"] for st in group], mode, device, mcts)
            spent["A" if is_a else "B"] += time.time() - t_sel
            for st, (mv, depth) in zip(group, res):
                st["board"].push(mv)
                st["plies"] += 1
                if is_a and mode == "voc":
                    voc_depths.append(depth)
        rounds += 1
        if rounds % 10 == 0:
            n_done = sum(st["done"] for st in states)
            print(f"  ... lượt {rounds} | {n_done}/{games} ván xong | {time.time() - t0:.0f}s "
                  f"({(time.time() - t0) / rounds:.1f}s/lượt; A {mode_a} {spent['A']:.0f}s, B {mode_b} {spent['B']:.0f}s)",
                  flush=True)

    w = d = l = 0
    reasons: Dict[str, int] = {}
    pgn_games = []
    scores: Dict[int, float] = {}
    for st in states:
        g, board, a_is_white = st["g"], st["board"], st["a_white"]
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            d += 1
            scores[g] = 0.5
        elif (outcome.winner == chess.WHITE) == a_is_white:
            w += 1
            scores[g] = 1.0
        else:
            l += 1
            scores[g] = 0.0
        result = outcome.result() if outcome is not None else "*(ply cap)"
        reason = outcome.termination.name if outcome is not None else "PLY_CAP"
        if outcome is not None and outcome.winner is not None:
            reason += "_A_WIN" if (outcome.winner == chess.WHITE) == a_is_white else "_A_LOSS"
        reasons[reason] = reasons.get(reason, 0) + 1
        if pgn_out:
            game = chess.pgn.Game.from_board(board)
            game.headers["Event"] = "ChessWM Arena"
            game.headers["Round"] = str(g + 1)
            game.headers["White"] = f"{name_a} ({mode_a})" if a_is_white else f"{name_b} ({mode_b})"
            game.headers["Black"] = f"{name_b} ({mode_b})" if a_is_white else f"{name_a} ({mode_a})"
            game.headers["Result"] = outcome.result() if outcome is not None else "1/2-1/2"
            game.headers["Termination"] = reason if outcome is not None else "Adjudicated draw (ply cap)"
            if not openings:
                game.comment = "First 4 plies are random opening moves"
            pgn_games.append(game)
        print(f"  game {g + 1}/{total_games}: A plays {'White' if a_is_white else 'Black'} | {result} "
              f"({board.ply()} plies) | {reason}", flush=True)

    if pgn_out:
        with open(pgn_out, "w", encoding="utf-8") as f:
            for game in pgn_games:
                print(game, file=f, end="\n\n")
        print(f"Saved {len(pgn_games)} games to {pgn_out}", flush=True)

    for side, mode, srch in (("A", mode_a, search_a), ("B", mode_b, search_b)):
        if mode == "puct" and srch is not None:
            print(f"Search {side} (puct): {srch[1]['stats'].summary(spent[side])}", flush=True)

    MATCHES.append({
        "name_a": name_a, "name_b": name_b, "mode_a": mode_a, "mode_b": mode_b, "w": w, "d": d, "l": l,
        "reasons": reasons, "scores": scores, "seconds": time.time() - t0, "pgn": pgn_out,
        "search": {side: {**vars(srch[1]["stats"].s), "moves": srch[1]["stats"].moves, "spent": spent[side]}
                   for side, mode, srch in (("A", mode_a, search_a), ("B", mode_b, search_b))
                   if mode == "puct" and srch is not None},
    })
    elo, ci = elo_diff(w, d, l)
    extra = f" | avg_voc_depth={sum(voc_depths)/max(1,len(voc_depths)):.2f}" if voc_depths else ""
    print(f"[{mode_a} vs {mode_b}] {name_a} vs {name_b}: W={w} D={d} L={l} | Elo = {elo:+.1f} +/- {ci:.1f}{extra}"
          f" | {time.time() - t0:.0f}s")
    print("Lý do kết thúc: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])))
    return w, d, l


MATCHES: list = []  # kết quả từng trận của tiến trình này (ghi ra --result-json để tiến trình cha gộp)


def run_workers(args) -> list:
    """Chia các cặp ván cho --workers tiến trình (mỗi tiến trình một lõi CPU cho search, chung GPU) rồi gộp kết quả."""
    import shutil
    import subprocess
    import tempfile
    n = min(args.workers, max(1, (args.games + 1) // 2))
    tmp = tempfile.mkdtemp(prefix="arena_")
    argv, skip = [], False
    for a in sys.argv[1:]:  # bỏ các cờ mà tiến trình cha tự quản
        if skip:
            skip = False
            continue
        name = a.split("=")[0]
        if name in ("--workers", "--pgn-out", "--result-json", "--sf-workers"):
            skip = "=" not in a
            continue
        argv.append(a)
    ncpu = os.cpu_count() or 2
    sf_total = args.sf_workers or max(1, ncpu - n)  # chừa lõi cho search: Stockfish tính theo giây, thiếu CPU là yếu đi
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    procs, logs = [], []
    t0 = time.time()
    n_gpu = torch.cuda.device_count()
    for i in range(n):
        if n_gpu > 1:  # nhiều GPU (Kaggle T4 x2): chia đều tiến trình
            env["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
        log = open(os.path.join(tmp, f"log_{i}.txt"), "w", encoding="utf-8")
        cmd = [sys.executable, "-u", os.path.abspath(__file__), *argv, "--shard", f"{i}/{n}",
               "--pgn-out", os.path.join(tmp, f"g_{i}.pgn") if args.pgn_out else "",
               "--result-json", os.path.join(tmp, f"r_{i}.json"), "--sf-workers", str(max(1, sf_total // n))]
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**env, "PYTHONIOENCODING": "utf-8"}))
        logs.append(log)
    print(f"Arena: {args.games} ván chia cho {n} tiến trình (log: {tmp})", flush=True)
    try:
        last = t0
        while any(p.poll() is None for p in procs):
            time.sleep(1)
            for i, p in enumerate(procs):
                if p.poll() not in (None, 0):
                    with open(logs[i].name, encoding="utf-8", errors="replace") as f:
                        raise SystemExit(f"LỖI: tiến trình arena {i} (exit {p.returncode}):\n{f.read()[-3000:]}")
            if time.time() - last >= 120:
                last = time.time()
                with open(logs[0].name, encoding="utf-8", errors="replace") as f:
                    lines = f.read().strip().splitlines()
                print(f"  {last - t0:.0f}s | tiến trình 0: {lines[-1].strip() if lines else '...'}", flush=True)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        for f in logs:
            f.close()
    parts = []
    for i in range(n):
        with open(os.path.join(tmp, f"r_{i}.json"), encoding="utf-8") as f:
            parts.append(json.load(f))
    merged = []
    for ms in zip(*parts):
        m = {k: ms[0][k] for k in ("name_a", "name_b", "mode_a", "mode_b")}
        for k in ("w", "d", "l"):
            m[k] = sum(x[k] for x in ms)
        m["scores"] = {int(g): v for x in ms for g, v in x["scores"].items()}
        m["seconds"] = max(x["seconds"] for x in ms)
        m["reasons"] = {}
        for x in ms:
            for k, v in x["reasons"].items():
                m["reasons"][k] = m["reasons"].get(k, 0) + v
        m["search"] = {}
        for side in ms[0]["search"]:
            ss = [x["search"][side] for x in ms]
            m["search"][side] = {k: (max if k in ("max_depth", "spent") else sum)(s[k] for s in ss) for k in ss[0]}
        if args.pgn_out:
            level = ms[0]["pgn"].rsplit("_sf", 1)
            out = args.pgn_out
            if args.stockfish_elo:
                root, ext = os.path.splitext(out)
                out = f"{root}_sf{level[1].split('.')[0]}{ext or '.pgn'}"
            with open(out, "w", encoding="utf-8") as f:
                for x in ms:
                    with open(x["pgn"], encoding="utf-8") as g:
                        f.write(g.read())
            m["pgn"] = out
        merged.append(m)
        print_merged(m)
    shutil.rmtree(tmp, ignore_errors=True)
    if args.stockfish_elo:
        print_ladder([(int(m["name_b"].split("=")[1].rstrip("]")), m["w"], m["d"], m["l"]) for m in merged],
                     args.mode_a, args.sf_movetime)
    return merged


def match_pairs(scores: Dict[int, float]) -> list:
    return [0.5 * (scores[g] + scores[g + 1]) for g in scores if g % 2 == 0 and g + 1 in scores]


def print_merged(m: dict):
    elo, ci = elo_diff(m["w"], m["d"], m["l"])
    for side, s in m["search"].items():
        n = max(1, s["nodes"])
        print(f"Search {side} (puct): {s['moves']} nước | {s['nodes'] / max(s['spent'], 1e-9):.0f} nodes/s (tổng) | độ sâu TB "
              f"{s['depth_sum'] / n:.1f}, max {s['max_depth']} | GPU {s['gpu_evals'] / n:.0%}, cache {s['cache_hits'] / n:.0%}")
    print(f"[{m['mode_a']} vs {m['mode_b']}] {m['name_a']} vs {m['name_b']}: W={m['w']} D={m['d']} L={m['l']} | "
          f"Elo = {elo:+.1f} +/- {pair_ci(match_pairs(m['scores'])):.1f} (theo cặp; theo ván ±{ci:.1f}) | {m['seconds']:.0f}s")
    print("Lý do kết thúc: " + ", ".join(f"{k}={v}" for k, v in sorted(m["reasons"].items(), key=lambda x: -x[1])), flush=True)


def rating_from_ladder(results) -> Tuple[float, float]:
    """Elo ước lượng (MLE, mô hình logistic) từ kết quả với nhiều đối thủ có Elo đã biết.
    results: [(elo_đối_thủ, W, D, L)]. Trả (elo, ±95%)."""
    def grad(r):
        g, h = 0.0, 0.0
        for e, w, d, l in results:
            n = w + d + l
            p = 1.0 / (1.0 + 10.0 ** ((e - r) / 400.0))
            g += (w + 0.5 * d) - n * p
            h += n * p * (1.0 - p)
        return g, h
    lo, hi = -1000.0, 5000.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if grad(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    info = grad(r)[1] * (math.log(10) / 400.0) ** 2
    return r, 1.96 / math.sqrt(max(info, 1e-9))


class PuctStats:
    """Cộng dồn thống kê search của một bên qua cả trận."""

    def __init__(self):
        self.s = SearchStats()
        self.moves = 0
        self.searched = 0
        self.sources: Dict[str, int] = {}

    def merge_all(self, results):
        for rr in results:
            self.moves += 1
            self.sources[rr.source] = self.sources.get(rr.source, 0) + 1
            if rr.source == "search":
                self.searched += 1
                self.s.merge(rr.stats)

    def summary(self, seconds_spent: float) -> str:
        s, n = self.s, max(1, self.searched)
        leaf_like = max(1, s.nodes)
        return (f"{self.moves} nước ({self.sources}) | {s.nodes / n:.0f} nodes/nước | "
                f"{s.nodes / max(seconds_spent, 1e-9):.0f} nodes/s (cả bên, mọi ván song song) | "
                f"độ sâu TB {s.depth_sum / leaf_like:.1f}, max {s.max_depth} | GPU {s.gpu_evals / leaf_like:.0%}, "
                f"cache {s.cache_hits / leaf_like:.0%}, chính xác (terminal+TB) {s.terminal_hits / leaf_like:.0%}, "
                f"TB {s.tb_hits} | va chạm {s.collisions}")


class LeafDump:
    """Ghi mẫu lá (theo tỉ lệ) và mọi thế gốc ra JSONL để chấm bằng Stockfish (scripts/leaf_value_mae.py)."""

    def __init__(self, path: str, rate: float, seed: int = 0):
        self.f = open(path, "a", encoding="utf-8")
        self.rate = rate
        self.rng = random.Random(seed)
        self.n_leaf = self.n_root = 0

    def sample(self) -> bool:
        return self.rng.random() < self.rate

    def __call__(self, info, v: float):
        fen, quiet, moves = info
        self.f.write(json.dumps({"kind": "leaf", "fen": fen, "moves": moves, "v": round(v, 5), "quiet": quiet}) + "\n")
        self.n_leaf += 1

    def log_root(self, board: chess.Board, rr):
        if rr.source != "search":
            return
        legal = list(board.legal_moves)
        self.f.write(json.dumps({"kind": "root", "fen": board.fen(), "moves": [m.uci() for m in board.move_stack],
                                 "v": round(rr.root_v_raw, 5), "q": round(rr.root_q, 5), "quiet": is_quiet(board, legal),
                                 "move": rr.move.uci()}) + "\n")
        self.n_root += 1

    def close(self):
        self.f.close()
        print(f"Leaf dump: {self.n_leaf} lá + {self.n_root} gốc", flush=True)


def make_search(args, side: str, model, device):
    """Tạo (GroundedPUCT, budget) cho bên `side` nếu mode của bên đó là puct."""
    if getattr(args, f"mode_{side}") != "puct":
        return None
    nodes = getattr(args, f"nodes_{side}") or None
    movetime = getattr(args, f"movetime_{side}") or None
    if movetime:
        nodes = None  # thời gian là ngân sách chính
        if (args.parallel_games or args.games) > 1:
            print(f"Lưu ý: --movetime-{side} {movetime}s chia GPU/CPU cho {args.parallel_games or args.games} ván song song "
                  f"=> mỗi nước được ít hơn {movetime}s tính toán riêng. Thời gian công bằng thật: --parallel-games 1.",
                  flush=True)
    logger = None
    if args.leaf_dump and side == "a":
        logger = LeafDump(args.leaf_dump, args.leaf_dump_rate)
    own = {k: float(v) for k, v in (x.split("=") for x in getattr(args, f"search_{side}").split(",") if x)}
    if isinstance(model, V5Player):
        if set(own) - {"c_puct", "fpu", "policy_temp", "q_init", "light", "memory", "reflex", "forget", "anchor", "root_c"}:
            raise SystemExit(f"--search-{side} (v5): chỉ nhận c_puct, fpu, policy_temp, q_init, light, memory, reflex, forget, anchor, root_c")
        prm = {"c_puct": args.c_puct, "fpu": args.fpu, "policy_temp": args.policy_temp, "q_init": 0.5, "light": 2.0, "memory": 0.0, "reflex": 5.0, "forget": 8.0, **own}
        n_par = args.parallel_games or args.games  # mọi ván song song: batch GPU tối đa = số ván x vl_batch
        srch = V5Searcher(model.path, device, args.vl_batch, args.syzygy, prm, max_batch=n_par * args.vl_batch)
        print(f"Search {side.upper()}: v5 {'Rust' if srch.pool is not None else 'Python'} | {prm} | "
              f"{f'{nodes} nodes' if nodes else f'{movetime}s'}/nước", flush=True)
        return srch, {"nodes": nodes, "movetime": movetime, "stats": PuctStats()}
    if set(own) - {"c_puct", "fpu_reduction", "policy_temp"}:
        raise SystemExit(f"--search-{side}: chỉ nhận c_puct, fpu_reduction, policy_temp")
    prm = {"c_puct": args.c_puct, "fpu_reduction": args.fpu, "policy_temp": args.policy_temp, **own}
    srch = GroundedPUCT(model, device, vl_batch=args.vl_batch, **prm, syzygy_path=args.syzygy, leaf_logger=logger,
                        rounds=getattr(args, f"rounds_{side}"), wdl_mix=getattr(args, f"wdl_mix_{side}"),
                        backend=args.search_backend, rethink=getattr(args, f"rethink_{side}"))
    msg = srch.pick_precision()
    if getattr(args, f"net_{side}"):
        from chess_wm.leela import LeelaNet
        if srch.pool is None:
            raise SystemExit("--net-a/b cần search Rust")
        LeelaNet.from_env().plug(srch, getattr(args, f"net_{side}"))
        print(f"Search {side.upper()} dùng {getattr(args, f'net_{side}')}", flush=True)
    if msg:
        print(msg, flush=True)
    print(f"Search {side.upper()}: {'Rust' if srch.pool is not None else 'Python'} | Brain {srch.rounds} vòng | "
          f"WDL mix {srch.wdl_mix} | {prm} | nghĩ lại: {srch.rethink_play or 'không'} | {f'{nodes} nodes' if nodes else f'{movetime}s'}/nước", flush=True)
    return srch, {"nodes": nodes, "movetime": movetime, "stats": PuctStats()}


def run_stockfish_ladder(args, model_a, arch_a, device, openings=None, shard=(0, 1)):
    elos = [int(x) for x in str(args.stockfish_elo).split(",") if x.strip()]
    workers = args.sf_workers or max(1, min(16, (os.cpu_count() or 2) - 1))
    name_a = f"A[{arch_a}:{os.path.basename(args.ckpt_a)}]"
    print(f"Stockfish: {args.stockfish_path} | movetime {args.sf_movetime}s | {workers} engine song song", flush=True)
    results = []
    search_a = make_search(args, "a", model_a, device)
    for elo in elos:
        if search_a is not None:
            search_a[1]["stats"] = PuctStats()  # thống kê search riêng cho từng mức Elo
        sf = StockfishPlayer(args.stockfish_path, elo, args.sf_movetime, workers)
        name_b = f"B[Stockfish UCI_Elo={sf.elo}]"
        pgn = None
        if args.pgn_out:
            root, ext = os.path.splitext(args.pgn_out)
            pgn = f"{root}_sf{sf.elo}{ext or '.pgn'}"
        print(f"\n=== {name_a} ({args.mode_a}) vs {name_b}, {args.games} ván ===", flush=True)
        try:
            w, d, l = play_match(model_a, sf, args.mode_a, "stockfish", args.games, args.sims_a, 0, device,
                                 name_a=name_a, name_b=name_b, pgn_out=pgn, max_plies=args.max_plies,
                                 search_a=search_a, parallel_games=args.parallel_games, openings=openings, shard=shard)
        finally:
            sf.close()
        diff, ci = elo_diff(w, d, l)
        print(f">>> Với Stockfish {sf.elo}: điểm {(w + 0.5 * d) / max(1, w + d + l):.0%} => hiệu suất ≈ {sf.elo + diff:.0f} "
              f"(±{ci:.0f})", flush=True)
        results.append((sf.elo, w, d, l))
    if search_a is not None and search_a[0].leaf_logger is not None:
        search_a[0].leaf_logger.close()
    print_ladder(results, args.mode_a, args.sf_movetime)


def print_ladder(results, mode_a: str, sf_movetime: float):
    r, ci = rating_from_ladder(results)
    print("\n==================== ELO ƯỚC LƯỢNG ====================")
    for e, w, d, l in results:
        print(f"  vs Stockfish {e}: W={w} D={d} L={l}")
    print(f"  => Model ({mode_a}) ≈ {r:.0f} ± {ci:.0f} Elo (thang UCI_Elo của Stockfish, movetime {sf_movetime}s)")
    if all(w + 0.5 * d >= (w + d + l) - 0.5 for _, w, d, l in results) or all(w + 0.5 * d <= 0.5 for _, w, d, l in results):
        print("  Cảnh báo: thắng/thua gần trắng mọi mức => ước lượng không tin cậy, hãy thêm mức Elo cao/thấp hơn.")


def _write_results(args):
    if args.result_json:
        with open(args.result_json, "w", encoding="utf-8") as f:
            json.dump(MATCHES, f)


def main():
    p = argparse.ArgumentParser(description="Chess World Model v4.1 Arena (v4 vs v4, or v4 vs v3.1)")
    p.add_argument("--ckpt-a", type=str, default=DEFAULT_CKPT_V4)
    p.add_argument("--ckpt-b", type=str, default=DEFAULT_CKPT_V3)
    p.add_argument("--arch-a", type=str, default="auto", choices=["auto", "v3", "v4", "v5"])
    p.add_argument("--arch-b", type=str, default="auto", choices=["auto", "v3", "v4", "v5"])
    p.add_argument("--mode-a", type=str, default="0-search", choices=["0-search", "voc", "mcts", "puct"])
    p.add_argument("--mode-b", type=str, default="0-search", choices=["0-search", "voc", "mcts", "puct"])
    p.add_argument("--voc-config-a", type=str, default=None)
    p.add_argument("--voc-config-b", type=str, default=None)
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--sims-a", type=int, default=32)
    p.add_argument("--sims-b", type=int, default=32)
    p.add_argument("--pgn-out", type=str, default="arena_games.pgn", help="Write all games as PGN ('' to disable)")
    p.add_argument("--max-plies", type=int, default=400, help="Quá số nửa nước này mà chưa xong => xử hòa")
    p.add_argument("--stockfish-elo", type=str, default=None,
                   help="Đấu với Stockfish giới hạn Elo thay vì --ckpt-b, vd '1500,1800,2100' (thang nhiều mức)")
    p.add_argument("--stockfish-path", type=str, default=None)
    p.add_argument("--sf-movetime", type=float, default=0.1, help="Giây suy nghĩ mỗi nước của Stockfish")
    p.add_argument("--sf-workers", type=int, default=0, help="Số engine Stockfish song song (0 = số CPU - 1)")
    # --- G1: grounded MCTS-PUCT (mode puct) ---
    p.add_argument("--nodes-a", type=int, default=800, help="puct: số lá mỗi nước (bị bỏ qua nếu có --movetime-a)")
    p.add_argument("--nodes-b", type=int, default=800)
    p.add_argument("--movetime-a", type=float, default=0.0, help="puct: giây mỗi nước (0 = dùng --nodes-a)")
    p.add_argument("--movetime-b", type=float, default=0.0)
    p.add_argument("--c-puct", type=float, default=1.75)
    p.add_argument("--fpu", type=float, default=0.15, help="FPU reduction (đơn vị xác suất thắng)")
    p.add_argument("--vl-batch", type=int, default=32, help="Số lá mỗi cây gom (virtual loss) trước mỗi lượt GPU")
    p.add_argument("--policy-temp", type=float, default=1.0, help="Nhiệt độ softmax của prior policy")
    p.add_argument("--rounds-a", type=int, default=1, help="G3: số vòng suy nghĩ của Brain (puct và 0-search)")
    p.add_argument("--rounds-b", type=int, default=1)
    p.add_argument("--wdl-mix-a", type=float, default=0.0, help="G3: phần value lấy từ head Thắng/Hòa/Thua (0..1)")
    p.add_argument("--wdl-mix-b", type=float, default=0.0)
    p.add_argument("--rethink-a", type=str, default="", help="G4: checkpoint module nghĩ lại sau khi tính (chess_wm/rethink.py)")
    p.add_argument("--rethink-b", type=str, default="")
    p.add_argument("--net-a", default="", choices=["", "leela", "leela-policy", "leela-value"],
                   help="Nghiên cứu: thay cả mạng / chỉ policy / chỉ value bằng mạng Leela (chess_wm/leela.py, biến LEELA_ONNX, LEELA_INDEX)")
    p.add_argument("--net-b", default="", choices=["", "leela", "leela-policy", "leela-value"])
    p.add_argument("--search-a", type=str, default="", help="Thông số search riêng của một bên, vd c_puct=1.2,fpu_reduction=0.3,policy_temp=1.4")
    p.add_argument("--search-b", type=str, default="")
    p.add_argument("--search-backend", default="auto", choices=["auto", "rust", "python"],
                   help="auto = Rust nếu đã build chess_wm_loader >= 4.3.0 (không cần --workers)")
    p.add_argument("--syzygy", type=str, default=None, help="Thư mục Syzygy (≤5 quân, scripts/download_syzygy.py)")
    p.add_argument("--parallel-games", type=int, default=0, help="Số ván chạy cùng lúc (0 = tất cả)")
    p.add_argument("--leaf-dump", type=str, default=None, help="JSONL: mẫu lá + thế gốc của bên A (puct) để đo MAE value")
    p.add_argument("--leaf-dump-rate", type=float, default=0.02, help="Tỉ lệ lá được ghi")
    p.add_argument("--no-contempt", action="store_true",
                   help="Tắt luật né lặp/50 nước khi đang thắng (đo model 'trần', như các trận trước)")
    p.add_argument("--openings", type=str, default="random",
                   help="random = 4 nửa nước ngẫu nhiên (các mốc cũ) | book = 1000 khai cuộc cân bằng | file .epd")
    p.add_argument("--workers", type=int, default=1,
                   help="Chia ván cho N tiến trình: đo nhanh hơn nhiều vì search bị giới hạn bởi một lõi CPU. "
                        "Chỉ dùng với ngân sách theo --nodes, không dùng với --movetime")
    p.add_argument("--result-json", type=str, default=None, help="Ghi kết quả trận ra JSON")
    p.add_argument("--shard", type=str, default="0/1", help=argparse.SUPPRESS)
    args = p.parse_args()

    global CONTEMPT
    CONTEMPT = not args.no_contempt
    openings = None
    if args.openings != "random":
        from chess_wm.openings import load_openings
        openings = load_openings(args.openings)
        if args.games > 2 * len(openings):
            p.error(f"--games {args.games} > 2 x {len(openings)} khai cuộc: model tất định nên ván sẽ lặp lại y hệt")
    if args.workers > 1:
        if args.movetime_a or args.movetime_b:
            p.error("--workers không dùng với --movetime (các tiến trình tranh CPU/GPU); dùng --nodes-a/--nodes-b")
        if args.leaf_dump:
            p.error("--workers không dùng với --leaf-dump")
        res = run_workers(args)
        if args.result_json:
            with open(args.result_json, "w", encoding="utf-8") as f:
                json.dump(res, f)
        return
    shard = tuple(int(x) for x in args.shard.split("/"))
    if shard[1] > 1:
        torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, arch_a = load_player(args.ckpt_a, args.arch_a, device, voc_json=args.voc_config_a)
    model_a.play_rounds = args.rounds_a
    if args.stockfish_elo:
        import shutil
        args.stockfish_path = args.stockfish_path or shutil.which("stockfish") or "/usr/games/stockfish"
        if arch_a == "v3" and args.mode_a != "0-search":
            args.mode_a = "0-search"
        run_stockfish_ladder(args, model_a, arch_a, device, openings, shard)
        _write_results(args)
        return
    model_b, arch_b = load_player(args.ckpt_b, args.arch_b, device, voc_json=args.voc_config_b)
    model_b.play_rounds = args.rounds_b
    for arch, side in ((arch_a, "a"), (arch_b, "b")):
        if arch == "v5" and getattr(args, f"mode_{side}") != "puct":
            print(f"Note: v5 bên {side.upper()} chỉ chơi bằng search: dùng --mode-{side} puct", flush=True)
            setattr(args, f"mode_{side}", "puct")
        if arch == "v3" and getattr(args, f"mode_{side}") != "0-search":
            print(f"Note: v3 model on side {side.upper()} supports only 0-search; using --mode-{side} 0-search")
            setattr(args, f"mode_{side}", "0-search")

    name_a = f"A[{arch_a}:{os.path.basename(args.ckpt_a)}]"
    name_b = f"B[{arch_b}:{os.path.basename(args.ckpt_b)}]"
    print(f"Arena: {name_a} ({args.mode_a}) vs {name_b} ({args.mode_b}), {args.games} games, swapped colors", flush=True)
    search_a = make_search(args, "a", model_a, device)
    search_b = make_search(args, "b", model_b, device)
    play_match(
        model_a, model_b, args.mode_a, args.mode_b, args.games, args.sims_a, args.sims_b, device,
        name_a=name_a, name_b=name_b, pgn_out=args.pgn_out or None, max_plies=args.max_plies,
        search_a=search_a, search_b=search_b, parallel_games=args.parallel_games, openings=openings, shard=shard,
    )
    _write_results(args)
    if search_a is not None and search_a[0].leaf_logger is not None:
        search_a[0].leaf_logger.close()


if __name__ == "__main__":
    main()
