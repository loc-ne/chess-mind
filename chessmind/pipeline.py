"""Training step split so that the GPU never waits for chess logic.

`prepare_batch` runs in background CPU threads: it decodes records, generates moves, mirrors boards and builds
the child
positions needed by the auxiliary losses. `compute_loss` then needs exactly one trunk pass with gradients and
one EMA pass:
  * mirrored positions (consistency loss) are appended to the main batch;
  * null-move positions (opponent threats) and child positions (Bellman backup) share a single EMA pass.
"""

from __future__ import annotations

import collections
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from .action_space import flip_square
from .chess_ops import extract_all_batch, extract_attack_bitmasks, step_batch_positions
from .features import build_features, mirror_batch_gpu
from .layers import GROUP_OF_PIECE, N_GROUPS
from .losses import bellman_schedule_weight, mirror_cons_schedule_weight, mirror_consistency_loss
from .t80 import unpack_ctx

MOVE_KEYS = ("move_aid", "move_src", "move_dst", "move_mask", "move_feats")
INPUT_KEYS = ("board", "castling", "ep", "check", "hist_boards", "rep_bits", "nhist", "atk_bits", *MOVE_KEYS)
_SWAP_COLOURS = torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=torch.uint8)
_FLIP_RANKS = torch.tensor([flip_square(i) for i in range(64)])
_GROUPS = torch.tensor(GROUP_OF_PIECE)


def count_groups(board: torch.Tensor, n_extra: int) -> list:
    """Tokens per square type, counted on the CPU so that sort_tokens needs no GPU sync."""
    return torch.bincount(_GROUPS[board.long()].flatten(), minlength=N_GROUPS).tolist() + [len(board) * n_extra]


def _null_move(b: dict, limit: int):
    """The same positions with the opponent to move, as if we had passed. Positions in check are skipped."""
    idx = torch.nonzero(b["check"][:limit] == 0).squeeze(-1)
    if not len(idx):
        return None
    n = len(idx)
    board = _SWAP_COLOURS[b["board"][idx].long()][:, _FLIP_RANKS]
    castling = b["castling"][idx][:, [2, 3, 0, 1]]
    flags = sum(castling[:, i] << i for i in range(4)).to(torch.uint8)
    ep, check = torch.full((n,), 8, dtype=torch.uint8), torch.zeros(n, dtype=torch.uint8)
    x = extract_all_batch(board, flags, ep, max_moves=256, with_concepts=False)
    inputs = dict(
        board=board,
        castling=castling,
        ep=ep,
        check=check,
        hist_boards=torch.zeros((n, 7, 64), dtype=torch.uint8),
        rep_bits=torch.zeros(n, 8),
        nhist=torch.zeros(n, dtype=torch.uint8),
        atk_bits=x["atk_bits"],
    )
    return idx, inputs, {k: x[k] for k in MOVE_KEYS}


def _children(b: dict, n: int, k: int):
    """Positions after the k best labelled moves of the first n positions, with exact values for finished games."""
    target = torch.zeros((n, 1858))
    target.scatter_add_(1, b["aids"][:n].clamp(min=0), b["pi"][:n] * (b["aids"][:n] >= 0).float())
    mask = b["move_mask"][:n]
    score = target.gather(1, b["move_aid"][:n].clamp(0, 1857)).masked_fill(~mask, -1e9)
    k = min(k, score.shape[1])
    pos = torch.topk(score, k, dim=-1).indices
    rep = torch.arange(n).repeat_interleave(k)
    child = step_batch_positions(
        *(b[key][rep] for key in ("board", "flags", "ep", "hist_boards", "rep_byte", "nhist")),
        b["move_aid"][:n].gather(1, pos).reshape(-1),
    )
    valid, term = mask.gather(1, pos).reshape(-1), child["term_flag"]
    q = torch.zeros((n * k, 3))
    q[(term == 1) & valid] = torch.tensor([1.0, 0.0, 0.0])  # checkmate
    q[(term == 2) & valid] = torch.tensor([0.0, 1.0, 0.0])  # draw
    live = torch.nonzero((term == 0) & valid).squeeze(-1)
    board, flags, ep = child["board"][live], child["flags"][live], child["ep"][live]
    inputs = dict(
        board=board,
        castling=torch.stack([(flags >> i) & 1 for i in range(4)], -1),
        ep=ep,
        check=(flags >> 4) & 1,
        hist_boards=child["hist"][live],
        rep_bits=torch.stack([((child["rep"][live] >> i) & 1).float() for i in range(8)], -1),
        nhist=child["nhist"][live],
        atk_bits=extract_attack_bitmasks(board, flags, ep),
    )
    return dict(pos=pos, q=q, live=live, ok=valid.view(n, k) & (term.view(n, k) != 255)), inputs


def prepare_batch(
    raw,
    step: int,
    cfg,
    *,
    q_mix: float,
    total_steps: int,
    seed: int,
    w_bellman: float,
    bellman_start: float,
    w_mirror: float,
    bellman_frac: float = 0.125,
    bellman_k: int = 3,
) -> dict:
    """CPU only. Random choices depend on (seed, step) alone, so a resumed run sees exactly the same data."""
    b = unpack_ctx(raw, q_mix=q_mix)
    b.update(extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=True))
    B, every, n_extra = len(raw), max(1, cfg.aux_every), 1 + cfg.num_registers
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    b, _ = mirror_batch_gpu(b, flip_mask=torch.rand(B, generator=g) < 0.5)
    out, inputs = {"B": B}, {k: b[k] for k in INPUT_KEYS}

    # Mirror consistency: append left-right mirrored copies of positions without castling rights
    if mirror_cons_schedule_weight(step, total_steps, w_mirror) > 0.0 and step % every == every - 1:
        sel = torch.nonzero(b["castling"].sum(-1) == 0).squeeze(-1)[: max(1, B // 10)]
        if len(sel):
            flipped, _ = mirror_batch_gpu(
                {k: b[k][sel] for k in INPUT_KEYS}, flip_mask=torch.ones(len(sel), dtype=torch.bool)
            )
            inputs, out["mirror_idx"] = {k: torch.cat([inputs[k], flipped[k]]) for k in INPUT_KEYS}, sel
    out["inputs"] = inputs
    out["labels"] = {k: v for k, v in b.items() if k not in INPUT_KEYS and k not in ("rep_byte", "flags")}
    if cfg.typed_ffn:
        out["group_sizes"] = count_groups(inputs["board"], n_extra)

    # Positions for the EMA pass: null moves first (they need a policy), then children (WDL only)
    parts, out["n_null"] = [], 0
    if step % every == 0:
        null = _null_move(b, max(1, B // 5))
        if null is not None:
            out["null_idx"], x, out["null_moves"] = null
            parts.append(x)
            out["n_null"] = len(out["null_idx"])
        if bellman_schedule_weight(step, total_steps, w_bellman, bellman_start) > 0.0:
            out["children"], x = _children(b, max(1, int(B * bellman_frac)), bellman_k)
            parts.append(x)
    if parts:
        out["ema"] = {k: torch.cat([p[k].to(parts[0][k].dtype) for p in parts]) for k in parts[0]}
        if cfg.typed_ffn:
            out["ema_group_sizes"] = count_groups(out["ema"]["board"], n_extra)
    return out


def _map(x, f):
    return {k: _map(v, f) for k, v in x.items()} if isinstance(x, dict) else f(x) if torch.is_tensor(x) else x


class Prefetcher:
    """Prepares batches in several threads and yields them in order."""

    def __init__(self, stream, start: int, stop: threading.Event, pin: bool, workers: int = 5, depth: int = 10, **kw):
        self.stream, self.start, self.stop, self.pin, self.workers, self.depth, self.kw = (
            stream,
            start,
            stop,
            pin,
            workers,
            depth,
            kw,
        )
        self.wait_seconds = 0.0  # time the training loop spent waiting for data

    def _prepare(self, raw, step):
        return _map(prepare_batch(raw, step, **self.kw), lambda t: t.contiguous().pin_memory() if self.pin else t)

    def __iter__(self):
        queue, step = collections.deque(), self.start
        with ThreadPoolExecutor(self.workers) as pool:
            while not self.stop.is_set():
                while len(queue) < self.depth:
                    queue.append(pool.submit(self._prepare, next(self.stream), step))
                    step += 1
                t = time.perf_counter()
                batch = queue.popleft().result()
                self.wait_seconds += time.perf_counter() - t
                yield batch


def _planes(x: dict, dropout: float, training: bool) -> dict:
    sq_cur, sq_hist, rule = build_features(
        x["board"],
        x["castling"],
        x["ep"],
        x["check"],
        hist_boards=x["hist_boards"],
        rep_bits=x["rep_bits"],
        nhist=x["nhist"],
        history_dropout=dropout,
        training=training,
    )
    return dict(sq_cur=sq_cur, sq_hist=sq_hist, rule_feats=rule, atk_bits=x["atk_bits"])


def compute_loss(model, ema, criterion, batch: dict, step: int, total_steps: int, *, cast, w_mirror: float, device):
    """Returns (loss, logs). Logs stay on the GPU: reading them here would stall the CPU."""
    cfg, g = model.cfg, _map(batch, lambda t: t.to(device, non_blocking=True))
    every = float(max(1, cfg.aux_every))
    null_policy = bellman = None
    if "ema" in g:
        with torch.no_grad(), cast():
            o = ema(
                **_planes(g["ema"], 0.0, False),
                group_sizes=g.get("ema_group_sizes"),
                n_policy=g["n_null"],
                **g.get("null_moves", {}),
            )
        if g["n_null"]:
            null_policy = F.softmax(o["policy_logits"].float(), -1)
        if "children" in g:
            c = g["children"]
            # the child is evaluated from the opponent's side, hence the flip
            q = c["q"].scatter(
                0, c["live"].unsqueeze(-1).expand(-1, 3), F.softmax(o["wdl_logits"].float(), -1).flip(-1)
            )
            bellman = (c["pos"], q.view(*c["pos"].shape, 3), c["ok"])

    x, B = g["inputs"], g["B"]
    criterion.aux_scale = every
    with cast():
        out = model(
            **_planes(x, cfg.history_dropout, True),
            return_aux=True,
            group_sizes=g.get("group_sizes"),
            **{k: x[k] for k in MOVE_KEYS},
        )
    main = {k: v[:B] for k, v in out.items()}
    targets = {**{k: v[:B] for k, v in x.items()}, **g["labels"]}
    loss, logs = criterion(
        main, targets, step, total_steps, null_policy=null_policy, null_idx=g.get("null_idx"), bellman_batch=bellman
    )
    if "mirror_idx" in g:
        i = g["mirror_idx"]
        l_mirror = every * mirror_consistency_loss(
            out["policy_logits"][i], out["wdl_logits"][i], out["policy_logits"][B:], out["wdl_logits"][B:]
        )
        loss = loss + mirror_cons_schedule_weight(step, total_steps, w_mirror) * l_mirror
        logs["mirror"] = l_mirror.detach()
    return loss, logs
