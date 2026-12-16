"""
[I] Full Leela V6/V7 Streaming Shard Builder for V5:
  - Builds REC_CTX (474B) shards with exact `in_check`, `ep`, `deblunder` (V6), `hist(7)`, `fut(8/16/32)`, `nxt(4)`.
  - With `--export-960-dir DIR`: extracts Chess960/DFRC positions with `castling == 0` instead of discarding them.
"""
from __future__ import annotations
import argparse
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.action_space import MOVE_TO_ACTION_ID  # noqa: E402
from chess_v5.t80 import FUT, REC_CTX, TOP, pack_nibble_boards  # noqa: E402

BASE = "https://storage.lczero.org/files/training_data/"
SOURCES = {
    "test80": ["test80"],
    "test91": ["test91"],
    "bt4": ["cleanvisits-bt4tf13g-v7op1", "k2hybrid-bt4tf13g-v7op1"],
}
NET_ERR = (OSError, EOFError, http.client.HTTPException)
TICK = float(os.environ.get("T80_TICK", 30))

V6 = np.dtype([
    ("version", "<u4"), ("fmt", "<u4"), ("pi", "<f4", 1858), ("planes", "u1", (104, 8)),
    ("castle", "u1", 4), ("stm", "u1"), ("r50", "u1"), ("inv", "u1"), ("dummy", "u1"),
    ("root_q", "<f4"), ("best_q", "<f4"), ("root_d", "<f4"), ("best_d", "<f4"), ("root_m", "<f4"), ("best_m", "<f4"),
    ("plies_left", "<f4"), ("result_q", "<f4"), ("result_d", "<f4"), ("played_q", "<f4"), ("played_d", "<f4"), ("played_m", "<f4"),
    ("orig_q", "<f4"), ("orig_d", "<f4"), ("orig_m", "<f4"), ("visits", "<u4"), ("played_idx", "<u2"), ("best_idx", "<u2"),
    ("kld", "<f4"), ("q_st", "<f4"),
])
V7 = np.dtype(V6.descr + [("d_st", "<f4"), ("opp_idx", "<u2"), ("next_idx", "<u2"), ("rsv", "<f4", 8)])


def _leela_moves() -> List[str]:
    name = lambda r, f: "abcdefgh"[f] + str(r + 1)
    out = []
    for s in range(64):
        r, f = divmod(s, 8)
        for d in range(64):
            dr, df = abs(d // 8 - r), abs(d % 8 - f)
            if s != d and (dr == 0 or df == 0 or dr == df or {dr, df} == {1, 2}):
                out.append(name(r, f) + name(*divmod(d, 8)))
    out += [name(6, f) + name(7, g) + p for f in range(8) for g in range(max(0, f - 1), min(8, f + 2)) for p in "qrb"]
    return out


def _tables():
    src, dst, plain, knight = (np.zeros(1858, np.int64) for _ in range(4))
    for i, u in enumerate(_leela_moves()):
        s, d = (ord(u[0]) - 97) + 8 * (int(u[1]) - 1), (ord(u[2]) - 97) + 8 * (int(u[3]) - 1)
        src[i], dst[i] = s, d
        plain[i] = MOVE_TO_ACTION_ID[(s, d, {"": 0, "q": 0, "b": 2, "r": 3}[u[4:]])]
        knight[i] = MOVE_TO_ACTION_ID.get((s, d, 1), -1) if len(u) == 4 else -1
    return src, dst, plain, knight


_SRC, _DST, _PLAIN, _KNIGHT = _tables()
_OO, _OOO = MOVE_TO_ACTION_ID[(4, 6, 0)], MOVE_TO_ACTION_ID[(4, 2, 0)]


def to_aid(board: np.ndarray, ix: np.ndarray) -> np.ndarray:
    s, d, a = _SRC[ix], _DST[ix], _PLAIN[ix]
    pc, to = np.take_along_axis(board, s, 1), np.take_along_axis(board, d, 1)
    a = np.where((pc == 1) & (_KNIGHT[ix] >= 0), _KNIGHT[ix], a)
    return np.where((pc == 6) & (to == 4), np.where(d == 7, _OO, _OOO), a)


def _rays():
    ray, kn = np.full((64, 8, 7), 64), np.full((64, 8), 64)
    for s in range(64):
        r, f = divmod(s, 8)
        for k, (a, b) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))):
            for n in range(1, 8):
                if 0 <= r + a * n < 8 and 0 <= f + b * n < 8:
                    ray[s, k, n - 1] = (r + a * n) * 8 + f + b * n
        for k, (a, b) in enumerate(((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2))):
            if 0 <= r + a < 8 and 0 <= f + b < 8:
                kn[s, k] = (r + a) * 8 + f + b
    return ray, kn


_RAY, _KN = _rays()


def in_check(board: np.ndarray) -> np.ndarray:
    n = len(board)
    b = np.concatenate([board, np.full((n, 1), 255, np.uint8)], 1)
    k, ar = (board == 6).argmax(1), np.arange(n)
    p = b[ar[:, None, None], _RAY[k]]
    first = np.take_along_axis(p, (p != 0).argmax(2)[..., None], 2)[..., 0]
    hit = ((first[:, :4] == 10) | (first[:, :4] == 11)).any(1) | ((first[:, 4:] == 9) | (first[:, 4:] == 11)).any(1)
    return hit | (b[ar[:, None], _KN[k]] == 8).any(1) | (p[:, 4:6, 0] == 7).any(1)


def to_chess(board: np.ndarray, castling=(0, 0, 0, 0), ep: int = 8) -> chess.Board:
    b = chess.Board(None)
    for s in np.flatnonzero(board):
        c = int(board[s]) - 1
        b.set_piece_at(int(s), chess.Piece(c % 6 + 1, c < 6))
    b.castling_rights = sum(m for m, on in zip((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8), castling) if on)
    b.ep_square = 40 + ep if ep < 8 else None
    return b


def _ep(board: np.ndarray, prev_opp_pawn: np.ndarray, prev_empty: np.ndarray) -> np.ndarray:
    jump = (board[:, 32:40] == 7) & (board[:, 48:56] != 7) & prev_opp_pawn[:, 48:56] & ~prev_opp_pawn[:, 32:40] & ~prev_empty[:, None]
    own = board[:, 32:40] == 1
    near = np.zeros_like(own)
    near[:, 1:] |= own[:, :-1]
    near[:, :-1] |= own[:, 1:]
    cand = jump & near
    out = np.full(len(board), 8, np.uint8)
    for i in np.flatnonzero(cand.any(1)):
        f = int(cand[i].argmax())
        if to_chess(board[i], ep=f).has_legal_en_passant():
            out[i] = f
    return out


def decode_planes(planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    bits = np.unpackbits(planes[:, :26], axis=-1).reshape(len(planes), 26, 64).astype(bool)
    board = np.zeros((len(planes), 64), np.uint8)
    for c in range(12):
        board[bits[:, c]] = c + 1
    return board, _ep(board, bits[:, 13 + 6], ~bits[:, 13:25].any((1, 2)))


def deblunder(g: np.ndarray, thr: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    zq, zd = g["result_q"].astype(np.float32).copy(), g["result_d"].astype(np.float32).copy()
    bad = g["best_q"] - g["played_q"] > thr
    q = d = None
    for i in range(len(g) - 1, -1, -1):
        if q is not None:
            q = -q
        if bad[i]:
            q, d = float(g["best_q"][i]), float(g["best_d"][i])
        if q is not None:
            zq[i], zd[i] = q, d
    return zq, zd


def read_game(gz: bytes) -> np.ndarray:
    raw = zlib.decompressobj(31).decompress(gz, 100_000_000)
    ver = int.from_bytes(raw[:4], "little") if len(raw) >= 4 else 0
    dt = {6: V6, 7: V7}.get(ver)
    if dt is None or len(raw) % dt.itemsize:
        raise ValueError(f"bad game V{ver}")
    g = np.frombuffer(raw, dt)
    if (g["version"] != ver).any() or (g["fmt"] != 1).any():
        raise ValueError(f"unsupported game format V{g['version'][0]} fmt={g['fmt'][0]}")
    return g


def is_standard(g: np.ndarray) -> bool:
    b, c = decode_planes(g["planes"][:1])[0][0], g["castle"][0] > 0
    need = ((c[0] or c[1], 4, 6), (c[0], 0, 4), (c[1], 7, 4), (c[2] or c[3], 60, 12), (c[2], 56, 10), (c[3], 63, 10))
    return all(b[sq] == pc for on, sq, pc in need if on)


def sample_idx(g: np.ndarray, k: int, rng: np.random.Generator, min_visits: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ok = np.flatnonzero(
        (g["visits"] >= min_visits)
        & ((g["pi"] >= 0).sum(1) > 1)
        & np.isfinite(g["best_q"])
        & np.isfinite(g["best_d"])
        & ((g["inv"] & 0x40) == 0)
    )
    if len(ok) > k:
        e = np.linspace(0, len(ok), k + 1)
        ok = ok[(e[:-1] + rng.random(k) * np.diff(e)).astype(np.int64)]
    if g.dtype == V7:
        zq, zd = g["result_q"].astype(np.float32), g["result_d"].astype(np.float32)
    else:
        zq, zd = deblunder(g[["result_q", "result_d", "best_q", "best_d", "played_q"]])
    return ok, zq, zd


def convert_ctx_game(g: np.ndarray, idx: np.ndarray, zq: np.ndarray, zd: np.ndarray) -> np.ndarray:
    board_all, ep_all = decode_planes(g["planes"])
    sub = g[idx]
    board = board_all[idx]
    ep = ep_all[idx]
    pi = np.maximum(sub["pi"], 0.0)
    top = np.argpartition(-pi, TOP, axis=1)[:, :TOP]
    p = np.take_along_axis(pi, top, 1)
    o = np.argsort(-p, axis=1, kind="stable")
    top, p = np.take_along_axis(top, o, 1), np.take_along_axis(p, o, 1)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-8)

    r = np.zeros(len(idx), REC_CTX)
    r["board"] = pack_nibble_boards(board)
    r["aids"] = np.where(p > 0, to_aid(board, top), -1)
    r["probs"] = np.round(p * 65535)
    c = sub["castle"] > 0
    r["flags"] = c[:, 1] | (c[:, 0] << 1) | (c[:, 3] << 2) | (c[:, 2] << 3) | (in_check(board) << 4)
    r["ep"] = ep
    r["r50"] = np.minimum(sub["r50"], 255)
    r["n"] = (p > 0).sum(1)
    r["q"], r["d"], r["zq"], r["zd"] = sub["best_q"], sub["best_d"], zq[idx], zd[idx]

    bits = np.unpackbits(sub["planes"][:, :104], axis=-1).reshape(len(idx), 104, 64).astype(bool)
    for k in range(1, 8):
        h = np.zeros((len(idx), 64), np.uint8)
        for ch in range(12):
            h[bits[:, 13 * k + ch]] = ch + 1
        r["hist"][:, k - 1] = pack_nibble_boards(h)
    r["rep"] = sum(bits[:, 13 * k + 12].any(1).astype(np.uint8) << k for k in range(8))
    r["nhist"] = np.minimum(idx, 7)

    n = len(g)
    played = to_aid(board_all, g["played_idx"].astype(np.int64)[:, None])[:, 0]
    for k, off in enumerate(FUT):
        j = idx + off
        ok = j < n
        r["fut"][ok, k] = pack_nibble_boards(board_all[j[ok]])
        r["fmask"] |= (ok.astype(np.uint8) << k)
    for k in range(4):
        j = idx + k
        r["nxt"][:, k] = np.where(j < n, played[np.minimum(j, n - 1)], -1)
    r["plies_left"] = sub["plies_left"]
    return r


def extract_960_castling_zero(g: np.ndarray, k: int, rng: np.random.Generator, min_visits: int = 100) -> np.ndarray:
    """[I] Extract Chess960/DFRC positions strictly after all castling rights are lost."""
    no_castle = (g["castle"].sum(axis=1) == 0)
    ok = np.flatnonzero(
        no_castle
        & (g["visits"] >= min_visits)
        & ((g["pi"] >= 0).sum(1) > 1)
        & np.isfinite(g["best_q"])
        & np.isfinite(g["best_d"])
        & ((g["inv"] & 0x40) == 0)
    )
    if len(ok) == 0:
        return np.zeros(0, REC_CTX)
    if len(ok) > k:
        e = np.linspace(0, len(ok), k + 1)
        ok = ok[(e[:-1] + rng.random(k) * np.diff(e)).astype(np.int64)]
    if g.dtype == V7:
        zq, zd = g["result_q"].astype(np.float32), g["result_d"].astype(np.float32)
    else:
        zq, zd = deblunder(g[["result_q", "result_d", "best_q", "best_d", "played_q"]])
    return convert_ctx_game(g, ok, zq, zd)


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "t80-v5-downloader/1.0"}), timeout=120)


def _exact(f, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        c = f.read(min(n - len(out), 1 << 20))
        if not c:
            raise EOFError
        out += c
    return bytes(out)


def games_of(f):
    while True:
        try:
            h = _exact(f, 512)
        except EOFError:
            return
        if h[0] == 0:
            return
        n = int(h[124:136].strip(b"\0 ") or b"0", 8)
        data = _exact(f, n + (-n % 512))[:n]
        if h[:100].split(b"\0")[0].endswith(b".gz"):
            yield data


def list_files(dirs: List[str], min_bytes: int) -> List[str]:
    out = []
    for d in dirs:
        with _get(BASE + d + "/") as r:
            html = r.read().decode()
        out += [
            f"{d}/{m[0]}"
            for m in re.findall(r'href="(training-[\w.-]+\.tar)">.*?</a>\s+\S+ \S+\s+(\d+)', html)
            if int(m[1]) >= min_bytes
        ]
    return sorted(out)


def url_of(name: str) -> str:
    return BASE + (name if "/" in name else "test80/" + name)


def _dedup_append(buf: List[np.ndarray], parts: List[np.ndarray], seen: set) -> int:
    r = np.concatenate(buf)
    buf.clear()
    keep = []
    for i, key in enumerate(zip(map(bytes, r["board"]), r["flags"].tolist(), r["ep"].tolist())):
        h = hash(key)
        if h not in seen:
            seen.add(h)
            keep.append(i)
    if keep:
        parts.append(r[keep])
    return len(keep)


def build_shard(name: str, out: str, out_960: str, rows: int, per_game: int, seed: int) -> dict:
    for attempt in range(6):
        rng = np.random.default_rng([seed, attempt])
        seen, parts, buf = set(), [], []
        seen_960, parts_960, buf_960 = set(), [], []
        n, n960, games, bad, odd, t0, full = 0, 0, 0, 0, 0, time.time(), True
        tick = t0

        def flush():
            nonlocal n, n960, tick
            if buf:
                n += _dedup_append(buf, parts, seen)
            if buf_960:
                n960 += _dedup_append(buf_960, parts_960, seen_960)
            if time.time() - tick >= TICK:
                tick = time.time()
                print(f"  ... {os.path.basename(out)}: {n:,}/{rows:,} ({n / rows:.0%}), 960={n960:,}", flush=True)

        try:
            with _get(url_of(name)) as f:
                for gz in games_of(f):
                    try:
                        g = read_game(gz)
                        if not is_standard(g):
                            odd += 1
                            if out_960 and n960 < rows:
                                r960 = extract_960_castling_zero(g, per_game, rng)
                                if len(r960) > 0:
                                    buf_960.append(r960)
                            if odd >= 300 and games < 0.05 * odd and not out_960:
                                return {"skip": True, "shard": os.path.basename(out), "chess960": odd, "games": games}
                            continue
                        if n < rows:
                            idx, zq, zd = sample_idx(g, per_game, rng)
                            if len(idx) > 0:
                                buf.append(convert_ctx_game(g, idx, zq, zd))
                        games += 1
                    except (ValueError, zlib.error):
                        bad += 1
                        if bad > 50 and bad > games + odd:
                            raise RuntimeError(f"{name}: most games unreadable")
                    if len(buf) >= 128 or len(buf_960) >= 128 or (n >= rows and games >= 500 and odd == 0):
                        flush()
                        if n >= rows and (not out_960 or n960 >= rows or (odd == 0 and games >= 500)):
                            full = False
                            break
            flush()
            if out_960 and parts_960:
                r960_all = np.concatenate(parts_960)[:rows]
                rng.shuffle(r960_all)
                os.makedirs(os.path.dirname(out_960) or ".", exist_ok=True)
                np.save(out_960 + ".tmp.npy", r960_all)
                os.replace(out_960 + ".tmp.npy", out_960)
            if n < min(rows, 20_000):
                return {"skip": True, "shard": os.path.basename(out), "chess960": odd, "games": games, "rows_960": n960}
            r = np.concatenate(parts)[:rows]
            rng.shuffle(r)
            np.save(out + ".tmp.npy", r)
            os.replace(out + ".tmp.npy", out)
            return {"shard": os.path.basename(out), "rows": len(r), "rows_960": n960, "games": games, "chess960": odd, "sec": round(time.time() - t0), "whole_file": full}
        except NET_ERR as e:
            if attempt == 5:
                raise RuntimeError(f"{name}: failed 6 times ({e!r})")
            time.sleep(10 * 2 ** attempt)
    raise RuntimeError("unreachable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-960-dir", default="", help="[I] Output directory for Chess960 castling==0 shards")
    ap.add_argument("--source", default="bt4", choices=sorted(SOURCES))
    ap.add_argument("--shards", type=int, default=100)
    ap.add_argument("--per-shard", type=int, default=500_000)
    ap.add_argument("--per-game", type=int, default=20)
    ap.add_argument("--val-rows", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--since", default="")
    ap.add_argument("--min-mb", type=float, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.export_960_dir:
        os.makedirs(a.export_960_dir, exist_ok=True)
    cfg = {"per_shard": a.per_shard, "per_game": a.per_game, "val_rows": a.val_rows, "source": a.source, "ctx": True}
    if a.since:
        cfg["since"] = a.since

    meta = f"{a.out}/files.json"
    if os.path.exists(meta):
        with open(meta) as f:
            m = json.load(f)
    else:
        mb = a.min_mb or (100 if a.source == "bt4" else a.per_shard / a.per_game * 22_000 * 1.3 / 1e6)
        fs = list_files(SOURCES[a.source], int(mb * 1e6))
        if a.since:
            fs = [f for f in fs if re.search(r"-(\d{6})\d\d-\d{4}\.tar$", f).group(1) >= a.since]
        if a.source != "bt4":
            fs = fs[::max(1, len(fs) // 1000)]
        random.Random(80).shuffle(fs)
        m = {"cfg": cfg, "val": fs[:8], "train": fs[8:]}
        with open(meta + ".tmp", "w") as f:
            json.dump(m, f)
        os.replace(meta + ".tmp", meta)

    shard = lambda i: f"{a.out}/train_{i:04d}.npy"
    shard_960 = lambda i: f"{a.export_960_dir}/train_{i:04d}.npy" if a.export_960_dir else ""
    skip_of = lambda p: p[:-4] + ".skip"
    have_rows = lambda: sum(len(np.load(shard(i), mmap_mode="r")) for i in range(len(m["train"])) if os.path.exists(shard(i)))
    n_have = lambda: sum(os.path.exists(shard(i)) for i in range(len(m["train"])))
    enough = lambda busy: (have_rows() + busy * a.per_shard >= a.rows) if a.rows else (n_have() + busy >= a.shards)

    nxt, running, fail = 0, {}, []
    def next_job():
        nonlocal nxt
        if not os.path.exists(f"{a.out}/val.npy") and not any(j[1].endswith("val.npy") for j in running.values()):
            for k, v in enumerate(m["val"]):
                if not os.path.exists(f"{a.out}/val_{k}.skip"):
                    return (v, f"{a.out}/val.npy", "", a.val_rows, a.per_game, 10 ** 6 + k, f"{a.out}/val_{k}.skip")
            raise SystemExit("ERROR: all val tar files skipped")
        busy = sum(not j[1].endswith("val.npy") for j in running.values())
        while nxt < len(m["train"]) and not enough(busy):
            i, nxt = nxt, nxt + 1
            if not os.path.exists(shard(i)) and not os.path.exists(skip_of(shard(i))):
                return (m["train"][i], shard(i), shard_960(i), a.per_shard, a.per_game, i, skip_of(shard(i)))
        return None

    with ProcessPoolExecutor(a.workers) as ex:
        def submit():
            while len(running) < a.workers:
                j = next_job()
                if j is None:
                    return
                running[ex.submit(build_shard, *j[:6])] = j
        submit()
        while running:
            f = next(as_completed(list(running)))
            j = running.pop(f)
            try:
                r = f.result()
                if r.get("skip"):
                    open(j[6], "w").close()
                print(r, flush=True)
            except Exception as e:
                fail.append(str(e))
                print("FAIL:", e, flush=True)
            if not fail:
                submit()
    if fail:
        raise SystemExit(f"ERROR: {len(fail)} shard(s) failed")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
