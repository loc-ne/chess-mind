"""Stream Leela Chess Zero self-play games into packed training shards (see chessmind/t80.py for the record layout).

    python scripts/build_dataset.py --out data/train --shards 512

Downloads from the public storage of the Lc0 project, one tar file per shard, keeping up to 20 positions per game.
Interrupted builds continue where they stopped. The first shard written is a held-out validation set, val.npy.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import numpy as np

from chessmind.action_space import MOVE_TO_ACTION_ID
from chessmind.t80 import HORIZONS, REC, TOP, pack_nibble_boards

BASE = "https://storage.lczero.org/files/training_data/"
NETWORK_ERRORS = (OSError, EOFError, http.client.HTTPException)

# Leela training formats (one record per position)
V6 = np.dtype(
    [
        ("version", "<u4"),
        ("fmt", "<u4"),
        ("pi", "<f4", 1858),
        ("planes", "u1", (104, 8)),
        ("castle", "u1", 4),
        ("stm", "u1"),
        ("r50", "u1"),
        ("inv", "u1"),
        ("dummy", "u1"),
        ("root_q", "<f4"),
        ("best_q", "<f4"),
        ("root_d", "<f4"),
        ("best_d", "<f4"),
        ("root_m", "<f4"),
        ("best_m", "<f4"),
        ("plies_left", "<f4"),
        ("result_q", "<f4"),
        ("result_d", "<f4"),
        ("played_q", "<f4"),
        ("played_d", "<f4"),
        ("played_m", "<f4"),
        ("orig_q", "<f4"),
        ("orig_d", "<f4"),
        ("orig_m", "<f4"),
        ("visits", "<u4"),
        ("played_idx", "<u2"),
        ("best_idx", "<u2"),
        ("kld", "<f4"),
        ("q_st", "<f4"),
    ]
)
V7 = np.dtype(V6.descr + [("d_st", "<f4"), ("opp_idx", "<u2"), ("next_idx", "<u2"), ("rsv", "<f4", 8)])


def _leela_moves() -> list[str]:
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
    jump = (
        (board[:, 32:40] == 7)
        & (board[:, 48:56] != 7)
        & prev_opp_pawn[:, 48:56]
        & ~prev_opp_pawn[:, 32:40]
        & ~prev_empty[:, None]
    )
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


def decode_planes(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bits = np.unpackbits(planes[:, :26], axis=-1).reshape(len(planes), 26, 64).astype(bool)
    board = np.zeros((len(planes), 64), np.uint8)
    for c in range(12):
        board[bits[:, c]] = c + 1
    return board, _ep(board, bits[:, 13 + 6], ~bits[:, 13:25].any((1, 2)))


def deblunder(g: np.ndarray, thr: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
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


def sample_idx(
    g: np.ndarray, k: int, rng: np.random.Generator, min_visits: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def convert_game(g: np.ndarray, idx: np.ndarray, zq: np.ndarray, zd: np.ndarray) -> np.ndarray:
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

    r = np.zeros(len(idx), REC)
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
    for k, off in enumerate(HORIZONS):
        j = idx + off
        ok = j < n
        r["fut"][ok, k] = pack_nibble_boards(board_all[j[ok]])
        r["fmask"] |= ok.astype(np.uint8) << k
    for k in range(4):
        j = idx + k
        r["nxt"][:, k] = np.where(j < n, played[np.minimum(j, n - 1)], -1)
    r["plies_left"] = sub["plies_left"]
    return r


def _get(url: str):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "chessmind-dataset/1.0"}), timeout=120
    )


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


def list_files(dirs: list[str], min_bytes: int) -> list[str]:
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


def build_shard(name: str, out: str, rows: int, per_game: int, seed: int) -> dict:
    """One tar file -> one shuffled shard without duplicate positions. Retries the whole file on network errors."""
    for attempt in range(6):
        rng = np.random.default_rng([seed, attempt])
        seen, parts, n, games, skipped, start = set(), [], 0, 0, 0, time.time()
        try:
            with _get(BASE + name) as f:
                for gz in games_of(f):
                    try:
                        g = read_game(gz)
                    except (ValueError, zlib.error):
                        skipped += 1
                        continue
                    if not is_standard(g):  # Chess960 games
                        skipped += 1
                        if skipped >= 300 and games < 0.05 * skipped:
                            return {"shard": os.path.basename(out), "skip": True, "games": games}
                        continue
                    games += 1
                    idx, zq, zd = sample_idx(g, per_game, rng)
                    if not len(idx):
                        continue
                    r = convert_game(g, idx, zq, zd)
                    keys = [hash(k) for k in zip(map(bytes, r["board"]), r["flags"].tolist(), r["ep"].tolist())]
                    new = [i for i, k in enumerate(keys) if k not in seen]
                    seen.update(keys)
                    parts.append(r[new])
                    n += len(new)
                    if n >= rows:
                        break
            if n < min(rows, 20_000):
                return {"shard": os.path.basename(out), "skip": True, "games": games}
            r = np.concatenate(parts)[:rows]
            rng.shuffle(r)
            np.save(out + ".tmp.npy", r)
            os.replace(out + ".tmp.npy", out)
            return {
                "shard": os.path.basename(out),
                "rows": len(r),
                "games": games,
                "seconds": round(time.time() - start),
            }
        except NETWORK_ERRORS as e:
            if attempt == 5:
                raise RuntimeError(f"{name}: failed 6 times ({e!r})") from e
            time.sleep(10 * 2**attempt)
    raise AssertionError


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--source", nargs="+", default=["test80"], help="run directories on storage.lczero.org")
    p.add_argument("--shards", type=int, default=512)
    p.add_argument("--rows", type=int, default=500_000, help="positions per shard")
    p.add_argument("--per-game", type=int, default=20)
    p.add_argument("--val-rows", type=int, default=200_000)
    p.add_argument("--since", default="", help="only files from this month on, e.g. 202601")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    manifest = f"{a.out}/files.json"
    if not os.path.exists(manifest):
        files = list_files(a.source, int(a.rows / a.per_game * 22_000 * 1.3))
        if a.since:
            files = [f for f in files if (m := re.search(r"-(\d{6})\d\d-\d{4}\.tar$", f)) and m[1] >= a.since]
        random.Random(80).shuffle(files)
        with open(manifest, "w", encoding="utf-8") as fh:
            json.dump({"val": files[:8], "train": files[8:]}, fh)
    with open(manifest, encoding="utf-8") as fh:
        files = json.load(fh)

    done = lambda path: os.path.exists(path) or os.path.exists(path + ".skip")
    for i, name in enumerate(files["val"]):  # the first readable file becomes the validation set
        if os.path.exists(f"{a.out}/val.npy"):
            break
        print(build_shard(name, f"{a.out}/val.npy", a.val_rows, a.per_game, 10**6 + i), flush=True)
    if not os.path.exists(f"{a.out}/val.npy"):
        raise SystemExit("no usable validation file")

    jobs = ((name, f"{a.out}/train_{i:04d}.npy", i) for i, name in enumerate(files["train"]))
    built = sum(os.path.exists(f"{a.out}/train_{i:04d}.npy") for i in range(len(files["train"])))
    running: dict = {}
    with ProcessPoolExecutor(a.workers) as pool:
        while True:
            while len(running) < a.workers and built + len(running) < a.shards:
                job = next((j for j in jobs if not done(j[1])), None)
                if job is None:
                    break
                running[pool.submit(build_shard, job[0], job[1], a.rows, a.per_game, job[2])] = job[1]
            if not running:
                break
            future = next(as_completed(running))
            path, result = running.pop(future), future.result()
            if result.get("skip"):
                open(path + ".skip", "w").close()
            else:
                built += 1
            print(result, flush=True)
    print(f"{built} shards in {a.out}")


if __name__ == "__main__":
    main()
