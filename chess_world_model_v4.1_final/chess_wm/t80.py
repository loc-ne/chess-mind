"""
Data tự chơi của Leela (test80 định dạng V6, hoặc data của mạng BT4 định dạng V7) -> bản ghi gọn 140 byte mỗi thế, cùng góc nhìn và cùng bảng nước đi với model.

  policy : phân phối lượt thăm của search Leela (tối đa 24 nước nhiều nhất).
  q, d   : đánh giá của search Leela tại thế đó.   zq, zd: kết quả ván, đã bỏ phần bị nước lỗi ngẫu nhiên làm sai (deblunder).
  V7 (thư mục *bt4tf13g-v7op1 trên storage.lczero.org): kết quả ván đã được chấm lại sẵn (tablebase đến 7 quân, deblunder, op1),
  dùng thẳng thay cho deblunder() của mình. V7 = V6 + 40 byte ở cuối (README.txt của thư mục đó).
Thang của q là thang Leela, KHÔNG phải thang Stockfish: chỉ dùng dạy head WDL, không dạy head value.
"""
from __future__ import annotations
import zlib
from typing import Dict, List, Tuple

import numpy as np

from .action_space import MOVE_TO_ACTION_ID

TOP = 24
V6 = np.dtype([("version", "<u4"), ("fmt", "<u4"), ("pi", "<f4", 1858), ("planes", "u1", (104, 8)),
               ("castle", "u1", 4),                       # mình: xa, gần; đối thủ: xa, gần
               ("stm", "u1"), ("r50", "u1"), ("inv", "u1"), ("dummy", "u1"),
               ("root_q", "<f4"), ("best_q", "<f4"), ("root_d", "<f4"), ("best_d", "<f4"), ("root_m", "<f4"), ("best_m", "<f4"),
               ("plies_left", "<f4"), ("result_q", "<f4"), ("result_d", "<f4"), ("played_q", "<f4"), ("played_d", "<f4"), ("played_m", "<f4"),
               ("orig_q", "<f4"), ("orig_d", "<f4"), ("orig_m", "<f4"), ("visits", "<u4"), ("played_idx", "<u2"), ("best_idx", "<u2"),
               ("kld", "<f4"), ("q_st", "<f4")])
assert V6.itemsize == 8356
V7 = np.dtype(V6.descr + [("d_st", "<f4"), ("opp_idx", "<u2"), ("next_idx", "<u2"), ("rsv", "<f4", 8)])
assert V7.itemsize == 8396
REC = np.dtype([("board", "u1", 32), ("aids", "<i2", TOP), ("probs", "<u2", TOP), ("flags", "u1"), ("ep", "u1"), ("r50", "u1"), ("n", "u1"),
                ("q", "<f2"), ("d", "<f2"), ("zq", "<f2"), ("zd", "<f2")])      # flags: bit 0..3 nhập thành, bit 4 đang bị chiếu
assert REC.itemsize == 140
# Bản ghi có NGỮ CẢNH VÁN (QUY_TRINH_KIEN_TRUC.md, ý E / Q / S / W): 140 byte đầu y hệt REC (code cũ đọc phần đầu là đủ), rồi:
#   hist (7,32): 7 thế TRƯỚC (cũ dần), cùng góc nhìn bên đi hiện tại (lấy từ mặt phẳng lịch sử của Leela), nibble như "board". nhist = số thế trước có thật.
#   fut (3,32) : bàn cờ sau 8 / 16 / 32 nửa nước (cùng bên đi => cùng góc nhìn). fmask bit k = có thật (ván chưa hết).
#   nxt (4,)   : nước ĐÃ ĐI ở thế này và 3 nửa nước tiếp theo, mỗi nước theo góc nhìn bên đi của chính thế đó; -1 = ván đã hết.
#   rep        : bit k = thế thứ k (0 = hiện tại, 1..7 = thế trước) là thế lặp lại.   plies_left: số nửa nước còn lại (của Leela).
REC_CTX = np.dtype(REC.descr + [("hist", "u1", (7, 32)), ("fut", "u1", (3, 32)), ("nxt", "<i2", 4), ("nhist", "u1"), ("fmask", "u1"),
                                ("rep", "u1"), ("pad", "u1"), ("plies_left", "<f2")])
assert REC_CTX.itemsize == 474
FUT = (8, 16, 32)


def leela_moves() -> List[str]:
    """1858 nước theo thứ tự của Leela (= tf/policy_index.py của lczero-training)."""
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
    for i, u in enumerate(leela_moves()):
        s, d = (ord(u[0]) - 97) + 8 * (int(u[1]) - 1), (ord(u[2]) - 97) + 8 * (int(u[3]) - 1)
        src[i], dst[i] = s, d
        plain[i] = MOVE_TO_ACTION_ID[(s, d, {"": 0, "q": 0, "b": 2, "r": 3}[u[4:]])]
        knight[i] = MOVE_TO_ACTION_ID.get((s, d, 1), -1) if len(u) == 4 else -1      # Leela: không hậu tố = phong Mã
    return src, dst, plain, knight


_SRC, _DST, _PLAIN, _KNIGHT = _tables()
_OO, _OOO = MOVE_TO_ACTION_ID[(4, 6, 0)], MOVE_TO_ACTION_ID[(4, 2, 0)]


def to_aid(board: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """Chỉ số policy Leela (N, L) -> aid của mình. Cần bàn cờ vì Leela ghi nhập thành là Vua tới ô Xe, phong Mã không hậu tố."""
    s, d, a = _SRC[ix], _DST[ix], _PLAIN[ix]
    pc, to = np.take_along_axis(board, s, 1), np.take_along_axis(board, d, 1)
    a = np.where((pc == 1) & (_KNIGHT[ix] >= 0), _KNIGHT[ix], a)
    return np.where((pc == 6) & (to == 4), np.where(d == 7, _OO, _OOO), a)


# ---------------------------------------------------------------- bị chiếu, bắt tốt qua đường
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
    """Vua mình có bị chiếu? board (N,64): 1..6 quân mình, 7..12 quân đối thủ, góc nhìn bên đi."""
    n = len(board)
    b = np.concatenate([board, np.full((n, 1), 255, np.uint8)], 1)      # ô 64 = ngoài bàn cờ
    k, ar = (board == 6).argmax(1), np.arange(n)
    p = b[ar[:, None, None], _RAY[k]]
    first = np.take_along_axis(p, (p != 0).argmax(2)[..., None], 2)[..., 0]
    hit = ((first[:, :4] == 10) | (first[:, :4] == 11)).any(1) | ((first[:, 4:] == 9) | (first[:, 4:] == 11)).any(1)
    return hit | (b[ar[:, None], _KN[k]] == 8).any(1) | (p[:, 4:6, 0] == 7).any(1)


def to_chess(board: np.ndarray, castling=(0, 0, 0, 0), ep: int = 8):
    """Bàn cờ python-chess, bên đi luôn là Trắng."""
    import chess
    b = chess.Board(None)
    for s in np.flatnonzero(board):
        c = int(board[s]) - 1
        b.set_piece_at(int(s), chess.Piece(c % 6 + 1, c < 6))
    b.castling_rights = sum(m for m, on in zip((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8), castling) if on)
    b.ep_square = 40 + ep if ep < 8 else None
    return b


def _ep(board: np.ndarray, prev_opp_pawn: np.ndarray, prev_empty: np.ndarray) -> np.ndarray:
    """Cột bắt được tốt qua đường HỢP LỆ (0..7), 8 = không. Suy từ bàn cờ trước đó: tốt đối thủ vừa đi 2 ô."""
    jump = (board[:, 32:40] == 7) & (board[:, 48:56] != 7) & prev_opp_pawn[:, 48:56] & ~prev_opp_pawn[:, 32:40] & ~prev_empty[:, None]
    own = board[:, 32:40] == 1
    near = np.zeros_like(own)
    near[:, 1:] |= own[:, :-1]
    near[:, :-1] |= own[:, 1:]
    cand = jump & near
    out = np.full(len(board), 8, np.uint8)
    for i in np.flatnonzero(cand.any(1)):                                # hiếm: nhờ python-chess xét ghim
        f = int(cand[i].argmax())
        if to_chess(board[i], ep=f).has_legal_en_passant():
            out[i] = f
    return out


def decode_planes(planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(N,104,8) byte -> (bàn cờ (N,64), cột ep (N,)). Mỗi byte một hàng, bit cao nhất = cột a."""
    bits = np.unpackbits(planes[:, :26], axis=-1).reshape(len(planes), 26, 64).astype(bool)
    board = np.zeros((len(planes), 64), np.uint8)
    for c in range(12):
        board[bits[:, c]] = c + 1
    return board, _ep(board, bits[:, 13 + 6], ~bits[:, 13:25].any((1, 2)))


# ---------------------------------------------------------------- ván -> bản ghi
def deblunder(g: np.ndarray, thr: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Kết quả ván nhìn từ từng thế. Leela đi nước ngẫu nhiên ở đầu ván: nước kém hơn nước tốt nhất quá thr thì các thế TRƯỚC nó
    nhận đánh giá tại đó thay cho kết quả ván."""
    zq, zd = g["result_q"].astype(np.float32).copy(), g["result_d"].astype(np.float32).copy()
    bad = g["best_q"] - g["played_q"] > thr                              # NaN => False
    q = d = None
    for i in range(len(g) - 1, -1, -1):
        if q is not None:
            q = -q
        if bad[i]:
            q, d = float(g["best_q"][i]), float(g["best_d"][i])
        if q is not None:
            zq[i], zd[i] = q, d
    return zq, zd


def short_term_q(g: np.ndarray, lam: float = 5 / 6, thr: float = 0.1) -> np.ndarray:
    """Điểm ngắn hạn: trung bình mũ của điểm search từ thế này trở đi (tầm ~6 nửa nước), góc nhìn bên đi tại thế đó. Nhãn cho optimistic policy.
    Nước đi ngẫu nhiên của Leela (kém nước tốt nhất quá thr) hoặc hết ván thì dừng: phần sau lấy bằng điểm tại đó."""
    best, bad = g["best_q"].astype(np.float32), g["best_q"] - g["played_q"] > thr
    st = best.copy()
    for i in range(len(g) - 2, -1, -1):
        if not bad[i] and np.isfinite(st[i + 1]):
            st[i] = (1 - lam) * best[i] - lam * st[i + 1]
    return st


def st_code(st: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Chênh lệch st - q vào 1 byte: 0 = không có nhãn, 128 = bằng nhau, thang căn bậc hai (mịn ở quanh 0)."""
    d = np.clip(st - q, -2, 2)
    return np.where(np.isfinite(d), 128 + np.rint(127 * np.sign(d) * np.sqrt(np.abs(d) / 2)), 0).astype(np.uint8)


def read_game(gz: bytes) -> np.ndarray:
    raw = zlib.decompressobj(31).decompress(gz, 100_000_000)
    ver = int.from_bytes(raw[:4], "little") if len(raw) >= 4 else 0
    dt = {6: V6, 7: V7}.get(ver)
    if dt is None or len(raw) % dt.itemsize:
        raise ValueError(f"ván hỏng hoặc định dạng lạ (V{ver})")
    g = np.frombuffer(raw, dt)
    if (g["version"] != ver).any() or (g["fmt"] != 1).any():
        raise ValueError(f"định dạng lạ: V{g['version'][0]}, input {g['fmt'][0]}")
    return g


def is_standard(g: np.ndarray) -> bool:
    """test80 lẫn nhiều ván Chess960 (data BT4: cả file toàn ván 960/DFRC): bỏ ván mà quyền nhập thành lúc đầu không phải Vua e, Xe a/h."""
    b, c = decode_planes(g["planes"][:1])[0][0], g["castle"][0] > 0
    need = ((c[0] or c[1], 4, 6), (c[0], 0, 4), (c[1], 7, 4), (c[2] or c[3], 60, 12), (c[2], 56, 10), (c[3], 63, 10))
    return all(b[sq] == pc for on, sq, pc in need if on)


def sample_idx(g: np.ndarray, k: int, rng: np.random.Generator, min_visits: int = 100):
    """Chỉ số tối đa k thế rải đều trong ván (mỗi đoạn một thế), và (zq, zd) của CẢ ván."""
    ok = np.flatnonzero((g["visits"] >= min_visits) & ((g["pi"] >= 0).sum(1) > 1) & np.isfinite(g["best_q"]) & np.isfinite(g["best_d"])
                        & ((g["inv"] & 0x40) == 0))
    if len(ok) > k:
        e = np.linspace(0, len(ok), k + 1)
        ok = ok[(e[:-1] + rng.random(k) * np.diff(e)).astype(np.int64)]
    if g.dtype == V7:                                                    # đã chấm lại sẵn: tablebase, deblunder, op1
        zq, zd = g["result_q"].astype(np.float32), g["result_d"].astype(np.float32)
    else:
        zq, zd = deblunder(g[["result_q", "result_d", "best_q", "best_d", "played_q"]])
    return ok, zq, zd


def sample_game(g: np.ndarray, k: int, rng: np.random.Generator, min_visits: int = 100):
    """Chọn tối đa k thế rải đều trong ván (mỗi đoạn một thế). Trả (các dòng V6, zq, zd)."""
    ok, zq, zd = sample_idx(g, k, rng, min_visits)
    return g[ok], zq[ok], zd[ok]


def _pack(board: np.ndarray) -> np.ndarray:
    return (board[:, ::2] | (board[:, 1::2] << 4)).astype(np.uint8)


def convert_ctx(g: np.ndarray, idx: np.ndarray, zq: np.ndarray, zd: np.ndarray) -> np.ndarray:
    """Như convert() cho các thế g[idx] của MỘT ván, kèm ngữ cảnh ván (REC_CTX). zq, zd: của cả ván."""
    base = convert(g[idx], zq[idx], zd[idx])
    r = np.zeros(len(idx), REC_CTX)
    for name in REC.names:
        r[name] = base[name]
    board_all = decode_planes(g["planes"])[0]                            # cả ván: cho bàn cờ tương lai và nước đã đi
    bits = np.unpackbits(g["planes"][idx][:, :104], axis=-1).reshape(len(idx), 104, 64).astype(bool)
    for k in range(1, 8):                                                # mặt phẳng lịch sử: 13 mặt phẳng mỗi thế, cùng góc nhìn hiện tại
        h = np.zeros((len(idx), 64), np.uint8)
        for c in range(12):
            h[bits[:, 13 * k + c]] = c + 1
        r["hist"][:, k - 1] = _pack(h)
    r["rep"] = sum(bits[:, 13 * k + 12].any(1).astype(np.uint8) << k for k in range(8))
    r["nhist"] = np.minimum(idx, 7)
    n = len(g)
    played = to_aid(board_all, g["played_idx"].astype(np.int64)[:, None])[:, 0]
    for k, off in enumerate(FUT):
        j = idx + off
        ok = j < n
        r["fut"][ok, k] = _pack(board_all[j[ok]])
        r["fmask"] |= (ok.astype(np.uint8) << k)
    for k in range(4):
        j = idx + k
        r["nxt"][:, k] = np.where(j < n, played[np.minimum(j, n - 1)], -1)
    r["plies_left"] = g["plies_left"][idx]
    r["pad"] = st_code(short_term_q(g), g["best_q"])[idx]                # shard cào trước 24/12/2026: 0 = không có nhãn
    return r


def convert(g: np.ndarray, zq: np.ndarray, zd: np.ndarray) -> np.ndarray:
    board, ep = decode_planes(g["planes"])
    pi = np.maximum(g["pi"], 0.0)                                        # -1 = nước không hợp lệ
    top = np.argpartition(-pi, TOP, axis=1)[:, :TOP]
    p = np.take_along_axis(pi, top, 1)
    o = np.argsort(-p, axis=1, kind="stable")
    top, p = np.take_along_axis(top, o, 1), np.take_along_axis(p, o, 1)
    p = p / p.sum(1, keepdims=True)
    r = np.zeros(len(g), REC)
    r["board"] = board[:, ::2] | (board[:, 1::2] << 4)
    r["aids"] = np.where(p > 0, to_aid(board, top), -1)
    r["probs"] = np.round(p * 65535)
    c = g["castle"] > 0
    r["flags"] = c[:, 1] | (c[:, 0] << 1) | (c[:, 3] << 2) | (c[:, 2] << 3) | (in_check(board) << 4)
    r["ep"], r["r50"], r["n"] = ep, np.minimum(g["r50"], 255), (p > 0).sum(1)
    r["q"], r["d"], r["zq"], r["zd"] = g["best_q"], g["best_d"], zq, zd
    return r


# ---------------------------------------------------------------- bản ghi -> batch train (chạy trên GPU)
def unpack(raw, q_mix: float = 0.7) -> Dict[str, "torch.Tensor"]:
    """raw: (N,140) uint8 trên thiết bị bất kỳ -> board, castling, ep, check, aids, pi, wdl."""
    import torch
    off = {k: REC.fields[k][1] for k in REC.names}
    col = lambda k, t, n: raw[:, off[k]:off[k] + n].contiguous().view(t)
    b = raw[:, :32]
    board = torch.stack([b & 15, b >> 4], -1).flatten(1)
    f = raw[:, off["flags"]]
    aids = col("aids", torch.int16, 2 * TOP).long()
    pi = (col("probs", torch.int16, 2 * TOP).int() & 0xFFFF).float()
    v = col("q", torch.float16, 8).float()                               # q, d, zq, zd
    q, d = (q_mix * v[:, i] + (1 - q_mix) * v[:, i + 2] for i in (0, 1))
    w = torch.stack([(1 + q - d) / 2, d, (1 - q - d) / 2], -1).clamp(min=0)
    return {"board": board, "castling": torch.stack([(f >> i) & 1 for i in range(4)], -1), "ep": raw[:, off["ep"]], "check": (f >> 4) & 1,
            "aids": aids, "pi": pi / pi.sum(-1, keepdim=True).clamp(min=1), "wdl": w / w.sum(-1, keepdim=True)}
