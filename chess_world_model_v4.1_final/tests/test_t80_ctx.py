"""Kiểm tra bản ghi có ngữ cảnh ván (t80.REC_CTX) trên data THẬT:  python tests/test_t80_ctx.py FILE.tar [FILE2.tar ...]   (tar tải dở cũng được)
  1. 140 byte đầu == t80.convert (code cũ đọc đúng)   2. thế trước (hist) == các thế trước trong ván, đổi về góc nhìn hiện tại
  3. bàn cờ tương lai == thế sau 8/16/32 nửa nước   4. nxt == nước đã đi, hợp lệ, đi lại ra đúng thế kế tiếp   5. dấu hiệu hết ván, nhist"""
import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from chess_wm import t80  # noqa: E402
from chess_wm.action_space import action_id_to_uci  # noqa: E402
from scripts.t80_build import games_of  # noqa: E402

FLIP_SQ = np.arange(64) ^ 56                                             # lật hàng
FLIP_PC = np.array([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], np.uint8)   # đổi quân mình <-> đối thủ


def unpack(p: np.ndarray) -> np.ndarray:
    return np.stack([p & 15, p >> 4], -1).reshape(*p.shape[:-1], 64)


def other_side(b: np.ndarray) -> np.ndarray:
    """Bàn cờ của bên kia nhìn sang góc nhìn của bên này."""
    return FLIP_PC[b[..., FLIP_SQ]]


def move(b, aid):
    s = action_id_to_uci(int(aid))
    if len(s) == 4 and b.piece_type_at(chess.parse_square(s[:2])) == chess.PAWN and s[3] == "8":
        s += "q"
    return chess.Move.from_uci(s)


def check(path: str, max_games: int):
    rng = np.random.default_rng(0)
    n = npos = nhist = nfut = nend = 0
    with open(path, "rb") as f:
        try:
            for gz in games_of(f):
                g = t80.read_game(gz)
                if not t80.is_standard(g):
                    continue
                idx, zq, zd = t80.sample_idx(g, 20, rng)
                idx = np.unique(np.concatenate([idx, [0, len(g) - 1]]))      # luôn thử cả nước đầu và nước cuối ván
                r = t80.convert_ctx(g, idx, zq, zd)
                base = t80.convert(g[idx], zq[idx], zd[idx])
                assert r.dtype.itemsize == 474 and r.view(np.uint8).reshape(len(r), -1)[:, :140].tobytes() == base.tobytes()
                full = t80.decode_planes(g["planes"])[0]
                played = t80.to_aid(full, g["played_idx"].astype(np.int64)[:, None])[:, 0]
                for row, i in zip(r, idx):
                    assert row["nhist"] == min(i, 7)
                    for k in range(1, int(row["nhist"]) + 1):                # thế i-k, đổi về góc nhìn của thế i
                        want = full[i - k] if k % 2 == 0 else other_side(full[i - k])
                        assert np.array_equal(unpack(row["hist"][k - 1]), want), (path, i, k)
                        nhist += 1
                    for k, off in enumerate(t80.FUT):
                        have = bool(row["fmask"] >> k & 1)
                        assert have == (i + off < len(g))
                        if have:
                            assert np.array_equal(unpack(row["fut"][k]), full[i + off])
                            nfut += 1
                        else:
                            assert not row["fut"][k].any()
                    for k in range(4):
                        assert row["nxt"][k] == (played[i + k] if i + k < len(g) else -1)
                        nend += row["nxt"][k] < 0
                    b = t80.to_chess(full[i], [(int(row["flags"]) >> j) & 1 for j in range(4)], int(row["ep"]))
                    m = move(b, row["nxt"][0])
                    assert m in set(b.legal_moves), (b.fen(), m)
                    if i + 1 < len(g):                                       # đi nước đó, lật bàn cờ => thế kế tiếp
                        b.push(m)
                        assert b.mirror().board_fen() == t80.to_chess(full[i + 1]).board_fen()
                n, npos = n + 1, npos + len(r)
                if n >= max_games:
                    break
        except EOFError:                                                     # tar tải dở
            pass
    assert n and nhist and nfut and nend, (n, nhist, nfut, nend)
    print(f"{os.path.basename(path)}: {n} ván, {npos} thế | {nhist} thế trước, {nfut} bàn cờ tương lai, {nend} ô 'hết ván' đều khớp")


for p in sys.argv[1:]:
    check(p, 80)
print("ĐẠT")
