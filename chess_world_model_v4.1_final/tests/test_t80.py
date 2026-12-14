"""Kiểm tra bộ chuyển data test80 trên data THẬT:  python tests/test_t80.py FILE.tar [policy_index.py]   (tar tải dở cũng được)
  1. bảng nước đi của Leela   2. bàn cờ, nhập thành, ep, chiếu, nước đi: đi lại nước Leela đã đi thì ra đúng thế kế tiếp
  3. mọi nước có lượt thăm đều hợp lệ   4. đầu vào dựng từ bản ghi == encode_board_v4   5. dấu của q và kết quả ván"""
import ast
import os
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from chess_wm import t80  # noqa: E402
from chess_wm.action_space import action_id_to_uci  # noqa: E402
from chess_wm.dataset import encode_board_v4  # noqa: E402
from chess_wm.features import build_features  # noqa: E402
from scripts.t80_build import games_of  # noqa: E402


def move(b, aid):
    s = action_id_to_uci(int(aid))
    if len(s) == 4 and b.piece_type_at(chess.parse_square(s[:2])) == chess.PAWN and s[3] == "8":
        s += "q"
    return chess.Move.from_uci(s)


def main():
    if len(sys.argv) > 2:
        assert t80.leela_moves() == ast.literal_eval(open(sys.argv[2]).read().split("=", 1)[1].strip())
        print("bảng nước đi: khớp policy_index.py")
    n = npos = neps = ncheck = ncastle = npromo = nblun = odd = 0
    corr, cq = [], []
    with open(sys.argv[1], "rb") as f:
        for gz in games_of(f):
            g = t80.read_game(gz)
            if not t80.is_standard(g):
                odd += 1
                continue
            zq, zd = t80.deblunder(g)
            nblun += bool((zq != g["result_q"]).any())
            r = t80.convert(g, zq, zd)
            u = t80.unpack(torch.from_numpy(r.view(np.uint8).reshape(len(r), -1).copy()))
            board = u["board"].numpy()
            sq, rule = build_features(u["board"], u["castling"], u["ep"], u["check"])
            played = t80.to_aid(board, g["played_idx"].astype(np.int64)[:, None])[:, 0]
            for i in range(len(r)):
                b = t80.to_chess(board[i], u["castling"][i].tolist(), int(u["ep"][i]))
                assert b.is_valid(), b.fen()
                e = encode_board_v4(b)
                assert np.array_equal(e[0], sq[i].numpy()) and np.allclose(e[1], rule[i].numpy(), atol=1e-6), b.fen()
                legal = set(b.legal_moves)
                assert all(move(b, a) in legal for a in r["aids"][i] if a >= 0), b.fen()
                m = move(b, played[i])
                assert m in legal, (b.fen(), m)
                neps += r["ep"][i] < 8; ncheck += b.is_check(); ncastle += b.is_castling(m); npromo += m.promotion is not None
                if i + 1 < len(r):                           # đi nước đó, lật bàn cờ => phải ra thế kế tiếp
                    b.push(m)
                    b = b.mirror()
                    nx = t80.to_chess(board[i + 1], u["castling"][i + 1].tolist(), int(u["ep"][i + 1]))
                    assert b.board_fen() == nx.board_fen() and b.castling_rights == nx.castling_rights, (b.fen(), nx.fen())
                    assert (b.ep_square if b.has_legal_en_passant() else None) == nx.ep_square, (b.fen(), nx.fen())
            assert (g["result_q"][1:] == -g["result_q"][:-1]).all()
            corr.append(np.corrcoef(g["best_q"], g["result_q"])[0, 1] if g["result_q"][0] else np.nan)
            cq += [(g["best_q"] * g["result_q"]).mean(), (g["best_q"] * zq).mean()]
            n, npos = n + 1, npos + len(r)
            if n >= 60:
                break
    print(f"{n} ván, {npos} thế: bàn cờ, nhập thành, đầu vào, nước đi đều khớp | ep {neps}, chiếu {ncheck}, nhập thành {ncastle}, phong cấp {npromo}")
    print(f"q với kết quả ván: tương quan trung bình {np.nanmean(corr):.2f} (phải dương) | {nblun}/{n} ván có nước lỗi bị cắt | bỏ {odd} ván Chess960")
    assert np.nanmean(corr) > 0.3 and neps and ncheck and ncastle and npromo


main()
