"""Phần tính toán của leela_match (không cần lc0)."""
import chess
import pytest

pytest.importorskip("chess_v5_rust")
try:
    from leela_match import cho_hong, giai_doan
except ImportError as e:
    pytest.skip(str(e), allow_module_level=True)


def test_cho_hong():
    ev = lambda *v: [(2 * i, 0, x) for i, x in enumerate(v)]
    assert cho_hong(ev(0.5, 0.3, 0.45, 0.35, 0.1))[0] == 6      # tụt, hồi lại, rồi tụt hẳn: tính lần tụt hẳn
    assert cho_hong(ev(0.3, 0.2, 0.1)) is None                  # kém ngay từ đầu
    assert cho_hong(ev(0.5, 0.45)) is None and cho_hong([]) is None


def test_giai_doan():
    assert giai_doan(chess.Board()) == 0
    assert giai_doan(chess.Board("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1")) == 1
    assert giai_doan(chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")) == 2
