"""Thế cờ khai cuộc cho arena và cho vòng dữ liệu G2.

  * `book`            : openings/balanced_1000.epd (thế thật từ ván Lichess, >= 30 quân, đã được Stockfish 17.1 xác nhận
                        cân bằng |cp| <= 35). Mỗi khai cuộc chơi 2 ván đổi màu.
  * file .epd/.txt    : mỗi dòng một FEN/EPD.
  * glob/thư mục parquet golden: lấy ngẫu nhiên các thế >= min_pieces quân và |cp| <= max_cp.
"""
from __future__ import annotations
import glob
import os
import random
from typing import List

BOOK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "openings", "balanced_1000.epd")


def load_openings(spec: str, n: int = 0, seed: int = 0, min_pieces: int = 28, max_cp: int = 80) -> List[str]:
    """n = số thế tối đa (0 = tất cả; bắt buộc > 0 với parquet). Thứ tự tất định theo seed với parquet, theo file với epd."""
    if spec == "book":
        spec = BOOK_PATH
    if not (spec.endswith(".parquet") or os.path.isdir(spec)):
        with open(spec, encoding="utf-8") as f:
            fens = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        return fens[:n] if n > 0 else fens

    import pyarrow.parquet as pq
    assert n > 0, "đọc khai cuộc từ parquet cần n > 0"
    files = sorted(glob.glob(os.path.join(spec, "*.parquet") if os.path.isdir(spec) else spec))
    if not files:
        raise FileNotFoundError(f"Không thấy parquet khai cuộc: {spec}")
    groups = [(f, rg) for f in files for rg in range(pq.ParquetFile(f).metadata.num_row_groups)]
    rng = random.Random(seed)
    rng.shuffle(groups)
    per_group = max(50, n // 20)  # trải trên nhiều row group
    out: List[str] = []
    for f, rg in groups:
        t = pq.ParquetFile(f).read_row_group(rg, columns=["fen", "pv_eval_cp", "pv_is_mate", "piece_count"]).to_pydict()
        ok = [fen for fen, cp, mate, pc in zip(t["fen"], t["pv_eval_cp"], t["pv_is_mate"], t["piece_count"])
              if pc >= min_pieces and not mate and abs(cp) <= max_cp]
        rng.shuffle(ok)
        out.extend(ok[:per_group])
        if len(out) >= n:
            break
    rng.shuffle(out)
    return out[:n]
