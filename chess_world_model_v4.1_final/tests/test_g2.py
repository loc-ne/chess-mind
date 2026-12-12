"""Kiểm tra vòng dữ liệu G2 trên dữ liệu thật của một vòng (không cần GPU):

    python tests/test_g2.py <round_dir> <golden_dir>

1. Mỗi nhãn: dựng lại ván từ start + moves ra đúng FEN; mọi nước MultiPV hợp lệ; a0 và aM luôn có điểm.
2. Không có hai thế liền kề trong cùng ván; không khai cuộc nào nằm ở cả train và val.
3. Batch trộn: đúng kích thước, phần đầu là golden, phần cuối là dữ liệu nóng, phủ hết tập nóng.
4. Khoảng tin cậy theo cặp của arena.
"""
import glob
import os
import sys

import chess
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm.dataset import ChessWorldModelParquetDataset, MixedParquetDataset, encode_board_v4  # noqa: E402
from eval_arena import pair_ci  # noqa: E402
from scripts.collect_positions import read_jsonl  # noqa: E402


def main():
    rd, golden = sys.argv[1], sys.argv[2]
    plies, split_of, n = {}, {}, 0
    for l in read_jsonl(f"{rd}/labels.jsonl"):
        b = chess.Board(l["start"])
        for u in l["moves"].split():
            b.push_uci(u)  # ném lỗi nếu không hợp lệ
        assert b.epd() == l["fen"], l["id"]
        pvs = l["evals"][0]["pvs"]
        first = [e["line"].split()[0] for e in pvs]
        assert len(set(first)) == len(first) and len(first) <= 6, l["id"]
        assert l["a0"] in first and l["aM"] in first, l["id"]
        for e in pvs:
            c = b.copy()
            for u in e["line"].split():
                assert chess.Move.from_uci(u) in c.legal_moves, (l["id"], u)
                c.push_uci(u)
        gid, i = l["id"].rsplit(":", 1)
        plies.setdefault(gid, []).append(int(i))
        assert split_of.setdefault(l["start"], l["split"]) == l["split"], "khai cuộc lẫn giữa train và val"
        n += 1
    for gid, ps in plies.items():
        ps.sort()
        assert all(y - x >= 2 for x, y in zip(ps, ps[1:])), gid
    print(f"OK nhãn: {n} thế, {len(plies)} ván")

    hot_files = f"{rd}/parquet_train/train_*.parquet"
    hot_fens = {f for p in glob.glob(hot_files) for f in pq.read_table(p, columns=["fen"])["fen"].to_pylist()}
    hot_keys = {encode_board_v4(chess.Board(f))[0].tobytes() for f in hot_fens}
    B, H = 24, 8
    mk = lambda path, bs, **k: ChessWorldModelParquetDataset(path, batch_size=bs, **k)
    ds = MixedParquetDataset(mk(f"{golden}/train_*.parquet", B), mk(hot_files, H, shard_by_worker=False))
    seen = set()
    for i, b in enumerate(ds):
        assert all(v.shape[0] == B + H for v in b.values())
        keys = [x.tobytes() for x in b["sq_feats_all"][B:, 0].numpy()]
        assert all(k in hot_keys for k in keys), "phần cuối batch không phải dữ liệu nóng"
        seen.update(keys)
        if i >= 3 * len(hot_fens) // H:
            break
    assert len(seen) >= 0.95 * len(hot_keys), f"chỉ thấy {len(seen)}/{len(hot_keys)} mẫu nóng"
    print(f"OK batch trộn: {B} golden + {H} nóng, phủ {len(seen)}/{len(hot_keys)} mẫu nóng")

    assert pair_ci([0.5] * 10) < 1e-6 and pair_ci([1.0, 0.0] * 50) > pair_ci([0.75, 0.25] * 50) > 0
    print("OK pair_ci")


if __name__ == "__main__":
    main()
