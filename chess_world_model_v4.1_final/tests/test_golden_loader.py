"""
Kiểm tra DataLoader v4.1 trên Golden Dataset thật (schema v4-golden-2 / v4-golden-3 của chess_wm_builder).

    python tests/test_golden_loader.py <shard_dir> [--batches 4]

1. Rust loader và Python fallback cho RA CÙNG tensor (không xáo trộn, cùng lát).
2. Đúng shape / dtype / miền giá trị; pv_len, off_pv_len trong [1, 6]; legal mask chứa nước PV.
3. Có cột soft_q_* (golden-3) => soft_q_mask có > 1 ứng viên ở phần lớn mẫu; cliff_mask = has_offpv_eval.
   Không có (golden-2) => Soft-Q lùi về One-Hot PV1; cliff_mask chỉ bật khi offpv_rank == 1.
4. Các lát của cùng 1 row group không chồng nhau và phủ đủ row group (kể cả khi xáo trộn).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm.dataset import ChessWorldModelParquetDataset, HAS_RUST_LOADER  # noqa: E402
from chess_wm.losses import unpack_legal_mask_torch  # noqa: E402


def collect(ds, n):
    out = []
    for i, b in enumerate(ds):
        if i >= n:
            break
        out.append({k: v.numpy() for k, v in b.items()})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir")
    ap.add_argument("--batches", type=int, default=4)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.shard_dir, "train_*.parquet")))
    assert files, "không thấy train_*.parquet"
    f0 = files[0]
    cols = pq.read_schema(f0).names
    golden3 = "soft_q_moves" in cols
    print(f"File: {f0} | schema: {'golden-3 (có Soft-Q)' if golden3 else 'golden-2 (không Soft-Q)'} | Rust loader: {HAS_RUST_LOADER}")
    fails = []

    kw = dict(batch_size=64, rollout_k=6, offpv_k=6, max_soft_q=6, shuffle_row_groups=False, rows_per_call=512)
    py = collect(ChessWorldModelParquetDataset(f0, use_rust=False, **kw), args.batches)
    if HAS_RUST_LOADER:
        rs = collect(ChessWorldModelParquetDataset(f0, use_rust=True, **kw), args.batches)
        assert len(rs) == len(py) and rs, "số batch khác nhau"
        for bi, (a, b) in enumerate(zip(rs, py)):
            if set(a) != set(b):
                fails.append(f"khóa khác nhau: {set(a) ^ set(b)}")
                break
            for k in a:
                if a[k].shape != b[k].shape:
                    fails.append(f"batch {bi} {k}: shape {a[k].shape} vs {b[k].shape}")
                elif a[k].dtype.kind == "f":
                    if not np.allclose(a[k], b[k], atol=1e-5):
                        fails.append(f"batch {bi} {k}: lệch tối đa {np.abs(a[k] - b[k]).max():.3g}")
                elif not np.array_equal(a[k], b[k]):
                    fails.append(f"batch {bi} {k}: {int((a[k] != b[k]).sum())} phần tử khác")
        print(f"1. Rust == Python trên {len(rs)} batch: {'OK' if not fails else 'LỖI'}")
    else:
        print("1. Bỏ qua (chưa build Rust loader)")
        rs = py

    b = rs[0]
    pv_len, off_len = b["pv_len"], b["off_pv_len"]
    if not ((pv_len >= 1) & (pv_len <= 6)).all():
        fails.append("pv_len ngoài [1, 6]")
    if not ((off_len >= 1) & (off_len <= 6)).all():
        fails.append("off_pv_len ngoài [1, 6]")
    if b["sq_feats_all"].shape[1:] != (7, 64, 19) or b["rule_feats_all"].shape[1:] != (7, 16):
        fails.append(f"shape đầu vào sai {b['sq_feats_all'].shape}")
    import torch
    legal0 = unpack_legal_mask_torch(torch.from_numpy(b["legal_masks_packed"][:, 0])).numpy()
    if not legal0[np.arange(len(legal0)), b["pv_actions"][:, 0]].all():
        fails.append("nước PV1[0] không nằm trong legal mask t=0")
    n_sq = b["soft_q_mask"].sum(1)
    print(f"2. pv_len TB {pv_len.mean():.2f} | off_pv_len TB {off_len.mean():.2f} | Soft-Q ứng viên TB {n_sq.mean():.2f} "
          f"| cliff_mask {b['cliff_mask'].mean():.0%} | delta_v TB {b['delta_v'].mean():.3f}")
    if golden3:
        if (n_sq > 1).mean() < 0.9:
            fails.append("golden-3 nhưng Soft-Q ít ứng viên")
        if not (b["cliff_mask"] == b["has_offpv_eval"]).all():
            fails.append("golden-3: cliff_mask phải = has_offpv_eval")
        if not (b["soft_q_actions"][:, 0] == b["pv_actions"][:, 0]).all():
            fails.append("Soft-Q[0] phải là nước PV1")
    else:
        if not (n_sq == 1).all():
            fails.append("golden-2: Soft-Q phải lùi về One-Hot")
    if (b["delta_v"] < 0).any():
        fails.append("delta_v âm (thiếu cột delta_v?)")

    # 4. Lát không chồng nhau, phủ đủ row group (xáo trộn bật)
    if HAS_RUST_LOADER:
        import chess_wm_loader
        n_rows = pq.ParquetFile(f0).metadata.row_group(0).num_rows
        from collections import Counter
        def fp(rb):
            return (rb["eval_cp"][0], rb["pv_actions"][0].tobytes(), rb["sq_feats_all"][0, 0].tobytes(),
                    rb["rule_feats_all"][0, 0].tobytes(), rb["off_pv_actions"][0].tobytes())
        sliced = Counter(fp(rb) for off in range(0, n_rows, 512)
                         for rb in chess_wm_loader.load_row_group_v4(f0, 0, 1, 6, 6, 6, True, 12345, off, 512))
        # Bản tham chiếu: cùng row group, KHÔNG xáo, cũng theo lát 512 (nạp nguyên cụm tốn vài GB RAM)
        whole = Counter(fp(rb) for off in range(0, n_rows, 512)
                        for rb in chess_wm_loader.load_row_group_v4(f0, 0, 1, 6, 6, 6, False, 0, off, 512))
        # So đa tập (không đếm "duy nhất"): thế cờ và bản đối xứng màu của nó cho tensor giống hệt nhau
        # (mã hóa theo góc nhìn bên đi) nên có thể trùng vân tay một cách hợp lệ.
        print(f"4. Lát xáo trộn: {sum(sliced.values())} mẫu / {n_rows} dòng row group 0 | "
              f"khớp nạp nguyên row group: {sliced == whole} | cặp vân tay trùng hợp lệ: {n_rows - len(whole)}")
        if sum(sliced.values()) != n_rows or sliced != whole:
            fails.append("các lát chồng nhau hoặc thiếu dòng")

    for f in fails:
        print("FAIL:", f)
    print("KẾT LUẬN:", "PASS" if not fails else "FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
