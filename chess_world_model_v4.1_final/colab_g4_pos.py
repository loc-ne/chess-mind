# Colab CPU (KHÔNG cần GPU, miễn phí, vài phút): lấy thế cờ đã có điểm Stockfish từ kho golden để module nghĩ lại học.
# Ra: Drive ckpt_v4_1_pro/g4/g4_pos.jsonl.gz -> tải về, đưa vào Kaggle thành dataset Private, rồi chạy quick_g4.py.
import glob, gzip, json, os, random, zlib

COUNT = globals().get("COUNT", 300_000)
CODE = globals().get("CODE", "/content/chess-mind/chess_world_model_v4.1_final")
GOLD = globals().get("GOLD", "/content/drive/MyDrive/chess_wm_shards_gold_v4")
DST = globals().get("DST", "/content/drive/MyDrive/ckpt_v4_1_pro/g4/g4_pos.jsonl.gz")


def main():
    import pyarrow.parquet as pq
    if DST.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")
    with gzip.open(f"{CODE}/positions/g4_train.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    ban = set()
    for name in ("g4_probe", "g4_quick_test"):     # thế dùng để thi: không được học
        with gzip.open(f"{CODE}/positions/{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                ban.add(" ".join(r.get("start", r.get("f", "")).split()[:4]))
    hot, seen = len(rows), {" ".join(r["f"].split()[:4]) for r in rows}
    files = sorted(glob.glob(f"{GOLD}/train_*.parquet"))
    if not files:
        raise SystemExit(f"LỖI: không thấy {GOLD}/train_*.parquet")
    rng = random.Random(42)
    rng.shuffle(files)
    read = 0
    for p in files:
        pf = pq.ParquetFile(p)
        groups = list(range(pf.metadata.num_row_groups))
        rng.shuffle(groups)
        for g in groups[:max(1, len(groups) // 4)]:      # mỗi file lấy một phần: thế đa dạng hơn
            if len(rows) >= COUNT:
                break
            t = pf.read_row_group(g, columns=["fen", "soft_q_moves", "soft_q_winp"]).to_pydict()
            for fen, mv, wp in zip(t["fen"], t["soft_q_moves"], t["soft_q_winp"]):
                read += 1
                mv, wp = mv.split(), [float(x) for x in wp.split()]
                # Cần đủ 4 nước có điểm, chưa ngã ngũ, và chọn nước nào phải có khác biệt
                if len(mv) < 4 or not 0.05 < max(wp) < 0.95 or max(wp) - min(wp) < 0.01:
                    continue
                k = " ".join(fen.split()[:4])
                if k in seen or k in ban:
                    continue
                seen.add(k)
                rows.append({"f": fen if len(fen.split()) == 6 else k + " 0 1", "m": "", "p": dict(zip(mv, wp)), "n": len(mv), "g": zlib.crc32(k.encode()) % 1000, "r": 0})
                if len(rows) >= COUNT:
                    break
        if len(rows) >= COUNT:
            break
        print(f"{len(rows):,}/{COUNT:,} thế", flush=True)
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    with gzip.open(DST + ".tmp", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(DST + ".tmp", DST)
    print(f"XONG: {len(rows):,} thế ({hot:,} thế nóng + {len(rows) - hot:,} từ golden, đã đọc {read:,}) -> {DST} ({os.path.getsize(DST) / 1e6:.0f} MB)")
    if len(rows) < COUNT:
        print("Lưu ý: chưa đủ số thế yêu cầu")


main()
