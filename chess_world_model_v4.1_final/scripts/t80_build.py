"""
Tải data test80 của Leela theo luồng và đóng thành shard gọn (chess_wm/t80.py). Không cần GPU: chạy trên Colab CPU.

  python scripts/t80_build.py --out DIR [--shards 100 --per-shard 500000 --per-game 20 --workers 4]
Mỗi shard lấy từ MỘT file tar khác nhau, thứ tự shard đã trộn theo thời gian => 10 shard đầu (5M thế) cũng trải khắp các tháng.
Bị ngắt thì chạy lại đúng lệnh: shard xong rồi được bỏ qua. Danh sách file chốt ở lần chạy đầu (DIR/files.json).
"""
from __future__ import annotations
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_wm import t80  # noqa: E402

URL = "https://storage.lczero.org/files/training_data/test80/"      # giấy phép ODbL; dự án Leela hướng dẫn tải từ đây


def get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "t80-downloader/1.0"}), timeout=120)


def exact(f, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        c = f.read(min(n - len(out), 1 << 20))
        if not c:
            raise EOFError
        out += c
    return bytes(out)


def games_of(f):
    """Nội dung từng file .gz trong luồng tar. Luồng đứt giữa chừng => EOFError (hàm gọi quyết định), hết tar thì dừng."""
    while True:
        try:
            h = exact(f, 512)
        except EOFError:
            return
        if h[0] == 0:
            return
        n = int(h[124:136].strip(b"\0 ") or b"0", 8)
        data = exact(f, n + (-n % 512))[:n]
        if h[:100].split(b"\0")[0].endswith(b".gz"):
            yield data


def list_files(min_bytes: int):
    with get(URL) as r:
        html = r.read().decode()
    return sorted(m[0] for m in re.findall(r'href="(training-run1-test80-\d{8}-\d{4}\.tar)">.*?</a>\s+\S+ \S+\s+(\d+)', html) if int(m[1]) >= min_bytes)


TICK = float(os.environ.get("T80_TICK", 30))      # giây giữa hai dòng tiến độ của mỗi luồng


def build(name: str, out: str, rows: int, per_game: int, seed: int) -> dict:
    """Một shard. Ghi file tạm rồi đổi tên: có file = shard trọn vẹn."""
    for attempt in range(6):
        rng = np.random.default_rng([seed, attempt])
        seen, parts, buf, n, games, bad, odd, t0 = set(), [], [], 0, 0, 0, 0, time.time()

        tick = t0

        def flush():
            nonlocal n, tick
            g, zq, zd = (np.concatenate([b[i] for b in buf]) for i in range(3))
            buf.clear()
            r = t80.convert(g, zq, zd)
            keep = []
            for i, key in enumerate(zip(map(bytes, r["board"]), r["flags"].tolist(), r["ep"].tolist())):
                h = hash(key)
                if h not in seen:
                    seen.add(h)
                    keep.append(i)
            parts.append(r[keep])
            n += len(keep)
            if time.time() - tick >= TICK:
                tick = time.time()
                print(f"  ... {os.path.basename(out)}: {n:,}/{rows:,} thế ({n / rows:.0%}), {n / (tick - t0):,.0f} thế/s", flush=True)
        try:
            with get(URL + name) as f:
                for gz in games_of(f):
                    try:
                        g = t80.read_game(gz)
                        if not t80.is_standard(g):
                            odd += 1
                            continue
                        buf.append(t80.sample_game(g, per_game, rng))
                        games += 1
                    except (ValueError, t80.zlib.error):
                        bad += 1
                        if bad > 50 and bad > games:
                            raise RuntimeError(f"{name}: hầu hết ván không đọc được")
                    if len(buf) >= 128:
                        flush()
                        if n >= rows:
                            break
            if buf:
                flush()
            if n < rows // 2:
                raise EOFError(f"chỉ được {n} thế")
            r = np.concatenate(parts)[:rows]
            rng.shuffle(r)
            np.save(out + ".tmp.npy", r)
            os.replace(out + ".tmp.npy", out)
            return {"shard": os.path.basename(out), "rows": len(r), "games": games, "chess960": odd, "bad": bad, "sec": round(time.time() - t0)}
        except (OSError, EOFError) as e:
            if attempt == 5:
                raise RuntimeError(f"{name}: tải hỏng 6 lần ({e!r})")
            print(f"  {os.path.basename(out)}: đứt mạng ({e!r}), thử lại lần {attempt + 2}", flush=True)
            time.sleep(10 * 2 ** attempt)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=100)
    ap.add_argument("--per-shard", type=int, default=500_000)
    ap.add_argument("--per-game", type=int, default=20)
    ap.add_argument("--val-rows", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = {"per_shard": a.per_shard, "per_game": a.per_game, "val_rows": a.val_rows}
    meta = f"{a.out}/files.json"
    if os.path.exists(meta):
        with open(meta) as f:
            m = json.load(f)
        if m["cfg"] != cfg:
            raise SystemExit(f"LỖI: {a.out} đã có shard của cấu hình khác {m['cfg']}. Dùng thư mục khác.")
    else:                                                    # trộn cố định; muốn nhiều shard hơn về sau thì lấy tiếp trong danh sách
        fs = list_files(int(a.per_shard / a.per_game * 22_000 * 1.3))
        step = max(1, len(fs) // 1000)
        fs = fs[::step]
        random.Random(80).shuffle(fs)
        m = {"cfg": cfg, "val": fs[0], "train": fs[1:]}
        with open(meta + ".tmp", "w") as f:
            json.dump(m, f)
        os.replace(meta + ".tmp", meta)
    if len(m["train"]) < a.shards:
        raise SystemExit(f"LỖI: chỉ có {len(m['train'])} file nguồn")
    jobs = [(m["val"], f"{a.out}/val.npy", a.val_rows, a.per_game, 10 ** 6)]
    jobs += [(m["train"][i], f"{a.out}/train_{i:04d}.npy", a.per_shard, a.per_game, i) for i in range(a.shards)]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{len(jobs) - len(todo)}/{len(jobs)} shard đã có, còn {len(todo)}. Mỗi luồng báo tiến độ ~{TICK:.0f} giây một lần", flush=True)
    t0, done, rows, fail = time.time(), 0, 0, []
    with ProcessPoolExecutor(a.workers) as ex:
        fut = [ex.submit(build, *j) for j in todo]
        for f in as_completed(fut):
            try:
                r = f.result()
            except Exception as e:
                fail.append(str(e))
                print("HỎNG:", e, flush=True)
                continue
            done, rows = done + 1, rows + r["rows"]
            h = (time.time() - t0) / 3600
            print(f"{r['shard']}: {r['rows']:,} thế / {r['games']:,} ván (bỏ {r['chess960']:,} ván Chess960), {r['sec']}s | tổng {rows / 1e6:.1f}M trong {h:.2f} giờ, còn ~{h / done * (len(todo) - done):.1f} giờ", flush=True)
    if fail:
        raise SystemExit(f"LỖI: {len(fail)} shard hỏng, chạy lại để tải tiếp")
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
