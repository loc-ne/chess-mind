"""
Tải data tự chơi của Leela theo luồng và đóng thành shard gọn (chess_wm/t80.py). Không cần GPU: chạy trên Colab CPU.

  python scripts/t80_build.py --out DIR [--source test80|test91|bt4] [--shards 100 --per-shard 500000 --per-game 20 --workers 4]
--source bt4: hai thư mục data của mạng BT4 (định dạng V7, 800 lượt thăm/nước). Các file ở đó xếp theo loại khai cuộc: cả file toàn ván
Chess960/DFRC thì tự bỏ (ghi train_XXXX.skip) và lấy file kế tiếp.
Mỗi shard lấy từ MỘT file tar khác nhau, thứ tự shard đã trộn theo thời gian => 10 shard đầu (5M thế) cũng trải khắp các tháng.
Bị ngắt thì chạy lại đúng lệnh: shard xong rồi được bỏ qua. Danh sách file chốt ở lần chạy đầu (DIR/files.json).
"""
from __future__ import annotations
import argparse
import http.client
import io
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

BASE = "https://storage.lczero.org/files/training_data/"      # giấy phép ODbL; dự án Leela hướng dẫn tải từ đây
SOURCES = {"test80": ["test80"], "test91": ["test91"], "bt4": ["cleanvisits-bt4tf13g-v7op1", "k2hybrid-bt4tf13g-v7op1"]}      # test91: V6, ~815 lượt thăm, 4/2026 -> nay
NET_ERR = (OSError, EOFError, http.client.HTTPException)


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


def list_files(dirs, min_bytes: int, max_bytes: float = float("inf")):
    out = []
    for d in dirs:
        with get(BASE + d + "/") as r:
            html = r.read().decode()
        out += [f"{d}/{m[0]}" for m in re.findall(r'href="(training-[\w.-]+\.tar)">.*?</a>\s+\S+ \S+\s+(\d+)', html) if min_bytes <= int(m[1]) < max_bytes]
    return sorted(out)


def url_of(name: str) -> str:
    return BASE + (name if "/" in name else "test80/" + name)          # files.json cũ của test80 chỉ ghi tên file


TICK = float(os.environ.get("T80_TICK", 30))      # giây giữa hai dòng tiến độ của mỗi luồng


def smart_idx(g, k: int, rng):
    """Như t80.sample_idx nhưng thế Leela phải nghĩ lại nhiều (kld: policy đổi sau search; |orig_q - best_q|: điểm đổi sau search) được bốc
    với trọng số 1..3. Vẫn rải theo ván, vẫn giữ thế thường. Mốc 0.34 và 0.07 = phân vị 90 đo trên test91 (24/12/2026)."""
    ok, zq, zd = t80.sample_idx(g, len(g), rng)            # mọi thế hợp lệ
    if len(ok) > k:
        hard = np.nan_to_num(g["kld"][ok] / 0.34).clip(0, 1) + np.nan_to_num(np.abs(g["orig_q"][ok] - g["best_q"][ok]) / 2 / 0.07).clip(0, 1)
        c = np.cumsum(1.0 + hard)
        ok = ok[np.unique(np.searchsorted(c, (np.arange(k) + rng.random(k)) * c[-1] / k, side="right").clip(0, len(ok) - 1))]
    return ok, zq, zd


def build(name: str, out: str, rows: int, per_game: int, seed: int, ctx: bool = False, smart: bool = False) -> dict:
    """Một shard. Ghi file tạm rồi đổi tên: có file = shard trọn vẹn. File gần như toàn ván Chess960 => {"skip": True}."""
    for attempt in range(6):
        rng = np.random.default_rng([seed, attempt])
        seen, parts, buf, n, games, bad, odd, t0, full = set(), [], [], 0, 0, 0, 0, time.time(), True

        tick = t0

        def flush():
            nonlocal n, tick
            if ctx:                                              # mỗi phần tử đã là bản ghi có ngữ cảnh ván (cần cả ván nên dựng ngay)
                r = np.concatenate(buf)
            else:
                g, zq, zd = (np.concatenate([b[i] for b in buf]) for i in range(3))
                r = t80.convert(g, zq, zd)
            buf.clear()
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
            with get(url_of(name)) as f:
                for gz in games_of(f):
                    try:
                        g = t80.read_game(gz)
                        if not t80.is_standard(g):
                            odd += 1
                            if odd >= 300 and games < 0.05 * odd:      # file toàn ván 960: đừng tải hết
                                return {"skip": True, "shard": os.path.basename(out), "chess960": odd, "games": games}
                            continue
                        if ctx:
                            idx, zq, zd = (smart_idx if smart else t80.sample_idx)(g, per_game, rng)
                            buf.append(t80.convert_ctx(g, idx, zq, zd))
                        else:
                            buf.append(t80.sample_game(g, per_game, rng))
                        games += 1
                    except (ValueError, t80.zlib.error):
                        bad += 1
                        if bad > 50 and bad > games:
                            raise RuntimeError(f"{name}: hầu hết ván không đọc được")
                    if len(buf) >= 128:
                        flush()
                        if n >= rows:
                            full = False
                            break
            if buf:
                flush()
            if n < min(rows, 20_000):                            # tải trọn file (luồng tar kết thúc bình thường) mà vẫn quá ít
                return {"skip": True, "shard": os.path.basename(out), "chess960": odd, "games": games}
            r = np.concatenate(parts)[:rows]
            rng.shuffle(r)
            np.save(out + ".tmp.npy", r)
            os.replace(out + ".tmp.npy", out)
            return {"shard": os.path.basename(out), "rows": len(r), "games": games, "chess960": odd, "bad": bad, "sec": round(time.time() - t0),
                    "whole_file": full}
        except NET_ERR as e:
            if attempt == 5:
                raise RuntimeError(f"{name}: tải hỏng 6 lần ({e!r})")
            print(f"  {os.path.basename(out)}: đứt mạng ({e!r}), thử lại lần {attempt + 2}", flush=True)
            time.sleep(10 * 2 ** attempt)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="test80", choices=sorted(SOURCES))
    ap.add_argument("--shards", type=int, default=100)
    ap.add_argument("--per-shard", type=int, default=500_000)
    ap.add_argument("--per-game", type=int, default=20)
    ap.add_argument("--val-rows", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rows", type=int, default=0, help="Dừng khi đủ ngần ấy thế (thay cho --shards); shard nhỏ hơn --per-shard nếu file nguồn hết ván")
    ap.add_argument("--ctx", action="store_true", help="Bản ghi có ngữ cảnh ván (t80.REC_CTX, 474 byte): 7 thế trước, bàn cờ sau 8/16/32 nửa nước, 4 nước tiếp theo")
    ap.add_argument("--since", default="", help="YYYYMM: chỉ lấy file từ tháng này trở đi (theo ngày trong tên file ...-YYYYMMDD-HHMM.tar)")
    ap.add_argument("--min-mb", type=float, default=0, help="Bỏ file tar nhỏ hơn (MB). 0 = theo cỡ shard (test80) / 100 (bt4)")
    ap.add_argument("--max-mb", type=float, default=0, help="Chỉ lấy file tar nhỏ hơn ngần này MB (0 = không chặn). Lượt t91c cũ chỉ lấy file >= 715 MB => 715 là không trùng file nào")
    ap.add_argument("--all-files", action="store_true", help="Dùng mọi file đạt điều kiện, không tỉa còn ~1000 file (cần khi cào hơn ~400M thế hoặc file nhỏ)")
    ap.add_argument("--smart", action="store_true", help="Bốc khéo: thế Leela phải nghĩ lại nhiều được bốc nhiều hơn, tối đa 3 lần (cần --ctx)")
    a = ap.parse_args()
    if a.smart and not a.ctx:
        ap.error("--smart cần --ctx")
    os.makedirs(a.out, exist_ok=True)
    cfg = {"per_shard": a.per_shard, "per_game": a.per_game, "val_rows": a.val_rows, "source": a.source}
    if a.ctx:                                                # chỉ ghi khi có, để files.json cũ vẫn khớp
        cfg["ctx"] = True
    if a.since:                                              # chỉ ghi khi có, để files.json cũ vẫn khớp
        cfg["since"] = a.since
    if a.smart:
        cfg["smart"] = True
    if a.max_mb:
        cfg.update(min_mb=a.min_mb, max_mb=a.max_mb)
    if a.all_files:
        cfg["all_files"] = True
    meta = f"{a.out}/files.json"
    if os.path.exists(meta):
        with open(meta) as f:
            m = json.load(f)
        m["cfg"].setdefault("source", "test80")             # files.json cũ của test80 chưa ghi nguồn
        if m["cfg"] != cfg:
            raise SystemExit(f"LỖI: {a.out} đã có shard của cấu hình khác {m['cfg']}. Dùng thư mục khác.")
    else:                                                    # trộn cố định; muốn nhiều shard hơn về sau thì lấy tiếp trong danh sách
        mb = a.min_mb or (100 if a.source == "bt4" else a.per_shard / a.per_game * 22_000 * 1.3 / 1e6)
        fs = list_files(SOURCES[a.source], int(mb * 1e6), a.max_mb * 1e6 if a.max_mb else float("inf"))
        if a.since:
            fs = [f for f in fs if re.search(r"-(\d{6})\d\d-\d{4}\.tar$", f).group(1) >= a.since]
            if not fs:
                raise SystemExit(f"LỖI: không có file nào từ {a.since}")
        if a.source != "bt4" and not a.all_files:                                # kho lớn: rải đều theo thời gian
            fs = fs[::max(1, len(fs) // 1000)]
        random.Random(80).shuffle(fs)
        m = {"cfg": cfg, "val": fs[:8], "train": fs[8:]}     # val: file đầu tiên không bị bỏ trong 8 file này
        with open(meta + ".tmp", "w") as f:
            json.dump(m, f)
        os.replace(meta + ".tmp", meta)
    vals = [m["val"]] if isinstance(m["val"], str) else m["val"]
    shard = lambda i: f"{a.out}/train_{i:04d}.npy"
    skip_of = lambda path: path[:-4] + ".skip"
    # Liệt kê thư mục MỘT lần rồi nhớ: mở lại mọi shard mỗi lần đếm làm sập kết nối Drive (Errno 107) khi có vài trăm shard.
    # Số thế tính từ cỡ file, không mở file.
    dt = t80.REC_CTX if a.ctx else t80.REC
    head = io.BytesIO()
    np.save(head, np.empty(0, dt))
    with os.scandir(a.out) as it:
        size = {e.name: e.stat().st_size for e in it if re.fullmatch(r"train_\d+\.(npy|skip)", e.name)}
    names = [os.path.basename(shard(i)) for i in range(len(m["train"]))]
    have = {i: round((size[x] - head.tell()) / dt.itemsize) for i, x in enumerate(names) if x in size}      # shard -> số thế
    skipped = {i for i, x in enumerate(names) if skip_of(x) in size}
    if not have and not skipped and time.time() - os.path.getmtime(meta) > 6 * 3600:      # Drive vừa nối có khi chưa liệt kê hết file
        raise SystemExit(f"LỖI: {a.out} có files.json cũ nhưng không thấy shard nào: có thể Drive chưa tải xong danh sách file. "
                         "Đợi một phút rồi chạy lại. Nếu thư mục trống thật thì xóa files.json trước.")
    n_have = lambda: len(have)
    have_rows = lambda: sum(have.values())
    enough = lambda busy: have_rows() + busy * a.per_shard >= a.rows if a.rows else n_have() + busy >= a.shards
    print(f"{n_have()} shard ({have_rows() / 1e6:.1f}M thế) đã có, cần {f'{a.rows / 1e6:.1f}M thế' if a.rows else f'{a.shards} shard'}, {len(skipped)} file đã bỏ (Chess960). "
          f"Mỗi luồng báo tiến độ ~{TICK:.0f} giây một lần", flush=True)
    t0, done, rows, fail, nxt, running = time.time(), 0, 0, [], 0, {}

    def next_job():
        """(file, đích, số thế, thế/ván, seed, file đánh dấu bỏ) kế tiếp; None nếu đã đủ shard (kể cả đang chạy) hoặc hết file."""
        nonlocal nxt
        if not os.path.exists(f"{a.out}/val.npy") and not any(j[1].endswith("val.npy") for j in running.values()):
            for k, v in enumerate(vals):
                if not os.path.exists(f"{a.out}/val_{k}.skip"):
                    return (v, f"{a.out}/val.npy", a.val_rows, a.per_game, 10 ** 6 + k, f"{a.out}/val_{k}.skip")
            raise SystemExit("LỖI: cả 8 file val đều bị bỏ")
        busy = sum(not j[1].endswith("val.npy") for j in running.values())
        while nxt < len(m["train"]) and not enough(busy):
            i, nxt = nxt, nxt + 1
            if i not in have and i not in skipped:
                return (m["train"][i], shard(i), a.per_shard, a.per_game, i, skip_of(shard(i)))
        return None

    with ProcessPoolExecutor(a.workers) as ex:
        def submit():
            while len(running) < a.workers:
                j = next_job()
                if j is None:
                    return
                running[ex.submit(build, *j[:5], a.ctx, a.smart and not j[1].endswith("val.npy"))] = j      # val luôn bốc đều
        submit()
        while running:
            f = next(as_completed(list(running)))
            j = running.pop(f)
            try:
                r = f.result()
            except Exception as e:
                fail.append(str(e))
                print("HỎNG:", e, flush=True)
            else:
                if r.get("skip"):
                    open(j[5], "w").close()
                    print(f"{r['shard']}: bỏ file {j[0]} ({r['chess960']:,} ván Chess960, {r['games']:,} ván thường)", flush=True)
                else:
                    done, rows = done + 1, rows + r["rows"]
                    if not j[1].endswith("val.npy"):
                        have[j[4]] = r["rows"]                   # j[4] = seed = số thứ tự shard
                    h, tot = (time.time() - t0) / 3600, have_rows()
                    left = max(0, a.rows - tot) / a.per_shard if a.rows else max(0, a.shards - n_have())
                    print(f"{r['shard']}: {r['rows']:,} thế / {r['games']:,} ván (bỏ {r['chess960']:,} ván Chess960), {r['sec']}s | "
                          f"đã có {tot / 1e6:.1f}M thế, lần này {rows / 1e6:.1f}M trong {h:.2f} giờ, còn ~{h / done * left:.1f} giờ", flush=True)
            if not fail:
                submit()
    if fail:
        raise SystemExit(f"LỖI: {len(fail)} shard hỏng, chạy lại để tải tiếp")
    if not enough(0):
        need = a.rows or a.shards * a.per_shard
        if have_rows() < 0.9 * need:
            raise SystemExit(f"LỖI: hết file nguồn, chỉ có {n_have()} shard, {have_rows():,} thế")
        print(f"Hết file nguồn: có {have_rows():,} thế, thiếu {1 - have_rows() / need:.0%} so với yêu cầu. Vẫn đủ để train", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
