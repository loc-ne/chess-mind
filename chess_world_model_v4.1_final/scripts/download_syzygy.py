"""
Tải tablebase Syzygy 3-4-5 quân (O1) cho grounded search: WDL (~380 MB) + DTZ (~560 MB).
  python scripts/download_syzygy.py /content/syzygy            # WDL + DTZ (khuyên dùng)
  python scripts/download_syzygy.py /content/syzygy --wdl-only # chỉ WDL: chấm lá; gốc ≤5 quân vẫn search bình thường
Có thể chép thư mục lên Drive một lần rồi dùng lại: --syzygy /content/drive/MyDrive/syzygy
"""
from __future__ import annotations
import argparse
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://tablebase.lichess.ovh/tables/standard/"  # 3-4-5-wdl/ và 3-4-5-dtz/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--wdl-only", action="store_true")
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--retries", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    names = []  # (url, tên file)
    for sub, ext in [("3-4-5-wdl/", ".rtbw")] + ([] if args.wdl_only else [("3-4-5-dtz/", ".rtbz")]):
        url = args.base_url + sub
        html = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "replace")
        found = sorted({n for n in re.findall(r'href="([^"/?]+)"', html) if n.endswith(ext)})
        if not found:
            raise SystemExit(f"Không đọc được danh sách file ở {url}")
        names += [(url + n, n) for n in found]
    print(f"{len(names)} file -> {args.out_dir}", flush=True)

    def fetch(item):
        src, name = item
        dst = os.path.join(args.out_dir, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return 0
        tmp = dst + ".part"
        for attempt in range(args.retries):
            try:
                with urllib.request.urlopen(src, timeout=120) as resp, open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                os.replace(tmp, dst)
                return os.path.getsize(dst)
            except Exception as e:  # server hay reset kết nối khi tải nhiều luồng: chờ rồi thử lại
                wait = min(60, 2 ** attempt)
                print(f"  {name}: {type(e).__name__} ({e}) — thử lại sau {wait}s ({attempt + 1}/{args.retries})", flush=True)
                time.sleep(wait)
        raise SystemExit(f"Không tải được {name} sau {args.retries} lần — chạy lại lệnh để tiếp tục (file đã xong được giữ)")

    total = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for i, n in enumerate(ex.map(fetch, names)):
            total += n
            if (i + 1) % 50 == 0:
                print(f"  ... {i + 1}/{len(names)} ({total / 1e6:.0f} MB mới)", flush=True)
    print(f"Xong: {len(names)} file, {total / 1e6:.0f} MB tải mới")


if __name__ == "__main__":
    main()
