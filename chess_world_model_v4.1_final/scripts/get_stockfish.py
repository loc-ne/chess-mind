"""
Tải Stockfish 19 (Linux x86-64, bản universal tự chọn mã theo CPU) và in ra đường dẫn.

Không dùng `apt install stockfish`: bản apt cũ và chậm hơn nhiều, mà chấm nhãn G2 bị giới hạn đúng bởi tốc độ này.

  python scripts/get_stockfish.py /content/sf        # dòng cuối = đường dẫn binary
"""
from __future__ import annotations
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request

VERSION = "19"
URL = f"https://github.com/official-stockfish/Stockfish/releases/download/sf_{VERSION}/stockfish-linux-x86-64-universal.tar.gz"


def get_stockfish(out_dir: str) -> str:
    final = os.path.join(out_dir, f"stockfish_{VERSION}")  # có số bản: không dùng nhầm binary bản cũ đã tải
    if os.path.exists(final):
        return final
    d = os.path.join(out_dir, f"unpack_{VERSION}")
    os.makedirs(d, exist_ok=True)
    tar = os.path.join(d, "sf.tar.gz")
    urllib.request.urlretrieve(URL, tar)
    with tarfile.open(tar) as t:
        t.extractall(d, filter="data")
    os.remove(tar)
    files = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.startswith("stockfish")]
    path = max(files, key=os.path.getsize)  # binary lớn hơn mọi file khác (chứa mạng NNUE)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    p = subprocess.run([path, "bench"], capture_output=True, text=True, timeout=300)
    m = re.search(r"Nodes/second\s*:\s*(\d+)", p.stderr + p.stdout)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"Stockfish {VERSION} không chạy được trên CPU này:\n{p.stderr[-1000:]}")
    print(f"  Stockfish {VERSION}: {int(m.group(1)):,} nodes/s (1 luồng)", flush=True)
    shutil.move(path, final)
    return final


if __name__ == "__main__":
    print(get_stockfish(sys.argv[1] if len(sys.argv) > 1 else "/content/sf"))
