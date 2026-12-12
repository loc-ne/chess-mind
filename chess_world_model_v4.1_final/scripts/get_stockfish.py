"""
Tải Stockfish 17.1 bản build cho CPU đang dùng (Linux) và in ra đường dẫn.

Vì sao không dùng `apt install stockfish`: bản apt build cho x86-64 chung nên NNUE chậm hơn bản AVX2/AVX-512 nhiều lần,
mà chấm nhãn G2 bị giới hạn đúng bởi tốc độ này. Script thử mọi bản CPU hỗ trợ bằng `bench`, giữ bản nhanh nhất.

  python scripts/get_stockfish.py /content/sf17        # dòng cuối = đường dẫn binary
"""
from __future__ import annotations
import os
import re
import stat
import subprocess
import sys
import tarfile
import urllib.request

URL = "https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-ubuntu-x86-64-{}.tar"


def cpu_flags() -> set:
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    return set()


def bench_nps(path: str) -> int:
    """nodes/s của `bench` mặc định (1 luồng); 0 nếu binary không chạy được trên CPU này."""
    try:
        p = subprocess.run([path, "bench"], capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return 0
    m = re.search(r"Nodes/second\s*:\s*(\d+)", p.stderr + p.stdout)
    return int(m.group(1)) if m and p.returncode == 0 else 0


def get_stockfish(out_dir: str) -> str:
    best_link = os.path.join(out_dir, "stockfish_best")
    if os.path.exists(best_link):
        return best_link
    os.makedirs(out_dir, exist_ok=True)
    fl = cpu_flags()
    cands = []
    if {"avx512f", "avx512bw", "avx512_vnni"} <= fl:
        cands.append("vnni512")
    if {"avx512f", "avx512bw"} <= fl:
        cands.append("avx512")
    if "bmi2" in fl:
        cands.append("bmi2")
    if "avx2" in fl:
        cands.append("avx2")
    if not cands:
        cands.append("sse41-popcnt")
    best, best_nps = None, 0
    for c in cands:
        d = os.path.join(out_dir, c)
        os.makedirs(d, exist_ok=True)
        tar = os.path.join(d, "sf.tar")
        try:
            urllib.request.urlretrieve(URL.format(c), tar)
            with tarfile.open(tar) as t:
                t.extractall(d, filter="data")
        except Exception as e:
            print(f"  {c}: bỏ qua ({type(e).__name__}: {e})", flush=True)
            continue
        finally:
            if os.path.exists(tar):
                os.remove(tar)
        path = os.path.join(d, "stockfish", f"stockfish-ubuntu-x86-64-{c}")
        if not os.path.exists(path):
            continue
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        nps = bench_nps(path)
        print(f"  Stockfish 17.1 {c}: {nps:,} nodes/s (1 luồng)", flush=True)
        if nps > best_nps:
            best, best_nps = path, nps
    if best is None:
        raise RuntimeError("Không chạy được bản Stockfish 17.1 nào trên CPU này")
    os.symlink(best, best_link)
    return best_link


if __name__ == "__main__":
    print(get_stockfish(sys.argv[1] if len(sys.argv) > 1 else "/content/sf17"))
