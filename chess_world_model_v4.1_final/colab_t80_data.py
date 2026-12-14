# Colab cell 1/2: tải data test80 của Leela về Drive. Dùng runtime CPU (KHÔNG bật GPU, khỏi tốn đơn vị A100).
#   from google.colab import drive; drive.mount('/content/drive')
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_t80_data.py
# 50M thế = ~60 GB tải về, ~7 GB trên Drive. Bị ngắt thì chạy lại: shard nào xong rồi thì bỏ qua.
import os, shutil, subprocess, sys

MILLIONS = globals().get("MILLIONS", 50)      # tăng lên rồi chạy lại = tải thêm, giữ phần cũ
WORKERS = globals().get("WORKERS", 4)         # số luồng tải; đừng tăng nhiều, đây là server cộng đồng
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
OUT = globals().get("T80_DATA_OUT", "/content/drive/MyDrive/ckpt_v4_1_pro/t80/data")

if not os.path.isdir("/content/drive/MyDrive"):
    raise SystemExit("LỖI: chưa nối Drive")
os.makedirs(OUT, exist_ok=True)
free = shutil.disk_usage("/content/drive/MyDrive").free / 1e9
if free < MILLIONS * 0.14 + 1:
    raise SystemExit(f"LỖI: Drive chỉ còn {free:.0f} GB, cần ~{MILLIONS * 0.14 + 1:.0f} GB")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-chess", "pyarrow"], check=True)


def run(*cmd):
    """Colab không hiện output của tiến trình con: đọc qua pipe rồi in."""
    p = subprocess.Popen([sys.executable, *cmd], cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
    finally:
        p.terminate() if p.poll() is None else None
    return p.wait()


if run("scripts/t80_build.py", "--out", OUT, "--shards", str(MILLIONS * 2), "--workers", str(WORKERS)):
    raise SystemExit("LỖI: xem các dòng trên, rồi chạy lại cell này để tải tiếp")
print("Đang kiểm định data...", flush=True)
if run("scripts/t80_check.py", OUT, "--need", str(MILLIONS * 10 ** 6)):
    raise SystemExit("LỖI: data không đạt kiểm định, đừng train")
