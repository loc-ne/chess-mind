# Colab cell 1/2: tải data tự chơi của Leela về Drive. Dùng runtime CPU (KHÔNG bật GPU, khỏi tốn đơn vị A100).
#   from google.colab import drive; drive.mount('/content/drive')
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_t80_data.py
# SOURCE = "bt4" (mặc định): data của mạng BT4, 800 lượt thăm/nước, kết quả ván đã chấm lại bằng tablebase 7 quân. File toàn ván Chess960 tự bỏ.
#          100M thế cần gần hết kho (~40 thế mỗi ván), tải ~80 GB, ~14 GB trên Drive.
# SOURCE = "test91": kho Leela đang chạy (4/2026 -> nay), ~1.7 TB, V6, ~815 lượt thăm/nước; tự trừ đi kết quả ván bằng deblunder của mình. Lấy 1105 file rải đều.
# SOURCE = "test80": data cũ (lượt trộn đầu tiên đã dùng 50M thế ở ckpt_v4_1_pro/t80/data).
# SINCE = "202608": chỉ lấy file từ tháng đó trở đi (chọn theo scripts/t91_probe.py), ghi vào thư mục riêng <nguồn>_<SINCE>.
# Bị ngắt thì chạy lại: shard nào xong rồi (hoặc file đã bỏ) thì bỏ qua.
import os, shutil, subprocess, sys

SOURCE = globals().get("SOURCE", "bt4")
MILLIONS = globals().get("MILLIONS", 100 if SOURCE == "bt4" else 50)      # tăng lên rồi chạy lại = tải thêm, giữ phần cũ
WORKERS = globals().get("WORKERS", 8)         # số luồng tải; đừng tăng quá 8, đây là server cộng đồng
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
SINCE = str(globals().get("SINCE", ""))
_DIR = {'bt4': 'bt4', 'test91': 't91'}.get(SOURCE, 't80') + (f"_{SINCE}" if SINCE else "")
OUT = globals().get("T80_DATA_OUT", f"/content/drive/MyDrive/ckpt_v4_1_pro/{_DIR}/data")
PER_GAME, PER_SHARD = (40, 400_000) if SOURCE == "bt4" else (20, 500_000)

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


if run("scripts/t80_build.py", "--out", OUT, "--source", SOURCE, "--rows", str(MILLIONS * 10 ** 6), "--per-shard", str(PER_SHARD),
       "--per-game", str(PER_GAME), "--workers", str(WORKERS), *(["--since", SINCE] if SINCE else [])):
    raise SystemExit("LỖI: xem các dòng trên, rồi chạy lại cell này để tải tiếp")
print("Đang kiểm định data...", flush=True)
if run("scripts/t80_check.py", OUT, "--need", str(int(MILLIONS * 0.9e6))):          # kho BT4 có thể hụt vài %
    raise SystemExit("LỖI: data không đạt kiểm định, đừng train")
