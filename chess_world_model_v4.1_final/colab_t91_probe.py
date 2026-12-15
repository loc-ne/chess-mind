# Colab (runtime CPU): đo chất lượng nhãn test91 theo tháng, so với BT4, TRƯỚC khi cào. ~1 giờ, không tốn đơn vị.
#   from google.colab import drive; drive.mount('/content/drive')
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_t91_probe.py
# Kết quả: Drive ckpt_v4_1_pro/t91_probe.json (chạy lại = đo tiếp các tháng còn thiếu). Đọc bảng TỔNG KẾT ở cuối:
#   regret thấp = nhãn policy tốt. Chọn SINCE = tháng đầu tiên mà regret đã ngang các tháng sau (và không kém BT4 rõ rệt).
import os, subprocess, sys

POSITIONS = globals().get("POSITIONS", 500)       # số thế mỗi tháng (sai số regret ~ ±0.003)
NODES = globals().get("NODES", 300_000)
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
OUT = globals().get("PROBE_OUT", "/content/drive/MyDrive/ckpt_v4_1_pro/t91_probe.json")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-chess"], check=True)
sf = subprocess.run([sys.executable, "scripts/get_stockfish.py", "/content/sf"], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
p = subprocess.Popen([sys.executable, "scripts/t91_probe.py", "--stockfish", sf, "--out", OUT, "--positions", str(POSITIONS),
                      "--nodes", str(NODES), "--workers", str(os.cpu_count() or 2)],
                     cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", env={**os.environ, "PYTHONUNBUFFERED": "1"})
for line in p.stdout:
    print(line, end="", flush=True)
print("Mã thoát:", p.wait())
