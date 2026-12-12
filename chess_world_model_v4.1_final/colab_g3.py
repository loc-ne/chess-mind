# Colab cell: chạy TRỌN G3 (train Brain lặp + W/D/L -> đo -> đấu model gốc -> ladder Stockfish) trên A100 (L4 cũng được, chậm hơn).
#   %run /content/chess-mind/chess_world_model_v4.1_final/colab_g3.py
# Chạy NỀN, log ở /content/g3.log: bấm dừng cell chỉ dừng việc xem log. Muốn dừng hẳn: xem dòng in ra lúc bắt đầu.
# Runtime ngắt => chạy lại đúng cell này: train tiếp từ checkpoint gần nhất, trận nào xong rồi thì bỏ qua.
import os, shutil, subprocess, sys, time

EPOCHS = globals().get("EPOCHS", 1.0)    # số epoch golden (19 triệu mẫu mỗi epoch)
BATCH = globals().get("BATCH", 0)        # 0 = tự chọn theo VRAM, hết VRAM tự hạ một nửa
NAME = globals().get("NAME", "run1")     # đổi tên => làm lại từ đầu ở thư mục khác

REPO = "/content/chess-mind"
CODE = f"{REPO}/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive"
CKPT_DIR = f"{DRIVE}/ckpt_v4_1_pro"
DRIVE_DATA, LOCAL_DATA = f"{DRIVE}/chess_wm_shards_gold_v4", "/content/data_gold_v4"
HOT = f"{CKPT_DIR}/g2/round1"
BASE = f"{HOT}/train/ckpt_v4_phase1_final.pt"
OUT = f"{CKPT_DIR}/g3/{NAME}"
LOG, PID = "/content/g3.log", "/content/g3.pid"

if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
assert os.path.exists(BASE), f"Không thấy model G2: {BASE}"


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"LỖI (exit {p.returncode}): {cmd}")


def running():
    """Pipeline còn sống? Nó là trưởng nhóm tiến trình (start_new_session), PID ghi ở file."""
    try:
        pid = int(open(PID).read())
        with open(f"/proc/{pid}/cmdline") as f, open(f"/proc/{pid}/stat") as g:
            return pid if "g3_pipeline.py" in f.read() and g.read().rsplit(")", 1)[1].split()[0] != "Z" else 0
    except (OSError, ValueError):
        return 0


if running():
    print(">>> G3 đang chạy nền — chỉ theo dõi log.", flush=True)
else:
    # 1. Công cụ: Rust loader + search, Stockfish bản apt (cùng thước với mốc 2965)
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    sh("pip install -q maturin pyarrow python-chess")
    sh(f"rm -rf /content/wheels && cd {CODE}/rust/chess_wm_loader && maturin build --release -q -o /content/wheels && "
       "pip install -q --force-reinstall --no-deps /content/wheels/chess_wm_loader-*.whl")
    if not os.path.exists("/usr/games/stockfish"):
        sh("apt-get -qq update && apt-get -qq install -y stockfish > /dev/null")

    # 2. Dữ liệu về SSD local
    def _manifest(d):
        p = f"{d}/manifest.json"
        return open(p).read() if os.path.exists(p) else None

    if _manifest(DRIVE_DATA) is None or _manifest(LOCAL_DATA) != _manifest(DRIVE_DATA):
        shutil.rmtree(LOCAL_DATA, ignore_errors=True)
        os.makedirs(LOCAL_DATA)
        sh(f"cp {DRIVE_DATA}/*.parquet {LOCAL_DATA}/ && cp {DRIVE_DATA}/manifest.json {LOCAL_DATA}/")  # manifest sau cùng = chép đủ
    SYZYGY = ""
    if os.path.isdir(f"{DRIVE}/syzygy"):
        SYZYGY = "/content/syzygy"
        sh(f"mkdir -p {SYZYGY} && cp -rn {DRIVE}/syzygy/. {SYZYGY}/")

    # 3. Kiểm tra nhanh (vài chục giây) rằng search Rust trên máy này khớp bản Python, rồi mới tốn giờ GPU
    sh(f"cd {CODE} && {sys.executable} tests/test_g3.py")

    # 4. Pipeline chạy nền
    cmd = [sys.executable, "scripts/g3_pipeline.py", "--base", BASE, "--out-dir", OUT, "--golden", LOCAL_DATA,
           "--hot-dir", HOT, "--syzygy", SYZYGY, "--epochs", str(EPOCHS), "--batch-size", str(BATCH)]
    with open(LOG, "w") as log:
        p = subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    with open(PID, "w") as f:
        f.write(str(p.pid))
    print(f">>> G3 chạy nền. Muốn dừng hẳn (cả train lẫn Stockfish):  !kill -TERM -- -{p.pid}", flush=True)
    time.sleep(2)

# 5. Theo dõi log; chép log lên Drive mỗi phút
with open(LOG, encoding="utf-8", errors="replace") as f:
    t_copy = 0.0
    while True:
        alive = running()
        chunk = f.read()
        if chunk:
            print(chunk, end="", flush=True)
        if time.time() - t_copy > 60 or not alive:
            t_copy = time.time()
            os.makedirs(OUT, exist_ok=True)
            shutil.copyfile(LOG, f"{OUT}/pipeline.log")
        if not alive:
            print("\n>>> Pipeline đã dừng (xem các dòng cuối ở trên).", flush=True)
            break
        time.sleep(2)
