# Colab cell: chạy TRỌN một vòng G2 (thu thế cờ -> Stockfish chấm -> tinh chỉnh -> đo) trên A100.
#   %run /content/chess-mind/chess_world_model_v4.1_final/colab_g2.py
# Chạy NỀN, log ở /content/g2.log: bấm dừng cell chỉ dừng việc xem log. Muốn dừng hẳn: !pkill -f "[g]2_pipeline.py"
# Runtime ngắt => chạy lại đúng cell này, mỗi giai đoạn tự tiếp tục từ dữ liệu đã lưu trên Drive.
import os, shutil, subprocess, sys, time

ROUND = globals().get("ROUND", 1)        # vòng 2 trở đi lấy model của vòng trước làm gốc và cộng dồn dữ liệu nóng
POSITIONS = 300_000                      # số thế actor ghi lại
ACTOR_NODES = 160                        # nodes/nước khi tự chơi
LABELS = 100_000                         # số thế gửi Stockfish
SF_NODES = 250_000                       # node Stockfish mỗi thế (MultiPV 4)
HOT_FRAC = 0.25                          # tỉ lệ dữ liệu nóng trong batch (spec: 15-30%)
LR = 1e-4
BATCH = 256                              # OOM thì hạ 128

REPO = "/content/chess-mind"
CODE = f"{REPO}/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive"
CKPT_DIR = f"{DRIVE}/ckpt_v4_1_pro"
DRIVE_DATA, LOCAL_DATA = f"{DRIVE}/chess_wm_shards_gold_v4", "/content/data_gold_v4"
G2_DIR = f"{CKPT_DIR}/g2"
BASE = f"{CKPT_DIR}/ckpt_v4_phase1_final.pt" if ROUND == 1 else f"{G2_DIR}/round{ROUND - 1}/train/ckpt_v4_phase1_final.pt"
LOG = "/content/g2.log"

if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
assert os.path.exists(BASE), f"Không thấy checkpoint gốc: {BASE}"


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = ""
    for line in p.stdout:
        print(line, end="", flush=True)
        last = line.strip() or last
    if p.wait() != 0:
        raise SystemExit(f"LỖI (exit {p.returncode}): {cmd}")
    return last


def running():
    return subprocess.run(["pgrep", "-f", "g2_pipeline.py"], capture_output=True).returncode == 0


if running():
    print(">>> G2 đang chạy nền — chỉ theo dõi log.", flush=True)
else:
    # 1. Công cụ: Rust loader + builder, Stockfish 17.1 đúng loại CPU
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    sh("pip install -q maturin pyarrow python-chess")
    sh(f"cd {CODE}/rust/chess_wm_loader && maturin build --release -q -o /content/wheels && "
       "pip install -q --force-reinstall --no-deps /content/wheels/chess_wm_loader-*.whl")
    sh(f"cd {REPO}/chess_wm_builder && cargo build --release -q")
    SF = sh(f"{sys.executable} {CODE}/scripts/get_stockfish.py /content/sf17")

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

    # 3. Pipeline chạy nền
    cmd = [sys.executable, "scripts/g2_pipeline.py", "--base", BASE, "--round-dir", f"{G2_DIR}/round{ROUND}",
           "--golden", LOCAL_DATA, "--builder", f"{REPO}/chess_wm_builder/target/release/chess_wm_builder",
           "--stockfish", SF, "--syzygy", SYZYGY, "--positions", str(POSITIONS), "--actor-nodes", str(ACTOR_NODES),
           "--labels", str(LABELS), "--sf-nodes", str(SF_NODES), "--hot-frac", str(HOT_FRAC), "--lr", str(LR),
           "--batch-size", str(BATCH), "--grad-accum", str(max(1, 1024 // BATCH))]
    with open(LOG, "w") as log:
        subprocess.Popen(["nohup"] + cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    time.sleep(2)

# 4. Theo dõi log; chép log lên Drive mỗi phút
with open(LOG, encoding="utf-8", errors="replace") as f:
    t_copy = 0.0
    while True:
        alive = running()
        chunk = f.read()
        if chunk:
            print(chunk, end="", flush=True)
        if time.time() - t_copy > 60 or not alive:
            t_copy = time.time()
            os.makedirs(f"{G2_DIR}/round{ROUND}", exist_ok=True)
            shutil.copyfile(LOG, f"{G2_DIR}/round{ROUND}/pipeline.log")
        if not alive:
            print("\n>>> Pipeline đã dừng (xem các dòng cuối ở trên).", flush=True)
            break
        time.sleep(2)
