# Kaggle TPU v5e-8 Launcher for Chess Mind V5 (`train_v5_tpu.py`).
#
# Cách dùng trên Kaggle Notebook (chọn Accelerator: TPU VM v5e-8):
#   !git clone -q https://github.com/<user>/chess-mind.git /kaggle/working/chess-mind
#   # Sửa DATA_DIRS / INIT_FROM bên dưới hoặc gán biến trước khi %run -i:
#   %run -i /kaggle/working/chess-mind/chess_world_model_v5/kaggle_tpu_v5.py
#
# Mỗi phiên TPU Kaggle dài tối đa 9 giờ (`MAX_MINUTES = 500` mặc định tự lưu `ckpt_latest.pt` và thoát an toàn).
# Phiên sau chỉ cần chạy lại đúng lệnh này (đặt OUT_DIR trỏ tới checkpoint phiên trước): script tự resume.

import glob
import os
import shutil
import subprocess
import sys

REPO = globals().get("REPO", "/kaggle/working/chess-mind")
V5 = f"{REPO}/chess_world_model_v5"

# --- CẤU HÌNH DỮ LIỆU & CHECKPOINT ---
# Có thể truyền nhiều thư mục data, vd: ["/kaggle/input/t91c-part1", "/kaggle/input/bt4c-part1"]
DATA_DIRS = globals().get("DATA_DIRS", ["/kaggle/input/t91c"])
VAL_NPY = globals().get("VAL_NPY", "")                  # để trống -> tự lấy <DATA_DIRS[0]>/val.npy
SUBTLE_DIRS = globals().get("SUBTLE_DIRS", [])          # tùy chọn: thư mục từ mine_subtle_v5.py
SUBTLE_FRAC = globals().get("SUBTLE_FRAC", 0.25)
T80_960_DIRS = globals().get("T80_960_DIRS", [])        # tùy chọn: shard Chess960 castling==0

# Để trống "" nếu train từ đầu; nếu train nối từ bản 115M thì trỏ tới ckpt.pt / ckpt_best.pt (đủ aux_heads)
INIT_FROM = globals().get("INIT_FROM", "")
SKIP_ROWS = globals().get("SKIP_ROWS", 0)               # ví dụ 115_000_000 nếu bỏ qua 115M đã học
LIMIT = globals().get("LIMIT", 250_000_000)

# --- CẤU HÌNH TRAIN TPU v5e-8 ---
RUN_NAME = globals().get("RUN_NAME", "v5_tpu")
OUT_DIR = globals().get("OUT_DIR", "/kaggle/working/runs")
PRESET = globals().get("PRESET", "pro_v2")
PER_CHIP_BS = globals().get("PER_CHIP_BS", 256)         # 256 x 8 chip = 2048 global batch
MAX_MOVES = globals().get("MAX_MOVES", 96)              # padding cứng cho XLA
LR_MUON = globals().get("LR_MUON", 1e-2)                # nếu train nối từ ckpt.pt nên hạ ~3e-3
LR_ADAM = globals().get("LR_ADAM", 1e-3)                # nếu train nối từ ckpt.pt nên hạ ~3e-4
SKIP_AUX_WARMUP = globals().get("SKIP_AUX_WARMUP", False)  # True nếu train nối từ checkpoint đã qua warmup
VAL_EVERY = globals().get("VAL_EVERY", 2000)
SAVE_EVERY = globals().get("SAVE_EVERY", 1000)
LOG_EVERY = globals().get("LOG_EVERY", 50)
MAX_MINUTES = globals().get("MAX_MINUTES", 500.0)       # < 540 phút (9h Kaggle TPU limit)
IN_RAM_GB = globals().get("IN_RAM_GB", 64.0)
TMP = "/tmp/v5_tpu_build"


def sh(cmd: str, must: bool = True) -> int:
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit(f"LỖI (exit {rc}): {cmd}")
    return rc


assert os.path.isdir(V5), f"Không thấy {V5}: hãy clone repo chess-mind vào {REPO} trước"
if isinstance(DATA_DIRS, str):
    DATA_DIRS = [DATA_DIRS]
if isinstance(SUBTLE_DIRS, str):
    SUBTLE_DIRS = [SUBTLE_DIRS]
if isinstance(T80_960_DIRS, str):
    T80_960_DIRS = [T80_960_DIRS]

# 1. Kiểm tra & cài chess_v5_rust nếu chưa có
os.makedirs(TMP, exist_ok=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
try:
    import chess_v5_rust  # noqa: F401
    print("chess_v5_rust đã có sẵn.", flush=True)
except ImportError:
    sh(f"{sys.executable} -m pip install -q 'maturin>=1.5,<2.0'")
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
    sh(
        f"rm -rf {TMP}/w5 && cd {V5}/rust/chess_v5_rust && "
        f"maturin build --release -q -i {sys.executable} --target-dir {TMP}/t5 -o {TMP}/w5 && "
        f"{sys.executable} -m pip install -q --force-reinstall --no-deps {TMP}/w5/chess_v5_rust-*.whl"
    )

# 2. Cấu hình môi trường PJRT TPU v5e-8
os.environ["PJRT_DEVICE"] = "TPU"
os.environ["XLA_USE_BF16"] = "0"  # dùng autocast bf16 tường minh để giữ master weights fp32
os.makedirs(OUT_DIR, exist_ok=True)

cmd = [
    sys.executable, "-u", "train_v5_tpu.py",
    "--preset", PRESET,
    "--name", RUN_NAME,
    "--ab-dir", OUT_DIR,
    "--per-chip-batch", str(PER_CHIP_BS),
    "--max-moves", str(MAX_MOVES),
    "--limit", str(LIMIT),
    "--skip-rows", str(SKIP_ROWS),
    "--in-ram-gb", str(IN_RAM_GB),
    "--lr-muon", str(LR_MUON),
    "--lr-adam", str(LR_ADAM),
    "--val-every", str(VAL_EVERY),
    "--save-every", str(SAVE_EVERY),
    "--log-every", str(LOG_EVERY),
    "--max-minutes", str(MAX_MINUTES),
]
for d in DATA_DIRS:
    cmd.extend(["--t80", d])
if VAL_NPY:
    cmd.extend(["--val-npy", VAL_NPY])
for d in SUBTLE_DIRS:
    cmd.extend(["--subtle", d])
if SUBTLE_DIRS:
    cmd.extend(["--subtle-frac", str(SUBTLE_FRAC)])
for d in T80_960_DIRS:
    cmd.extend(["--t80-960", d])
if INIT_FROM:
    cmd.extend(["--init-from", INIT_FROM])
if SKIP_AUX_WARMUP:
    cmd.append("--skip-aux-warmup")

print("Chạy:", " ".join(cmd), flush=True)
rc = subprocess.run(cmd, cwd=V5).returncode
run_out = os.path.join(OUT_DIR, RUN_NAME)
print(f"\n=== KẾT THÚC (exit={rc}) | Thư mục output: {run_out} ===", flush=True)
for fn in sorted(glob.glob(f"{run_out}/*.pt")):
    sz = os.path.getsize(fn) / (1024 ** 2)
    print(f"  - {os.path.basename(fn)} ({sz:.1f} MB)", flush=True)
if rc:
    raise SystemExit(f"LỖI: mã thoát {rc}")
print("Để tiếp tục ở phiên Kaggle sau: lưu output thành Dataset/input rồi chép vào OUT_DIR/RUN_NAME để script tự resume từ ckpt_latest.pt.", flush=True)
