# Colab cell: bot Lichess chạy model v5 (search PUCT theo WDL, Q khởi tạo từ q_wdl) trên GPU, tự thách bot khác.
#   %run -i /content/chess-mind/chess_world_model_v5/colab_bot_v5.py
# Cần trước: nối Drive, clone repo vào /content/chess-mind, os.environ["LICHESS_TOKEN"].
# Model: CKPT, hoặc /content/ckpt_best_infer.pt, hoặc Drive ckpt_v4_1_pro/v5/ckpt_best_infer.pt,
#        không có thì lấy từ Modal volume chess-v5-runs (cần Modal đã đăng nhập) rồi chép lên Drive cho lần sau.
import glob, os, shutil, subprocess, sys

TC = globals().get("TC", "60+1,180+0,180+2")
HOURS = globals().get("HOURS", 2)
Q_INIT = globals().get("Q_INIT", 0.5)       # 0 = FPU kiểu cũ, 1 = tin hẳn q_wdl cho nước chưa thăm
COMPILE = globals().get("COMPILE", True)  # True: torch.compile (nhanh nhất trên T4, ~2x) | "graphs": CUDA graphs tự ghi | False: không
VL_BATCH = globals().get("VL_BATCH", 64)    # số lá chấm cùng một lần trên GPU
PONDER = globals().get("PONDER", True)      # nghĩ trong giờ của đối thủ (cây được giữ lại cho nước sau)
HARD_MULT = globals().get("HARD_MULT", 2.5)  # search chưa ổn định: nghĩ tới hệ số này x thời gian dự định
EXTRA = globals().get("EXTRA", [])          # vd ["--bots-only", "--range", "400"]
COMBO = globals().get("COMBO", False)       # True: bộ search mới (+223 ±69 tự đấu ở 400 nodes). Bật sau khi colab_duel_v5.py xác nhận ở 3200 nodes
CKPT = globals().get("CKPT", "")
REPO = "/content/chess-mind"
CODE = f"{REPO}/chess_world_model_v5"
DRIVE_CK = "/content/drive/MyDrive/ckpt_v4_1_pro/v5/ckpt_best_infer.pt"
TMP = "/tmp/bot"


def sh(cmd, must=True):
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit(f"LỖI (exit {rc}): {cmd}")
    return rc


assert os.environ.get("LICHESS_TOKEN"), 'Chưa có token: os.environ["LICHESS_TOKEN"] = ...'
assert os.path.isdir(CODE), f"Không thấy {CODE}: clone repo trước"
os.makedirs(TMP, exist_ok=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow requests")

ck = CKPT or next((p for p in ("/content/ckpt_best_infer.pt", DRIVE_CK) if os.path.exists(p)), "")
if not ck:
    sh("pip install -q modal")
    sh("cd /content && modal volume get --force chess-v5-runs v5_main/ckpt_best_infer.pt .")
    ck = "/content/ckpt_best_infer.pt"
    if os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(os.path.dirname(DRIVE_CK), exist_ok=True)
        shutil.copyfile(ck, DRIVE_CK)
        print("Đã chép model lên Drive:", DRIVE_CK, flush=True)
print("Model:", ck, flush=True)

if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf {TMP}/wheels && cd {CODE}/rust/chess_v5_rust && maturin build --release -q -i python3 --target-dir {TMP}/target -o {TMP}/wheels && "
   f"pip install -q --force-reinstall --no-deps {TMP}/wheels/chess_v5_rust-*.whl")
syz = []
if sh(f"cd {REPO}/chess_world_model_v4.1_final && {sys.executable} scripts/download_syzygy.py {TMP}/syzygy", must=False) == 0:
    syz = ["--syzygy", f"{TMP}/syzygy"]

cmd = [sys.executable, "-u", "lichess_bot_v5.py", "--ckpt", ck, "--tc", TC, "--hours", str(HOURS), "--q-init", str(Q_INIT), "--vl-batch", str(VL_BATCH),
       *(["--cuda-graphs"] if COMPILE == "graphs" else ["--compile"] if COMPILE else []), *([] if PONDER else ["--no-ponder"]), "--hard-mult", str(HARD_MULT), *syz,
       *(["--c-puct", "0.5", "--light", "3.5", "--forget", "8", "--reflex", "5", "--anchor", "3", "--root-c", "0.6"] if COMBO else []), *EXTRA]
p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                     env={**os.environ, "PYTHONIOENCODING": "utf-8"})
stopped = False
try:
    for line in p.stdout:
        print(line, end="", flush=True)
except KeyboardInterrupt:
    print(">>> Chờ bot đánh nốt ván đang dở...", flush=True)
    stopped = True
    for line in p.stdout:
        print(line, end="", flush=True)
print(f">>> Bot đã nghỉ (exit {p.wait()})")
if not stopped and p.returncode == 0:
    from google.colab import runtime
    print("Tắt máy để khỏi tốn đơn vị.", flush=True)
    runtime.unassign()
