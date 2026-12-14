# Colab cell 2/2: train G3 trên data test80, Dynamics đóng băng. Cần A100 (L4 cũng được, chậm hơn). Chạy sau colab_t80_data.py.
#   from google.colab import drive; drive.mount('/content/drive')
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_t80.py
# Làm 5M thế trước; hơn G3 rõ ràng thì tự train tiếp 50M, không thì dừng. Runtime ngắt => chạy lại cell, train tiếp từ checkpoint.
import glob, json, os, shutil, subprocess, sys

SIZES = globals().get("SIZES", "5,50")       # triệu thế
FORCE = globals().get("FORCE", False)        # True: vẫn train 50M dù 5M không hơn
AUTO_OFF = globals().get("AUTO_OFF", True)   # xong hoặc lỗi thì tắt máy, khỏi tốn đơn vị
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive"
CKPT = f"{DRIVE}/ckpt_v4_1_pro"
BASE, DATA, OUT = f"{CKPT}/g3/run1/train/ckpt_g3_final.pt", f"{CKPT}/t80/data", globals().get("T80_OUT", f"{CKPT}/t80/run1")
GOLD, L_GOLD, L_DATA = f"{DRIVE}/chess_wm_shards_gold_v4", "/content/data_gold_v4", "/content/t80"


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True, executable="/bin/bash").returncode:
        raise SystemExit(f"LỖI: {cmd}")


need = max(int(x) for x in SIZES.split(","))
for p in (BASE, f"{DATA}/val.npy", f"{GOLD}/manifest.json"):
    if not os.path.exists(p):
        raise SystemExit(f"LỖI: không thấy {p}. Đã nối Drive và chạy colab_t80_data.py chưa?")
have = sorted(glob.glob(f"{DATA}/train_*.npy"))
if sum(os.path.getsize(p) for p in have) // 140 < need * 10 ** 6:
    raise SystemExit(f"LỖI: mới có {sum(os.path.getsize(p) for p in have) / 140e6:.1f}M thế, cần {need}M. Chạy lại colab_t80_data.py (MILLIONS lớn hơn nếu thiếu chút ít)")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh("pip install -q maturin pyarrow python-chess")
sh(f"rm -rf /content/wheels && cd {CODE}/rust/chess_wm_loader && maturin build --release -q -o /content/wheels && "
   "pip install -q --force-reinstall --no-deps /content/wheels/chess_wm_loader-*.whl")
sh(f"mkdir -p {L_DATA} {L_GOLD} {OUT} && rsync -a --include='*.npy' --exclude='*' {DATA}/ {L_DATA}/ && rsync -a {GOLD}/ {L_GOLD}/")
hot = f"{CKPT}/g2/round1/parquet_val/val_*.parquet"
cmd = [sys.executable, "scripts/t80_pipeline.py", "--base", BASE, "--t80", L_DATA, "--golden", L_GOLD, "--out", OUT, "--sizes", SIZES]
cmd += ["--hot-val", hot] if glob.glob(hot) else []
cmd += ["--force"] if FORCE else []
p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                     env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
try:
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
except KeyboardInterrupt:                    # bấm Stop: dừng train, giữ máy
    os.killpg(p.pid, 15)
    AUTO_OFF = False
code = p.wait()
print("Mã thoát:", code, "| kết quả ở", OUT, flush=True)
if AUTO_OFF:
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()
