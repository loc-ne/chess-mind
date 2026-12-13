# Kaggle cell: bot Lichess chạy bản mạnh nhất (G3 + WDL 0.5 + search Rust) trên GPU T4, tự thách bot khác.
#   %run -i /tmp/chess-mind/chess_world_model_v4.1_final/kaggle_bot.py
# Colab (GPU T4, đã nối Drive): cùng cell, model và module lấy từ Drive; đặt os.environ["LICHESS_TOKEN"] trước. Hết HOURS thì tự tắt máy.
# Kaggle cần: Internet On, Accelerator GPU T4, Secret LICHESS_TOKEN, và dataset chứa file .pt của model.
import glob, os, shutil, subprocess, sys

TC = globals().get("TC", "60+1,180+0,180+2")
COLAB = os.path.isdir("/content")
HOURS = globals().get("HOURS", 3 if COLAB else 11)       # phiên Kaggle tối đa 12 giờ
EXTRA = globals().get("EXTRA", [])       # vd ["--bots-only", "--range", "400"]
CODE = globals().get("CODE", "/content/chess-mind/chess_world_model_v4.1_final" if COLAB else "/tmp/chess-mind/chess_world_model_v4.1_final")
DRIVE = "/content/drive/MyDrive/ckpt_v4_1_pro"
WDL = globals().get("WDL", 0.5)           # +97 Elo so với 0 (chỉ model có head WDL: G3 trở đi)
RETHINK = globals().get("RETHINK", False)  # True: dùng g4_module.pt trong Input. Chỉ bật khi module đã thắng trận đấu
TMP = "/tmp/bot"


def sh(cmd, must=True):
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit(f"LỖI (exit {rc}): {cmd}")
    return rc


if not os.environ.get("LICHESS_TOKEN"):
    assert not COLAB, 'Chưa có token: os.environ["LICHESS_TOKEN"] = "lip_..."'
    from kaggle_secrets import UserSecretsClient
    os.environ["LICHESS_TOKEN"] = UserSecretsClient().get_secret("LICHESS_TOKEN")
if COLAB:
    ckpts = glob.glob(f"{DRIVE}/g3/run1/train/ckpt_g3_final.pt") + sorted(glob.glob(f"{DRIVE}/g4/run_*/g4_module.pt"), key=os.path.getmtime)
    assert ckpts, f"Không thấy model trong {DRIVE}: đã nối Drive chưa?"
else:
    ckpts = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True), key=os.path.getsize)
g3 = [p for p in ckpts if os.path.basename(p) == "ckpt_g3_final.pt"]
mods = [p for p in ckpts if os.path.basename(p) == "g4_module.pt"]
if g3:
    ckpts = g3
    EXTRA = [*(["--wdl-mix", str(WDL)] if "--wdl-mix" not in EXTRA else []), *EXTRA]
else:
    print("CẢNH BÁO: không thấy ckpt_g3_final.pt (bản mạnh nhất), dùng file .pt nặng nhất và không bật WDL", flush=True)
if RETHINK:
    assert mods, "RETHINK = True nhưng không thấy g4_module.pt trong Input"
    EXTRA = [*EXTRA, "--rethink", mods[-1]]
assert ckpts, "Không thấy file .pt nào trong /kaggle/input: bấm Add Input, chọn dataset chứa model"
print("Model:", ckpts[-1], "| tùy chọn:", " ".join(EXTRA), flush=True)

os.makedirs(TMP, exist_ok=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q maturin python-chess pyarrow requests")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
# Search Rust chỉ để nhanh hơn: build hỏng thì bot tự dùng bản Python
sh(f"rm -rf {TMP}/wheels && cd {CODE}/rust/chess_wm_loader && maturin build --release -q --target-dir {TMP}/target -o {TMP}/wheels && "
   f"pip install -q --force-reinstall --no-deps {TMP}/wheels/*.whl", must=False)
syz = []
if sh(f"cd {CODE} && {sys.executable} scripts/download_syzygy.py {TMP}/syzygy", must=False) == 0:  # bảng cờ tàn ≤ 5 quân, ~1 GB
    syz = ["--syzygy", f"{TMP}/syzygy"]

p = subprocess.Popen([sys.executable, "-u", "lichess_bot.py", "--ckpt", ckpts[-1], "--tc", TC, "--hours", str(HOURS), *syz, *EXTRA],
                     cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                     env={**os.environ, "PYTHONIOENCODING": "utf-8"})
try:
    for line in p.stdout:
        print(line, end="", flush=True)
except KeyboardInterrupt:  # nút Stop của Kaggle gửi SIGINT cho cả bot: bot đánh nốt ván rồi nghỉ
    print(">>> Chờ bot đánh nốt ván đang dở...", flush=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    COLAB = False  # người dùng bấm dừng: giữ máy để chạy lại
print(f">>> Bot đã nghỉ (exit {p.wait()})")
if COLAB and p.returncode == 0:
    from google.colab import runtime
    print("Tắt máy để khỏi tốn đơn vị.", flush=True)
    runtime.unassign()
