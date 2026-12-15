# Colab cell: train tiếp G3 trên Leela test80 (colab_t80_data.py) + golden-4 Stockfish (chess_wm_builder/colab_scrape_v5.py), Dynamics đóng băng.
# Mỗi bước số mẫu hai bên bằng nhau, loss 50/50. Cần A100 (L4 chậm hơn).
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_mix.py
# Cứ 1000 bước so với G3 trên val golden CŨ và tập nóng. Runtime ngắt => chạy lại cell, train tiếp từ checkpoint.
import glob, os, shutil, subprocess, sys

RUN = globals().get("RUN", "bt4")             # "bt4": lượt 2, train tiếp từ model trộn trên data BT4 | "t80": lượt 1 (từ G3, data test80)
LEELA_M = globals().get("LEELA_M", 100 if RUN == "bt4" else 50)         # triệu thế Leela = số mẫu Stockfish
HOURS = globals().get("HOURS", 2.0 if RUN == "bt4" else 5.5)      # lượt 2: ~2 giờ A100 (~20 đơn vị); trainer tự tính học được bao nhiêu % data            # trần giờ train: đo tốc độ thật rồi tự rút số bước cho vừa
TEST = globals().get("TEST", False)            # True: chạy thử ~60 bước bằng data đã có trên GPU MIỄN PHÍ (T4), kết quả bỏ đi
DEEP = globals().get("DEEP", "refute")         # "refute": gốc + phản đòn cho 1/4 mẫu | "all": thêm cả PV, nặng gần gấp đôi | "none"
MAX_STEPS = globals().get("MAX_STEPS", 0)     # vd 5000 = dừng sớm để xem; chạy lại với 0 = train tiếp, cùng lịch learning rate
AUTO_OFF = globals().get("AUTO_OFF", True)    # xong hoặc lỗi thì tắt máy
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive"
CKPT = f"{DRIVE}/ckpt_v4_1_pro"
SF = globals().get("SF", 0.0 if RUN == "bt4" else 1.0)      # tỉ trọng Stockfish so với Leela (0.25 = ~20% loss); 0 = bỏ hẳn Stockfish
W_VL = globals().get("W_VL", (1.0 if SF == 0 else 0.5) if RUN == "bt4" else 0.0)    # head value học thêm nhãn Leela (quy về thang Stockfish); 0 = chỉ Stockfish
if RUN == "bt4":
    BASE, MIX_OUT, NAME = f"{CKPT}/mix/run1/ckpt_mix_final.pt", globals().get("MIX_OUT", f"{CKPT}/mix/run2"), "ckpt_mix2_final.pt"
    T80, L_T80 = f"{CKPT}/bt4/data", "/content/bt4"
else:
    BASE, MIX_OUT, NAME = f"{CKPT}/g3/run1/train/ckpt_g3_final.pt", globals().get("MIX_OUT", f"{CKPT}/mix/run1"), "ckpt_mix_final.pt"
    T80, L_T80 = f"{CKPT}/t80/data", "/content/t80"
NEW, OLD, L_NEW, L_OLD = f"{DRIVE}/chess_wm_shards_gold_v5", f"{DRIVE}/chess_wm_shards_gold_v4", "/content/gold_v5", "/content/gold_v4_val"


if TEST:
    LEELA_M, MAX_STEPS, HOURS, AUTO_OFF, MIX_OUT, NEW = 1, 60, 0, False, "/content/mix_test", OLD
    shutil.rmtree(MIX_OUT, ignore_errors=True)


def run(cmd, log=None):
    """Colab giấu output của tiến trình con: đọc qua pipe rồi in. Trả mã thoát."""
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if log:
                log.write(line)
                log.flush()
    except KeyboardInterrupt:
        os.killpg(p.pid, 15)
        raise
    return p.wait()


def sh(cmd):
    print("$", cmd, flush=True)
    if run(cmd):
        raise SystemExit(f"LỖI: {cmd}")


for p in (BASE, f"{T80}/val.npy", *([f"{NEW}/manifest.json"] if SF else []), f"{OLD}/manifest.json"):     # manifest được chép sau cùng: có nó = đủ file
    if not os.path.exists(p):
        raise SystemExit(f"LỖI: không thấy {p}. Đã nối Drive và cào xong golden-4 chưa?")
have = sum(os.path.getsize(p) for p in glob.glob(f"{T80}/train_*.npy")) // 140
if have < LEELA_M * 10 ** 6:
    raise SystemExit(f"LỖI: mới có {have / 1e6:.1f}M thế Leela, cần {LEELA_M}M. Chạy colab_t80_data.py với MILLIONS = {LEELA_M}")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh("pip install -q maturin pyarrow python-chess")
sh("rm -rf /content/wheels && cd rust/chess_wm_loader && maturin build --release -q -o /content/wheels && "
   "pip install -q --force-reinstall --no-deps /content/wheels/chess_wm_loader-*.whl")
# Chạy thử: chỉ chép vài file
t80_src = ("rsync -a " + " ".join(sorted(glob.glob(f"{T80}/train_*.npy"))[:2]) + f" {T80}/val.npy") if TEST else f"rsync -a {T80}/*.npy"
new_src = f"rsync -a {sorted(glob.glob(f'{NEW}/train_*.parquet'))[0]}" if TEST else f"rsync -a {NEW}/"
if TEST:
    L_T80, L_NEW = L_T80 + "_test", L_NEW + "_test"
new_src = f"{new_src} {L_NEW}/" if SF else "true"                  # bỏ Stockfish: khỏi chép golden-4 (chỉ cần tập val golden cũ để đo)
sh(f"mkdir -p {L_NEW} {L_OLD} {L_T80} {MIX_OUT} && {t80_src} {L_T80}/ && {new_src} && rsync -a {OLD}/val_*.parquet {L_OLD}/")
hot = f"{CKPT}/g2/round1/parquet_val/val_*.parquet"
val = ["--val-sf", f"golden_cu={L_OLD}/val_*.parquet"] + (["--val-sf", f"nong={hot}"] if glob.glob(hot) else [])
bs, acc, code = (128 if TEST else 512), 2, 3
try:
    with open(f"{MIX_OUT}/log.txt", "a", encoding="utf-8") as f:
        while code == 3 and bs >= 128:                               # 3 = hết VRAM: batch nhỏ lại một nửa, train tiếp
            code = run([sys.executable, "train_t80.py", "--init-from", BASE, "--t80", L_T80, "--limit", str(LEELA_M * 10 ** 6),
                        *(["--golden", f"{L_NEW}/train_*.parquet", "--sf-weight", str(SF)] if SF else []), "--batch-size", str(bs),
                        "--max-steps", str(MAX_STEPS), "--golden-batch", str(max(32, int(bs * SF))), "--grad-accum", str(acc),
                        "--num-workers", str(max(2, (os.cpu_count() or 4) - 2)), "--out-dir", MIX_OUT, "--name", NAME, "--w-value-leela", str(W_VL),
                        "--val-every", "1000", "--compile", "--sf-deep", DEEP, "--hours", str(HOURS), "--save-every", "30" if TEST else "2000",
                        "--log-every", "10" if TEST else "50", *(["--allow-no-bf16", "--val-sf-rows", "2048"] if TEST else []), *val], f)
            bs, acc = bs // 2, acc * 2
    print("Mã thoát:", code, "| kết quả ở", MIX_OUT, flush=True)
except KeyboardInterrupt:
    AUTO_OFF = False
    print("Đã dừng train, giữ máy. Chạy lại cell để train tiếp", flush=True)
if AUTO_OFF:
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()
