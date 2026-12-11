# Colab cell: train Phase 1 Chess World Model v4.1 trên A100 với Golden Dataset 20M (chess_wm_builder).
#   %run /content/chess-mind/chess_world_model_v4.1_final/colab_train_a100.py
# Chạy lại cell sau khi Colab ngắt => tự resume từ <OUT_DIR>/ckpt_latest.pt, bỏ qua phần dữ liệu đã train.
# Train chạy NỀN, log ở /content/train_phase1.log: bấm dừng cell chỉ dừng việc xem log, train vẫn chạy
# (để chạy cell khác). Chạy lại cell này khi train đang chạy => chỉ theo dõi log, không khởi động bản thứ hai.
import os, shutil, subprocess, sys, time

REPO = "/content/chess-mind"
CODE = f"{REPO}/chess_world_model_v4.1_final"
DRIVE_DATA = "/content/drive/MyDrive/chess_wm_shards_gold_v4"   # thư mục cell cào đã chép lên
LOCAL_DATA = "/content/data_gold_v4"                              # chép về SSD local: đọc nhanh hơn Drive nhiều
OUT_DIR = "/content/drive/MyDrive/ckpt_v4_1_pro"                  # checkpoint lưu thẳng lên Drive

PRESET = "pro"          # ~38.5M tham số
BATCH = 256             # bench A100 40GB (sampled+compile): 128 -> 851, 192 -> 891 pos/s; 256 ~31 GB VRAM. OOM thì hạ 192
ACCUM = max(1, 1024 // BATCH)  # giữ batch hiệu dụng ~1024 (LR 3e-4 chỉnh cho mức này)
EPOCHS = 2              # tổng số epoch; resume từ model epoch 1 => train epoch 2 (LR tự tăng dần lại, không nhảy vọt)
LR = 3e-4
GRAD_CKPT = "none"      # none | brain | dyn_brain | all  (theo bench_speed)
COMPILE = True          # gấp ~2.4x; mất ~4-6 phút biên dịch lúc khởi động
BRAIN_STATES = "sampled"  # Brain 5/13 trạng thái + trọng số importance (cùng mục tiêu về kỳ vọng); "all" = bản cũ
WORKERS = max(2, (os.cpu_count() or 4) - 2)

# 0. Drive PHẢI được mount: nếu không, checkpoint ghi vào thư mục local /content/drive/... và mất khi runtime reset
if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
assert os.path.isdir("/content/drive/MyDrive"), "Drive chưa mount — không train (checkpoint sẽ mất)"

def sh(cmd):
    # Colab không hiện stdout/stderr của tiến trình con -> đọc rồi in lại vào cell
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"LỖI (exit {p.returncode}): {cmd}")

sys.path.insert(0, f"{CODE}/scripts")
import importlib, watch_train
importlib.reload(watch_train)

if watch_train.train_running():
    print(">>> Train đang chạy nền — chỉ theo dõi log (không khởi động bản thứ hai).", flush=True)
else:
    # 1. Code mới nhất + Rust loader
    sh(f"git -C {REPO} pull --ff-only")
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    sh("pip install -q maturin pyarrow python-chess tqdm")
    sh(f"cd {CODE}/rust/chess_wm_loader && maturin build --release -q -o /content/wheels && "
       "pip install -q --force-reinstall --no-deps /content/wheels/chess_wm_loader-*.whl")

    # 2. Dữ liệu: Drive -> SSD local (một lần mỗi runtime)
    def _manifest(d):
        p = f"{d}/manifest.json"
        return open(p).read() if os.path.exists(p) else None

    if _manifest(LOCAL_DATA) != _manifest(DRIVE_DATA):  # chưa có, hoặc Drive đã có bản cào mới hơn (vd golden-3)
        shutil.rmtree(LOCAL_DATA, ignore_errors=True)
        os.makedirs(LOCAL_DATA, exist_ok=True)
        t = time.time()
        sh(f"cp {DRIVE_DATA}/*.parquet {DRIVE_DATA}/manifest.json {LOCAL_DATA}/")
        print(f"Đã chép dataset về SSD trong {time.time() - t:.0f}s")

    # 3. Kiểm tra nhanh loader trên dữ liệu thật trước khi đốt GPU
    sh(f"cd {CODE} && python tests/test_golden_loader.py {LOCAL_DATA} --batches 2")

    # Giữ riêng model epoch 1 trước khi epoch 2 ghi đè ckpt_v4_phase1_final.pt (bản từ trước khi có tên theo epoch)
    _final = f"{OUT_DIR}/ckpt_v4_phase1_final.pt"
    if os.path.exists(_final) and not any(n.startswith("ckpt_v4_phase1_ep") for n in os.listdir(OUT_DIR)):
        shutil.copyfile(_final, f"{OUT_DIR}/ckpt_v4_phase1_ep1.pt")
        print("Đã lưu bản sao model epoch 1: ckpt_v4_phase1_ep1.pt", flush=True)

    # 4. Train (stream log ra cell)
    cmd = [
        sys.executable, "train_phase1.py",
        "--train-parquet", f"{LOCAL_DATA}/train_*.parquet",
        "--val-parquet", f"{LOCAL_DATA}/val_*.parquet",
        "--preset", PRESET, "--rollout-k", "6", "--offpv-k", "6",
        "--batch-size", str(BATCH), "--grad-accum", str(ACCUM), "--epochs", str(EPOCHS),
        "--lr", str(LR), "--min-lr", str(LR / 10), "--warmup-steps", "1500",
        "--precision", "bf16", "--num-workers", str(WORKERS),
        "--log-every", "50", "--val-every", "1000", "--val-batches", "40", "--save-every", "500",
        "--keep-last", "3", "--out-dir", OUT_DIR, "--resume", "auto",
        "--grad-ckpt", GRAD_CKPT, "--brain-states", BRAIN_STATES,
    ] + (["--compile"] if COMPILE else [])
    print("$", " ".join(cmd), flush=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # bớt phân mảnh VRAM
    log = open(watch_train.LOG, "a")
    subprocess.Popen(["nohup"] + cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                     env={**os.environ, "PYTHONUNBUFFERED": "1"})
    time.sleep(2)

watch_train.watch()
