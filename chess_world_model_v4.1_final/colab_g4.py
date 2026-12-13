# Colab A100: G4 — dạy G3 so các nước với nhau (train_g4.py). CHỈ train: chạy nền, lưu lên Drive, xong hoặc lỗi thì TỰ TẮT máy.
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_g4.py
# Kết quả: Drive ckpt_v4_1_pro/g4/<NAME>/ckpt_g4_final.pt -> đem sang Kaggle chạy kaggle_g4.py.
# Bấm dừng cell chỉ dừng xem log; chạy lại cell thì xem tiếp. Máy bị ngắt: chạy lại cell, train tiếp từ lần lưu cuối.
import glob, os, random, shutil, subprocess, sys, time

HOURS = globals().get("HOURS", 1.2)            # giờ train thật (chưa kể ~15 phút cài đặt)
AUTO_OFF = globals().get("AUTO_OFF", True)
KIND = globals().get("KIND", "diff")            # loss so nước: diff | ce | kl (chess_wm/compare.py)
TRIAL = globals().get("TRIAL", "")             # vd "diff,ce": thi nhanh từng bản TRIAL_MIN phút rồi tắt máy, không train thật
TRIAL_MIN = globals().get("TRIAL_MIN", 10)
NAME = globals().get("NAME", "trial" if TRIAL else "run2")
if TRIAL:
    HOURS = TRIAL_MIN / 60
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive"
CKPT = f"{DRIVE}/ckpt_v4_1_pro"
GOLD, HOT = f"{DRIVE}/chess_wm_shards_gold_v4", f"{CKPT}/g2/round1"
G3 = f"{CKPT}/g3/run1/train/ckpt_g3_final.pt"
OUT = f"{CKPT}/g4/{NAME}"
LOC = "/content/g4_data"
LOG, PID, RC = "/content/g4.log", "/content/g4.pid", "/content/g4.rc"


def alive():
    try:
        with open(PID) as f:
            pid = int(f.read())
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError):
        return False


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-3000:], end="", flush=True)
    if p.returncode:
        raise SystemExit(f"LỖI (exit {p.returncode}): {cmd}")


def off():
    if AUTO_OFF:
        print("Tắt máy để khỏi tốn đơn vị.", flush=True)
        from google.colab import drive, runtime
        drive.flush_and_unmount()
        time.sleep(5)
        runtime.unassign()


def setup():
    if not os.path.ismount("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    if not gpu:
        raise SystemExit("LỖI: chưa có GPU. Runtime -> Change runtime type -> A100")
    print("GPU:", gpu, flush=True)
    files = sorted(glob.glob(f"{GOLD}/train_*.parquet"))
    for what, ok in ((G3, os.path.exists(G3)), (f"{GOLD}/train_*.parquet", files), (f"{HOT}/parquet_train", glob.glob(f"{HOT}/parquet_train/*.parquet"))):
        if not ok:
            raise SystemExit(f"LỖI: không thấy {what}")
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
    sh("pip install -q maturin pyarrow python-chess")
    sh(f"rm -rf /content/wheels && cd {CODE}/rust/chess_wm_loader && maturin build --release -q -o /content/wheels && "
       "pip install -q --force-reinstall --no-deps /content/wheels/chess_wm_loader-*.whl")
    sh(f"cd {CODE} && {sys.executable} tests/test_g4_compare.py")
    # Đủ dữ liệu cho số giờ này thôi (19 triệu mẫu, ~2000 mẫu/s là dư): khỏi chờ chép cả kho
    n = max(1, min(len(files), round(len(files) * min(1.0, HOURS * 3600 * 2000 / 19e6))))
    pick = sorted(random.Random(4).sample(files, n))
    t = time.time()
    for sub, src in (("gold", pick + sorted(glob.glob(f"{GOLD}/val_*.parquet"))[:1]),
                     ("hot", glob.glob(f"{HOT}/parquet_train/train_*.parquet") + glob.glob(f"{HOT}/parquet_val/val_*.parquet"))):
        os.makedirs(f"{LOC}/{sub}", exist_ok=True)
        for x in src:
            y = f"{LOC}/{sub}/{os.path.basename(x)}"
            if not os.path.exists(y) or os.path.getsize(y) != os.path.getsize(x):
                shutil.copyfile(x, y)
    shutil.copyfile(G3, f"{LOC}/g3.pt")
    print(f"Chép {n}/{len(files)} file dữ liệu xong sau {time.time() - t:.0f}s", flush=True)
    gb = int(gpu.splitlines()[0].split(",")[1]) / 1024
    return 1024 if gb > 30 else 640


def start():
    boards = setup()
    os.makedirs(OUT, exist_ok=True)
    base = (f'"{sys.executable}" -u train_g4.py --init-from {LOC}/g3.pt --golden {LOC}/gold --hot-dir {LOC}/hot --out-dir "{OUT}" --hours {HOURS} --kind {KIND} --guard 0.45')
    # Hết VRAM (mã 3) thì hạ nửa batch, gấp đôi tích lũy
    if TRIAL:
        from shlex import quote
        one = [f'{sys.executable} -u train_g4.py --init-from {LOC}/g3.pt --golden {LOC}/gold --hot-dir {LOC}/hot --out-dir /content/trial/{k} --hours {HOURS} '
               f'--kind {k} --val-batches 60 --val-at 0.5 --boards {boards} --accum {3 * 1024 // boards}' for k in TRIAL.split(",")]
        show = f"{sys.executable} scripts/g4_trial.py /content/trial"
        cmd = f"rm -rf /content/trial; cd {CODE}; " + "; ".join(f"echo; echo '##### BẢN {k}'; {c}" for k, c in zip(TRIAL.split(","), one)) + (
            f"; {show}; rc=$?; mkdir -p {quote(OUT)}; for k in {TRIAL.replace(',', ' ')}; do cp /content/trial/$k/train_log.jsonl {quote(OUT)}/$k.jsonl; done; echo $rc > {RC}")
    else:
        cmd = full(base, boards)
    if os.path.exists(RC):
        os.remove(RC)
    with open(LOG, "w") as f:
        p = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    with open(PID, "w") as f:
        f.write(str(p.pid))
    print(f"Train chạy nền. Muốn dừng hẳn:  !kill -TERM -- -{p.pid}", flush=True)


def full(base, boards):
    return (f"cd {CODE}; B={boards}; A={3 * 1024 // boards}; for i in 1 2 3; do {base} --boards $B --accum $A; rc=$?; "
           f"[ $rc -ne 3 ] && break; B=$((B/2)); A=$((A*2)); echo \"=> hạ xuống $B bàn cờ\"; done; echo $rc > {RC}")


try:
    if alive():
        print("Đang chạy sẵn, xem tiếp log.", flush=True)
    else:
        start()
    with open(LOG, encoding="utf-8", errors="replace") as f:
        while True:
            run = alive()                     # hỏi trước khi đọc: không sót dòng cuối
            text = f.read()
            if text:
                print(text, end="", flush=True)
            if not run:
                break
            time.sleep(2)
except KeyboardInterrupt:
    print("\nChỉ dừng xem log, train vẫn chạy nền. CHÚ Ý: phải chạy lại cell này thì máy mới tự tắt khi xong.")
except SystemExit as e:
    print(e, flush=True)
    off()
else:
    shutil.copyfile(LOG, f"{OUT}/colab_{time.strftime('%m%d_%H%M')}.log")
    ok = os.path.exists(RC) and open(RC).read().strip() == "0" and (TRIAL or os.path.exists(f"{OUT}/ckpt_g4_final.pt"))
    print(f"\n{'XONG' if ok else 'DỪNG VÌ LỖI (log đã lưu lên Drive)'}: {OUT}", flush=True)
    off()
