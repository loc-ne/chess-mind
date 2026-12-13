# Thử nhanh G4 chặng 4.2 (so với 4.1 gốc) trong ~40 phút, chạy được trên Kaggle (T4 x2, Internet On, Input có ckpt_g3_final.pt) hoặc Colab (L4, có Drive; xong tự tắt máy).
# Bốn bản học cùng dữ liệu, thi cùng thế: 4.1 chỉ con số / 4.1 xem thế cờ / 4.2a đọc cả biến 6 nước / 4.2b thêm Brain nghĩ lại. Không đo Elo.
import glob, os, shutil, subprocess, sys, time

T0 = time.time()
COLAB = os.path.isdir("/content")
CODE = globals().get("CODE", "/content/chess-mind/chess_world_model_v4.1_final" if COLAB else "/tmp/chess-mind/chess_world_model_v4.1_final")
OUT = globals().get("OUT", "/content/g4q" if COLAB else "/kaggle/working/g4q")
MINUTES = globals().get("MINUTES", 18)      # phút tạo dữ liệu train
TEST = globals().get("TEST", 2500)
AUTO_OFF = globals().get("AUTO_OFF", COLAB)
DRIVE = "/content/drive/MyDrive/ckpt_v4_1_pro"


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"LỖI: {cmd}")


def both(cmds):
    ps = [subprocess.Popen([str(x) for x in c], cwd=CODE, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k % n_gpu)},
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") for k, c in enumerate(cmds)]
    from threading import Thread
    ts = [Thread(target=lambda p=p: [print(x, end="", flush=True) for x in p.stdout]) for p in ps]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if any([p.wait() for p in ps]):
        raise SystemExit("LỖI: một tiến trình dừng giữa chừng, xem dòng trên")


def stage(s):
    print(f"\n=== phút {(time.time() - T0) / 60:.0f} | {s}", flush=True)


def install():
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    sh("pip install -q maturin python-chess pyarrow")
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
    sh(f"rm -rf /tmp/whl && cd {CODE}/rust/chess_wm_loader && maturin build --release -q --target-dir /tmp/rs -o /tmp/whl && "
       "pip install -q --force-reinstall --no-deps /tmp/whl/*.whl")


def main():
    global n_gpu
    stage("Cài đặt")
    if COLAB:
        if not os.path.ismount("/content/drive"):
            from google.colab import drive
            drive.mount("/content/drive")
        hits = glob.glob(f"{DRIVE}/g3/run1/train/ckpt_g3_final.pt")
    else:
        hits = glob.glob(globals().get("INPUT", "/kaggle/input") + "/**/ckpt_g3_final.pt", recursive=True)
    if not hits:
        raise SystemExit("LỖI: không thấy ckpt_g3_final.pt")
    n_gpu = int(subprocess.run([sys.executable, "-c", "import torch;print(torch.cuda.device_count())"], capture_output=True, text=True).stdout or 0)
    if not n_gpu:
        raise SystemExit("LỖI: chưa bật GPU")
    install()
    os.environ.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    shutil.rmtree(OUT, ignore_errors=True)
    ck = f"{OUT}/g3.pt"
    os.makedirs(f"{OUT}/train")
    shutil.copyfile(hits[0], ck)
    P = max(2, n_gpu)
    G = [sys.executable, "scripts/g4_rethink.py"]
    data = lambda sub, extra: both([[*G, "data", "--ckpt", ck, "--out", f"{OUT}/{sub}", "--trees", 32, "--depth", 6, "--shard", f"{k}/{P}", *extra] for k in range(P)])
    stage("G3 search các thế chưa học (bài thi)")
    data("test", ["--positions", f"{CODE}/positions/g4_quick_test.jsonl.gz", "--limit", TEST, "--snaps", "400"])
    stage(f"G3 search các thế để module học ({MINUTES} phút)")
    data("train", ["--snaps", "400", "--hours", MINUTES / 60])
    if COLAB:  # giữ dữ liệu để khỏi tạo lại
        shutil.copytree(OUT, f"{DRIVE}/g4/quick2", dirs_exist_ok=True, ignore=shutil.ignore_patterns("g3.pt"))
    stage("Train 4 bản module, G3 khóa")
    both([[*G, "train", "--ckpt", ck, "--out", f"{OUT}/train", "--name", n, "--epochs", e, "--batch", 64] for n, e in (("latent", 4), ("scalar", 12))])
    both([[*G, "train", "--ckpt", ck, "--out", f"{OUT}/train", "--name", n, "--epochs", 4, "--batch", 64] for n in ("deep", "brain")])
    stage("KẾT QUẢ")
    both([[sys.executable, "scripts/g4_quick.py", "--ckpt", ck, "--out", OUT]])
    os.remove(ck)
    print(f"\nXong sau {(time.time() - T0) / 60:.0f} phút", flush=True)


try:
    main()
except SystemExit as e:
    print(e, flush=True)
finally:
    if AUTO_OFF:
        print("Tắt máy để khỏi tốn đơn vị.", flush=True)
        from google.colab import drive, runtime
        drive.flush_and_unmount()
        time.sleep(5)
        runtime.unassign()
