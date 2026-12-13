# G4 gọn trong ~1 giờ: tạo dữ liệu, train 4.1 và 4.2b, thi, rồi bản tốt nhất đấu G3; chạy được trên Kaggle (T4 x2, Internet On, Input có ckpt_g3_final.pt) hoặc Colab (L4, có Drive; xong tự tắt máy).
# Các bản học cùng dữ liệu, thi cùng thế. Trận đấu ngắn ở 400 nodes nên Elo chỉ là sơ bộ. Module: OUT/g4_module.pt (dùng với --rethink).
import glob, json, os, shutil, subprocess, sys, time

T0 = time.time()
COLAB = os.path.isdir("/content")
CODE = globals().get("CODE", "/content/chess-mind/chess_world_model_v4.1_final" if COLAB else "/tmp/chess-mind/chess_world_model_v4.1_final")
OUT = globals().get("OUT", "/content/g4q" if COLAB else "/kaggle/working/g4q")
# MINUTES (đặt trước %run): số phút tối đa để tạo dữ liệu. Mặc định 14; có g4_pos.jsonl.gz thì 300
POS = globals().get("POS", "")              # file thế cờ riêng; "" = tự tìm g4_pos.jsonl.gz trong Input / Drive, không có thì dùng 68k thế sẵn có
TEST = globals().get("TEST", 2500)
GAMES = globals().get("GAMES", 300)         # 0 = không đấu
NODES = 400
SYZ = globals().get("SYZ", "")
AUTO_OFF = globals().get("AUTO_OFF", COLAB)
DRIVE = "/content/drive/MyDrive/ckpt_v4_1_pro"


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"LỖI: {cmd}")


def both(cmds, gpu=True):
    ps = [subprocess.Popen([str(x) for x in c], cwd=CODE, env={**os.environ, **({"CUDA_VISIBLE_DEVICES": str(k % n_gpu)} if gpu else {})},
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
    pos = POS or ((glob.glob(f"{DRIVE}/g4/g4_pos.jsonl.gz") or [""]) if COLAB else
                  [x for x in glob.glob(globals().get("INPUT", "/kaggle/input") + "/**/g4_pos.jsonl*", recursive=True) if os.path.isfile(x)] or [""])[0]
    minutes = globals().get("MINUTES") or (300 if pos else 14)
    print("Thế để học:", pos or "68k thế sẵn có", f"| tối đa {minutes} phút", flush=True)
    install()
    os.environ.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    shutil.rmtree(OUT, ignore_errors=True)
    ck = f"{OUT}/g3.pt"
    os.makedirs(f"{OUT}/train")
    shutil.copyfile(hits[0], ck)
    for sub in ("test", "train"):     # dữ liệu của lần chạy trước bị ngắt: dùng lại, chỉ làm phần thiếu
        for p in [] if COLAB else glob.glob(f"{globals().get('INPUT', '/kaggle/input')}/**/g4q/{sub}/data_*.npz", recursive=True):
            if ".tmp" not in p:
                os.makedirs(f"{OUT}/{sub}", exist_ok=True)
                shutil.copyfile(p, f"{OUT}/{sub}/{os.path.basename(p)}")
    P = max(2, n_gpu)
    G = [sys.executable, "scripts/g4_rethink.py"]
    data = lambda sub, extra: both([[*G, "data", "--ckpt", ck, "--out", f"{OUT}/{sub}", "--trees", 32, "--depth", 6, "--shard", f"{k}/{P}", *extra] for k in range(P)])
    stage("G3 search các thế chưa học (bài thi)")
    data("test", ["--positions", f"{CODE}/positions/g4_quick_test.jsonl.gz", "--limit", TEST, "--snaps", "400"])
    stage(f"G3 search các thế để module học (tối đa {minutes} phút)")
    data("train", [*(["--positions", pos] if pos else []), "--snaps", "200,400", "--hours", minutes / 60])
    if COLAB:  # giữ dữ liệu để khỏi tạo lại
        shutil.copytree(OUT, f"{DRIVE}/g4/quick2", dirs_exist_ok=True, ignore=shutil.ignore_patterns("g3.pt"))
    stage("Train 3 module, G3 khóa")
    both([[*G, "train", "--ckpt", ck, "--out", f"{OUT}/train", "--name", n, "--epochs", e, "--batch", 64] for n, e in ((("brain", 1), ("latent", 2), ("scalar", 4)) if pos else (("brain", 3), ("latent", 4), ("scalar", 12)))])
    stage("KẾT QUẢ")
    both([[sys.executable, "scripts/g4_quick.py", "--ckpt", ck, "--out", OUT]])
    with open(f"{OUT}/quick.json", encoding="utf-8") as f:
        pick = json.load(f)["pick"]
    if pick:
        import torch
        c = torch.load(f"{OUT}/train/mod_{pick}.pt", map_location="cpu", weights_only=False)
        c["play"] = {**c["play"], "mode": "final"}
        torch.save(c, f"{OUT}/g4_module.pt")
        if COLAB:
            shutil.copytree(OUT, f"{DRIVE}/g4/quick_run", dirs_exist_ok=True, ignore=shutil.ignore_patterns("g3.pt", "data_*"))
    if pick and GAMES:
        mine = NODES - {"scalar": 0, "latent": 9, "brain": 30}[pick]      # trừ số bàn cờ module phải chạy qua G3
        stage(f"Đấu: G3 + module '{pick}' ({mine} nodes) với G3 thường ({NODES} nodes), {GAMES} ván")
        both([[sys.executable, "eval_arena.py", "--ckpt-a", ck, "--ckpt-b", ck, "--mode-a", "puct", "--mode-b", "puct", "--nodes-a", mine, "--nodes-b", NODES,
               "--wdl-mix-a", 0.5, "--wdl-mix-b", 0.5, "--rethink-a", f"{OUT}/g4_module.pt", "--games", GAMES, "--openings", "book", "--workers", n_gpu,
               "--pgn-out", f"{OUT}/match.pgn", "--result-json", f"{OUT}/match.json", *(["--syzygy", SYZ] if SYZ else [])]], gpu=False)
        sys.path[:0] = [CODE, f"{CODE}/scripts"]
        from g2_pipeline import elo_line
        e, err, r = elo_line(f"{OUT}/match.json")
        stage("ELO SƠ BỘ")
        print(f"G3 + nghĩ lại ({pick}) với G3: {e:+.1f} ±{err:.1f}  (W{r['w']} D{r['d']} L{r['l']})")
        print("=> " + ("THẮNG vượt sai số" if e > err else "THUA vượt sai số" if e < -err else "chưa phân thắng bại, cần nhiều ván hơn"))
        if COLAB:
            shutil.copytree(OUT, f"{DRIVE}/g4/quick_run", dirs_exist_ok=True, ignore=shutil.ignore_patterns("g3.pt", "data_*"))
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
