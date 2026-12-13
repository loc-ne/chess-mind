# G4 gọn: tạo dữ liệu, train 4.1 và 4.2b, thi, rồi bản tốt nhất đấu G3.
# Kaggle (T4 x2, Internet On): Input có ckpt_g3_final.pt. Input có thêm g4_module.pt / mod_*.pt => chỉ đấu. Colab (A100/L4, có Drive): tự tắt máy khi xong, không đấu nếu
# không đặt GAMES (đem g4_module.pt sang Kaggle đấu miễn phí); dữ liệu chép dần lên Drive, đứt thì chạy lại là làm tiếp.
# Các bản học cùng dữ liệu, thi cùng thế. Trận đấu ngắn ở 400 nodes nên Elo chỉ là sơ bộ. Module: OUT/g4_module.pt (dùng với --rethink).
import glob, json, os, shutil, subprocess, sys, threading, time

T0 = time.time()
COLAB = os.path.isdir("/content")
CODE = globals().get("CODE", "/content/chess-mind/chess_world_model_v4.1_final" if COLAB else "/tmp/chess-mind/chess_world_model_v4.1_final")
OUT = globals().get("OUT", "/content/g4q" if COLAB else "/kaggle/working/g4q")
# MINUTES (đặt trước %run): số phút tối đa để tạo dữ liệu. Mặc định 14; có g4_pos.jsonl.gz thì Kaggle 300, Colab = phần còn lại của HOURS
HOURS = globals().get("HOURS", 2.0)         # Colab: tổng thời gian nhắm tới
RESERVE = 35                                # Colab: phút để dành cho train + thi
POS = globals().get("POS", "")              # file thế cờ riêng; "" = tự tìm g4_pos.jsonl.gz trong Input / Drive, không có thì dùng 68k thế sẵn có
TEST = globals().get("TEST", 2500)
GAMES = globals().get("GAMES", 0 if COLAB else 300)         # 0 = không đấu
NODES = 400
BIG = globals().get("BIG", 1600)             # chỉ đấu: số nodes của trận cuối (0 = bỏ)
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


def sync(src, dst, stop):
    """Chép dần dữ liệu đã xong lên Drive."""
    while True:
        last = stop.wait(120)
        for p in glob.glob(f"{src}/data_*.npz"):
            q = f"{dst}/{os.path.basename(p)}"
            if ".tmp" not in p and not os.path.exists(q):
                shutil.copyfile(p, q + ".part")
                os.replace(q + ".part", q)
        if last:
            return


def play(ck, path, pick, games, nodes=NODES):
    """Trả (Elo, sai số) của G3 + module so với G3 thường, cùng thời gian."""
    mine = nodes - {"scalar": 0, "latent": 9, "brain": 30}[pick]      # trừ số bàn cờ module phải chạy qua G3
    stage(f"Đấu: G3 + module '{pick}' ({mine} nodes) với G3 thường ({nodes} nodes), {games} ván")
    res = f"{OUT}/match_{pick}_{nodes}"
    both([[sys.executable, "eval_arena.py", "--ckpt-a", ck, "--ckpt-b", ck, "--mode-a", "puct", "--mode-b", "puct", "--nodes-a", mine, "--nodes-b", nodes,
           "--wdl-mix-a", 0.5, "--wdl-mix-b", 0.5, "--rethink-a", path, "--games", games, "--openings", "book", "--workers", n_gpu,
           "--pgn-out", f"{res}.pgn", "--result-json", f"{res}.json", *(["--syzygy", SYZ] if SYZ else [])]], gpu=False)
    if CODE not in sys.path:
        sys.path[:0] = [CODE, f"{CODE}/scripts"]
    from g2_pipeline import elo_line
    e, err, r = elo_line(f"{res}.json")
    stage("ELO")
    print(f"G3 + nghĩ lại ({pick}, {nodes} nodes) với G3: {e:+.1f} ±{err:.1f}  (W{r['w']} D{r['d']} L{r['l']})")
    print("=> " + ("THẮNG vượt sai số" if e > err else "THUA vượt sai số" if e < -err else "chưa phân thắng bại, cần nhiều ván hơn"), flush=True)
    return e, err


def match_only(ck, files):
    """Kaggle: đấu từng module ở 400 nodes, rồi bản thắng đấu ở số nodes gần lúc bot chơi thật (module chỉ học từ cây 200-400 nodes)."""
    import torch
    mods, out = {}, []
    for f in files:
        c = torch.load(f, map_location="cpu", weights_only=False)
        if not c.get("model"):
            continue
        n = "brain" if c["args"]["brain"] else "latent" if c["args"]["latent"] else "scalar"
        if n not in mods:
            mods[n] = f"{OUT}/play_{n}.pt"
            torch.save({**c, "play": {**c["play"], "mode": "final"}}, mods[n])
    for n, f in mods.items():
        out.append((n, NODES, *play(ck, f, n, globals().get("GAMES_ONLY", 600))))
    best = max(out, key=lambda x: x[2])
    if best[2] > 0 and BIG:
        out.append((best[0], BIG, *play(ck, mods[best[0]], best[0], globals().get("GAMES_BIG", 400), BIG)))
    stage("TỔNG KẾT")
    for n, k, e, err in out:
        print(f"  {n:<8} {k:>5} nodes: {e:+.1f} ±{err:.1f} Elo", flush=True)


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
    global n_gpu, started
    stage("Cài đặt")
    if COLAB:
        if not os.path.ismount("/content/drive"):
            from google.colab import drive
            for i in range(3):
                try:
                    drive.mount("/content/drive", force_remount=i > 0)
                    break
                except Exception as e:
                    print(f"Nối Drive lần {i + 1} không được: {e}", flush=True)
                    time.sleep(5)
            else:
                raise SystemExit("LỖI: không nối được Google Drive. Chạy lại cell, bấm cho phép HẾT các ô quyền trong cửa sổ hiện ra.")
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
    given = globals().get("MINUTES")
    if COLAB and not pos and not given:
        raise SystemExit("LỖI: Drive chưa có g4/g4_pos.jsonl.gz. Chạy colab_g4_pos.py trên máy CPU trước (miễn phí), rồi mới mở GPU.")
    minutes = given or (300 if pos else 14)
    vram = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
    mod = [] if COLAB else [p for n in ("g4_module", "mod_*") for p in sorted(glob.glob(globals().get("INPUT", "/kaggle/input") + f"/**/{n}.pt", recursive=True))]
    print("Thế để học:", pos or "68k thế sẵn có", f"| VRAM {vram / 1024:.0f} GB", flush=True)
    install()
    os.environ.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    shutil.rmtree(OUT, ignore_errors=True)
    ck = f"{OUT}/g3.pt"
    os.makedirs(f"{OUT}/train")
    shutil.copyfile(hits[0], ck)
    if mod:
        match_only(ck, mod)
        os.remove(ck)
        return
    for sub in ("test", "train"):     # dữ liệu của lần chạy trước bị ngắt: dùng lại, chỉ làm phần thiếu
        for p in [] if COLAB else glob.glob(f"{globals().get('INPUT', '/kaggle/input')}/**/g4q/{sub}/data_*.npz", recursive=True):
            if ".tmp" not in p:
                os.makedirs(f"{OUT}/{sub}", exist_ok=True)
                shutil.copyfile(p, f"{OUT}/{sub}/{os.path.basename(p)}")
    # GPU càng to càng cần lô lớn và nhiều tiến trình xen kẽ (một bên lo cây trên CPU thì bên kia dùng GPU)
    P, trees = globals().get("PROCS") or ((4, 128) if vram > 30000 else (2, 64) if vram > 20000 else (max(2, n_gpu), 32))
    keep = f"{DRIVE}/g4/run_{P}_{os.path.getsize(pos) if pos else 0}" if COLAB else ""      # đổi cách chia hay file thế cờ => thư mục khác
    if keep:
        for sub in ("test", "train"):
            os.makedirs(f"{keep}/{sub}", exist_ok=True)
            os.makedirs(f"{OUT}/{sub}", exist_ok=True)
            old = glob.glob(f"{keep}/{sub}/data_*.npz")
            [shutil.copyfile(p, f"{OUT}/{sub}/{os.path.basename(p)}") for p in old]
            if old:
                print(f"Dùng lại {len(old)} file dữ liệu ({sub}) đã có trên Drive", flush=True)
    os.environ["RAYON_NUM_THREADS"] = os.environ.get("RAYON_NUM_THREADS") or str(max(2, os.cpu_count() // max(1, P // 2)))
    G = [sys.executable, "scripts/g4_rethink.py"]
    started = True
    data = lambda sub, extra: both([[*G, "data", "--ckpt", ck, "--out", f"{OUT}/{sub}", "--trees", trees, "--depth", 6, "--shard", f"{k}/{P}", *extra] for k in range(P)])
    stage("G3 search các thế chưa học (bài thi)")
    data("test", ["--positions", f"{CODE}/positions/g4_quick_test.jsonl.gz", "--limit", TEST, "--snaps", "400"])
    if COLAB and not given:
        minutes = max(15, HOURS * 60 - RESERVE - (time.time() - T0) / 60)
    stage(f"G3 search các thế để module học (tối đa {minutes:.0f} phút, {P} tiến trình x {trees} cây)")
    stop = threading.Event()
    up = [threading.Thread(target=sync, args=(f"{OUT}/{sub}", f"{keep}/{sub}", stop)) for sub in ("test", "train")] if keep else []
    [t.start() for t in up]
    try:
        data("train", [*(["--positions", pos] if pos else []), "--snaps", "200,400", "--hours", minutes / 60])
    finally:
        stop.set()
        [t.join() for t in up]
    n = len([p for p in glob.glob(f"{OUT}/train/data_*.npz") if ".tmp" not in p]) * 1024
    ep = 3 if n < 40_000 else 2 if n < 180_000 else 1
    stage(f"Train 3 module trên ~{n:,} thế, G3 khóa")
    both([[*G, "train", "--ckpt", ck, "--out", f"{OUT}/train", "--name", m, "--epochs", e, "--batch", 64] for m, e in (("brain,latent", ep), ("scalar", 4 * ep))])
    stage("KẾT QUẢ")
    both([[sys.executable, "scripts/g4_quick.py", "--ckpt", ck, "--out", OUT]])
    with open(f"{OUT}/quick.json", encoding="utf-8") as f:
        pick = json.load(f)["pick"]
    if pick:
        import torch
        c = torch.load(f"{OUT}/train/mod_{pick}.pt", map_location="cpu", weights_only=False)
        c["play"] = {**c["play"], "mode": "final"}
        torch.save(c, f"{OUT}/g4_module.pt")
    if pick and GAMES:
        play(ck, f"{OUT}/g4_module.pt", pick, GAMES)
    if keep:
        for p in ("g4_module.pt", "quick.json", "train/mod_brain.pt", "train/mod_latent.pt", "train/mod_scalar.pt"):
            if os.path.exists(f"{OUT}/{p}"):
                shutil.copyfile(f"{OUT}/{p}", f"{keep}/{os.path.basename(p)}")
        print(f"Đã lưu vào {keep}", flush=True)
    os.remove(ck)
    print(f"\nXong sau {(time.time() - T0) / 60:.0f} phút", flush=True)


started = False     # lỗi ngay ở khâu chuẩn bị thì KHÔNG tắt máy: sửa rồi chạy lại cell được luôn
try:
    main()
except SystemExit as e:
    print(e, flush=True)
finally:
    if AUTO_OFF and not started:
        print("Máy VẪN BẬT và đang tính đơn vị: sửa lỗi rồi chạy lại cell, không thì tự ngắt máy.", flush=True)
    elif AUTO_OFF:
        print("Tắt máy để khỏi tốn đơn vị.", flush=True)
        from google.colab import drive, runtime
        drive.flush_and_unmount()
        time.sleep(5)
        runtime.unassign()
