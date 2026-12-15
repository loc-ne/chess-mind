# Bản mạnh nhất (mặc định: model trộn Leela, WDL 0.5, không module) đấu mạng Leela 20M, đồng hồ 1+1, mỗi GPU một ván. Không train. Chạy được trên Colab (T4) và Kaggle (T4 x2).
#   Colab : nối Drive trước, rồi %run -i /content/chess-mind/chess_world_model_v4.1_final/kaggle_solo.py
#           Model lấy từ Drive, ván xong được chép lên Drive solo_<model>/; đứt thì chạy lại là đánh tiếp. Xong thì tự tắt máy (AUTO_OFF = False để giữ).
#   Kaggle: %run -i /tmp/chess-mind/chess_world_model_v4.1_final/kaggle_solo.py
#           Internet On, Input có ckpt_mix_final.pt (hoặc ckpt_g3_final.pt); bị ngắt thì thêm output vào Input rồi chạy lại.
# Kết quả: solo_<model>/tongket.txt và solo.pgn (Colab: trên Drive ckpt_v4_1_pro/solo_<model>/). Leela chạy trong bộ search của mình, không phải phần mềm lc0.
import glob, json, os, shutil, subprocess, sys, threading, time, urllib.request

COLAB = os.path.isdir("/content")
DRIVE = globals().get("DRIVE", "/content/drive/MyDrive/ckpt_v4_1_pro")
CODE = globals().get("CODE", "/content/chess-mind/chess_world_model_v4.1_final" if COLAB else "/tmp/chess-mind/chess_world_model_v4.1_final")
TC = globals().get("TC", "60+1")                         # giây + giây cộng mỗi nước
GAMES = globals().get("GAMES", 200 if globals().get("NODES") else 60 if COLAB else 200)      # một T4: ~17 ván/giờ (ước lượng). Tăng lên rồi chạy lại = đánh thêm
HOURS = globals().get("HOURS", 4 if COLAB else 10.5)      # hết giờ thì không mở cặp ván mới
WDL = globals().get("WDL", 0.5)                          # phần value lấy từ head Thắng/Hòa/Thua
CKPT = globals().get("CKPT", "")                         # "" = model trộn mới nhất (ckpt_mix*_final.pt), không có thì G3
MODULE = globals().get("MODULE", False)                  # True: thêm g4_module.pt. Chỉ hợp với G3 (bản trộn đã đổi Encoder)
NODES = globals().get("NODES", 0)                        # > 0: chế độ NHANH, mọi ván chạy song song, mỗi nước số nodes cố định (thay đồng hồ)
RATIO = globals().get("RATIO", 2.1)                      # chế độ nhanh: Leela được NODES x RATIO nodes = cùng thời gian (đo trên T4 1+1: 7310 / 3429)
LEELA_SEARCH = globals().get("LEELA_SEARCH", "")         # vd "c_puct=3.0,policy_temp=1.36" (gần thông số gốc của Leela); "" = như G3
AUTO_OFF = globals().get("AUTO_OFF", COLAB)
INPUT = globals().get("INPUT", DRIVE if COLAB else "/kaggle/input")
OUT_SET, TMP = globals().get("OUT_DIR", ""), "/tmp/bot"     # OUT_DIR / SAVE_DIR: đặt riêng nếu muốn (biến OUT, SAVE của lần chạy trước bị bỏ qua)
SAVE_SET = globals().get("SAVE_DIR", None)      # nơi chép ván ra trong lúc đấu (Colab: Drive)
LEELA = "https://huggingface.co/pilipolio/lczero/resolve/main/t1-256x10-distilled-swa-2432500.onnx"
LEELA_INDEX = "https://raw.githubusercontent.com/LeelaChessZero/lczero-training/master/tf/policy_index.py"
PY = f'"{sys.executable}"'


def show(p):
    """Colab không hiện output của tiến trình con: đọc qua pipe rồi in, đồng thời ghi log."""
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    show(p)
    if p.wait():
        raise SystemExit(f"LỖI: {cmd}")


def save():
    """Chép file mới hơn lên Drive. Drive lỗi tạm thời thì lần sau chép lại."""
    for p in glob.glob(f"{OUT}/*") if SAVE else []:
        q = f"{SAVE}/{os.path.basename(p)}"
        try:
            if not os.path.exists(q) or os.path.getsize(q) != os.path.getsize(p):
                shutil.copyfile(p, q)
        except OSError as e:
            print(f"CẢNH BÁO: chưa chép được lên Drive ({e})", flush=True)


def find(name):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits and COLAB:
        raise SystemExit(f"LỖI: không thấy {name} trong {INPUT}. Đã nối Drive chưa?")
    if not hits:
        raise SystemExit(f"LỖI: không thấy {name} trong Input. Bấm Add Input và chọn dataset chứa nó.")
    return max(hits, key=os.path.getmtime)


mine = CKPT or max(glob.glob(f"{INPUT}/**/ckpt_mix*_final.pt", recursive=True), key=os.path.getmtime, default="") or find("ckpt_g3_final.pt")
kind = "g3" if os.path.basename(mine) == "ckpt_g3_final.pt" else os.path.basename(mine).removeprefix("ckpt_").removesuffix(".pt").removesuffix("_final")
if MODULE and kind != "g3":
    raise SystemExit("LỖI: module nghĩ lại chỉ dùng được với G3 (bản trộn đã đổi Encoder). Đặt MODULE = False")
module = find("g4_module.pt") if MODULE else ""
NAME = kind.upper() + (f" WDL{WDL}" if WDL else "") + ("+module" if module else "")
tag = f"solo_{kind}" + ("_mod" if module else "") + (f"_n{NODES}" if NODES else "")        # mỗi model một thư mục: ván của các model không lẫn vào nhau
OUT = OUT_SET or (f"/content/{tag}" if COLAB else f"/kaggle/working/{tag}")
SAVE = f"{DRIVE}/{tag}" if SAVE_SET is None and COLAB else SAVE_SET or ""
print(f"Bên mình: {NAME} ({mine})", flush=True)
os.makedirs(f"{TMP}/leela", exist_ok=True)
os.makedirs(OUT, exist_ok=True)
if SAVE:
    os.makedirs(SAVE, exist_ok=True)
for p in glob.glob(f"{SAVE}/*" if SAVE else f"{INPUT}/**/{tag}/*", recursive=True):
    q = f"{OUT}/{os.path.basename(p)}"
    if (p.endswith(".jsonl") or p.endswith("run.json")) and not os.path.exists(q):
        shutil.copyfile(p, q)
        print("Lấy lại ván cũ:", p, flush=True)
cfg = {"tc": TC if not NODES else f"{NODES} x {RATIO}", "leela_search": LEELA_SEARCH, "ckpt": os.path.basename(mine), "wdl": WDL}
if os.path.exists(f"{OUT}/run.json"):
    with open(f"{OUT}/run.json") as f:
        if json.load(f) != cfg:
            raise SystemExit("LỖI: ván cũ là của cấu hình khác. Gỡ output cũ khỏi Input, hoặc đặt OUT_DIR (Colab: cả SAVE_DIR) rồi chạy lại.")
with open(f"{OUT}/run.json", "w") as f:
    json.dump(cfg, f)

os.environ["PYTHONIOENCODING"], os.environ["PYTHONUNBUFFERED"] = "utf-8", "1"
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q maturin python-chess pyarrow requests onnx onnxruntime-gpu")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf {TMP}/wheels && cd {CODE}/rust/chess_wm_loader && maturin build --release -q --target-dir {TMP}/target -o {TMP}/wheels && "
   f"pip install -q --force-reinstall --no-deps {TMP}/wheels/*.whl")
os.chdir(CODE)
import torch
n_gpu = torch.cuda.device_count()
if not n_gpu:
    raise SystemExit("LỖI: chưa bật GPU. Colab: Runtime -> Change runtime type -> T4 GPU. Kaggle: Accelerator = GPU T4 x2")
sh(f"{PY} scripts/download_syzygy.py {TMP}/syzygy")
for url, name in ((LEELA, "fp32.onnx"), (LEELA_INDEX, "policy_index.py")):
    if not os.path.exists(f"{TMP}/leela/{name}"):
        urllib.request.urlretrieve(url, f"{TMP}/leela/{name}.part")
        os.replace(f"{TMP}/leela/{name}.part", f"{TMP}/leela/{name}")
sh(f"{PY} scripts/leela_check.py {TMP}/leela")           # dừng ngay nếu Leela không chạy được trên GPU
with open(f"{TMP}/leela/pick.json") as f:
    os.environ["LEELA_ONNX"] = json.load(f)["onnx"]
os.environ["LEELA_INDEX"] = f"{TMP}/leela/policy_index.py"
if module:  # đọc và chọn lại sau khi search hết giờ, như các trận đấu module trước
    c = torch.load(module, map_location="cpu", weights_only=False)
    torch.save({**c, "play": {**c["play"], "mode": "final"}}, f"{TMP}/module.pt")
    print(f"Module: {'brain' if c['args']['brain'] else 'latent' if c['args']['latent'] else 'scalar'} ({module})", flush=True)

if NODES:
    # Mọi ván song song trên một GPU, mỗi bên một bộ search Rust. Công bằng theo thời gian nhờ RATIO (tốc độ đo khi chơi từng ván một).
    nl = round(NODES * RATIO)
    print(f"CHẾ ĐỘ NHANH: {NAME} {NODES} nodes/nước, Leela {nl} nodes/nước (x{RATIO}), {GAMES} ván song song", flush=True)
    cmd = [sys.executable, "-u", "eval_arena.py", "--ckpt-a", mine, "--mode-a", "puct", "--nodes-a", str(NODES), "--wdl-mix-a", str(WDL),
           "--ckpt-b", mine, "--mode-b", "puct", "--net-b", "leela", "--nodes-b", str(nl), "--games", str(GAMES), "--openings", "book",
           "--syzygy", f"{TMP}/syzygy", "--pgn-out", f"{OUT}/fast.pgn", "--result-json", f"{OUT}/fast.json", *(["--rethink-a", f"{TMP}/module.pt"] if module else []),
           *(["--search-b", LEELA_SEARCH] if LEELA_SEARCH else [])]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    threading.Thread(target=show, args=(p,), daemon=True).start()
    try:
        while p.poll() is None:
            time.sleep(20)
    except KeyboardInterrupt:
        AUTO_OFF = False
        p.kill()
    codes = [p.wait()]
    time.sleep(1)
    if os.path.exists(f"{OUT}/fast.json"):
        sys.path[:0] = [CODE, f"{CODE}/scripts"]
        from g2_pipeline import elo_line
        elo, ci, m = elo_line(f"{OUT}/fast.json")
        line = (f"{NAME} ({NODES} nodes) với Leela ({nl} nodes, x{RATIO}), {m['w'] + m['d'] + m['l']} ván: thắng {m['w']}, hòa {m['d']}, thua {m['l']} => "
                f"{elo:+.0f} ±{ci:.0f} Elo" + (" => quá ít ván để kết luận" if m["w"] + m["d"] + m["l"] < 40 else
                                               " => MÌNH MẠNH HƠN" if elo > ci else " => LEELA MẠNH HƠN" if elo < -ci else " => chưa phân biệt được"))
        print("\n" + line, flush=True)
        with open(f"{OUT}/tongket.txt", "w", encoding="utf-8") as f:
            f.write(line + "\n")
    save()
else:
    ps = [subprocess.Popen([sys.executable, "scripts/clock_match.py", "play", "--ckpt", mine, "--rethink", f"{TMP}/module.pt" if module else "", "--wdl-mix", str(WDL), "--name", NAME, "--out", OUT, "--tc", TC, "--games", str(GAMES),
                            "--hours", str(HOURS), "--shard", f"{k}/{n_gpu}", "--syzygy", f"{TMP}/syzygy", "--search-leela", LEELA_SEARCH],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)},
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") for k in range(n_gpu)]
    for p in ps:
        threading.Thread(target=show, args=(p,), daemon=True).start()
    try:
        while any(p.poll() is None for p in ps):
            time.sleep(20)
            save()
    except KeyboardInterrupt:                                # bấm Stop: giữ máy, vẫn tổng kết các ván đã xong
        AUTO_OFF = False
        [p.kill() for p in ps]
    codes = [p.wait() for p in ps]
    if glob.glob(f"{OUT}/games_*.jsonl"):
        sh(f'{PY} scripts/clock_match.py report --out "{OUT}" --tc {TC} --name "{NAME}"')
        save()
    save()
if any(codes) and not AUTO_OFF:
    raise SystemExit(f"LỖI: tiến trình đấu dừng với mã {codes} (các ván đã xong vẫn được giữ)")
if AUTO_OFF and COLAB:                                   # cả khi đấu lỗi giữa chừng: ván và log.txt đã ở Drive
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()
