# Kaggle: đấu G3 với G2 rồi ladder Stockfish, KHÔNG train. Chạy qua đêm bằng Save Version -> Save & Run All.
# Cần: Internet On, GPU T4 x2, Input có ckpt_g3_final.pt và ckpt_v4_phase1_final.pt (model G2).
# Hết 11 giờ mà chưa xong: thêm output của lần chạy này vào Input rồi chạy lại, trận nào xong rồi thì bỏ qua.
import glob, os, shutil, subprocess, sys, tarfile, urllib.request

HOURS = globals().get("HOURS", 11)
CODE = globals().get("CODE", "/tmp/chess-mind/chess_world_model_v4.1_final")
OUT = "/kaggle/working/g3_arena"
TMP = "/tmp/bot"
SF_URL = "https://github.com/official-stockfish/Stockfish/releases/download/sf_16/stockfish-ubuntu-x86-64-avx2.tar"


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit(f"LỖI: {cmd}")


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"LỖI: không thấy {name} trong Input. Bấm Add Input và chọn dataset chứa nó.")
    print(name, "=", hits[0], flush=True)
    return hits[0]


def stockfish16():
    """Đúng bản 16 như mốc cũ: UCI_Elo của bản 14 chỉ tới ~2850."""
    d = f"{TMP}/sf16"
    if not os.path.isdir(d):
        os.makedirs(d)
        urllib.request.urlretrieve(SF_URL, f"{TMP}/sf16.tar")
        with tarfile.open(f"{TMP}/sf16.tar") as t:
            t.extractall(d, filter="data")
    p = max((os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.startswith("stockfish")), key=os.path.getsize)
    os.chmod(p, 0o755)
    import chess.engine
    e = chess.engine.SimpleEngine.popen_uci(p)
    print(e.id["name"], "| UCI_Elo tối đa", e.options["UCI_Elo"].max, flush=True)
    ok = e.options["UCI_Elo"].max >= 3100
    e.quit()
    if not ok:
        raise SystemExit("LỖI: bản Stockfish này không có mức 3100")
    return p


g3, g2 = find("ckpt_g3_final.pt"), find("ckpt_v4_phase1_final.pt")
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
for p in glob.glob("/kaggle/input/**/g3_arena/*.json", recursive=True):  # kết quả của lần chạy trước
    if os.path.basename(p) != "run.json" and not os.path.exists(f"{OUT}/{os.path.basename(p)}"):
        shutil.copyfile(p, f"{OUT}/{os.path.basename(p)}")
        print("Lấy lại kết quả cũ:", os.path.basename(p), flush=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q maturin python-chess pyarrow requests")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf {TMP}/wheels && cd {CODE}/rust/chess_wm_loader && maturin build --release -q --target-dir {TMP}/target -o {TMP}/wheels && "
   f"pip install -q --force-reinstall --no-deps {TMP}/wheels/*.whl")
import torch
n_gpu = torch.cuda.device_count()
if not n_gpu:
    raise SystemExit("LỖI: chưa bật GPU. Chọn Accelerator = GPU T4 x2")
sh(f"cd {CODE} && {sys.executable} tests/test_g3.py")
sh(f"cd {CODE} && {sys.executable} scripts/download_syzygy.py {TMP}/syzygy")
cmd = [sys.executable, "-u", "scripts/g3_pipeline.py", "--trained", g3, "--base", g2, "--skip-offline", "--out-dir", OUT,
       "--local", f"{TMP}/g3_local", "--stockfish", stockfish16(), "--syzygy", f"{TMP}/syzygy", "--workers", str(n_gpu),
       "--sf-workers", str(os.cpu_count() or 4), "--hours", str(HOURS)]
p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                     env={**os.environ, "PYTHONIOENCODING": "utf-8"})
with open(f"{OUT}/pipeline.log", "a", encoding="utf-8") as log:
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
if p.wait():
    raise SystemExit(f"LỖI: pipeline dừng với mã {p.returncode}, kết quả đã xong vẫn nằm trong {OUT}")
