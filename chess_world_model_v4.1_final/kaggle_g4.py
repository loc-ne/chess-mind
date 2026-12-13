# Kaggle (miễn phí) sau khi train G4 trên Colab: G4 có chọn nước tốt hơn G3 không -> dò thông số search -> đấu G3 -> ladder Stockfish 16.
# Cần: Internet On, GPU T4 x2, Input có ckpt_g3_final.pt và ckpt_g4_final.pt. Chạy bằng Save Version -> Save & Run All.
# Chưa có G4 cũng chạy được: dò thông số search cho G3 rồi đấu với G3 mặc định.
# Hết giờ giữa chừng: thêm output vào Input rồi chạy lại, phần xong được giữ.
import glob, json, os, shutil, signal, subprocess, sys, tarfile, time, urllib.request

T0 = time.time()
CODE = globals().get("CODE", "/tmp/chess-mind/chess_world_model_v4.1_final")
HOURS = globals().get("HOURS", 11)
POSITIONS = globals().get("POSITIONS", 2000)   # số thế để thi và dò
GAMES = globals().get("GAMES", 600)
NODES = globals().get("NODES", 800)
LADDER = globals().get("LADDER", 100)          # số ván mỗi mức Stockfish (0 = bỏ)
INPUT = globals().get("INPUT", "/kaggle/input")
OUT = globals().get("OUT", "/kaggle/working/g4")
TMP = globals().get("TMP", "/tmp/bot")
SF16 = "https://github.com/official-stockfish/Stockfish/releases/download/sf_16/stockfish-ubuntu-x86-64-avx2.tar"
PY = f'"{sys.executable}"'


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit(f"LỖI: {cmd}")


def stage(s):
    print(f"\n{'=' * 78}\n=== {(time.time() - T0) / 3600:.1f} giờ | {s}\n{'=' * 78}", flush=True)


def find(name, must=True):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits and must:
        raise SystemExit(f"LỖI: không thấy {name} trong Input. Bấm Add Input và chọn dataset chứa nó.")
    print(name, "=", hits[0] if hits else "không có", flush=True)
    return hits[0] if hits else ""


def stockfish16():
    """Đúng bản của mốc cũ (G3 = 3096): UCI_Elo của bản khác không so được."""
    d = f"{TMP}/sf16"
    if not os.path.isdir(d):
        os.makedirs(d)
        urllib.request.urlretrieve(SF16, f"{TMP}/sf16.tar")
        with tarfile.open(f"{TMP}/sf16.tar") as t:
            t.extractall(d, filter="data")
    p = max((os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.startswith("stockfish")), key=os.path.getsize)
    os.chmod(p, 0o755)
    return p


def arena(name, extra, games):
    """Một trận -> OUT/<name>.json. Hết giờ thì dừng gọn."""
    out = f"{OUT}/{name}.json"
    if not os.path.exists(out):
        cmd = [sys.executable, "eval_arena.py", "--mode-a", "puct", "--games", games, "--syzygy", f"{TMP}/syzygy", "--workers", n_gpu,
               "--pgn-out", f"{OUT}/{name}.pgn", "--result-json", out + ".tmp", *extra]
        p = subprocess.Popen([str(x) for x in cmd], cwd=CODE, start_new_session=True)
        try:
            rc = p.wait(max(60, HOURS * 3600 - (time.time() - T0)))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            print(f"\nHẾT GIỜ khi đang ở trận {name}. Thêm output này vào Input rồi chạy lại để làm tiếp.", flush=True)
            raise SystemExit(0)
        if rc:
            raise SystemExit(f"LỖI: trận {name} dừng với mã {rc}")
        os.replace(out + ".tmp", out)
    return elo_line(out)


g3, g4 = find("ckpt_g3_final.pt"), find("ckpt_g4_final.pt", must=False)
new, label = (g4, "G4") if g4 else (g3, "G3 chỉnh search")
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
for p in glob.glob(f"{INPUT}/**/g4/*", recursive=True):  # kết quả của lần chạy trước
    if os.path.isfile(p) and p.endswith((".json", ".jsonl", ".pgn")) and not os.path.exists(f"{OUT}/{os.path.basename(p)}"):
        shutil.copyfile(p, f"{OUT}/{os.path.basename(p)}")
        print("Lấy lại kết quả cũ:", os.path.basename(p), flush=True)
cfg = {"g4": os.path.getsize(g4) if g4 else 0, "positions": POSITIONS}
if os.path.exists(f"{OUT}/run.json"):
    with open(f"{OUT}/run.json") as f:
        if json.load(f) != cfg:
            raise SystemExit("LỖI: output cũ trong Input là của model hoặc cấu hình khác. Gỡ nó khỏi Input rồi chạy lại.")
else:
    with open(f"{OUT}/run.json", "w") as f:
        json.dump(cfg, f)
os.environ["PYTHONIOENCODING"], os.environ["PYTHONUNBUFFERED"] = "utf-8", "1"

stage("1/4 Cài đặt")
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
os.chdir(CODE)
sys.path[:0] = [CODE, f"{CODE}/scripts"]
from eval_arena import rating_from_ladder
from g2_pipeline import elo_line
from get_stockfish import get_stockfish
sh(f"{PY} scripts/download_syzygy.py {TMP}/syzygy")
sf19, sf16 = get_stockfish(f"{TMP}/sf19"), stockfish16() if LADDER else ""

stage(f"2/4 Thi trên thế chưa học và dò thông số search ({label})")
if not os.path.exists(f"{OUT}/pick.json"):
    ps = [subprocess.Popen([sys.executable, "scripts/g4_tune.py", "search", "--g3", g3, "--g4", g4, "--out", OUT, "--shard", f"{k}/{n_gpu}",
                            "--positions", str(POSITIONS), "--syzygy", f"{TMP}/syzygy"], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)})
          for k in range(n_gpu)]
    codes = [p.wait() for p in ps]
    if any(codes):
        raise SystemExit(f"LỖI: dò thông số dừng với mã {codes}")
    sh(f'{PY} scripts/g4_probe.py grade --out "{OUT}" --stockfish "{sf19}"')
sh(f'{PY} scripts/g4_tune.py pick --out "{OUT}"')
with open(f"{OUT}/pick.json", encoding="utf-8") as f:
    pick = json.load(f)
mine = ["--ckpt-a", new, "--wdl-mix-a", pick["mix"], "--search-a", pick["search"]]

if not g4 and pick["name"] == "g3 goc":
    print("\nKhông thông số nào hơn mặc định: không có gì để đấu.", flush=True)
else:
    stage(f"3/4 Đấu: {label} với G3 mặc định, {GAMES} ván, cùng {NODES} nodes (hai mạng cùng cỡ nên cùng thời gian)")
    elo, err, r = arena("match", [*mine, "--ckpt-b", g3, "--mode-b", "puct", "--wdl-mix-b", 0.5, "--openings", "book",
                                  "--nodes-a", NODES, "--nodes-b", NODES], GAMES)
    match = f"{label} với G3: Elo {elo:+.1f} ±{err:.1f}  (W{r['w']} D{r['d']} L{r['l']})"
    print("\n>>> " + match, flush=True)
    rows = []
    if LADDER and elo - err > 0:
        stage("4/4 Ladder Stockfish 16, 2666 nodes/nước (cùng thước với G3 = 3096 ± 52)")
        for e in (2900, 3100):
            _, _, m = arena(f"sf_{e}", [*mine, "--stockfish-elo", e, "--nodes-a", 2666, "--vl-batch", 64, "--stockfish-path", sf16,
                                        "--sf-movetime", 1.0, "--sf-workers", os.cpu_count() or 4], LADDER)
            rows.append((e, m["w"], m["d"], m["l"]))
    stage("KẾT QUẢ G4")
    sh(f'{PY} scripts/g4_tune.py pick --out "{OUT}"')
    print("\n  " + match)
    if rows:
        x, c = rating_from_ladder(rows)
        print(f"  Stockfish 16: {x:.0f} ± {c:.0f}   " + ", ".join(f"SF{e} {w}-{d}-{l}" for e, w, d, l in rows) + "   (G3: 3096 ± 52)")
    print("  => " + ("ĐẠT +100 Elo (cả cận dưới)" if elo - err >= 100 else "Khoảng +100 hoặc hơn, nhưng cận dưới chưa tới 100" if elo >= 100 else
                     f"MẠNH HƠN G3 nhưng chưa tới +100" if elo - err > 0 else "KÉM G3" if elo + err < 0 else "Chưa phân thắng bại"), flush=True)
    s = dict(x.split("=") for x in pick["search"].split(",") if x)
    print(f"  Cấu hình chơi: wdl_mix {pick['mix']}" + "".join(f", {k} {v}" for k, v in s.items()))
