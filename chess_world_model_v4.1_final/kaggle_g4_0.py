# Kaggle: G4 chặng 4.0, KHÔNG train. Chạy bằng Save Version -> Save & Run All.
#   1) G3 đấu chính nó để chọn mức WDL mix (0.25 / 0.75 / 1.0 với 0.5)   2) đo search còn chọn sai bao nhiêu, có gì để sửa không
# Bản nhanh (~1 giờ): đặt MIXES = [] và LIMIT = 500 trước %run -i => bỏ phần chọn WDL, chỉ đo 500 thế ngẫu nhiên.
# Cần: Internet On, GPU T4 x2, Input có ckpt_g3_final.pt. Hết giờ giữa chừng: thêm output vào Input rồi chạy lại, phần xong được giữ.
import glob, os, shutil, subprocess, sys

CODE = globals().get("CODE", "/tmp/chess-mind/chess_world_model_v4.1_final")
GAMES = globals().get("GAMES", 400)
LIMIT = globals().get("LIMIT", 0)          # số thế để đo (0 = cả 3000)
MIXES = globals().get("MIXES", [0.25, 0.75, 1.0])
INPUT = globals().get("INPUT", "/kaggle/input")
OUT = globals().get("OUT", "/kaggle/working/g4_0")
TMP = globals().get("TMP", "/tmp/bot")


PY = f'"{sys.executable}"'


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit(f"LỖI: {cmd}")


def stage(s):
    print(f"\n{'=' * 78}\n=== {s}\n{'=' * 78}", flush=True)


hits = glob.glob(f"{INPUT}/**/ckpt_g3_final.pt", recursive=True)
if not hits:
    raise SystemExit("LỖI: không thấy ckpt_g3_final.pt trong Input. Bấm Add Input và chọn dataset chứa nó.")
ckpt = hits[0]
print("Model:", ckpt, flush=True)
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
for p in glob.glob(f"{INPUT}/**/g4_0/*.json*", recursive=True):  # kết quả của lần chạy trước
    if not os.path.exists(f"{OUT}/{os.path.basename(p)}"):
        shutil.copyfile(p, f"{OUT}/{os.path.basename(p)}")
        print("Lấy lại kết quả cũ:", os.path.basename(p), flush=True)
os.environ["PYTHONIOENCODING"], os.environ["PYTHONUNBUFFERED"] = "utf-8", "1"

stage("1/5 Cài đặt")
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
from g2_pipeline import elo_line
from get_stockfish import get_stockfish
sh(f"{PY} scripts/download_syzygy.py {TMP}/syzygy")
sf = get_stockfish(f"{TMP}/sf19")

stage("2/5 Chọn mức WDL mix: G3 mức mới đấu G3 mức 0.5 (400 nodes/nước)")
best, best_low, table = 0.5, 0.0, []
for m in MIXES:
    out = f"{OUT}/wdl_{m}.json"
    if not os.path.exists(out):
        sh(f"{PY} eval_arena.py --ckpt-a {ckpt} --ckpt-b {ckpt} --mode-a puct --mode-b puct --nodes-a 400 --nodes-b 400 "
           f"--wdl-mix-a {m} --wdl-mix-b 0.5 --games {GAMES} --openings book --syzygy {TMP}/syzygy --workers {n_gpu} "
           f"--pgn-out {OUT}/wdl_{m}.pgn --result-json {out}.tmp")
        os.replace(f"{out}.tmp", out)
    elo, err, r = elo_line(out)
    table.append(f"  WDL {m} với 0.5: Elo {elo:+.1f} ±{err:.1f}  (W{r['w']} D{r['d']} L{r['l']})")
    print(table[-1], flush=True)
    if elo - err > best_low:  # chỉ đổi khi thắng vượt sai số
        best, best_low = m, elo - err
print(f">>> Dùng WDL mix {best}", flush=True)

stage("3/5 Model nghĩ ở 200 / 700 / 1400 / 2700 / 10800 nodes")
# Tên thư mục có mức WDL: đổi mức thì không trộn với kết quả cũ. Nằm phẳng trong OUT để lần chạy sau lấy lại được
work = f"{TMP}/probe_{best}"
os.makedirs(work, exist_ok=True)
for p in glob.glob(f"{OUT}/probe_{best}_*.jsonl"):
    shutil.copyfile(p, f"{work}/{os.path.basename(p).split('_', 2)[2]}")


def keep():
    for p in glob.glob(f"{work}/*.json*"):
        shutil.copyfile(p, f"{OUT}/probe_{best}_{os.path.basename(p)}")


ps = [subprocess.Popen([sys.executable, "scripts/g4_probe.py", "search", "--ckpt", ckpt, "--out", work, "--shard", f"{k}/{n_gpu}",
                        "--wdl-mix", str(best), "--syzygy", f"{TMP}/syzygy", "--limit", str(LIMIT)],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(n_gpu)]
codes = [p.wait() for p in ps]
keep()
if any(codes):
    raise SystemExit(f"LỖI: đo search dừng với mã {codes}")

stage("4/5 Stockfish 19 chấm các nước đã chọn")
rc = subprocess.run([sys.executable, "scripts/g4_probe.py", "grade", "--out", work, "--stockfish", sf]).returncode
keep()
if rc:
    raise SystemExit(f"LỖI: chấm dừng với mã {rc}")

stage("5/5 Báo cáo")
print("Chọn mức WDL (400 nodes/nước):\n" + "\n".join(table) + f"\n  => dùng {best}", flush=True)
sh(f"{PY} scripts/g4_probe.py report --out {work}")
keep()
