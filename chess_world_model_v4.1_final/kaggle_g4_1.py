# Kaggle: G4 chặng 4.1 + 4.2b trọn gói — module "nghĩ lại sau khi tính": tạo dữ liệu -> train -> thi -> đấu G3. Save Version -> Save & Run All.
# Cần: Internet On, GPU T4 x2, Input có ckpt_g3_final.pt. Dừng giữa chừng: thêm output vào Input rồi chạy lại, phần xong được giữ.
import glob, json, os, shutil, signal, subprocess, sys, time

T0 = time.time()
globals().update(json.loads(os.environ.get("G4_PARAMS", "{}")))   # colab_g4_1.py truyền tham số qua đây
CODE = globals().get("CODE", "/tmp/chess-mind/chess_world_model_v4.1_final")
WDL = globals().get("WDL", 0.5)                # mức WDL mix dùng chung cho mọi bước
HOURS = globals().get("HOURS", 11)             # phiên Kaggle tối đa 12 giờ
DATA_HOURS = globals().get("DATA_HOURS", 2.5)
GAMES = globals().get("GAMES", 600)
NODES = globals().get("NODES", 800)            # nodes/nước của G3 thường trong trận đấu
LIMIT = globals().get("LIMIT", 0)              # thử nhanh: số thế train và thi
PROCS = globals().get("PROCS", 0)              # số tiến trình search (0 = mỗi GPU một; A100: 3)
MATCH = globals().get("MATCH", True)           # False: thi xong thì dừng, đấu ở máy khác
EPOCHS = globals().get("EPOCHS", 6)
INPUT = globals().get("INPUT", "/kaggle/input")
OUT = globals().get("OUT", "/kaggle/working/g4_1")
TMP = globals().get("TMP", "/tmp/bot")
PY = f'"{sys.executable}"'


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit(f"LỖI: {cmd}")


def stage(s):
    print(f"\n{'=' * 78}\n=== {(time.time() - T0) / 3600:.1f} giờ | {s}\n{'=' * 78}", flush=True)


def both(name, cmds):
    """Chạy song song, lệnh thứ k ở GPU thứ k."""
    ps = [subprocess.Popen([sys.executable, *map(str, c)], cwd=CODE, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k % n_gpu)})
          for k, c in enumerate(cmds)]
    codes = [p.wait() for p in ps]
    if any(codes):
        raise SystemExit(f"LỖI: {name} dừng với mã {codes}. Phần đã xong nằm trong {OUT}")


hits = glob.glob(f"{INPUT}/**/ckpt_g3_final.pt", recursive=True)
if not hits:
    raise SystemExit("LỖI: không thấy ckpt_g3_final.pt trong Input. Bấm Add Input và chọn dataset chứa nó.")
ckpt = hits[0]
print("Model:", ckpt, flush=True)
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
for p in glob.glob(f"{INPUT}/**/g4_1/*", recursive=True):  # kết quả của lần chạy trước
    if os.path.isfile(p) and not os.path.exists(f"{OUT}/{os.path.basename(p)}"):
        shutil.copyfile(p, f"{OUT}/{os.path.basename(p)}")
        print("Lấy lại kết quả cũ:", os.path.basename(p), flush=True)
cfg = {"v": 2, "wdl": WDL, "limit": LIMIT, "model": os.path.getsize(ckpt)}
if os.path.exists(f"{OUT}/run.json"):
    with open(f"{OUT}/run.json") as f:
        if json.load(f) != cfg:
            raise SystemExit(f"LỖI: {OUT} là của cấu hình khác (WDL/LIMIT/model). Bỏ output cũ khỏi Input hoặc xóa thư mục đó.")
else:
    with open(f"{OUT}/run.json", "w") as f:
        json.dump(cfg, f)
os.environ["PYTHONIOENCODING"], os.environ["PYTHONUNBUFFERED"] = "utf-8", "1"

stage("1/6 Cài đặt")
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
PROCS = PROCS or n_gpu
os.chdir(CODE)
sys.path[:0] = [CODE, f"{CODE}/scripts"]
from g2_pipeline import elo_line
from get_stockfish import get_stockfish
sh(f"{PY} tests/test_g4.py")
sh(f"{PY} scripts/download_syzygy.py {TMP}/syzygy")
sf = get_stockfish(f"{TMP}/sf19")
common = ["--ckpt", ckpt, "--out", OUT, "--wdl-mix", WDL, "--syzygy", f"{TMP}/syzygy", "--limit", LIMIT]
G4 = "scripts/g4_rethink.py"

stage("2/6 Tạo dữ liệu: G3 search các thế train, chụp cây giữa chừng")
if all(os.path.exists(f"{OUT}/mod_{x}.pt") for x in ("latent", "scalar", "brain")):
    pass
else:
    if not os.path.exists(f"{OUT}/data_done"):
        both("tạo dữ liệu", [[G4, "data", *common, "--depth", 6, "--shard", f"{k}/{PROCS}", "--hours", DATA_HOURS] for k in range(PROCS)])
        open(f"{OUT}/data_done", "w").close()
    stage("3/6 Train 3 module (4.1 xem thế cờ, 4.1 chỉ con số, 4.2b Brain nghĩ lại), G3 đóng băng")
    todo = [[G4, "train", *common, "--name", x, "--epochs", e] for x, e in (("brain", max(1, EPOCHS * 2 // 3)), ("latent", EPOCHS), ("scalar", 4 * EPOCHS))
            if not os.path.exists(f"{OUT}/mod_{x}.pt")]
    both("train", todo)

stage("4/6 Thi: chọn nước ở các thế G3 chưa học, cùng thời gian với search thường")
if not os.path.exists(f"{OUT}/pick.json"):
    both("thi", [[G4, "exam", *common, "--shard", f"{k}/{PROCS}"] for k in range(PROCS)])
    sh(f'{PY} scripts/g4_probe.py grade --out "{OUT}" --stockfish "{sf}"')
sh(f'{PY} {G4} pick --out "{OUT}"')
with open(f"{OUT}/pick.json", encoding="utf-8") as f:
    pick = json.load(f)

if not pick["pick"]:
    print("\nKẾT QUẢ CHẶNG 4.1: TRƯỢT ở bài thi, dừng ở đây.", flush=True)
elif not MATCH:
    print(f"\nThi xong. Trận đấu chưa chạy (MATCH = False). Module: {OUT}/g4_module.pt", flush=True)
else:
    costs = []
    for p in glob.glob(f"{OUT}/cost_*.json"):
        with open(p) as f:
            costs.append(json.load(f)["by"].get(pick["pick"].split("_")[1], 0.0))
    frac = 0.0 if pick["pick"] == "mid_visits" else min(0.3, max(costs))
    mine = round(NODES * (1 - frac))   # phần thời gian module chiếm trong nước 1 giây
    stage(f"5/6 Đấu: G3 + nghĩ lại ({mine} nodes) với G3 thường ({NODES} nodes), {GAMES} ván")
    out = f"{OUT}/match.json"
    if not os.path.exists(out):
        cmd = [sys.executable, "eval_arena.py", "--ckpt-a", ckpt, "--ckpt-b", ckpt, "--mode-a", "puct", "--mode-b", "puct",
               "--nodes-a", str(mine), "--nodes-b", str(NODES), "--wdl-mix-a", str(WDL), "--wdl-mix-b", str(WDL),
               "--rethink-a", f"{OUT}/g4_module.pt", "--games", str(GAMES), "--openings", "book", "--syzygy", f"{TMP}/syzygy",
               "--workers", str(PROCS), "--pgn-out", f"{OUT}/match.pgn", "--result-json", out + ".tmp"]
        left = HOURS * 3600 - (time.time() - T0)
        p = subprocess.Popen(cmd, cwd=CODE, start_new_session=True)
        try:
            rc = p.wait(max(60, left))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            print("\nHẾT GIỜ khi đang đấu. Thêm output này vào Input rồi chạy lại: chỉ phải đấu lại, không train lại.", flush=True)
            raise SystemExit(0)
        if rc:
            raise SystemExit(f"LỖI: trận đấu dừng với mã {rc}")
        os.replace(out + ".tmp", out)
    elo, err, r = elo_line(out)
    stage("6/6 KẾT QUẢ CHẶNG 4.1")
    sh(f'{PY} {G4} pick --out "{OUT}"')
    print(f"\nG3 + nghĩ lại với G3 thường: Elo {elo:+.1f} ±{err:.1f}  (W{r['w']} D{r['d']} L{r['l']})")
    print("=> " + ("THẮNG vượt sai số: giữ, làm tiếp chặng 4.2" if elo - err > 0 else
                   "Thua: bỏ 4.1" if elo + err < 0 else "Chưa phân thắng bại: chênh lệch còn nằm trong sai số"), flush=True)
    print(f"Module: {OUT}/g4_module.pt (dùng với --rethink)")
