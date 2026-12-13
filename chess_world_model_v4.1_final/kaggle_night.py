# Kaggle T4 x2, qua đêm (~11 giờ, miễn phí): tìm BẰNG CHỨNG cho đường lên 3300, không train.
# Cần: Internet On, GPU T4 x2, Input có ckpt_g3_final.pt; có thêm g4_module.pt / mod_*.pt thì xét luôn. Chạy bằng Save Version -> Save & Run All.
#   1. Trên thế chưa học, Stockfish 19 chấm: 14 cấu hình search x module; mạng Leela 20M cắm vào CÙNG bộ search; ghép nửa Leela nửa G3 (G3 yếu ở policy hay value?)
#   2. Cấu hình tốt nhất đấu G3    3. Leela 20M đấu G3 cùng số nodes    4. Leela 20M và bản thắng gặp Stockfish 16 mức 3200
#   5. Còn giờ: ứng viên thứ hai; G3 nghĩ gấp đôi đấu G3
# Số ván tự giảm cho vừa giờ. Bị ngắt: thêm output vào Input rồi chạy lại, phần xong được giữ.
import glob, json, os, shutil, signal, subprocess, sys, tarfile, time, urllib.request

T0 = time.time()
CODE = globals().get("CODE", "/tmp/chess-mind/chess_world_model_v4.1_final")
HOURS = globals().get("HOURS", 11.2)
POSITIONS = globals().get("POSITIONS", 2000)
GAMES = globals().get("GAMES", 400)
NODES = globals().get("NODES", 800)
LADDER = globals().get("LADDER", 100)          # số ván mỗi mức Stockfish 16
SEARCH_HOURS = globals().get("SEARCH_HOURS", 3.5)
INPUT = globals().get("INPUT", "/kaggle/input")
OUT = globals().get("OUT", "/kaggle/working/night")
TMP = globals().get("TMP", "/tmp/bot")
SF16 = "https://github.com/official-stockfish/Stockfish/releases/download/sf_16/stockfish-ubuntu-x86-64-avx2.tar"
LEELA = "https://huggingface.co/pilipolio/lczero/resolve/main/t1-256x10-distilled-swa-2432500.onnx"
LEELA_INDEX = "https://raw.githubusercontent.com/LeelaChessZero/lczero-training/master/tf/policy_index.py"
COST = {"": 0, "scalar": 0, "latent": 9, "brain": 30}    # số bàn cờ module phải chạy qua G3: trừ vào nodes
LADDER_NODES = 2666
PY = f'"{sys.executable}"'
lines = []                                               # phần tổng kết


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit(f"LỖI: {cmd}")


def left():
    return HOURS * 3600 - (time.time() - T0)


def stage(s):
    print(f"\n{'=' * 78}\n=== {(time.time() - T0) / 3600:.1f} giờ | {s}\n{'=' * 78}", flush=True)


def note(s):
    lines.append(s)
    print("\n>>> " + s, flush=True)
    with open(f"{OUT}/tongket.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def stockfish16():
    """Đúng bản của mốc cũ: UCI_Elo của bản khác không so được."""
    d = f"{TMP}/sf16"
    if not os.path.isdir(d):
        os.makedirs(d)
        urllib.request.urlretrieve(SF16, f"{TMP}/sf16.tar")
        with tarfile.open(f"{TMP}/sf16.tar") as t:
            t.extractall(d, filter="data")
    p = max((os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.startswith("stockfish")), key=os.path.getsize)
    os.chmod(p, 0o755)
    return p


def leela():
    """Tải mạng Leela, đổi sang fp16 nếu đầu ra vẫn trùng. Trả bàn cờ/giây của một GPU; 0 = không dùng được."""
    try:
        d = f"{TMP}/leela"
        os.makedirs(d, exist_ok=True)
        for url, name in ((LEELA, "fp32.onnx"), (LEELA_INDEX, "policy_index.py")):
            if not os.path.exists(f"{d}/{name}"):
                urllib.request.urlretrieve(url, f"{d}/{name}.part")
                os.replace(f"{d}/{name}.part", f"{d}/{name}")
        sh("pip install -q onnx onnxruntime-gpu")
        # Tiến trình riêng: lỗi CUDA của onnxruntime không kéo theo bài chính
        out = subprocess.run([sys.executable, "scripts/leela_check.py", d], capture_output=True, text=True, encoding="utf-8")
        print(out.stdout[-1500:], out.stderr[-1500:] if out.returncode else "", flush=True)
        with open(f"{d}/pick.json") as f:
            pick = json.load(f)
        os.environ["LEELA_ONNX"], os.environ["LEELA_INDEX"] = pick["onnx"], f"{d}/policy_index.py"
        return pick["speed"]
    except (Exception, SystemExit) as e:
        print(f"CẢNH BÁO: không dùng được mạng Leela ({e!r}). Bỏ các phần so với Leela, phần còn lại vẫn chạy.", flush=True)
        return 0.0


def arena(name, extra, games):
    """Một trận -> (Elo, sai số, kết quả); None nếu hết giờ."""
    out = f"{OUT}/{name}.json"
    if not os.path.exists(out):
        cmd = [sys.executable, "eval_arena.py", "--ckpt-a", g3, "--mode-a", "puct", "--games", games, "--syzygy", f"{TMP}/syzygy",
               "--workers", n_gpu, "--pgn-out", f"{OUT}/{name}.pgn", "--result-json", out + ".tmp", *extra]
        p = subprocess.Popen([str(x) for x in cmd], cwd=CODE, start_new_session=True)
        try:
            rc = p.wait(max(60, left()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            print(f"\nHẾT GIỜ khi đang ở trận {name}.", flush=True)
            return None
        if rc:
            print(f"\nLỖI: trận {name} dừng với mã {rc}, bỏ qua trận này", flush=True)
            return None
        os.replace(out + ".tmp", out)
    return elo_line(out)


def fit(want, *cost, keep=0.0):
    """Số ván vừa thời gian còn lại (chừa keep giây). cost: giây một nước của từng bên; ~60 nước mỗi bên một ván, 0.7: đoạn cuối ít ván song song."""
    n = int((left() - keep) / (60 * sum(cost) / 0.7))
    return min(want, n // 4 * 4)


def match(key, what, want, extra, cost, keep=0.0):
    """Đấu với G3 gốc ở NODES. None nếu không đủ giờ."""
    n = fit(want, cost, NODES / nps, keep=keep)
    if n < 100 and not os.path.exists(f"{OUT}/{key}.json"):
        print(f"Không đủ giờ cho trận {what}, bỏ qua", flush=True)
        return None
    r = arena(key, [*BASE, *extra, "--nodes-b", NODES], n)
    if r:
        note(f"{what} với G3: {r[0]:+.1f} ±{r[1]:.1f} Elo (W{r[2]['w']} D{r[2]['d']} L{r[2]['l']})" +
             (" => THẮNG" if r[0] > r[1] else " => THUA" if r[0] < -r[1] else " => chưa rõ"))
    return r


def ladder(key, what, extra, cost, elo=3200):
    """LADDER ván với Stockfish 16, mỗi nước của nó 1 giây chia cho số CPU."""
    if left() < 1.1 * LADDER * 60 * (cost / 0.7 + 1.0 / (os.cpu_count() or 4)) and not os.path.exists(f"{OUT}/{key}.json"):
        print(f"Không đủ giờ cho {what} gặp Stockfish {elo}", flush=True)
        return
    r = arena(key, [*extra, "--stockfish-elo", elo, "--vl-batch", 64, "--stockfish-path", sf16, "--sf-movetime", 1.0,
                    "--sf-workers", os.cpu_count() or 4], LADDER)
    if r:
        w, d, l = r[2]["w"], r[2]["d"], r[2]["l"]
        x, c = rating_from_ladder([(elo, w, d, l)])
        note(f"{what} trên thang Stockfish 16: {x:.0f} ± {c:.0f}  (SF{elo} {w}-{d}-{l}; G3 cũ 3096 ± 52; mục tiêu 3300)")


def side(c, nodes, x="a"):
    r = [f"--wdl-mix-{x}", c["mix"], f"--nodes-{x}", nodes - COST[c["mod"]]]
    if c["search"]:
        r += [f"--search-{x}", c["search"]]
    if c["mod"]:
        r += [f"--rethink-{x}", mods[c["mod"]]]
    return r


hits = glob.glob(f"{INPUT}/**/ckpt_g3_final.pt", recursive=True)
if not hits:
    raise SystemExit("LỖI: không thấy ckpt_g3_final.pt trong Input. Bấm Add Input và chọn dataset chứa nó.")
g3 = hits[0]
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
for p in glob.glob(f"{INPUT}/**/night/*", recursive=True):
    if os.path.isfile(p) and p.endswith((".json", ".jsonl", ".pgn")) and not os.path.exists(f"{OUT}/{os.path.basename(p)}"):
        shutil.copyfile(p, f"{OUT}/{os.path.basename(p)}")
        print("Lấy lại kết quả cũ:", os.path.basename(p), flush=True)
os.environ["PYTHONIOENCODING"], os.environ["PYTHONUNBUFFERED"] = "utf-8", "1"

stage("Cài đặt")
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
from scripts.g4_night import AT, mod_name
sh(f"{PY} scripts/download_syzygy.py {TMP}/syzygy")
sf19, sf16 = get_stockfish(f"{TMP}/sf19"), stockfish16()
mods = {}
for p in [p for n in ("g4_module", "mod_*") for p in sorted(glob.glob(f"{INPUT}/**/{n}.pt", recursive=True))]:
    c = torch.load(p, map_location="cpu", weights_only=False)
    if c.get("model") and mod_name(c["args"]) not in mods:
        mods[mod_name(c["args"])] = f"{TMP}/{mod_name(c['args'])}.pt"
        torch.save({**c, "play": {**c["play"], "mode": "final"}}, mods[mod_name(c["args"])])
print("Module:", ", ".join(mods) or "KHÔNG CÓ (chỉ dò thông số search)", flush=True)
leela_speed = leela()
cfg = {"v": 2, "leela": bool(leela_speed), "positions": POSITIONS, "nodes": NODES, "mods": sorted(mods)}
if os.path.exists(f"{OUT}/run.json"):
    with open(f"{OUT}/run.json") as f:
        if json.load(f) != cfg:
            raise SystemExit("LỖI: output cũ trong Input là của cấu hình khác. Gỡ nó khỏi Input rồi chạy lại.")
else:
    with open(f"{OUT}/run.json", "w") as f:
        json.dump(cfg, f)

stage("1/5 Thi: cấu hình search x module, và mạng Leela trong cùng bộ search")
if not os.path.exists(f"{OUT}/pick.json"):
    ps = [subprocess.Popen([sys.executable, "scripts/g4_night.py", "search", "--ckpt", g3, "--mods", ",".join(mods.values()), "--out", OUT, "--shard", f"{k}/{n_gpu}",
                            "--positions", str(POSITIONS), "--hours", str(SEARCH_HOURS), "--syzygy", f"{TMP}/syzygy"],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(n_gpu)]
    codes = [p.wait() for p in ps]
    if any(codes):
        raise SystemExit(f"LỖI: bước thi dừng với mã {codes}")
    sh(f'{PY} scripts/g4_probe.py grade --out "{OUT}" --stockfish "{sf19}" --free-nodes 600000 --nodes-each 250000')
sh(f'{PY} scripts/g4_night.py pick --out "{OUT}"')
with open(f"{OUT}/pick.json", encoding="utf-8") as f:
    pick = json.load(f)
cands = pick["cands"]
nps = 0.0
for p in glob.glob(f"{OUT}/speed_*.json"):
    with open(p) as f:
        nps += json.load(f)["nps"]
note(f"Tốc độ {n_gpu} GPU: {nps:.0f} nodes/s khi nghĩ nhiều thế cùng lúc")

BASE = ["--ckpt-b", g3, "--mode-b", "puct", "--wdl-mix-b", 0.5, "--openings", "book"]
won = []
mine = NODES / nps
stage("2/5 Cấu hình tốt nhất đấu G3 gốc")
for i, c in enumerate(cands[:1]):
    r = match(f"match_{i}", c["name"], GAMES, side(c, NODES), mine, keep=3600)
    if r and r[0] > r[1]:
        won.append((r[0], c))
if leela_speed:
    stage("3/5 Mạng Leela 20 triệu tham số đấu G3, cùng bộ search, cùng số nodes")
    lee = ["--net-a", "leela", "--wdl-mix-a", 0.5, *(["--search-a", pick["leela"]] if pick["leela"] else [])]
    lps = leela_speed * n_gpu
    match("leela", f"Leela 20M ({NODES} nodes)", 240, [*lee, "--nodes-a", NODES], NODES / lps, keep=1800)
    stage("4/5 Gặp Stockfish 16")
    ladder("sf_leela", f"Leela 20M trong search của mình ({LADDER_NODES} nodes)", [*lee, "--nodes-a", LADDER_NODES], LADDER_NODES / lps)
if won:
    ladder("sf_best", won[0][1]["name"], side(won[0][1], LADDER_NODES), LADDER_NODES / nps)
stage("5/5 Còn giờ thì làm thêm")
for i, c in enumerate(cands[1:], 1):
    r = match(f"match_{i}", c["name"], GAMES, side(c, NODES), mine)
    if r and r[0] > r[1]:
        won.append((r[0], c))
match("double", f"G3 nghĩ gấp đôi ({2 * NODES} nodes; tự đấu nên số thường cao hơn khi gặp đối thủ khác)", GAMES, ["--wdl-mix-a", 0.5, "--nodes-a", 2 * NODES], 2 * mine)

stage("TỔNG KẾT")
sh(f'{PY} scripts/g4_night.py pick --out "{OUT}"')
print("\n" + "\n".join("  " + x for x in lines))
if won:
    best = max(won, key=lambda x: x[0])[1]
    print(f"\n  Cấu hình chơi: module {best['mod'] or 'không'}, wdl_mix {best['mix']}, {best['search'] or 'thông số search mặc định'}", flush=True)
