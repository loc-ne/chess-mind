# Kaggle T4 x2, qua đêm (~11 giờ, miễn phí): tìm cấu hình mạnh nhất của G3 + module nghĩ lại mà KHÔNG train thêm, rồi đo còn cách 3300 bao xa.
# Cần: Internet On, GPU T4 x2, Input có ckpt_g3_final.pt; có thêm g4_module.pt / mod_*.pt thì xét luôn. Chạy bằng Save Version -> Save & Run All.
#   1. 14 cấu hình search x mọi module trên thế chưa học, Stockfish 19 chấm    2. Hai ứng viên đấu G3 gốc
#   3. Bản thắng leo thang Stockfish 16 (cùng thước G3 = 3096)                4. G3 nghĩ gấp đôi đấu G3: tăng tốc đáng bao nhiêu Elo
# Số ván tự giảm cho vừa giờ. Bị ngắt: thêm output vào Input rồi chạy lại, phần xong được giữ.
import glob, json, os, shutil, signal, subprocess, sys, tarfile, time, urllib.request

T0 = time.time()
CODE = globals().get("CODE", "/tmp/chess-mind/chess_world_model_v4.1_final")
HOURS = globals().get("HOURS", 11.2)
POSITIONS = globals().get("POSITIONS", 2000)
GAMES = globals().get("GAMES", 600)
NODES = globals().get("NODES", 800)
LADDER = globals().get("LADDER", 100)          # số ván mỗi mức Stockfish 16
SEARCH_HOURS = globals().get("SEARCH_HOURS", 3.0)
INPUT = globals().get("INPUT", "/kaggle/input")
OUT = globals().get("OUT", "/kaggle/working/night")
TMP = globals().get("TMP", "/tmp/bot")
SF16 = "https://github.com/official-stockfish/Stockfish/releases/download/sf_16/stockfish-ubuntu-x86-64-avx2.tar"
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


def fit(want, na, nb, keep=0.0):
    """Số ván vừa thời gian còn lại (chừa keep giây); ~60 nước mỗi bên một ván, hệ số 0.7 cho đoạn cuối ít ván song song."""
    n = int((left() - keep) / (60 * (na + nb) / (0.7 * nps)))
    return min(want, n // 4 * 4)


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
cfg = {"v": 1, "positions": POSITIONS, "nodes": NODES, "mods": sorted(mods)}
if os.path.exists(f"{OUT}/run.json"):
    with open(f"{OUT}/run.json") as f:
        if json.load(f) != cfg:
            raise SystemExit("LỖI: output cũ trong Input là của cấu hình khác. Gỡ nó khỏi Input rồi chạy lại.")
else:
    with open(f"{OUT}/run.json", "w") as f:
        json.dump(cfg, f)

stage("1/4 Thi: 14 cấu hình search x module")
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
    cands = json.load(f)["cands"]
nps = 0.0
for p in glob.glob(f"{OUT}/speed_*.json"):
    with open(p) as f:
        nps += json.load(f)["nps"]
note(f"Tốc độ {n_gpu} GPU: {nps:.0f} nodes/s khi nghĩ nhiều thế cùng lúc")

BASE = ["--ckpt-b", g3, "--mode-b", "puct", "--wdl-mix-b", 0.5, "--openings", "book"]
won = []
for i, c in enumerate(cands):
    stage(f"2/4 Đấu {i + 1}/{len(cands)}: {c['name']} với G3 gốc, {NODES} nodes")
    n = fit(GAMES, NODES, NODES, keep=2.5 * 3600 if i == 0 else 2 * 3600)
    if n < 100 and not os.path.exists(f"{OUT}/match_{i}.json"):
        print("Không đủ giờ, bỏ qua", flush=True)
        continue
    r = arena(f"match_{i}", [*BASE, *side(c, NODES), "--nodes-b", NODES], n)
    if r:
        note(f"{c['name']} với G3: {r[0]:+.1f} ±{r[1]:.1f} Elo (W{r[2]['w']} D{r[2]['d']} L{r[2]['l']})" +
             (" => THẮNG" if r[0] > r[1] else " => THUA" if r[0] < -r[1] else " => chưa rõ"))
        if r[0] > r[1]:
            won.append((r[0], c))

best = max(won, key=lambda x: x[0])[1] if won else {"name": "G3 gốc", "search": "", "mix": 0.5, "mod": ""}
stage(f"3/4 Thang Stockfish 16: {best['name']}, {LADDER_NODES} nodes")
rows = []
for e in (3000, 3200) if won else ():
    # Stockfish nghĩ 1 giây mỗi nước, chia cho số CPU
    need = LADDER * 60 * (LADDER_NODES / (0.7 * nps) + 1.0 / (os.cpu_count() or 4))
    if left() < need * 1.1 and not os.path.exists(f"{OUT}/sf_{e}.json"):
        print(f"Không đủ giờ cho SF {e}", flush=True)
        continue
    r = arena(f"sf_{e}", [*side(best, LADDER_NODES), "--stockfish-elo", e, "--vl-batch", 64, "--stockfish-path", sf16, "--sf-movetime", 1.0,
                          "--sf-workers", os.cpu_count() or 4], LADDER)
    if r:
        rows.append((e, r[2]["w"], r[2]["d"], r[2]["l"]))
if rows:
    x, c = rating_from_ladder(rows)
    note(f"{best['name']} trên thang Stockfish 16: {x:.0f} ± {c:.0f}   (G3 cũ: 3096 ± 52; mục tiêu 3300)   " + ", ".join(f"SF{e} {w}-{d}-{l}" for e, w, d, l in rows))
elif not won:
    note("Không ứng viên nào thắng rõ: giữ nguyên G3 gốc, bỏ qua thang Stockfish")

stage("4/4 Tăng tốc đáng bao nhiêu: G3 nghĩ gấp đôi đấu G3")
n = fit(400, 2 * NODES, NODES)
if n >= 100 or os.path.exists(f"{OUT}/double.json"):
    r = arena("double", [*BASE, "--wdl-mix-a", 0.5, "--nodes-a", 2 * NODES, "--nodes-b", NODES], n)
    if r:
        note(f"Nghĩ gấp đôi ({2 * NODES} với {NODES} nodes): {r[0]:+.1f} ±{r[1]:.1f} Elo. Tự đấu với mình thường cho số cao hơn khi gặp đối thủ khác")
else:
    print("Không đủ giờ, bỏ qua", flush=True)

stage("TỔNG KẾT")
sh(f'{PY} scripts/g4_night.py pick --out "{OUT}"')
print("\n" + "\n".join("  " + x for x in lines))
if won:
    print(f"\n  Cấu hình chơi: module {best['mod'] or 'không'}, wdl_mix {best['mix']}, {best['search'] or 'thông số search mặc định'}", flush=True)
