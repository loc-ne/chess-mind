# Colab cell: đo Elo của v5 bằng eval_arena (chế độ NHANH: mọi ván song song, mỗi nước số nodes cố định, khai cuộc sách, đổi màu).
#   %run -i /content/chess-mind/chess_world_model_v5/colab_arena_v5.py
# Cần trước: nối Drive, clone repo vào /content/chess-mind. GPU bất kỳ (T4 được).
#
# OPP = "v41"   : v5 đấu model v4.1 mạnh nhất trên Drive (ckpt_mix*_final.pt, không có thì G3), cùng bộ search Rust của v4.1
#       "leela" : v5 đấu Leela T1-256x10 (chạy trong search Rust của v4.1, như kaggle_solo.py)
#       "self"  : v5 đấu chính nó, khác thông số search (A/B chỉnh tham số: SEARCH_A vs SEARCH_B)
# NODES_B mặc định = NODES (so chất lượng mỗi node). Muốn so cùng thời gian thì đặt NODES_B = NODES x (tốc độ B / tốc độ v5).
import glob, json, os, shutil, subprocess, sys, urllib.request

OPP = globals().get("OPP", "v41")
NODES = globals().get("NODES", 800)
NODES_B = globals().get("NODES_B", NODES)
GAMES = globals().get("GAMES", 200)                 # chẵn: mỗi khai cuộc 2 ván đổi màu
SEARCH_A = globals().get("SEARCH_A", "q_init=0.5")  # v5: c_puct, fpu, policy_temp, q_init, light (mặc định 2), memory (mặc định 0), reflex (5), forget (8)
SEARCH_B = globals().get("SEARCH_B", "q_init=0.5" if OPP == "self" else "")
WDL_B = globals().get("WDL_B", 0.5)                 # v4.1: phần value lấy từ head WDL (như kaggle_solo)
GRAPHS = globals().get("GRAPHS", True)             # v5: compile + CUDA graphs (làm nóng vài phút, chạy nhanh hơn)
VL_BATCH = globals().get("VL_BATCH", 16)            # lá mỗi cây mỗi lượt; nhiều ván song song nên batch GPU = số ván x VL_BATCH
CKPT = globals().get("CKPT", "")
REPO = "/content/chess-mind"
V5, V41 = f"{REPO}/chess_world_model_v5", f"{REPO}/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive/ckpt_v4_1_pro"
DRIVE_CK = f"{DRIVE}/v5/ckpt_best_infer.pt"
TMP = "/tmp/arena"
LEELA = "https://huggingface.co/pilipolio/lczero/resolve/main/t1-256x10-distilled-swa-2432500.onnx"
LEELA_INDEX = "https://raw.githubusercontent.com/LeelaChessZero/lczero-training/master/tf/policy_index.py"


def sh(cmd, must=True):
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit(f"LỖI (exit {rc}): {cmd}")
    return rc


assert OPP in ("v41", "leela", "self"), 'OPP phải là "v41", "leela" hoặc "self"'
assert os.path.isdir(V5), f"Không thấy {V5}: clone repo trước"
os.makedirs(TMP, exist_ok=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow requests" + (" onnx onnxruntime-gpu" if OPP == "leela" else ""))

ck = CKPT or next((p for p in ("/content/ckpt_best_infer.pt", DRIVE_CK) if os.path.exists(p)), "")
if not ck:
    sh("pip install -q modal")
    sh("cd /content && modal volume get --force chess-v5-runs v5_main/ckpt_best_infer.pt .")
    ck = "/content/ckpt_best_infer.pt"
    if os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(os.path.dirname(DRIVE_CK), exist_ok=True)
        shutil.copyfile(ck, DRIVE_CK)
print("v5:", ck, flush=True)

if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf {TMP}/w5 && cd {V5}/rust/chess_v5_rust && maturin build --release -q -i python3 --target-dir {TMP}/t5 -o {TMP}/w5 && "
   f"pip install -q --force-reinstall --no-deps {TMP}/w5/chess_v5_rust-*.whl")
opp_ck = ck
if OPP != "self":  # search Rust của v4.1 (cho v4.1 và cho Leela)
    sh(f"rm -rf {TMP}/w4 && cd {V41}/rust/chess_wm_loader && maturin build --release -q -i python3 --target-dir {TMP}/t4 -o {TMP}/w4 && "
       f"pip install -q --force-reinstall --no-deps {TMP}/w4/*.whl")
    opp_ck = max(glob.glob(f"{DRIVE}/**/ckpt_mix*_final.pt", recursive=True), key=os.path.getmtime, default="") or \
        next(iter(glob.glob(f"{DRIVE}/**/ckpt_g3_final.pt", recursive=True)), "")
    assert opp_ck, f"Không thấy ckpt_mix*_final.pt hay ckpt_g3_final.pt trong {DRIVE} (cần cả khi OPP = leela: làm vỏ search)"
    print("Đối thủ:", "Leela trong vỏ " if OPP == "leela" else "", opp_ck, flush=True)
syz = ["--syzygy", f"{TMP}/syzygy"] if sh(f"cd {V41} && {sys.executable} scripts/download_syzygy.py {TMP}/syzygy", must=False) == 0 else []
if OPP == "leela":
    os.makedirs(f"{TMP}/leela", exist_ok=True)
    for url, name in ((LEELA, "fp32.onnx"), (LEELA_INDEX, "policy_index.py")):
        if not os.path.exists(f"{TMP}/leela/{name}"):
            urllib.request.urlretrieve(url, f"{TMP}/leela/{name}.part")
            os.replace(f"{TMP}/leela/{name}.part", f"{TMP}/leela/{name}")
    sh(f"cd {V41} && {sys.executable} scripts/leela_check.py {TMP}/leela")
    with open(f"{TMP}/leela/pick.json") as f:
        os.environ["LEELA_ONNX"] = json.load(f)["onnx"]
    os.environ["LEELA_INDEX"] = f"{TMP}/leela/policy_index.py"

tag = f"v5_vs_{OPP}_n{NODES}x{NODES_B}"
if OPP == "self":  # mỗi cặp thông số một thư mục: trận sau không đè trận trước
    tag += "_" + "_vs_".join(s.replace(",", "_").replace("=", "") for s in (SEARCH_A, SEARCH_B))
out = f"/content/{tag}"
os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/result.json"):
    os.remove(f"{out}/result.json")  # trận hỏng thì không in nhầm kết quả cũ
cmd = [sys.executable, "-u", "eval_arena.py", "--ckpt-a", ck, "--mode-a", "puct", "--nodes-a", str(NODES),
       "--ckpt-b", opp_ck, "--mode-b", "puct", "--nodes-b", str(NODES_B), "--games", str(GAMES), "--openings", "book",
       "--vl-batch", str(VL_BATCH), "--pgn-out", f"{out}/games.pgn", "--result-json", f"{out}/result.json", *syz]
if SEARCH_A:
    cmd += ["--search-a", SEARCH_A]
if SEARCH_B:
    cmd += ["--search-b", SEARCH_B]
if OPP == "v41":
    cmd += ["--wdl-mix-b", str(WDL_B)]
if OPP == "leela":
    cmd += ["--net-b", "leela"]
print("$", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, cwd=V41, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                     env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "V5_CUDA_GRAPHS": "1" if GRAPHS else "0"})
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if os.path.exists(f"{out}/result.json"):
    sys.path[:0] = [V41, f"{V41}/scripts"]
    from g2_pipeline import elo_line
    elo, ci, m = elo_line(f"{out}/result.json")
    n = m["w"] + m["d"] + m["l"]
    verdict = ("quá ít ván để kết luận" if n < 40 else "V5 MẠNH HƠN" if elo > ci else "ĐỐI THỦ MẠNH HƠN" if elo < -ci else "chưa phân biệt được")
    line = f"v5 ({NODES} nodes, {SEARCH_A or 'mặc định'}) vs {OPP} ({NODES_B} nodes): +{m['w']} ={m['d']} -{m['l']} => {elo:+.0f} ±{ci:.0f} Elo => {verdict}"
    print("\n" + line, flush=True)
    with open(f"{out}/tongket.txt", "w", encoding="utf-8") as f:
        f.write(line + "\n")
    if os.path.isdir(DRIVE):
        shutil.copytree(out, f"{DRIVE}/{tag}", dirs_exist_ok=True)
        print("Đã chép kết quả lên Drive:", f"{DRIVE}/{tag}", flush=True)
if rc:
    raise SystemExit(f"eval_arena dừng với mã {rc}")
