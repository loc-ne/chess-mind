# Colab cell: tinh chỉnh tham số search v5 bằng tự đấu trên T4 (tune_v5.py). In ra dòng EXTRA để dán vào cell bot.
#   MINUTES, NODES, GAMES = 75, 300, 96
#   %run -i /content/chess-mind/chess_world_model_v5/colab_tune_v5.py
# Chỉ đấu bật/tắt một thứ (vd trí nhớ ảo tưởng), cộng dồn tới hết giờ:
#   AB, MINUTES, NODES, GAMES = ["memory=0.4"], 150, 800, 96  # đèn soi đang mặc định 2: AB = ["light=0"] là đấu tắt với bật
# Bài thi chiến thuật (nhanh, chạy TRƯỚC khi đấu): cùng số node, đèn soi có tìm ra nhiều đòn hơn không:
#   TACTICS, NODES = ["light=0.5", "light=1", "light=2"], 800
#   thêm BASE_B = ["c_puct=0.5", ...] thì mỗi bộ TACTICS được cộng lên BASE_B và so với chính BASE_B
# Cần trước: nối Drive, clone repo vào /content/chess-mind.
import os, shutil, subprocess, sys

MINUTES = globals().get("MINUTES", 75)   # tổng thời gian đấu (không tính build + compile ~5-8 phút)
NODES = globals().get("NODES", 300)      # nodes mỗi nước khi đấu
GAMES = globals().get("GAMES", 96)       # ván mỗi trận (nhiều = chính xác hơn, chậm hơn)
CKPT = globals().get("CKPT", "")
AB = globals().get("AB", [])              # [] = dò lần lượt mọi tham số; ["memory=0.4"] = chỉ đấu bộ này với mặc định
BASE_B = globals().get("BASE_B", [])      # đổi bên B của AB, vd ["c_puct=1.75", "light=0"]; [] = mặc định
TACTICS = globals().get("TACTICS", [])    # khác [] = chạy tactics_v5.py với từng bộ này thay cho đấu
REPO = "/content/chess-mind"
V5, V41 = f"{REPO}/chess_world_model_v5", f"{REPO}/chess_world_model_v4.1_final"
DRIVE_CK = "/content/drive/MyDrive/ckpt_v4_1_pro/v5/ckpt_best_infer.pt"
TMP = "/tmp/tune"


def sh(cmd, must=True):
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit(f"LỖI (exit {rc}): {cmd}")
    return rc


assert os.path.isdir(V5), f"Không thấy {V5}: clone repo trước"
os.makedirs(TMP, exist_ok=True)
sh(f"cd {REPO} && git pull -q", must=False)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow requests")
ck = CKPT or next((p for p in ("/content/ckpt_best_infer.pt", DRIVE_CK) if os.path.exists(p)), "")
assert ck, f"Không thấy checkpoint (/content/ckpt_best_infer.pt hoặc {DRIVE_CK}): chạy cell bot một lần trước"
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf {TMP}/w5 && cd {V5}/rust/chess_v5_rust && maturin build --release -q -i python3 --target-dir {TMP}/t5 -o {TMP}/w5 && "
   f"pip install -q --force-reinstall --no-deps {TMP}/w5/chess_v5_rust-*.whl")
syz = ["--syzygy", f"{TMP}/syzygy"] if sh(f"cd {V41} && {sys.executable} scripts/download_syzygy.py {TMP}/syzygy", must=False) == 0 else []
out = "/content/ab_v5.json" if AB else "/content/tune_v5.json"
cmd = [sys.executable, "-u", "tune_v5.py", "--ckpt", ck, "--nodes", str(NODES), "--games", str(GAMES),
       "--minutes", str(MINUTES), "--out", out, *syz, *(x for v in AB for x in ("--ab", v)), *(x for v in BASE_B for x in ("--base", v))]
if TACTICS:
    out = "/content/tactics_v5.json"
    cmd = [sys.executable, "-u", "tactics_v5.py", "--ckpt", ck, "--nodes", str(NODES), "--out", out, *(x for v in TACTICS for x in ("--try", v)), *(x for v in BASE_B for x in ("--base", v))]
p = subprocess.Popen(cmd, cwd=V5, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                     env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
for line in p.stdout:
    if "Warning" not in line:
        print(line, end="", flush=True)
rc = p.wait()
if os.path.exists(out) and os.path.isdir("/content/drive/MyDrive"):
    shutil.copyfile(out, os.path.dirname(DRIVE_CK) + "/" + os.path.basename(out))
    print("Đã lưu kết quả lên Drive:", os.path.dirname(DRIVE_CK) + "/" + os.path.basename(out))
if rc:
    raise SystemExit(f"tune_v5 dừng với mã {rc}")
