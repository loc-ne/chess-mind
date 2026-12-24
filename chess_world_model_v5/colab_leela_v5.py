# Colab cell (GPU, runtime KHÁC với cell cào): v5 đấu lc0 chính chủ + mạng Leela T1-256x10 (20.2M tham số).
#   from google.colab import drive; drive.mount("/content/drive")
#   (clone repo vào /content/chess-mind)
#   %run -i /content/chess-mind/chess_world_model_v5/colab_leela_v5.py
# Đổi được trước khi %run:
#   NODES = 1 (mặc định, 0-search: so mạng trần) | 400, 800 = đấu có search
#   GAMES = 400 ở 0-search, 100 khi có search.   CKPT = đường dẫn model v5.   NET = link mạng Leela .pb.gz khác
# Kết quả: MyDrive/ckpt_v4_1_pro/v5/leela/<model>_n<NODES>.txt / .json / .pgn.  lc0 dựng xong được cất lên Drive, lần sau khỏi dựng.
import glob, os, shutil, subprocess, sys, threading, urllib.request

D = "/content/drive/MyDrive/ckpt_v4_1_pro/v5"
NODES = int(globals().get("NODES", 1))
GAMES = int(globals().get("GAMES", 400 if NODES <= 1 else 100))
CKPT = globals().get("CKPT", f"{D}/runs/v5_b2_565/ckpt_infer.pt")
NET = globals().get("NET", "https://storage.lczero.org/files/networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz")
CODE, T, VER = "/content/chess-mind/chess_world_model_v5", "/content/lc0_build", "v0.32.1"
assert os.path.exists(CKPT), f"Không thấy model {CKPT}: đã nối Drive chưa?"
import torch
assert torch.cuda.is_available(), "Chưa bật GPU"
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":/usr/local/cuda/bin:" + os.environ["PATH"]


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, executable="/bin/bash", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"LỖI: {cmd}")


sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow requests meson ninja")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf /tmp/w5 && cd {CODE}/rust/chess_v5_rust && maturin build --release -q -i {sys.executable} --target-dir /tmp/t5 -o /tmp/w5 && "
   f"{sys.executable} -m pip install -q --force-reinstall --no-deps /tmp/w5/chess_v5_rust-*.whl")
os.makedirs(T, exist_ok=True)
os.makedirs(f"{D}/leela", exist_ok=True)
net = f"{T}/{os.path.basename(NET)}"
if not os.path.exists(net):
    urllib.request.urlretrieve(NET, net + ".part")
    os.replace(net + ".part", net)


def thu_lc0(exe):
    """Cho lc0 đi một nước. Trả (chạy được không, output). Giữ stdin mở tới khi có bestmove: đóng sớm thì lc0 thoát trước khi trả lời."""
    try:
        p = subprocess.Popen([exe, f"--weights={net}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as e:
        return False, str(e)
    t = threading.Timer(180, p.kill)
    t.start()
    p.stdin.write("position startpos\ngo nodes 1\n")
    p.stdin.flush()
    seen = []
    for line in p.stdout:
        seen.append(line)
        if line.startswith("bestmove"):
            break
    t.cancel()
    p.kill()
    return bool(seen) and seen[-1].startswith("bestmove"), "".join(seen)


exe, cat = f"{T}/lc0", f"{D}/leela/lc0_{VER}"
if not os.path.exists(exe) and os.path.exists(cat):
    shutil.copy(cat, exe)
    os.chmod(exe, 0o755)
if not thu_lc0(exe)[0]:
    cuda = shutil.which("nvcc") is not None
    print(f"Dựng lc0 {VER} ({'GPU' if cuda else 'CPU: máy không có nvcc, chỉ hợp với 0-search'}), vài phút", flush=True)
    opt = "-Dplain_cuda=true -Dcudnn=false -Dcudnn_libdirs=/usr/local/cuda/lib64 -Dcudnn_include=/usr/local/cuda/include" if cuda else "-Dplain_cuda=false"
    sh(f"cd {T} && rm -rf src && git clone -q --depth 1 -b {VER} --recurse-submodules --shallow-submodules https://github.com/LeelaChessZero/lc0.git src 2>/dev/null && cd src && "
       f"meson setup b --buildtype release -Db_lto=false -Dnative_arch=false -Dopenblas=false -Dmkl=false -Ddnnl=false -Dispc=false -Dgtest=false -Donnx=false -Dxla=false {opt} > ../setup.log 2>&1 "
       f"|| (tail -30 ../setup.log; exit 1) && (ninja -C b lc0 > ../build.log 2>&1 || (tail -30 ../build.log; exit 1)) && cp b/lc0 {exe}")
    ok, log = thu_lc0(exe)
    if not ok:
        raise SystemExit("LỖI: lc0 dựng xong nhưng không chạy được:\n" + log[-1500:])
    shutil.copy(exe, cat)
ten = os.path.basename(os.path.dirname(CKPT)) if os.path.basename(CKPT).startswith("ckpt") else os.path.basename(CKPT)[:-3]
out = f"{T}/{ten}_n{NODES}"
sh(f"cd {CODE} && {sys.executable} -u leela_match.py --ckpt '{CKPT}' --lc0 {exe} --net {net} --nodes {NODES} --games {GAMES} --out {out} {'--compile' if NODES > 1 else ''}")
for p in glob.glob(out + ".*"):
    shutil.copy(p, f"{D}/leela/")
print("Đã lưu vào", f"{D}/leela/", flush=True)
