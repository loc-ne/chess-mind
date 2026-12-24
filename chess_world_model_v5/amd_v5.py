#!/usr/bin/env python3
"""Train v5 trên máy AMD thuê (MI300X, Ubuntu, ROCm). Chỉ dùng thư viện chuẩn của Python để chạy được ngay trên máy trắng.

  python3 amd_v5.py cai            # 1. cài PyTorch ROCm, Rust, rclone, build crate, kiểm GPU
  python3 amd_v5.py drive          # 2. nối Google Drive (dán token rclone lấy từ máy nhà)
  python3 amd_v5.py tai            # 3. tải data 300M, val, checkpoint gốc từ Drive
  python3 amd_v5.py thu            # 4. train thử vài phút: mọi loss, bf16, compile; đo tốc độ thật
  python3 amd_v5.py train --name A --millions 30 --q-mix 0.7 --no-soft-policy    # 5a. bản thử A: chỉ thêm moves-left
  python3 amd_v5.py train --name B --millions 30                                 # 5b. bản thử B: thêm policy mềm + q-mix 0.9 (chạy sau khi A xong)
  python3 amd_v5.py dau --a B --b A                                              # 5c. đấu B với A bằng combo của bot
  python3 amd_v5.py train --gio 24 # 5d. train nền, tự chạy lại khi lỗi, tự sao lưu lên Drive mỗi giờ
  python3 amd_v5.py xem            #    xem tiến độ (tắt SSH vẫn chạy)
  python3 amd_v5.py luu            # 6. sao lưu + đối chiếu với Drive. ĐẠT rồi mới DESTROY máy
  python3 amd_v5.py dung           #    dừng train (chạy lại lệnh train là học tiếp)

Tắt máy vẫn bị tính tiền: xong việc phải DESTROY.
Mọi thứ nằm trong WORK (mặc định ~/v5work; đổi bằng biến môi trường WORK).
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

V5 = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.abspath(os.environ.get("WORK", os.path.expanduser("~/v5work")))
VENV = f"{WORK}/venv"
DATA, RUNS = f"{WORK}/data", f"{WORK}/runs"
INIT, VAL, SPEED = f"{WORK}/init.pt", f"{WORK}/val.npy", f"{WORK}/speed.json"
R_ROOT = os.environ.get("DRIVE_ROOT", "drive:ckpt_v4_1_pro")
R_DATA, R_VAL = f"{R_ROOT}/t91d/data", f"{R_ROOT}/t91c/data/val.npy"
R_INIT, R_RUNS = f"{R_ROOT}/v5/runs/v5_b2_565/ckpt_latest.pt", f"{R_ROOT}/v5/runs"
TORCH_ROCM = os.environ.get("TORCH_ROCM", "rocm7.2")
ROW = 474
BACKUP_SEC = 3600
COPY = ["--transfers", "8", "--checkers", "16", "--drive-chunk-size", "64M", "--stats", "30s", "--stats-one-line", "-v"]


def py() -> str:
    return os.environ.get("V5_PY") or (f"{VENV}/bin/python" if os.path.exists(f"{VENV}/bin/python") else sys.executable)


def sh(cmd, **k):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), **k)
    if r.returncode:
        raise SystemExit(f"LỖI (mã {r.returncode}) ở lệnh trên")


def out(cmd) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def env() -> dict:
    return {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}


def read_json(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def rows_of(d: str) -> int:
    return sum(max(0, os.path.getsize(f) - 128) // ROW for f in glob.glob(f"{d}/train_*.npy"))


def alive(pid) -> bool:
    """Tiến trình trông coi còn sống (và đúng là nó, không phải pid bị dùng lại)."""
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            return b"_trong" in f.read()
    except (OSError, TypeError, ValueError):
        return False


# ---------------------------------------------------------------- 1. cài
def cai(_):
    os.makedirs(WORK, exist_ok=True)
    root = [] if os.geteuid() == 0 else ["sudo"]
    sh([*root, "apt-get", "update", "-qq"])
    sh([*root, "apt-get", "install", "-y", "-qq", "python3-venv", "python3-dev", "build-essential", "curl", "git", "rclone"])
    if not os.path.exists("/dev/kfd"):
        raise SystemExit("LỖI: không thấy /dev/kfd, máy chưa có driver AMD. Tạo lại máy với image có ROCm")
    if not os.path.exists(f"{VENV}/bin/python"):
        sh([sys.executable, "-m", "venv", VENV])
    pip = [f"{VENV}/bin/python", "-m", "pip", "install", "-q"]
    sh([*pip, "-U", "pip"])
    sh([*pip, "torch", "--index-url", f"https://download.pytorch.org/whl/{TORCH_ROCM}"])
    sh([*pip, "numpy", "chess", "pyarrow", "pytest", "maturin>=1.5,<2.0"])
    cargo = os.path.expanduser("~/.cargo/bin")
    os.environ["PATH"] = f"{VENV}/bin:{cargo}:" + os.environ["PATH"]
    if shutil.which("cargo") is None:
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
    wheels = f"{WORK}/wheels"
    shutil.rmtree(wheels, ignore_errors=True)
    sh([f"{VENV}/bin/maturin", "build", "--release", "-q", "-i", f"{VENV}/bin/python", "--target-dir", f"{WORK}/target", "-o", wheels],
       cwd=f"{V5}/rust/chess_v5_rust")
    sh([*pip, "--force-reinstall", "--no-deps", *glob.glob(f"{wheels}/chess_v5_rust-*.whl")])
    sh([f"{VENV}/bin/python", "-c",
        "import torch, chess_v5_rust\n"
        "assert torch.version.hip, 'PyTorch này không phải bản ROCm'\n"
        "assert torch.cuda.is_available(), 'PyTorch không thấy GPU AMD'\n"
        "assert torch.cuda.is_bf16_supported(including_emulation=False), 'GPU không báo hỗ trợ bf16'\n"
        "x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16); assert torch.isfinite((x @ x).float()).all()\n"
        "p = torch.cuda.get_device_properties(0)\n"
        "print('ĐẠT:', p.name, f'{p.total_memory / 2**30:.0f} GB | torch', torch.__version__, '| ROCm', torch.version.hip)"])


# ---------------------------------------------------------------- 2. Drive
def drive(_):
    print("Ở MÁY NHÀ (có trình duyệt), cài rclone rồi chạy:   rclone authorize \"drive\"")
    print("Đăng nhập đúng tài khoản đang giữ data. Nó in ra một dòng {\"access_token\":...}. Dán nguyên dòng đó vào đây:")
    tok = input("> ").strip()
    try:
        assert "refresh_token" in json.loads(tok)
    except (ValueError, AssertionError):
        raise SystemExit("LỖI: không phải token rclone (phải là một dòng JSON có refresh_token)")
    conf = os.path.expanduser("~/.config/rclone/rclone.conf")
    os.makedirs(os.path.dirname(conf), exist_ok=True)
    old = open(conf, encoding="utf-8").read() if os.path.exists(conf) else ""
    old = re.sub(r"(?ms)^\[drive\]\n.*?(?=^\[|\Z)", "", old)
    with open(os.open(conf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(old + f"[drive]\ntype = drive\nscope = drive\ntoken = {tok}\n")
    sh(["rclone", "lsd", R_ROOT])
    print("ĐẠT: đã nối Drive")


# ---------------------------------------------------------------- 3. tải
def tai(_):
    os.makedirs(DATA, exist_ok=True)
    s = json.loads(out(["rclone", "size", R_DATA, "--include", "train_*.npy", "--json"]) or "{}")
    need, n = s.get("bytes", 0), s.get("count", 0)
    if not n:
        raise SystemExit(f"LỖI: không thấy train_*.npy ở {R_DATA}")
    have = sum(os.path.getsize(f) for f in glob.glob(f"{DATA}/train_*.npy"))
    free = shutil.disk_usage(WORK).free
    print(f"Drive có {n} shard, {need / 1e9:.0f} GB (~{need / ROW / 1e6:.0f}M thế); đã tải {have / 1e9:.0f} GB; ổ còn {free / 1e9:.0f} GB", flush=True)
    if free < need - have + 20e9:
        raise SystemExit("LỖI: ổ không đủ chỗ. Đặt WORK sang ổ lớn hơn (xem: df -h)")
    sh(["rclone", "copyto", R_VAL, VAL])
    sh(["rclone", "copyto", R_INIT, INIT])
    sh(["rclone", "copy", R_DATA, DATA, "--include", "train_*.npy", *COPY])
    sh(["rclone", "check", R_DATA, DATA, "--include", "train_*.npy", "--one-way", "--size-only"])
    print(f"ĐẠT: {rows_of(DATA) / 1e6:.1f}M thế trong {DATA}")


# ---------------------------------------------------------------- 4 + 5. train
def train_cmd(a, name: str, limit: int, compile_: bool, extra) -> list:
    data = a.data or DATA
    size = limit * ROW / 2 ** 30
    try:
        ram = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) / 2 ** 20
    except (OSError, AttributeError):
        ram = 0.0
    in_ram = size + 1 if ram > size + 30 else 0.0       # đủ RAM: nạp hết để trộn đều cả tập; không đủ: đọc lần lượt từng shard
    cmd = [py(), "-u", f"{V5}/train_v5.py", "--t80", data, "--val-npy", a.val or VAL, "--limit", str(limit), "--in-ram-gb", f"{in_ram:.1f}",
           "--preset", a.preset, "--batch-size", str(a.batch_size), "--lr-muon", str(a.lr_muon), "--lr-adam", str(a.lr_muon / 10),
           "--q-mix", str(a.q_mix), "--val-q-mix", "0.7", "--lr-decay", a.lr_decay, "--name", name, "--ab-dir", RUNS]
    if a.init != "none":
        cmd += ["--init-from", a.init or INIT]
    if not a.no_moves_left:
        cmd += ["--flag", "use_moves_left=1"]
    if not a.no_soft_policy:
        cmd += ["--flag", "use_soft_policy=1"]
    if a.optimistic:
        cmd += ["--flag", "use_optimistic=1"]
    return cmd + (["--compile"] if compile_ else []) + list(extra)


def last_log(name: str) -> dict:
    try:
        with open(f"{RUNS}/{name}/train_log.jsonl", encoding="utf-8") as f:
            return json.loads(f.read().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return {}


def thu(a):
    """500 bước theo lịch, chạy 250: đã qua mốc 15% nên mọi loss phụ đều bật => tốc độ và VRAM đúng như lúc train thật."""
    best = None
    for comp in ([True, False] if not a.no_compile else [False]):
        name = "thu_compile" if comp else "thu_thuong"
        shutil.rmtree(f"{RUNS}/{name}", ignore_errors=True)
        cmd = train_cmd(a, name, 500 * a.batch_size, comp, ["--max-steps", str(a.steps), "--log-every", str(max(1, a.steps // 5)),
                                                            "--save-every", "100000", "--val-rows", str(a.val_rows)])
        print("$", " ".join(cmd), flush=True)
        if subprocess.run(cmd, env=env()).returncode == 0:
            g = last_log(name)
            best = {"compile": comp, "pos_per_sec": g["pos_per_sec"], "vram_gb": g["vram_gb"], "batch_size": a.batch_size, "preset": a.preset}
            break
        print(f"!!! {'có' if comp else 'không'} compile: LỖI" + (", thử lại không compile" if comp else ""), flush=True)
    if best is None:
        raise SystemExit("LỖI: không train được. Dán các dòng trên cho người viết code, và DESTROY máy nếu chưa sửa ngay")
    with open(SPEED, "w") as f:
        json.dump(best, f)
    v, have = best["pos_per_sec"], rows_of(a.data or DATA)
    print(f"\nĐẠT: {v:,.0f} thế/s, VRAM {best['vram_gb']:.0f} GB, compile={'có' if best['compile'] else 'không'}")
    print(f"Data {have / 1e6:.0f}M thế => {have / v / 3600:.1f} giờ ≈ {have / v / 3600 * a.gia:.0f} USD (giá {a.gia} USD/giờ)")


def dau(a):
    """Đấu hai model, cùng combo search của bot, cùng nodes. a / b = tên lượt train hoặc đường dẫn *_infer.pt."""
    ck = [x if x.endswith(".pt") else f"{RUNS}/{x}/ckpt_infer.pt" for x in (a.a, a.b)]
    for x in ck:
        if not os.path.exists(x):
            raise SystemExit(f"LỖI: không thấy {x}")
    for st in glob.glob(f"{RUNS}/*/state.json"):
        if alive(read_json(st, {}).get("pid")):
            raise SystemExit(f"LỖI: {os.path.basename(os.path.dirname(st))} đang train, đợi xong (hoặc lệnh dung) rồi hãy đấu")
    combo = ["c_puct=0.5", "light=3.5", "forget=8", "reflex=5", "anchor=3", "root_c=0.6"]
    print(f"A = {ck[0]}\nB = {ck[1]}", flush=True)
    sh([py(), "-u", f"{V5}/tune_v5.py", "--ckpt", ck[0], "--ckpt-b", ck[1], "--nodes", str(a.nodes), "--games", str(a.games), "--minutes", str(a.phut),
        "--out", f"{RUNS}/dau_{int(time.time())}.json", *(x for v in combo for k in ("--ab", "--base") for x in (k, v)),
        "--ab", f"optim={a.optim}", *([] if (read_json(SPEED) or {}).get("compile") else ["--no-compile"])], env=env())


def backup(name: str) -> bool:
    """Chép checkpoint + log lên Drive. Lượt lưu ghi file .tmp rồi đổi tên nên file đang chép luôn trọn vẹn."""
    if os.environ.get("NO_BACKUP"):
        return True
    r = subprocess.run(["rclone", "copy", f"{RUNS}/{name}", f"{R_RUNS}/{name}", "--exclude", "*.tmp", "--retries", "5"], capture_output=True, text=True)
    print(f"[{time.strftime('%d/%m %H:%M')}] sao lưu Drive: {'xong' if r.returncode == 0 else 'HỎNG ' + r.stderr[-300:]}", flush=True)
    return r.returncode == 0


def train(a):
    d = f"{RUNS}/{a.name}"
    os.makedirs(d, exist_ok=True)
    st = read_json(f"{d}/state.json", {})
    if alive(st.get("pid")):
        raise SystemExit(f"Đang train rồi (pid {st['pid']}). Xem: python3 amd_v5.py xem")
    plan = read_json(f"{d}/plan.json")
    if plan:                                              # học tiếp: giữ nguyên lệnh cũ, lịch LR phải khớp
        print(f"Học tiếp lượt {a.name}: {plan['limit'] / 1e6:.0f}M thế (bỏ qua các tham số vừa gõ)")
    else:
        sp = read_json(SPEED)
        if not sp:
            raise SystemExit("Chưa đo tốc độ: chạy  python3 amd_v5.py thu  trước")
        if (sp["preset"], sp["batch_size"]) != (a.preset, a.batch_size):
            raise SystemExit("Tốc độ đo với preset / batch khác: chạy lại  thu")
        have, v = rows_of(a.data or DATA), sp["pos_per_sec"]
        limit = min(have, int(a.millions * 1e6) if a.millions else have, int(v * a.gio * 3600 * 0.92))      # chừa 8% cho val, lưu, nạp data
        limit = limit // a.batch_size * a.batch_size
        if not limit:
            raise SystemExit("LỖI: không có data")
        cmd = train_cmd(a, a.name, limit, sp["compile"], ["--val-every", str(a.val_every), "--save-every", str(a.save_every)])
        plan = {"limit": limit, "steps": limit // a.batch_size, "cmd": cmd, "gia": a.gia}
        with open(f"{d}/plan.json", "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=1, ensure_ascii=False)
        h = limit / v / 3600 / 0.92
        print(f"Kế hoạch: {limit / 1e6:.0f}M / {have / 1e6:.0f}M thế, {plan['steps']:,} bước, ~{h:.1f} giờ ≈ {h * a.gia:.0f} USD")
    for f in ("XONG", "DUNG"):
        if os.path.exists(f"{d}/{f}"):
            os.remove(f"{d}/{f}")
    with open(f"{d}/nen.log", "a", encoding="utf-8") as lg:
        p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "_trong", "--name", a.name], stdout=lg, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, env=env())
    with open(f"{d}/state.json", "w") as f:
        json.dump({"pid": p.pid, "start": time.time()}, f)
    print(f"Đang train nền (pid {p.pid}), tắt SSH được. Xem: python3 amd_v5.py xem")


def _trong(a):
    """Trông coi: chạy train_v5, lỗi thì chạy lại từ checkpoint (tối đa 5 lần liền không tiến thêm bước nào), sao lưu mỗi giờ."""
    d = f"{RUNS}/{a.name}"
    plan, child, stop = read_json(f"{d}/plan.json"), [None], threading.Event()

    def on_term(*_):
        stop.set()
        if child[0] and child[0].poll() is None:
            child[0].terminate()
    signal.signal(signal.SIGTERM, on_term)

    def loop():
        while not stop.wait(BACKUP_SEC):
            backup(a.name)
    threading.Thread(target=loop, daemon=True).start()

    fails, seen = 0, -1
    while not stop.is_set():
        child[0] = subprocess.Popen(plan["cmd"], cwd=V5, env=env())
        rc = child[0].wait()
        if stop.is_set():
            break
        if rc == 0:
            ok = backup(a.name)
            open(f"{d}/XONG", "w").close()
            print("TRAIN XONG" + ("" if ok else ", nhưng SAO LƯU HỎNG") + ". Chạy: python3 amd_v5.py luu", flush=True)
            stop.set()
            return
        step = last_log(a.name).get("step", 0)
        fails, seen = (fails + 1 if step <= seen else 1), max(seen, step)
        print(f"!!! train dừng với mã {rc} ở bước ~{step} (lần {fails}/5)", flush=True)
        if fails >= 5:
            backup(a.name)
            open(f"{d}/DUNG", "w").close()
            print("!!! BỎ CUỘC sau 5 lần. Máy vẫn đang tính tiền", flush=True)
            return
        stop.wait(20)
    backup(a.name)


def xem(a):
    d = f"{RUNS}/{a.name}"
    st, plan, g = read_json(f"{d}/state.json", {}), read_json(f"{d}/plan.json"), last_log(a.name)
    if not plan:
        raise SystemExit(f"Chưa có lượt {a.name}")
    tt = "XONG" if os.path.exists(f"{d}/XONG") else "HỎNG, đã bỏ cuộc" if os.path.exists(f"{d}/DUNG") else "đang chạy" if alive(st.get("pid")) else "ĐÃ DỪNG"
    print(f"== {a.name}: {tt}")
    if g:
        left = (plan["steps"] - g["step"]) * a.batch_size / max(g["pos_per_sec"], 1) / 3600
        h = (time.time() - st.get("start", time.time())) / 3600
        print(f"bước {g['step']:,}/{plan['steps']:,} ({g['step'] / plan['steps']:.0%}) | {g['pos_per_sec']:,.0f} thế/s | còn ~{left:.1f} giờ ≈ {left * plan['gia']:.0f} USD"
              f" | từ lần chạy gần nhất {h:.1f} giờ ≈ {h * plan['gia']:.0f} USD")
    try:
        lines = open(f"{d}/nen.log", encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        lines = []
    print("\n".join([x for x in lines if ">>> VAL" in x][-6:]))
    print("...\n" + "\n".join(x[:300] for x in lines[-a.dong:]))
    print("Mốc phải vượt (v5_main): ce_policy 1.7581, ce_wdl 0.5706, top1 0.6002")


def dung(a):
    st = read_json(f"{RUNS}/{a.name}/state.json", {})
    if not alive(st.get("pid")):
        raise SystemExit("Không có lượt nào đang chạy")
    os.kill(st["pid"], signal.SIGTERM)
    print("Đã báo dừng, chờ sao lưu", flush=True)
    while alive(st["pid"]):
        time.sleep(1)
    print("Đã dừng. Mất tối đa --save-every bước cuối; chạy lại  train  là học tiếp. Máy VẪN tính tiền tới khi destroy")


def luu(a):
    if not backup(a.name):
        raise SystemExit("LỖI: sao lưu hỏng, ĐỪNG destroy máy")
    run = alive(read_json(f"{RUNS}/{a.name}/state.json", {}).get("pid"))
    sh(["rclone", "check", f"{RUNS}/{a.name}", f"{R_RUNS}/{a.name}", "--one-way", "--exclude", "*.tmp", *(["--exclude", "*.log", "--exclude", "*.jsonl"] if run else [])])
    print(f"ĐẠT: {R_RUNS}/{a.name} khớp với máy này." + (" Lượt train CÒN ĐANG CHẠY" if run else
          " Có thể DESTROY máy" if os.path.exists(f"{RUNS}/{a.name}/XONG") else " Nhưng lượt train CHƯA xong"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("viec", choices=("cai", "drive", "tai", "thu", "train", "_trong", "xem", "dung", "luu", "dau"))
    ap.add_argument("--name", default="v5_b3")
    ap.add_argument("--gio", type=float, default=24, help="Số giờ GPU tối đa cho lượt train; data dư thì cắt bớt để kịp hạ LR")
    ap.add_argument("--millions", type=float, default=0, help="Giới hạn số triệu thế (0 = hết data)")
    ap.add_argument("--gia", type=float, default=1.99, help="USD mỗi giờ")
    ap.add_argument("--preset", default="pro_v2")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr-muon", type=float, default=2e-3, help="LR đỉnh Muon; AdamW = 1/10. 2e-3 là mức đã thắng +63 ở v5_b2_565")
    ap.add_argument("--q-mix", type=float, default=0.9, help="Tỉ lệ điểm search trong nhãn value; phần còn lại là kết quả ván. Các lượt cũ: 0.7")
    ap.add_argument("--lr-decay", default="sqrt:0.2:0.01", help="20%% cuối, kiểu 1 - sqrt: tốt nhất trong arXiv 2405.18392 và 2602.02522 (bài sau dùng Muon). Lượt cũ: cos:0.15:0.05")
    ap.add_argument("--no-soft-policy", action="store_true")
    ap.add_argument("--optimistic", action="store_true", help="Train thêm optimistic policy. Để đợt sau: cần data có nhãn điểm ngắn hạn (t80_check.py in ra tỉ lệ)")
    ap.add_argument("--optim", type=float, default=0.0, help="Lệnh dau: bên A dùng optimistic policy mức này (0..1)")
    ap.add_argument("--a", default="", help="Lệnh dau: lượt / file model bên A")
    ap.add_argument("--b", default="", help="Lệnh dau: lượt / file model bên B")
    ap.add_argument("--nodes", type=int, default=400)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--phut", type=float, default=60)
    ap.add_argument("--no-moves-left", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--init", default="", help="Checkpoint gốc đủ head phụ (bỏ trống = đã tải; none = học từ đầu)")
    ap.add_argument("--data", default="")
    ap.add_argument("--val", default="")
    ap.add_argument("--val-rows", type=int, default=20000, help="Số thế val của lệnh thu")
    ap.add_argument("--steps", type=int, default=250, help="Số bước của lệnh thu")
    ap.add_argument("--dong", type=int, default=6, help="Số dòng log cuối của lệnh xem")
    a = ap.parse_args()
    globals()[a.viec](a)


if __name__ == "__main__":
    main()
