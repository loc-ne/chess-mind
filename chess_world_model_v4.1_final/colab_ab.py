# Colab cell: các lượt A/B của quy trình kiến trúc (QUY_TRINH_KIEN_TRUC.md). Chạy trên Colab L4 (bf16, nên dùng) hoặc T4 (fp16).
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_ab.py
# Mặc định = bước 0e: bản gốc mini x 3 seed trên 5M thế => σ của mọi thước + tốc độ thật. Kết quả: Drive ckpt_v4_1_pro/ab/
# Đổi lượt: đặt RUNS trước khi chạy, vd RUNS = [("AC", 1, ["use_gated_attn=1"])]. Lượt đã xong (có metrics.json trên Drive) thì bỏ qua.
# Runtime ngắt => chạy lại cell: lượt dở tự tiếp từ ckpt_latest.pt (chép qua lại Drive).
import glob, os, shutil, subprocess

RUNS = globals().get("RUNS", [("goc_s1", 1, []), ("goc_s2", 2, []), ("goc_s3", 3, [])])   # (tên, seed, cờ)
PRESET = globals().get("PRESET", "mini")
MILLIONS = globals().get("MILLIONS", 5)          # triệu thế đầu của tập A/B (bước 2: 5, bước 3-5: 20)
VAL_EVERY = globals().get("VAL_EVERY", 0)        # vd 1000 = ghi đường học (bước 3); 0 = chỉ đo cuối
TEST = globals().get("TEST", False)              # True: 200k thế, 50 bước, kết quả bỏ đi (kiểm cài đặt)
AUTO_OFF = globals().get("AUTO_OFF", False)
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
CKPT = "/content/drive/MyDrive/ckpt_v4_1_pro"
SRC = globals().get("SRC", None)                 # thư mục shard; None = t91c/data nếu có, không thì t91/data, rồi bt4/data
OUT = f"{CKPT}/ab" if not TEST else "/content/ab_test"
HOT = f"{CKPT}/g2/round1/parquet_val/val_*.parquet"
LOCAL = "/content/abdata"


def run(cmd):
    p = subprocess.Popen(cmd, shell=True, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        os.killpg(p.pid, 15)
        raise
    return p.wait()


def sh(cmd):
    print("$", cmd, flush=True)
    if run(cmd):
        raise SystemExit(f"LỖI: {cmd}")


if SRC is None:
    SRC = next((d for d in (f"{CKPT}/t91c/data", f"{CKPT}/t91/data", f"{CKPT}/bt4/data") if os.path.exists(f"{d}/val.npy")), None)
    if SRC is None:
        raise SystemExit("LỖI: không thấy shard nào (t91c / t91 / bt4). Đã nối Drive chưa?")
import numpy as np
need = int((0.2 if TEST else MILLIONS) * 10 ** 6)
take, have = [], 0
for f in sorted(glob.glob(f"{SRC}/train_*.npy")):                # chỉ chép đủ số thế cần (các shard ĐẦU: cố định giữa các lượt)
    if have >= need:
        break
    take.append(f)
    have += len(np.load(f, mmap_mode="r"))
if have < need:
    raise SystemExit(f"LỖI: {SRC} mới có {have / 1e6:.1f}M thế, cần {need / 1e6:.1f}M")
print(f"Data: {SRC} ({len(take)} shard, {have / 1e6:.1f}M thế) | GPU: ", end="", flush=True)
run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip install -q pyarrow python-chess")
os.makedirs(LOCAL, exist_ok=True)
sh("rsync -a " + " ".join(take) + f" {SRC}/val.npy {LOCAL}/")
os.makedirs(OUT, exist_ok=True)

code = 0
for name, seed, flags in RUNS:
    if os.path.exists(f"{OUT}/{name}/metrics.json"):
        print(f"== {name}: đã xong, bỏ qua", flush=True)
        continue
    os.makedirs(f"/content/ab/{name}", exist_ok=True)
    if os.path.exists(f"{OUT}/{name}/ckpt_latest.pt"):                       # lượt dở từ runtime trước
        shutil.copy(f"{OUT}/{name}/ckpt_latest.pt", f"/content/ab/{name}/")
    fl = " ".join(f"--flag {x}" for x in flags)
    extra = "--max-steps 50 --log-every 10" if TEST else ""
    # Lưu cục bộ (nhanh), chép lên Drive sau mỗi lượt; KET_QUA.md cục bộ được nối vào bản Drive.
    code = run(f"python train_ab.py --t80 {LOCAL} --limit {need} --preset {PRESET} --name {name} --seed {seed} {fl} "
               f"--ab-dir /content/ab --val-every {VAL_EVERY} {extra}")
    sh(f"mkdir -p {OUT}/{name} && rsync -a /content/ab/{name}/ {OUT}/{name}/")
    if code:
        print(f"LỖI: lượt {name} mã thoát {code}", flush=True)
        break
    if os.path.exists("/content/ab/KET_QUA.md"):
        lines = open("/content/ab/KET_QUA.md", encoding="utf-8").read().splitlines()
        kq = f"{OUT}/KET_QUA.md"
        with open(kq, "a", encoding="utf-8") as f:
            if not os.path.exists(kq) or os.path.getsize(kq) == 0:
                f.write("\n".join(lines[:2]) + "\n")
            f.write("\n".join(lines[2:]) + "\n")
        os.remove("/content/ab/KET_QUA.md")

done = [f"{OUT}/{n}/ckpt.pt" for n, _, _ in RUNS if os.path.exists(f"{OUT}/{n}/ckpt.pt")]
if done and not code and glob.glob(HOT):
    sh(f"python scripts/ab_eval.py {' '.join(done)} --hot \"{HOT}\" --no-rust")
elif not glob.glob(HOT):
    print(f"Không thấy tập nóng {HOT}: bỏ qua thước regret", flush=True)
print(f"Mã thoát: {code}", flush=True)
if AUTO_OFF and not TEST:
    from google.colab import runtime
    runtime.unassign()
