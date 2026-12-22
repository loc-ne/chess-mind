# Kaggle cell (T4 x2, Internet bật, Input có ckpt_best_infer.pt): đấu ý tưởng search mới với combo mới, mỗi GPU một ý, chạy tới hết giờ.
# Bấm "Save Version" -> "Save & Run All" để chạy nền. Cell:
#   (repo private: tạo Secret GH_TOKEN trong Add-ons -> Secrets, đừng dán token vào cell)
#   import os; from kaggle_secrets import UserSecretsClient; os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GH_TOKEN")
#   !rm -rf /kaggle/working/chess-mind && git clone -q --depth 1 https://$GH_TOKEN@github.com/loc-ne/chess-mind /kaggle/working/chess-mind && git -C /kaggle/working/chess-mind remote remove origin
#   %run -i /kaggle/working/chess-mind/chess_world_model_v5/kaggle_solo_v5.py
# Đổi được trước khi %run:  HOURS, NODES, GAMES = 6, 400, 96;  IDEAS = [["fog=0.5"], ["duel=0.03"]]
# Kết quả ghi dần: /kaggle/working/solo_<k>.json và .log (bị ngắt vẫn còn các trận đã xong).
import glob, os, shutil, subprocess, sys, time

HOURS, NODES, GAMES = globals().get("HOURS", 6), globals().get("NODES", 400), globals().get("GAMES", 96)
IDEAS = globals().get("IDEAS", [["fog=0.5"], ["duel=0.03"]])
COMBO = ["c_puct=0.5", "light=3.5", "forget=8", "reflex=5", "anchor=3", "root_c=0.6", "memory=0"]
OUT = "/kaggle/working"
V5 = f"{OUT}/chess-mind/chess_world_model_v5"

ck = globals().get("CKPT") or next(iter(sorted(glob.glob("/kaggle/input/**/ckpt_best_infer.pt", recursive=True))), "")
assert ck, "Không thấy ckpt_best_infer.pt trong Input"
import torch  # noqa: E402
n_gpu = torch.cuda.device_count()
assert n_gpu, "Chưa bật GPU"
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow requests")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf /tmp/w5 && cd {V5}/rust/chess_v5_rust && maturin build --release -q -i {sys.executable} --target-dir /tmp/t5 -o /tmp/w5 && "
   "pip install -q --force-reinstall --no-deps /tmp/w5/chess_v5_rust-*.whl")

if len(IDEAS) > n_gpu:
    print(f"Chỉ có {n_gpu} GPU: bỏ {IDEAS[n_gpu:]}", flush=True)
procs = []
for k, idea in enumerate(IDEAS[:n_gpu]):
    cmd = [sys.executable, "-u", "tune_v5.py", "--ckpt", ck, "--nodes", str(NODES), "--games", str(GAMES), "--minutes", str(HOURS * 60),
           "--out", f"{OUT}/solo_{k}.json", *(x for v in COMBO + idea for x in ("--ab", v)), *(x for v in COMBO for x in ("--base", v))]
    log = open(f"{OUT}/solo_{k}.log", "w", encoding="utf-8")
    procs.append((idea, subprocess.Popen(cmd, cwd=V5, stdout=log, stderr=subprocess.STDOUT,
                                         env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k), "PYTHONIOENCODING": "utf-8"})))
    print(f"GPU {k}: combo mới + {idea} vs combo mới, {NODES} nodes, {HOURS} giờ", flush=True)


def last(k):
    rows = [x for x in open(f"{OUT}/solo_{k}.log", encoding="utf-8", errors="replace").read().splitlines() if "Elo =>" in x]
    return rows[-1] if rows else "chưa xong trận nào"


tick = 0
while any(p.poll() is None for _, p in procs):
    time.sleep(60)
    tick += 1
    if tick % 10:
        continue
    for k, (idea, _) in enumerate(procs):
        print(time.strftime("%H:%M"), idea, "|", last(k), flush=True)
print("\nKẾT QUẢ")
for k, (idea, p) in enumerate(procs):
    print(idea, f"(exit {p.returncode}):", last(k))
    if p.returncode:
        print(open(f"{OUT}/solo_{k}.log", encoding="utf-8", errors="replace").read()[-3000:])
