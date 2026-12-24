# Colab cell: đấu model mới với v5_main (mặc định); thêm "search" để kiểm lại combo mà bot đang dùng.
#   %run -i /content/chess-mind/chess_world_model_v5/colab_duel_v5.py
#   Trận 1 "model" : model mới vs v5_main, hai bên cùng combo search, 400 nodes
#   Trận 2 "search": combo vs search gốc (c_puct 1.75, light 2; bot đã chạy combo từ trước, trận này chỉ để kiểm lại), cùng model mới, 3200 nodes (gần lúc bot đánh thật)
# Đổi được trước khi %run:  TRAN = ["model"];  MINUTES = 60 (mỗi trận);  MOI, CU = đường dẫn hai model
# Cần trước: GPU, nối Drive, clone repo vào /content/chess-mind, dừng bot (cùng GPU). Kết quả: /content/duel_<trận>.json
import os, shutil, subprocess, sys

D = "/content/drive/MyDrive/ckpt_v4_1_pro/v5"
MOI = globals().get("MOI", f"{D}/runs/v5_b2_565/ckpt_infer.pt")
CU = globals().get("CU") or next((p for p in (f"{D}/ckpt_best_infer.pt", "/content/drive/MyDrive/chessmind_v5/ckpt_best_infer.pt") if os.path.exists(p)), "")
TRAN, MINUTES = globals().get("TRAN", ["model"]), globals().get("MINUTES", 60)
CODE = "/content/chess-mind/chess_world_model_v5"
COMBO_AB = ["c_puct=0.5", "light=3.5", "forget=8", "reflex=5", "anchor=3", "root_c=0.6"]
BOT_CU = ["c_puct=1.75", "light=2", "forget=8", "reflex=5", "anchor=1", "root_c=1"]
CFG = {"model": (["--ckpt-b", CU], COMBO_AB, 400, 96), "search": ([], BOT_CU, 3200, 60)}

for p in (MOI, CU):
    assert os.path.exists(p), f"Không thấy model {p!r}: đặt MOI / CU rồi chạy lại"
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow requests")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(f"rm -rf /tmp/w5 && cd {CODE}/rust/chess_v5_rust && maturin build --release -q -i {sys.executable} --target-dir /tmp/t5 -o /tmp/w5 && "
   f"{sys.executable} -m pip install -q --force-reinstall --no-deps /tmp/w5/chess_v5_rust-*.whl")
for k in TRAN:
    extra, base, nodes, games = CFG[k]
    print(f"\n=== TRẬN {k}: {nodes} nodes, tối đa {MINUTES} phút", flush=True)
    p = subprocess.Popen([sys.executable, "-u", "tune_v5.py", "--ckpt", MOI, *extra, "--nodes", str(nodes), "--games", str(games), "--minutes", str(MINUTES),
                          "--out", f"/content/duel_{k}.json", *(x for v in COMBO_AB for x in ("--ab", v)), *(x for v in base for x in ("--base", v))],
                         cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, f"Trận {k} lỗi"
    if os.path.exists(f"/content/duel_{k}.json"):
        shutil.copy(f"/content/duel_{k}.json", D)
