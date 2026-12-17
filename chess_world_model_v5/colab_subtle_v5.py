# Colab cell: Lọc thế cờ "vi tế" (rẻ, không cần Stockfish) và Fine-tune an toàn cho Chess Mind V5.
#
# Cách dùng trên Colab (nối Drive + clone repo vào /content/chess-mind trước):
#   Bước 1 (Lọc data, chạy trên L4/T4/A100):
#     STEP = "mine"
#     %run -i /content/chess-mind/chess_world_model_v5/colab_subtle_v5.py
#
#   Bước 2 (Fine-tune ngắn ~20M thế, nên chạy trên Colab A100):
#     STEP = "finetune"
#     %run -i /content/chess-mind/chess_world_model_v5/colab_subtle_v5.py
#
#   Bước 3 (Chỉ đo lại trước/sau):
#     STEP = "eval"
#     %run -i /content/chess-mind/chess_world_model_v5/colab_subtle_v5.py

import glob
import json
import os
import shutil
import subprocess
import sys

STEP = globals().get("STEP", "mine")                  # "mine" | "finetune" | "eval"
REPO = "/content/chess-mind"
V5 = f"{REPO}/chess_world_model_v5"
DRIVE = "/content/drive/MyDrive/ckpt_v4_1_pro"
T91C = globals().get("T91C", f"{DRIVE}/t91c/data")
# PHẢI là ckpt_best.pt (đủ head phụ). ckpt_best_infer.pt đã cắt aux_heads => fine-tune khởi tạo ngẫu nhiên các head đó,
# loss phụ vọt lên và kéo lệch thân model. Lấy từ Modal: modal volume get chess-v5-runs v5_main/ckpt_best.pt <Drive>/v5/
BASE_CKPT = globals().get("BASE_CKPT", f"{DRIVE}/v5/ckpt_best.pt")
SUBTLE_DIR = globals().get("SUBTLE_DIR", f"{DRIVE}/v5/subtle_data")
RUN_DIR = globals().get("RUN_DIR", f"{DRIVE}/v5/runs")
RUN_NAME = globals().get("RUN_NAME", "v5_subtle_ft1")

# Tham số Bước 1 (mine)
MINE_LIMIT = globals().get("MINE_LIMIT", 115_000_000) # số thế t91c tối đa sẽ quét
MAX_KEEP = globals().get("MAX_KEEP", 5_000_000)       # dừng sớm khi lọc đủ số thế này
MINE_BS = globals().get("MINE_BS", 1024)
MIN_PIECES = globals().get("MIN_PIECES", 6)
MAX_PIECES = globals().get("MAX_PIECES", 28)
MIN_P1 = globals().get("MIN_P1", 0.45)
MIN_MARGIN = globals().get("MIN_MARGIN", 0.15)
MAX_V5_PROB = globals().get("MAX_V5_PROB", 0.25)

# Tham số Bước 2 (finetune)
SUBTLE_FRAC = globals().get("SUBTLE_FRAC", 0.25)      # 25% thế vi tế (chỉ dạy policy) + 75% Leela thường
FT_LIMIT = globals().get("FT_LIMIT", 20_000_000)      # ~20M thế (~19,500 bước ở bs=1024)
FT_BS = globals().get("FT_BS", 1024)
LR_MUON = globals().get("LR_MUON", 2e-3)              # 1/5 LR gốc để tinh chỉnh êm, không quên chiến thuật
LR_ADAM = globals().get("LR_ADAM", 2e-4)
PRECISION = globals().get("PRECISION", "auto")        # A100/L4 -> bf16, T4 -> fp16
COMPILE = globals().get("COMPILE", True)
VAL_EVERY = globals().get("VAL_EVERY", 2000)
SAVE_EVERY = globals().get("SAVE_EVERY", 1000)

VAL_NPY = globals().get("VAL_NPY", f"{T91C}/val.npy")
HOT_GLOB = globals().get("HOT_GLOB", f"{DRIVE}/g2/round1/parquet_val/val_*.parquet")
GOLD_GLOB = globals().get("GOLD_GLOB", "/content/drive/MyDrive/chess_wm_shards_gold_v4/val_*.parquet")
TMP = "/tmp/subtle_v5"


def sh(cmd, must=True):
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit(f"LỖI (exit {rc}): {cmd}")
    return rc


assert STEP in ("mine", "finetune", "eval"), 'STEP phải là "mine", "finetune" hoặc "eval"'
assert os.path.isdir(V5), f"Không thấy {V5}: hãy clone repo chess-mind vào {REPO} trước"
assert os.path.exists(BASE_CKPT), f"Không thấy checkpoint gốc: {BASE_CKPT}"

os.makedirs(TMP, exist_ok=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("pip install -q 'maturin>=1.5,<2.0' chess pyarrow")
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
sh(
    f"rm -rf {TMP}/w5 && cd {V5}/rust/chess_v5_rust && "
    f"maturin build --release -q -i python3 --target-dir {TMP}/t5 -o {TMP}/w5 && "
    f"pip install -q --force-reinstall --no-deps {TMP}/w5/chess_v5_rust-*.whl"
)


def _run_eval_pair(base_ck: str, new_ck: str):
    out_base_h = f"{TMP}/eval_base_hot.json"
    out_new_h = f"{TMP}/eval_new_hot.json"
    out_base_g = f"{TMP}/eval_base_gold.json"
    out_new_g = f"{TMP}/eval_new_gold.json"

    for tag, ck, oh, og in (
        ("BASE", base_ck, out_base_h, out_base_g),
        ("FT  ", new_ck, out_new_h, out_new_g),
    ):
        print(f"\n=== EVAL {tag}: {ck} ===", flush=True)
        sh(f'cd {V5} && {sys.executable} scripts/eval_v5.py "{ck}" --val "{VAL_NPY}" --hot "{HOT_GLOB}" --out "{oh}"')
        if glob.glob(GOLD_GLOB):
            sh(f'cd {V5} && {sys.executable} scripts/eval_v5.py "{ck}" --hot "{GOLD_GLOB}" --out "{og}"')

    with open(out_base_h) as f:
        bh = json.load(f)
    with open(out_new_h) as f:
        nh = json.load(f)
    print("\n=== SO SÁNH BASE vs FINE-TUNE (Leela Val + Hot) ===", flush=True)
    for k in ("ce_policy", "ce_wdl", "top1", "regret", "tail05", "tail10", "out_top3", "hot_top1", "val_mae"):
        if k in bh and k in nh:
            diff = nh[k] - bh[k]
            print(f"  {k:10s}: BASE={bh[k]:.4f}  ->  FT={nh[k]:.4f}  (delta={diff:+.4f})", flush=True)

    if os.path.exists(out_base_g) and os.path.exists(out_new_g):
        with open(out_base_g) as f:
            bg = json.load(f)
        with open(out_new_g) as f:
            ng = json.load(f)
        print("\n=== SO SÁNH BASE vs FINE-TUNE (Golden cũ) ===", flush=True)
        for k in ("regret", "tail05", "tail10", "out_top3", "hot_top1", "val_mae"):
            if k in bg and k in ng:
                diff = ng[k] - bg[k]
                print(f"  {k:10s}: BASE={bg[k]:.4f}  ->  FT={ng[k]:.4f}  (delta={diff:+.4f})", flush=True)


if STEP == "mine":
    os.makedirs(SUBTLE_DIR, exist_ok=True)
    cmd = (
        f'cd {V5} && {sys.executable} -u scripts/mine_subtle_v5.py '
        f'--ckpt "{BASE_CKPT}" --t80 "{T91C}" --out-dir "{SUBTLE_DIR}" '
        f'--limit {MINE_LIMIT} --max-keep {MAX_KEEP} --batch-size {MINE_BS} '
        f'--min-pieces {MIN_PIECES} --max-pieces {MAX_PIECES} '
        f'--min-p1 {MIN_P1} --min-margin {MIN_MARGIN} --max-v5-prob {MAX_V5_PROB} '
        f'--precision {PRECISION}'
    )
    sh(cmd)
    stats_file = os.path.join(SUBTLE_DIR, "mine_stats.json")
    if os.path.exists(stats_file):
        with open(stats_file, encoding="utf-8") as f:
            print("\n=== KẾT QUẢ LỌC ===", flush=True)
            print(json.dumps(json.load(f), indent=2, ensure_ascii=False), flush=True)

elif STEP == "finetune":
    subtle_shards = sorted(glob.glob(f"{SUBTLE_DIR}/train_*.npy"))
    assert subtle_shards, f"Chưa có shard nào trong {SUBTLE_DIR}. Hãy chạy STEP='mine' trước."
    os.makedirs(RUN_DIR, exist_ok=True)
    comp_flag = " --compile" if COMPILE else ""
    cmd = (
        f'cd {V5} && {sys.executable} -u train_v5.py '
        f'--t80 "{T91C}" --val-npy "{VAL_NPY}" '
        f'--subtle "{SUBTLE_DIR}" --subtle-frac {SUBTLE_FRAC} '
        f'--init-from "{BASE_CKPT}" '
        f'--preset pro_v2 --name "{RUN_NAME}" --ab-dir "{RUN_DIR}" '
        f'--limit {FT_LIMIT} --batch-size {FT_BS} '
        f'--lr-muon {LR_MUON} --lr-adam {LR_ADAM} '
        f'--precision {PRECISION} --val-every {VAL_EVERY} '
        f'--save-every {SAVE_EVERY} --log-every 100{comp_flag}'
    )
    sh(cmd)
    ft_ck = os.path.join(RUN_DIR, RUN_NAME, "ckpt_best_infer.pt")
    if os.path.exists(ft_ck):
        _run_eval_pair(BASE_CKPT, ft_ck)

elif STEP == "eval":
    ft_ck = globals().get("FT_CKPT", os.path.join(RUN_DIR, RUN_NAME, "ckpt_best_infer.pt"))
    assert os.path.exists(ft_ck), f"Không thấy checkpoint fine-tune: {ft_ck}"
    _run_eval_pair(BASE_CKPT, ft_ck)
