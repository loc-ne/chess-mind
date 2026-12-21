"""
Chess Mind V5 trên Modal: cào data -> kiểm định -> preflight -> chạy thử -> train chính. Mọi thứ nằm trên Modal Volume, không qua Google Drive.

Cài một lần ở máy local:   uv tool install modal   (hoặc pip install modal)   rồi   modal token new
Chạy từ thư mục chess_world_model_v5/ (lệnh nào lâu thì thêm --detach để tắt máy local vẫn chạy):

  1. modal run --detach modal_v5.py::scrape --millions 250     # CPU, cào test91 từ storage.lczero.org vào Volume "chess-v5-data" (~vài giờ, rẻ)
  2. modal run modal_v5.py::check --millions 250               # CPU, kiểm định data (đúng luật, không trùng, không lẫn val). Phải ra ĐẠT
  3. modal run modal_v5.py::preflight                          # H100 ~5 phút: VRAM, tốc độ, NaN, cân bằng gradient. Phải ra PASS
  4. modal run --detach modal_v5.py::pilot                     # H100 ~20-40 phút: pro_v2 trên 10M thế, ĐỦ lịch LR. Xem VAL có giảm đều không
  5. modal run --detach modal_v5.py::train --hours 6           # H100: số thế tự tính từ tốc độ THẬT của lượt chạy thử để xong trọn lịch LR trong 6 giờ

  modal run modal_v5.py::status                                # xem data đã có bao nhiêu, các lượt train đến đâu, VAL mới nhất
  modal volume get chess-v5-runs v5_main/ckpt_best_infer.pt .  # tải checkpoint về máy

Bước 1 và 4 chạy song song được: chạy thử chỉ cần 10M thế đầu + val.npy (được cào trước tiên).
Lượt nào bị ngắt (preempt, hết giờ, Ctrl-C khi không --detach): chạy lại ĐÚNG lệnh đó, nó tiếp từ checkpoint/shard đã có.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent              # chess_world_model_v5/
REPO = HERE.parent                                  # chess-mind/
SKIP = {".venv", "target", "__pycache__", ".pytest_cache", "runs", ".git", "positions"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "pkg-config")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .pip_install("torch==2.15.0", "numpy>=1.26", "chess>=1.10", "pyarrow>=15", "maturin>=1.5,<2.0", "pytest>=8")
    .add_local_dir(HERE, "/repo/chess_world_model_v5", copy=True, ignore=lambda p: any(x in SKIP for x in Path(p).parts))
    # Bộ cào của v4.1 (scripts/t80_build.py --ctx): cùng định dạng 474 byte, ĐÃ test trên data test91 thật (tests/test_t80_ctx.py)
    .add_local_dir(REPO / "chess_world_model_v4.1_final", "/repo/chess_world_model_v4.1_final", copy=True,
                   ignore=lambda p: any(x in SKIP or x == "rust" for x in Path(p).parts))
    .run_commands(
        "cd /repo/chess_world_model_v5/rust/chess_v5_rust && export PATH=/root/.cargo/bin:$PATH && "
        "maturin build --release -i python3 -o /wheels && pip install /wheels/chess_v5_rust-*.whl",
        "cd /repo/chess_world_model_v5 && python -c 'import chess_v5_rust, chess_v5; print(\"rust + chess_v5 OK\")'",
    )
)

app = modal.App("chess-mind-v5", image=image)
data_vol = modal.Volume.from_name("chess-v5-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("chess-v5-runs", create_if_missing=True)
V5, V41 = "/repo/chess_world_model_v5", "/repo/chess_world_model_v4.1_final"
GPU = "H100"


def _data_dir(source: str) -> str:
    return f"/data/{ {'test91': 't91', 'bt4': 'bt4'}[source] }c"


def _run(cmd: list[str], cwd: str, vols=(), commit_every: float = 600.0) -> int:
    """Chạy tiến trình con (log hiện thẳng trên Modal) và commit Volume định kỳ để checkpoint/shard không mất khi bị ngắt."""
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    last = time.time()
    while p.poll() is None:
        time.sleep(15)
        if vols and time.time() - last > commit_every:
            for v in vols:
                v.commit()
            last = time.time()
    for v in vols:
        v.commit()
    return p.returncode


def _rows(d: str) -> int:
    import glob
    import numpy as np
    return sum(len(np.load(f, mmap_mode="r")) for f in glob.glob(f"{d}/train_*.npy"))


# ---------------------------------------------------------------- 1. cào data (CPU)
@app.function(volumes={"/data": data_vol}, cpu=8.0, memory=16384, timeout=24 * 3600, retries=2)
def scrape(millions: int = 250, source: str = "test91", workers: int = 8):
    """Không tăng workers quá 8: storage.lczero.org là server cộng đồng. Chạy lại = tải tiếp phần còn thiếu."""
    out = _data_dir(source)
    os.makedirs(out, exist_ok=True)
    per_game, per_shard = (40, 400_000) if source == "bt4" else (20, 500_000)
    code = _run(["python", "scripts/t80_build.py", "--out", out, "--source", source, "--ctx", "--rows", str(millions * 10 ** 6),
                 "--per-shard", str(per_shard), "--per-game", str(per_game), "--workers", str(min(workers, 8))],
                cwd=V41, vols=(data_vol,), commit_every=300)
    print(f"Mã thoát {code} | {out}: {_rows(out) / 1e6:.1f}M thế", flush=True)
    if code:
        raise SystemExit("LỖI khi cào: chạy lại đúng lệnh để tải tiếp")


@app.function(volumes={"/data": data_vol}, cpu=4.0, memory=32768, timeout=3 * 3600)
def check(millions: int = 250, source: str = "test91"):
    out = _data_dir(source)
    code = _run(["python", "scripts/t80_check.py", out, "--need", str(int(millions * 0.9e6))], cwd=V41)
    print("ĐẠT" if code == 0 else "KHÔNG ĐẠT: đừng train", flush=True)


# ---------------------------------------------------------------- 2. preflight (GPU, vài phút)
@app.function(volumes={"/data": data_vol, "/runs": runs_vol}, gpu=GPU, cpu=8.0, memory=32768, timeout=3600)
def preflight(source: str = "test91", preset: str = "pro_v2", batch_size: int = 1024, steps: int = 40, compile: bool = False):
    d = _data_dir(source)
    if not os.path.exists(f"{d}/val.npy"):
        raise SystemExit(f"LỖI: chưa có {d}/val.npy. Chạy scrape trước (val được cào đầu tiên)")
    out = f"/runs/preflight_{preset}{'_compile' if compile else ''}.json"
    _run(["python", "scripts/h100_preflight.py", "--t80", d, "--preset", preset, "--batch-size", str(batch_size),
          "--precision", "bf16", "--steps", str(steps), "--out", out, *(["--compile"] if compile else [])], cwd=V5, vols=(runs_vol,))
    r = json.load(open(out))
    print(f"\n==> {r['status']} | lỗi: {r['errors'] or 'không'}", flush=True)


# ---------------------------------------------------------------- 3. train (GPU)
def _train(name: str, source: str, limit: int, preset: str, batch_size: int, val_every: int, save_every: int, extra: list[str]) -> int:
    d = _data_dir(source)
    have = _rows(d)
    if have < limit:
        raise SystemExit(f"LỖI: {d} mới có {have / 1e6:.1f}M thế, cần {limit / 1e6:.1f}M. Đợi scrape xong hoặc giảm số thế")
    return _run(["python", "train_v5.py", "--t80", d, "--limit", str(limit), "--preset", preset, "--name", name, "--ab-dir", "/runs",
                 "--batch-size", str(batch_size), "--precision", "bf16", "--val-every", str(val_every), "--save-every", str(save_every),
                 "--log-every", "100", "--compile", *extra], cwd=V5, vols=(runs_vol,))   # compile: ~2.5x nhanh hơn (đo trên H100)


def _speed(name: str) -> float:
    """Tốc độ thật (thế/s) của một lượt: trung vị của nửa sau log, lúc Bellman [C] và lật gương [B] đã bật đủ."""
    logs = [json.loads(x) for x in open(f"/runs/{name}/train_log.jsonl") if x.strip()]
    v = sorted(x["pos_per_sec"] for x in logs[len(logs) // 2:] if "pos_per_sec" in x)
    if not v:
        raise SystemExit(f"LỖI: /runs/{name}/train_log.jsonl chưa có số đo tốc độ")
    return v[len(v) // 2]


@app.function(volumes={"/data": data_vol, "/runs": runs_vol}, gpu=GPU, cpu=8.0, memory=32768, timeout=6 * 3600, retries=1)
def pilot(millions: int = 10, source: str = "test91", preset: str = "pro_v2", batch_size: int = 2048):
    """Chạy thử ĐỦ lịch LR (warmup -> ổn định -> hạ) trên ít data: bắt lỗi LR / loss phá model trước khi dồn tiền.
    Đạt khi: VAL ce_policy giảm đều, top1 tăng đều, không NaN, pol/wdl trong log giảm. Tốc độ đo ở đây dùng để tính lượt train chính."""
    name = f"pilot_{preset}_{millions}m"
    code = _train(name, source, millions * 10 ** 6, preset, batch_size, val_every=1000, save_every=1000, extra=[])
    runs_vol.reload()
    if os.path.exists(f"/runs/{name}/metrics.json"):
        m = json.load(open(f"/runs/{name}/metrics.json"))
        print("\nĐường học (VAL Leela):", flush=True)
        for c in m["curve"]:
            print(f"  {c['seen'] / 1e6:6.1f}M thế | ce_policy {c['ce_policy']:.4f} | top1 {c['top1']:.2%} | ce_wdl {c['ce_wdl']:.4f}", flush=True)
        print(f"Tốc độ thật: {_speed(name):,.0f} thế/s", flush=True)
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}")


@app.function(volumes={"/data": data_vol, "/runs": runs_vol}, gpu=GPU, cpu=8.0, memory=32768, timeout=24 * 3600, retries=2)
def train(hours: float = 5.0, source: str = "test91", preset: str = "pro_v2", batch_size: int = 2048, name: str = "v5_main",
          pilot_name: str = "", millions: float = 0.0, safety: float = 0.85):
    """Số thế = tốc độ thật của lượt chạy thử x hours x safety (phần dư cho val, lưu checkpoint, chênh tốc độ), để lượt train
    XONG TRỌN lịch LR trước khi hết giờ. Hết giờ giữa chừng = checkpoint chưa hạ LR, kém hẳn. millions > 0: tự đặt số thế."""
    plan_path = f"/runs/{name}/plan.json"
    if os.path.exists(plan_path):                                   # chạy lại sau khi bị ngắt: GIỮ NGUYÊN số thế (lịch LR phải khớp)
        plan = json.load(open(plan_path))
        print(f"Tiếp tục lượt {name} theo kế hoạch cũ: {plan}", flush=True)
    else:
        d = _data_dir(source)
        have = _rows(d)
        if millions > 0:
            limit, speed = int(millions * 10 ** 6), None
        else:
            pilot_name = pilot_name or f"pilot_{preset}_10m"
            speed = _speed(pilot_name)
            limit = int(speed * hours * 3600 * safety)
        limit = min(limit, have)
        plan = {"limit": limit, "hours": hours, "speed_pos_s": speed, "data_rows": have, "preset": preset, "batch_size": batch_size}
        os.makedirs(f"/runs/{name}", exist_ok=True)
        json.dump(plan, open(plan_path, "w"), indent=1)
        runs_vol.commit()
        print(f"Kế hoạch: {limit / 1e6:.1f}M thế (data có {have / 1e6:.1f}M"
              + (f", tốc độ chạy thử {speed:,.0f} thế/s, ước {limit / speed / 3600:.1f} giờ" if speed else "") + ")", flush=True)
    code = _train(name, source, plan["limit"], plan["preset"], plan["batch_size"], val_every=5000, save_every=2000, extra=[])
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}. Chạy lại đúng lệnh để tiếp từ checkpoint")


@app.function(volumes={"/data": data_vol, "/runs": runs_vol}, cpu=2.0, memory=8192, timeout=600)
def status():
    import glob
    for d in sorted(glob.glob("/data/*c")):
        print(f"data {d}: {_rows(d) / 1e6:.1f}M thế | val.npy: {'có' if os.path.exists(d + '/val.npy') else 'CHƯA'}")
    for p in sorted(glob.glob("/runs/preflight_*.json")):
        r = json.load(open(p))
        print(f"{os.path.basename(p)}: {r['status']} | {r.get('benchmark', r)}"[:400])
    for d in sorted(glob.glob("/runs/*/")):
        log = Path(d) / "train_log.jsonl"
        if not log.exists():
            continue
        lines = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        last = lines[-1] if lines else {}
        done = (Path(d) / "metrics.json").exists()
        print(f"{Path(d).name}: bước {last.get('step')} | {last.get('pos_per_sec')} thế/s | pol {last.get('pol', 0):.4f} | "
              f"{'XONG' if done else 'đang chạy / dở'}")
        if done:
            v = json.load(open(Path(d) / "metrics.json"))["val"]
            print(f"   VAL cuối: {v}")


@app.function(volumes={"/data": data_vol}, gpu=GPU, cpu=8.0, memory=32768, timeout=3600)
def profile(source: str = "test91", preset: str = "pro_v2", batch_size: int = 1024, flags: str = "", compile: bool = False):
    """Đo thời gian từng phần của một bước train. flags: các cờ cách nhau bởi dấu phẩy, vd "threat_mode=none,use_move_reasoning=0"."""
    fl = [x for f in flags.split(",") if f for x in ("--flag", f)]
    _run(["python", "scripts/profile_step.py", "--t80", _data_dir(source), "--preset", preset, "--batch-size", str(batch_size), *fl, *(["--compile"] if compile else [])], cwd=V5)


# ---------------------------------------------------------------- 5. lọc thế vi tế + fine-tune
@app.function(volumes={"/data": data_vol, "/runs": runs_vol}, gpu="L4", cpu=4.0, memory=16384, timeout=6 * 3600, retries=0)
def mine(millions: float = 40.0, max_keep_m: float = 3.0, source: str = "test91", ckpt: str = "/runs/v5_main/ckpt_best.pt",
         skip_m: float = 115.0):
    """Lọc thế yên lặng + 6..28 quân + nước #1 Leela rõ ràng mà v5 1-ply bỏ sót => /data/subtle/train_*.npy (L4, rẻ)."""
    out = "/data/subtle"
    import shutil
    shutil.rmtree(out, ignore_errors=True)            # xoá shard cũ (vd lần thử trên data đã học) để không lẫn vào
    code = _run(["python", "scripts/mine_subtle_v5.py", "--ckpt", ckpt, "--t80", _data_dir(source), "--out-dir", out,
                 "--limit", str(int(millions * 1e6)), "--max-keep", str(int(max_keep_m * 1e6)), "--batch-size", "1024",
                 "--precision", "bf16", "--skip-rows", str(int(skip_m * 1e6))], cwd=V5, vols=(data_vol,))
    data_vol.commit()
    if os.path.exists(f"{out}/mine_stats.json"):
        print(open(f"{out}/mine_stats.json").read(), flush=True)
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}")


@app.function(volumes={"/data": data_vol, "/runs": runs_vol}, gpu=GPU, cpu=8.0, memory=32768, timeout=6 * 3600, retries=1)
def finetune(millions: float = 8.0, name: str = "v5_subtle_ft1", frac: float = 0.25, lr_muon: float = 2e-3, lr_adam: float = 2e-4,
             source: str = "test91", init: str = "/runs/v5_main/ckpt_best.pt", skip_m: float = 115.0):
    """Fine-tune ngắn từ v5 cuối: frac thế vi tế (chỉ dạy policy) + phần còn lại Leela, LR 1/5. Chạy lại đúng lệnh = tiếp từ checkpoint."""
    if not glob_any("/data/subtle/train_*.npy"):
        raise SystemExit("LỖI: chưa có /data/subtle: chạy mine trước")
    st = json.load(open("/data/subtle/mine_stats.json"))
    if int(st["args"].get("skip_rows", 0)) < int(skip_m * 1e6):
        raise SystemExit(f"LỖI: /data/subtle lọc với skip_rows={st['args'].get('skip_rows', 0)}, chưa phải data mới. Chạy lại mine")
    have = _rows(_data_dir(source))
    if have - skip_m * 1e6 < millions * 1e6:
        raise SystemExit(f"LỖI: sau khi bỏ {skip_m}M chỉ còn {(have - skip_m * 1e6) / 1e6:.1f}M thế mới, cần {millions}M")
    code = _train(name, source, int(millions * 1e6), "pro_v2", 2048, val_every=1000, save_every=500,
                  extra=["--subtle", "/data/subtle", "--subtle-frac", str(frac), "--init-from", init,
                         "--lr-muon", str(lr_muon), "--lr-adam", str(lr_adam), "--skip-rows", str(int(skip_m * 1e6))])
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}. Chạy lại đúng lệnh để tiếp từ checkpoint")


def glob_any(pat: str) -> bool:
    import glob
    return bool(glob.glob(pat))


@app.function(volumes={"/runs": runs_vol}, gpu="L4", cpu=4.0, memory=16384, timeout=3 * 3600, retries=0)
def duel(a: str = "/runs/v5_subtle_ft1/ckpt_best_infer.pt", b: str = "/runs/v5_main/ckpt_best_infer.pt", nodes: int = 400, games: int = 100):
    """Đấu hai checkpoint v5 (mặc định: bản fine-tune A vs bản gốc B) trên L4."""
    out = "/runs/duel_" + os.path.basename(os.path.dirname(a)) + "_vs_" + os.path.basename(os.path.dirname(b)) + f"_n{nodes}.json"
    code = _run(["python", "scripts/duel_v5.py", "--a", a, "--b", b, "--nodes", str(nodes), "--games", str(games), "--out", out],
                cwd=V5, vols=(runs_vol,))
    runs_vol.commit()
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}")


# Bài thi chiến thuật (tactics_v5.py): rẻ hơn đấu Elo nhiều. timeout = trần chi phí (~0.9 USD/giờ => 20 phút ~0.3 USD).
@app.function(image=image.add_local_file(REPO / "vocab" / "actions_1858.json", "/repo/vocab/actions_1858.json")
              .add_local_file(REPO / "output" / "a_puzzle.parquet", "/repo/output/a_puzzle.parquet"),
              volumes={"/runs": runs_vol}, gpu="L4", cpu=2.0, memory=8192, timeout=1200, retries=0)
def tactics(tries: str = "light=1;memory=0.4;light=2;light=0.5", nodes: int = 600, count: int = 1000,
            ckpt: str = "/runs/v5_main/ckpt_best_infer.pt"):
    """tries: các bộ tham số cách nhau dấu ';', mỗi bộ dạng TÊN=SỐ[,TÊN=SỐ...]."""
    cmd = ["python", "tactics_v5.py", "--ckpt", ckpt, "--nodes", str(nodes), "--count", str(count), "--out", "/runs/tactics_v5.json"]
    for t in tries.split(";"):
        cmd += ["--try", t]
    code = _run(cmd, cwd=V5, vols=(runs_vol,), commit_every=60.0)
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}")


# Đấu hai bộ thông số search trên cùng model. minutes = thời gian đấu (chưa tính ~3 phút làm nóng); timeout = trần chi phí.
@app.function(volumes={"/runs": runs_vol}, gpu="L4", cpu=2.0, memory=8192, timeout=1260, retries=0)
def ab(a: str = "c_puct=0.5,light=2,memory=0.4", b: str = "c_puct=1.75,light=0,memory=0,reflex=0,forget=0", nodes: int = 400, games: int = 100,
       minutes: float = 15.0, ckpt: str = "/runs/v5_main/ckpt_best_infer.pt"):
    cmd = ["python", "tune_v5.py", "--ckpt", ckpt, "--nodes", str(nodes), "--games", str(games), "--minutes", str(minutes),
           "--out", "/runs/ab_v5.json"]
    for flag, prm in (("--ab", a), ("--base", b)):
        for x in prm.split(","):
            cmd += [flag, x]
    code = _run(cmd, cwd=V5, vols=(runs_vol,), commit_every=60.0)
    if code:
        raise SystemExit(f"LỖI: mã thoát {code}")
