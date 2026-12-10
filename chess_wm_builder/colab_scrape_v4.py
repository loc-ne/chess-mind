# Colab cell: cào Golden Dataset v4 (20M mẫu) từ lichess_db_eval.jsonl.zst
# Tải theo khúc Range 64MB có thử lại -> zstd -dc -> chess_wm_builder (tự dừng khi đủ TARGET).
# Lưu kèm file .zst: chạy lại cell (kể cả sau khi rớt mạng) sẽ phát lại phần đã tải rồi tải tiếp, không tải lại từ đầu.
import json, os, re, shutil, subprocess, threading, time, urllib.error, urllib.request

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
REPO = "/content/chess-mind"
RAW = "/content/lichess_db_eval.jsonl.zst"
SHARD_DIR = "/content/shards_gold_v4"
DRIVE_DIR = "/content/drive/MyDrive/chess_wm_shards_gold_v4"
TARGET = 20_000_000
CHUNK = 64 << 20
KEEP_RAW = True  # False nếu ổ đĩa chật (khi đó rớt mạng phải tải lại từ đầu)

# 0. Dừng hẳn lần chạy trước (ngắt cell KHÔNG dừng builder/zstd/luồng tải cũ)
if "stop" in globals():
    stop.set()
subprocess.run("pkill -f chess_wm_builder; pkill -f 'zstd -dc'", shell=True)
time.sleep(3)

subprocess.run("apt-get update -qq && apt-get install -qq -y zstd", shell=True, check=True)
subprocess.run("pip install -q chess pyarrow duckdb", shell=True, check=True)

# 1. Lấy code mới nhất + build builder
subprocess.run(f"git -C {REPO} pull --ff-only", shell=True, check=True)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
if shutil.which("cargo") is None:
    subprocess.run("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", shell=True, check=True)
subprocess.run("cargo build --release", shell=True, check=True, cwd=f"{REPO}/chess_wm_builder")
BIN = f"{REPO}/chess_wm_builder/target/release/chess_wm_builder"

# 2. Ống: downloader -> zstd -> builder
zstd = subprocess.Popen(["zstd", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
builder = subprocess.Popen([BIN, "-raw", SHARD_DIR, f"target={TARGET}"], stdin=zstd.stdout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
zstd.stdout.close()
stop = threading.Event()
state = {"sent": 0, "total": None, "err": None}

def feed():
    try:
        raw = open(RAW, "ab+") if KEEP_RAW else None
        if raw is not None:  # phát lại phần đã tải ở lần chạy trước
            raw.seek(0)
            while not stop.is_set():
                b = raw.read(8 << 20)
                if not b:
                    break
                zstd.stdin.write(b)
                state["sent"] += len(b)
            raw.seek(0, 2)
            if state["sent"]:
                print(f"[tải] Đã phát lại {state['sent'] / 2**30:.2f} GiB có sẵn, tải tiếp...")
        last_report = state["sent"]
        while not stop.is_set():
            s = state["sent"]
            if state["total"] is not None and s >= state["total"]:
                break
            req = urllib.request.Request(URL, headers={"Range": f"bytes={s}-{s + CHUNK - 1}"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    m = re.search(r"/(\d+)$", r.headers.get("Content-Range", ""))
                    if m:
                        state["total"] = int(m.group(1))
                    data = r.read()
            except urllib.error.HTTPError as e:
                if e.code == 416:
                    break  # hết file
                print(f"[tải] HTTP {e.code}, thử lại sau 5s"); time.sleep(5); continue
            except Exception as e:
                print(f"[tải] {type(e).__name__}, thử lại sau 5s"); time.sleep(5); continue
            if not data:
                break
            zstd.stdin.write(data)  # ghi vào ống TRƯỚC: nếu ống đã đóng thì không ghi thêm vào file .zst
            if raw is not None:
                raw.write(data); raw.flush()
            state["sent"] += len(data)
            if state["sent"] - last_report >= 1 << 30:
                last_report = state["sent"]
                tot = f"/{state['total'] / 2**30:.1f}" if state["total"] else ""
                print(f"[tải] {state['sent'] / 2**30:.1f}{tot} GiB")
    except BrokenPipeError:
        pass  # builder đã đủ TARGET và thoát
    except Exception as e:
        state["err"] = e
    finally:
        try:
            zstd.stdin.close()
        except Exception:
            pass

t = threading.Thread(target=feed, daemon=True)
t0 = time.time()
t.start()
for line in builder.stdout:
    print(line, end="")
rc = builder.wait()
stop.set()
zstd.kill()
t.join(timeout=30)
print(f"\nBuilder exit={rc} | đã tải {state['sent'] / 2**30:.2f} GiB | {(time.time() - t0) / 60:.1f} phút")
if state["err"]:
    print("Lỗi downloader:", repr(state["err"]))

# 3. Kiểm tra manifest + QA gate
man = json.load(open(f"{SHARD_DIR}/manifest.json"))
if not man["complete"]:
    raise SystemExit(f"CHƯA ĐỦ: {man['counts']} — chạy lại cell để tải tiếp.")
qa = subprocess.run(f"python {REPO}/chess_wm_builder/check_quality_v4.py {SHARD_DIR} --replay 20000", shell=True)
div = subprocess.run(f"python {REPO}/chess_wm_builder/check_diversity_v4.py {SHARD_DIR} --neighbor-sample 100000", shell=True)

# 4. Chép lên Drive
if os.path.exists("/content/drive/MyDrive"):
    os.makedirs(DRIVE_DIR, exist_ok=True)
    subprocess.run(f"cp -v {SHARD_DIR}/*.parquet {SHARD_DIR}/manifest.json {DRIVE_DIR}/", shell=True, check=True)
    print(f"\n>>> XONG: {man['counts']} -> {DRIVE_DIR} | QA {'PASS' if qa.returncode == 0 else 'FAIL (xem log trên)'} | Đa dạng {'ĐẠT' if div.returncode == 0 else 'CHƯA ĐẠT'}")
else:
    print(f"\n>>> XONG: {man['counts']} tại {SHARD_DIR} (chưa mount Drive) | QA {'PASS' if qa.returncode == 0 else 'FAIL'} | Đa dạng {'ĐẠT' if div.returncode == 0 else 'CHƯA ĐẠT'}")
