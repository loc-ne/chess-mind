# Colab cell: cào thêm dữ liệu vàng (golden-4) từ lichess_db_eval, KHÔNG trùng golden cũ / dữ liệu nóng. Chỉ cần máy CPU.
#   %run -i /content/chess-mind/chess_wm_builder/colab_scrape_v5.py
# Đổi trước khi chạy nếu cần (nhờ -i):  TARGET = 30_000_000
# Vì sao 50M chứ không 100M: đo trên 2,78 triệu thế thật (14/12/2026), sau khi trừ golden cũ cả nguồn 416M thế chỉ còn
#   ~22M theo đúng hạn mức golden-3, ~57M với wide=1 (đang dùng), ~78M nếu bỏ hết hạn mức. Trên mức đó phải nhận thế gần trùng nhau.
import glob, json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request

G = globals().get
TARGET = G("TARGET", 50_000_000)
MIN_OK = G("MIN_OK", 0.8)          # nguồn hết trước khi đủ: vẫn nhận nếu đạt ngần này phần TARGET
URL = G("URL", "https://database.lichess.org/lichess_db_eval.jsonl.zst")
REPO = G("REPO", "/content/chess-mind")
DRIVE = G("DRIVE", "/content/drive/MyDrive")
WORK = G("WORK", "/content")
EXTRA = G("EXTRA", [])              # tham số thêm cho builder (để thử)
GOLD_DRIVE = f"{DRIVE}/chess_wm_shards_gold_v4"
HOT = sorted(glob.glob(f"{DRIVE}/ckpt_v4_1_pro/g2/round*/parquet_*"))
OUT, OUT_DRIVE, OLD = f"{WORK}/shards_gold_v5", f"{DRIVE}/chess_wm_shards_gold_v5", f"{WORK}/old_gold"
CHUNK = 64 << 20
BUILDER = f"{REPO}/chess_wm_builder"


def run(c, **k):
    """Chạy lệnh và in output ra cell (Colab giấu output của tiến trình con nếu không đọc lại). Trả mã thoát."""
    p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}, **k)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def sh(c, **k):
    print(f"[{time.strftime('%H:%M:%S')}] $ {c}", flush=True)
    rc = run(c, shell=True, **k)
    if rc:
        raise SystemExit(f"LỖI (exit {rc}): {c}")


# 0. Dừng lần chạy trước; kiểm tra đủ dữ liệu cũ (thiếu val cũ => không chặn được rò rỉ)
if "stop" in globals():
    stop.set()  # noqa: F821
subprocess.run(["pkill", "-x", "chess_wm_builde"])  # Linux cắt tên tiến trình còn 15 ký tự
if DRIVE.startswith("/content/drive") and not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
    HOT = sorted(glob.glob(f"{DRIVE}/ckpt_v4_1_pro/g2/round*/parquet_*"))
for k in ("train", "val"):
    if not glob.glob(f"{GOLD_DRIVE}/{k}_*.parquet"):
        raise SystemExit(f"LỖI: không thấy {k}_*.parquet trong {GOLD_DRIVE}")
if not HOT:
    raise SystemExit(f"LỖI: không thấy dữ liệu nóng {DRIVE}/ckpt_v4_1_pro/g2/round*/parquet_* (tập VAL nong nằm ở đó)")
if os.path.exists(f"{OUT_DRIVE}/manifest.json"):
    raise SystemExit(f"Đã có dữ liệu hoàn chỉnh ở {OUT_DRIVE}. Muốn cào lại thì đổi tên thư mục đó trước.")
if "max_gap" not in open(f"{BUILDER}/src/main.rs", encoding="utf8").read():
    raise SystemExit("LỖI: repo trên Colab là bản cũ. Push code mới từ máy rồi git pull.")

# 1. Công cụ
if shutil.which("zstd") is None:  # chỉ để giải nén ở tiến trình riêng cho nhanh; không cài được thì builder tự giải nén
    run("apt-get install -qq -y zstd || (apt-get update -qq; apt-get install -qq -y zstd)", shell=True)
ZSTD = G("ZSTD", shutil.which("zstd"))
print(">>> Giải nén bằng", ZSTD or "builder", flush=True)
sh(f"{sys.executable} -m pip install -q chess pyarrow pandas") if not G("SKIP_PIP") else None
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
if shutil.which("cargo") is None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
sh("cargo build --release", cwd=BUILDER)

# 2. Dữ liệu cũ về ổ local (builder và QA đều đọc)
olds = []
for i, d in enumerate([GOLD_DRIVE, *HOT]):
    dst = f"{OLD}/{i}"
    os.makedirs(dst, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] Chép dữ liệu cũ về máy: {d}", flush=True)
    for f in glob.glob(f"{d}/*.parquet"):
        t = f"{dst}/{os.path.basename(f)}"
        if not os.path.exists(t) or os.path.getsize(t) != os.path.getsize(f):
            shutil.copyfile(f, t)
    if glob.glob(f"{dst}/*.parquet"):
        olds.append(dst)
print(f">>> Loại trừ {len(olds)} bộ dữ liệu cũ: {[GOLD_DRIVE, *HOT]}", flush=True)

# 3. Tải theo khúc (rớt mạng tự tải lại khúc đó) -> zstd -> builder
def scrape():
    global stop
    cmd = [f"{BUILDER}/target/release/chess_wm_builder", "-raw" if ZSTD else "-", OUT, f"target={TARGET}", "wide=1", "max_gap=50",
           "val_permille=2", f"exclude={','.join(olds)}", *EXTRA]
    zstd = subprocess.Popen([ZSTD, "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) if ZSTD else None
    builder = subprocess.Popen(cmd, stdin=zstd.stdout if zstd else subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    if zstd:
        zstd.stdout.close()
    sink = zstd.stdin if zstd else builder.stdin.buffer
    stop = threading.Event()
    state = {"sent": 0, "total": None, "etag": None, "err": None}


    def feed():
        mark, fails = 0, 0
        try:
            while not stop.is_set() and (state["total"] is None or state["sent"] < state["total"]):
                s = state["sent"]
                try:
                    with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={s}-{s + CHUNK - 1}"}), timeout=60) as r:
                        m = re.match(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                        if r.status != 206 or not m or int(m[1]) != s:
                            raise OSError(f"máy chủ không trả đúng khúc (HTTP {r.status})")
                        tag = r.headers.get("ETag") or r.headers.get("Last-Modified")
                        if state["etag"] not in (None, tag):
                            state["err"] = "file nguồn vừa được Lichess cập nhật giữa chừng, chạy lại cell"
                            return
                        data = r.read()
                        if len(data) != int(m[2]) - s + 1:
                            raise OSError("khúc tải bị thiếu")
                        state.update(total=int(m[3]), etag=tag)
                except Exception as e:
                    fails += 1
                    if fails > 60:
                        state["err"] = f"tải hỏng 60 lần liền: {e}"
                        return
                    print(f"[tải] {type(e).__name__}: {e} — thử lại", flush=True)
                    time.sleep(min(60, 5 * fails))
                    continue
                fails = 0
                sink.write(data)
                state["sent"] += len(data)
                if state["sent"] - mark >= 2 << 30:
                    mark = state["sent"]
                    print(f"[tải] {mark / 2**30:.1f}/{state['total'] / 2**30:.1f} GiB", flush=True)
        except BrokenPipeError:
            pass  # builder đã đủ TARGET
        except Exception as e:
            state["err"] = repr(e)
        finally:
            try:
                sink.close()
            except Exception:
                pass


    t0 = time.time()
    th = threading.Thread(target=feed, daemon=True)
    th.start()
    for line in builder.stdout:
        print(line, end="", flush=True)
    rc = builder.wait()
    stop.set()
    if zstd:
        zstd.terminate() if rc == 0 else zstd.wait()
    th.join(timeout=90)
    print(f"\nBuilder exit={rc} | đã tải {state['sent'] / 2**30:.2f} GiB | {(time.time() - t0) / 60:.0f} phút", flush=True)
    if rc not in (0, 2) or state["err"] or (rc == 2 and state["sent"] != state["total"]):
        raise SystemExit(f"LỖI khi cào: {state['err'] or 'builder hoặc ống tải dừng sớm'} — chạy lại cell")
    return rc


DONE, SIG = f"{WORK}/scrape_v5_done.json", {"target": TARGET, "url": URL, "old": olds, "extra": EXTRA}
done = json.load(open(DONE)) if os.path.exists(DONE) else {}
if done.get("sig") == SIG and os.path.exists(f"{OUT}/manifest.json"):
    rc = done["rc"]
    print(">>> Đã cào xong ở lần chạy trước, chỉ làm lại QA và chép Drive", flush=True)
else:
    if os.path.exists(DONE):
        os.remove(DONE)
    rc = scrape()
    json.dump({"sig": SIG, "rc": rc}, open(DONE, "w"))
man = json.load(open(f"{OUT}/manifest.json"))
n = man["counts"]["total"]
if n < MIN_OK * TARGET:
    raise SystemExit(f"Nguồn đã hết mà mới có {n:,} / {TARGET:,} mẫu. Hạ TARGET rồi chạy lại.")

# 4. QA: hỏng bài nào thì KHÔNG chép lên Drive
qa = [[sys.executable, f"{BUILDER}/check_quality_v4.py", OUT, "--replay", "20000", "--min-trap", "0.24"] + (["--allow-partial"] if rc == 2 else []),
      [sys.executable, f"{BUILDER}/check_extra_v5.py", OUT, "--sample", str(G("QA_SAMPLE", 20000))] + [x for d in olds for x in ("--old", d)]]
for c in qa:
    if run(c):
        raise SystemExit(f"QA KHÔNG ĐẠT ({os.path.basename(c[1])}) — chưa chép gì lên Drive. Gửi log này để xem lỗi.")

# 5. Lên Drive; manifest chép sau cùng = bộ dữ liệu đã đủ file
os.makedirs(OUT_DRIVE, exist_ok=True)
for f in sorted(glob.glob(f"{OUT}/*.parquet")) + [f"{OUT}/manifest.json"]:
    t = f"{OUT_DRIVE}/{os.path.basename(f)}"
    shutil.copyfile(f, t)
    if os.path.getsize(t) != os.path.getsize(f):
        raise SystemExit(f"LỖI: chép thiếu {t} (Drive đầy?)")
print(f"\n>>> XONG: {man['counts']} -> {OUT_DRIVE} | QA PASS")
