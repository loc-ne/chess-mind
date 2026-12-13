# Colab A100: G4 chặng 4.1 (cùng nội dung kaggle_g4_1.py). Chạy nền, kết quả trên Drive, xong hoặc lỗi thì TỰ TẮT máy.
#   %run -i /content/chess-mind/chess_world_model_v4.1_final/colab_g4_1.py
# Bấm dừng cell chỉ dừng xem log; chạy lại cell thì xem tiếp. Máy bị ngắt: chạy lại cell, phần xong được giữ.
import json, os, shutil, subprocess, sys, time

DATA_HOURS = globals().get("DATA_HOURS", 0.6)
MATCH = globals().get("MATCH", True)          # False: thi xong là tắt, đem đấu ở Kaggle
AUTO_OFF = globals().get("AUTO_OFF", True)
NAME = globals().get("NAME", "run1")
CODE = "/content/chess-mind/chess_world_model_v4.1_final"
DRIVE = "/content/drive/MyDrive/ckpt_v4_1_pro"
OUT = f"{DRIVE}/g4/{NAME}/g4_1"
LOG, PID, RC = "/content/g4.log", "/content/g4.pid", "/content/g4.rc"

if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
src = f"{DRIVE}/g3/run1/train/ckpt_g3_final.pt"
assert os.path.exists(src), f"Không thấy model G3: {src}"


def alive():
    try:
        with open(PID) as f:
            pid = int(f.read())
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError):
        return False


if alive():
    print("Đang chạy sẵn, xem tiếp log.", flush=True)
else:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    assert gpu, "Chưa có GPU: Runtime -> Change runtime type -> A100"
    print("GPU:", gpu, flush=True)
    os.makedirs("/content/g4_in", exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    shutil.copyfile(src, "/content/g4_in/ckpt_g3_final.pt")
    params = {"CODE": CODE, "INPUT": "/content/g4_in", "OUT": OUT, "TMP": "/content/g4_tmp", "DATA_HOURS": DATA_HOURS, "MATCH": MATCH,
              "PROCS": 3 if int(gpu.splitlines()[0].split(",")[1]) > 20000 else 1, "HOURS": 8}
    if os.path.exists(RC):
        os.remove(RC)
    with open(LOG, "w") as f:
        p = subprocess.Popen(["bash", "-c", f'"{sys.executable}" -u "{CODE}/kaggle_g4_1.py"; echo $? > {RC}'], stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True, env={**os.environ, "G4_PARAMS": json.dumps(params), "PYTHONIOENCODING": "utf-8"})
    with open(PID, "w") as f:
        f.write(str(p.pid))

try:
    with open(LOG, encoding="utf-8", errors="replace") as f:
        while True:
            run = alive()                     # hỏi trước khi đọc: không sót dòng cuối
            text = f.read()
            if text:
                print(text, end="", flush=True)
            if not run:
                break
            time.sleep(2)
except KeyboardInterrupt:
    print("\nChỉ dừng xem log, việc vẫn chạy nền. CHÚ Ý: phải chạy lại cell này thì máy mới tự tắt khi xong.")
else:
    shutil.copyfile(LOG, f"{OUT}/colab.log")
    ok = os.path.exists(RC) and open(RC).read().strip() == "0"
    print(f"\n{'XONG' if ok else 'DỪNG VÌ LỖI'}. Kết quả và log: {OUT}", flush=True)
    if AUTO_OFF:
        print("Tắt máy để khỏi tốn đơn vị.", flush=True)
        from google.colab import drive, runtime
        drive.flush_and_unmount()
        time.sleep(5)
        runtime.unassign()
