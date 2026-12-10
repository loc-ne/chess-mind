"""Theo dõi log train đang chạy nền (bấm dừng cell chỉ dừng việc xem, KHÔNG dừng train).
  %run /content/chess-mind/chess_world_model_v4.1_final/scripts/watch_train.py
"""
import os, subprocess, time

LOG = "/content/train_phase1.log"


def train_running() -> bool:
    # Không dùng shell: dòng lệnh của chính shell chứa "train_phase1.py" và sẽ tự khớp
    return subprocess.run(["pgrep", "-f", "train_phase1.py"], capture_output=True).returncode == 0


def watch(log: str = LOG, last: int = 40):
    while not os.path.exists(log):
        time.sleep(1)
    with open(log, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
        print("".join(lines[-last:]), end="", flush=True)
        idle = 0
        while True:
            line = f.readline()
            if line:
                print(line, end="", flush=True)
                idle = 0
                continue
            idle += 1
            if idle % 30 == 0 and not train_running():
                print("\n>>> Tiến trình train đã kết thúc (xem các dòng cuối ở trên).", flush=True)
                return
            time.sleep(1)


if __name__ == "__main__":
    watch()
