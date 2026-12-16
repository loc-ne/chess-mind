"""train_ab.py chạy hết trên shard GIẢ (CPU, preset tiny): ghi metrics/KET_QUA, ngắt rồi chạy tiếp ra đúng kết quả như chạy một mạch."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from chess_wm.t80 import REC, REC_CTX, TOP
import train_ab


def fake_rows(n, rng, ctx=False):
    r = np.zeros(n, REC_CTX if ctx else REC)
    r["board"] = rng.integers(0, 13, (n, 32)) | (rng.integers(0, 13, (n, 32)) << 4)
    r["aids"] = rng.integers(0, 1858, (n, TOP))
    r["probs"] = rng.integers(0, 1000, (n, TOP))
    r["ep"] = 8
    q = rng.uniform(-0.9, 0.9, n)
    r["q"], r["zq"], r["d"], r["zd"] = q, np.sign(q), 0.1, 0.0
    return r


def make_data(d):
    rng = np.random.default_rng(0)
    np.save(f"{d}/train_0000.npy", fake_rows(3000, rng, ctx=True))   # định dạng 474 byte
    np.save(f"{d}/train_0001.npy", fake_rows(3000, rng))
    np.save(f"{d}/val.npy", fake_rows(500, rng))


def run(d, name, *extra):
    return train_ab.main(["--t80", d, "--limit", "5000", "--preset", "tiny", "--batch-size", "256", "--warmup-steps", "3",
                          "--name", name, "--ab-dir", f"{d}/ab", "--save-every", "5", "--log-every", "5", "--val-rows", "500", *extra])


def test_run_and_resume():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        make_data(d)
        full = run(d, "goc")                                     # 19 bước một mạch
        assert os.path.exists(f"{d}/ab/goc/metrics.json")
        m = json.load(open(f"{d}/ab/goc/metrics.json"))
        assert m["precision"] == "fp32" and m["step" if "step" in m else "limit"] == 5000
        run(d, "ngat", "--max-steps", "10")                      # ngắt ở bước 10
        assert not os.path.exists(f"{d}/ab/ngat/metrics.json")
        again = run(d, "ngat")                                   # chạy lại đúng lệnh: tiếp từ bước 10
        for k in full:
            assert abs(full[k] - again[k]) < 1e-4, (k, full[k], again[k])
        run(d, "AC", "--flag", "use_gated_attn=1", "--flag", "gab_mode=static")
        lines = open(f"{d}/ab/KET_QUA.md").read().strip().splitlines()
        assert len(lines) == 2 + 3, lines                        # tiêu đề + goc, ngat, AC
        print(*lines, sep="\n")


if __name__ == "__main__":
    test_run_and_resume()
    print("ĐẠT test_run_and_resume")
