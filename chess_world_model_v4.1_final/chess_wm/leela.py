"""
Mạng Leela (ONNX, 112 mặt phẳng) cắm vào search của mình, để biết một mạng cỡ này mạnh tới đâu và để làm thầy cho G3.

  net = LeelaNet("t1-256x10-distilled-swa-2432500.onnx", "policy_index.py")
  net.plug(s, "leela")          # s: GroundedPUCT (search Rust). "leela-policy" / "leela-value": chỉ thay một nửa, nửa kia vẫn của G3
PuctPool chỉ đưa thế hiện tại nên 8 nước lịch sử được lặp lại từ thế này (Leela cũng làm vậy khi chỉ có FEN): hơi thiệt cho Leela.
"""
from __future__ import annotations
import ast
import os

import numpy as np

from .action_space import ACTION_DST, ACTION_PROMO, ACTION_SRC

_SQ = [f + r for r in "12345678" for f in "abcdefgh"]


def _maps(path: str):
    """aid của mình -> chỉ số policy của Leela: (nước thường, khi là Tốt phong Hậu, khi là Vua nhập thành)."""
    with open(path, encoding="utf-8") as f:
        ix = {u: i for i, u in enumerate(ast.literal_eval(f.read().split("=", 1)[1].strip()))}
    norm, queen, castle = (np.zeros(len(ACTION_SRC), np.int64) for _ in range(3))
    for a, (s, d, p) in enumerate(zip(ACTION_SRC, ACTION_DST, ACTION_PROMO)):
        u = _SQ[s] + _SQ[d]
        norm[a] = ix[u + {0: "", 1: "", 2: "b", 3: "r"}[int(p)]]       # Leela: không hậu tố = phong Mã
        queen[a] = ix.get(u + "q", norm[a])
        castle[a] = ix[{"e1g1": "e1h1", "e1c1": "e1a1"}.get(u, u)]     # Leela ghi nhập thành là Vua tới ô Xe
    return norm, queen, castle


class LeelaNet:
    def __init__(self, onnx: str, policy_index: str, temp: float = 1.0, batch: int = 256, threads: int = 0, need_gpu: bool = False):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()                  # dùng thư viện CUDA đi kèm torch
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        prov = ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else []
        self.se = ort.InferenceSession(onnx, o, providers=[*prov, "CPUExecutionProvider"])
        self.inp, self.out = self.se.get_inputs()[0].name, [x.name for x in self.se.get_outputs()]
        self.norm, self.queen, self.castle = _maps(policy_index)
        self.temp, self.batch = temp, batch
        self.device = self.se.get_providers()[0]
        if need_gpu and not self.device.startswith("CUDA"):
            raise RuntimeError("onnxruntime không chạy được trên GPU")
        self.half = self.se.get_inputs()[0].type == "tensor(float16)"

    @classmethod
    def from_env(cls, temp: float = 1.0):
        """LEELA_ONNX, LEELA_INDEX; LEELA_CPU=1 cho phép chạy CPU (để test)."""
        return cls(os.environ["LEELA_ONNX"], os.environ["LEELA_INDEX"], temp, need_gpu=os.environ.get("LEELA_CPU") != "1")

    def plug(self, s, what: str):
        own = s._evaluate_compact
        self.temp = s.policy_temp

        def mixed(d):
            (v, p), (lv, lp) = own(d), self.evaluate(d)
            return (v, lp) if what == "leela-policy" else (lv, p)
        s._evaluate_compact = self.evaluate if what == "leela" else mixed

    @staticmethod
    def planes(d: dict) -> np.ndarray:
        n = len(d["board"])
        one = (d["board"][:, None, :] == np.arange(1, 13, dtype=np.uint8)[None, :, None]).astype(np.float32)      # 6 quân mình, 6 quân đối thủ
        x = np.zeros((n, 112, 64), np.float32)
        for h in range(8):
            x[:, h * 13:h * 13 + 12] = one
        c = d["castling"].astype(np.float32)                  # mình: gần, xa; đối thủ: gần, xa
        for p, k in zip((104, 105, 106, 107), (1, 0, 3, 2)):  # Leela: xa trước, gần sau
            x[:, p] = c[:, k, None]
        x[:, 109] = d["hist"][:, :1] * 100.0                  # số nửa nước không ăn quân, không đi Tốt
        x[:, 12] = d["hist"][:, 1:2] > 0
        x[:, 111] = 1.0
        return x.reshape(n, 112, 8, 8)

    def raw(self, d: dict):
        """(WDL [N,3], logit của các nước trong d['aids'] [N,L]; cột thừa = -1e9)."""
        w, g = [], []
        for i in range(0, len(d["board"]), self.batch):
            s = {k: v[i:i + self.batch] for k, v in d.items()}
            out = dict(zip(self.out, self.se.run(None, {self.inp: self.planes(s).astype(np.float16 if self.half else np.float32)})))
            p = next(v for v in out.values() if v.shape[-1] == 1858)
            w.append(next(v for v in out.values() if v.shape[-1] == 3))
            a = np.maximum(s["aids"], 0).astype(np.int64)
            src, dst = ACTION_SRC[a], ACTION_DST[a]
            pc = np.take_along_axis(s["board"], src, 1)
            ix = np.where((pc == 1) & (dst >= 56) & (ACTION_PROMO[a] == 0), self.queen[a], np.where((pc == 6) & (np.abs(dst - src) == 2), self.castle[a], self.norm[a]))
            g.append(np.where(s["aids"] >= 0, np.take_along_axis(p, ix, 1), -1e9))
        return np.concatenate(w).astype(np.float32), np.concatenate(g).astype(np.float32)

    def evaluate(self, d: dict):
        """Cùng giao diện với GroundedPUCT._evaluate_compact: (value [N] trong [0,1], prior [N,L])."""
        w, g = self.raw(d)
        e = g / self.temp
        e = np.exp(e - e.max(1, keepdims=True)) * (d["aids"] >= 0)
        return (w[:, 0] + 0.5 * w[:, 1]).astype(np.float32), (e / np.maximum(e.sum(1, keepdims=True), 1e-9)).astype(np.float32)
