"""
G4 chặng 4.1 — "nghĩ lại sau khi tính": module nhỏ đọc kết quả search ở gốc rồi chấm lại K nước đã xem nhiều nhất.

Đầu vào (PuctPool.read): thế gốc, thế sau mỗi nước, thế sau nước đáp chính (latent Encoder + Brain của bàn cờ THẬT, G3 đóng băng)
và các con số của search (lượt thăm, q, prior...). Đầu ra: delta cho từng nước, cộng vào log(tỉ lệ lượt thăm).
Lớp ra khởi tạo 0 => bước 0 chọn đúng nước của search.

Hai cách dùng (ghi trong checkpoint):
  mid   : đọc cây giữa chừng (frac ngân sách), pha phân phối mới vào prior của gốc rồi search tiếp trên cùng cây.
  final : search hết ngân sách rồi mới đọc; đổi nước chỉ khi hơn nước của search ít nhất `margin`.
"""
from __future__ import annotations
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .action_space import ACTION_DST, ACTION_SRC
from .features import build_features

N_SCALAR = 14


def scalars(stat: torch.Tensor, aid: torch.Tensor, root_v: torch.Tensor) -> torch.Tensor:
    """(B,K,8) của PuctPool.read -> (B,K,N_SCALAR). n là lượt thăm nên phải đưa về tỉ lệ và log."""
    ok = (aid >= 0).float()
    n, q, p, cv, term, rf, rq, rp = stat.unbind(-1)
    tot = n.sum(1, keepdim=True).clamp(min=1.0)
    f = n / tot
    top_q = q[:, :1]
    x = torch.stack([f, torch.log(f.clamp(min=1e-4)) / 3, q, (q - top_q) * 10, p, torch.log(p.clamp(min=1e-5)) / 4, cv, (cv - q) * 5,
                     term, rf, (rq - q) * 5, rp, (torch.log10(tot) - 3).expand_as(n), root_v[:, None].expand_as(n)], -1)
    return x * ok[..., None]


def base_logits(stat: torch.Tensor, aid: torch.Tensor) -> torch.Tensor:
    """log tỉ lệ lượt thăm; nước trống = -1e9."""
    n = stat[..., 0]
    return torch.log(n.clamp(min=1e-3) / n.sum(1, keepdim=True).clamp(min=1.0)).masked_fill(aid < 0, -1e9)


class _Block(nn.Module):
    def __init__(self, d: int, heads: int, latent: bool):
        super().__init__()
        self.h, self.latent = heads, latent
        if latent:
            self.n_c, self.q_c, self.o_c = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)
        self.n_s, self.qkv, self.o_s = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n_f = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def _att(self, q, k, v, mask):
        B, L, D = q.shape
        sp = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2)
        return F.scaled_dot_product_attention(sp(q), sp(k), sp(v), attn_mask=mask).transpose(1, 2).reshape(B, L, D)

    def forward(self, x, mem, mem_mask, self_mask):
        """x (B,K,T,d); mem (B*K,M,d); mem_mask (B*K,1,1,M); self_mask (B,1,1,K*T)."""
        B, K, T, D = x.shape
        if self.latent:
            y = x.reshape(B * K, T, D)
            k, v = self.kv(mem).chunk(2, -1)
            x = x + self.o_c(self._att(self.q_c(self.n_c(y)), k, v, mem_mask)).view(B, K, T, D)
        y = x.reshape(B, K * T, D)
        q, k, v = self.qkv(self.n_s(y)).chunk(3, -1)
        y = y + self.o_s(self._att(q, k, v, self_mask))
        y = y + self.ff(self.n_f(y))
        return y.view(B, K, T, D)


class Rethinker(nn.Module):
    """latent=False: bản đối chứng, chỉ thấy các con số của search."""

    def __init__(self, d_model: int = 480, k: int = 4, d: int = 256, layers: int = 2, heads: int = 8, latent: bool = True):
        super().__init__()
        self.args = dict(d_model=d_model, k=k, d=d, layers=layers, heads=heads, latent=latent)
        self.k, self.latent = k, latent
        self.T = 4 if latent else 1                  # mỗi nước: token số + ô đi + ô đến + token đọc tự do
        self.inp = nn.Sequential(nn.Linear(N_SCALAR, d), nn.GELU(), nn.Linear(d, d))
        if latent:
            self.zn, self.zp = nn.LayerNorm(d_model), nn.Linear(d_model, d)
            self.kind = nn.Parameter(torch.randn(3, d) * 0.02)      # gốc / sau nước đi / sau nước đáp
            self.tok = nn.Parameter(torch.randn(4, d) * 0.02)
            self.register_buffer("src", torch.as_tensor(ACTION_SRC).long(), persistent=False)
            self.register_buffer("dst", torch.as_tensor(ACTION_DST).long(), persistent=False)
        self.blocks = nn.ModuleList(_Block(d, heads, latent) for _ in range(layers))
        self.out_n, self.out = nn.LayerNorm(d), nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Optional[torch.Tensor], mask: torch.Tensor, aid: torch.Tensor, stat: torch.Tensor,
                root_v: torch.Tensor) -> torch.Tensor:
        """z (B,1+2K,S,D) latent mọi bàn cờ. Trả logits (B,K) = log tỉ lệ lượt thăm + delta."""
        B, K = aid.shape
        ok = aid >= 0
        x = self.inp(scalars(stat, aid, root_v))[:, :, None, :]
        mem = mm = None
        if self.latent:
            m = self.zp(self.zn(z))                                             # (B,1+2K,S,d)
            S, D = m.shape[2], m.shape[3]
            root, after, reply = m[:, :1], m[:, 1:1 + K], m[:, 1 + K:1 + 2 * K]
            a = aid.clamp(min=0).long()
            pick = lambda sq: root[:, 0].gather(1, sq[a][..., None].expand(B, K, D))
            x = x + torch.stack([torch.zeros_like(x[:, :, 0]), pick(self.src), pick(self.dst), torch.zeros_like(x[:, :, 0])], 2) + self.tok
            mem = torch.cat([root.expand(B, K, S, D) + self.kind[0], after + self.kind[1], reply + self.kind[2]], 2).reshape(B * K, 3 * S, D)
            has = torch.stack([torch.ones_like(ok), mask[:, 1:1 + K].bool(), mask[:, 1 + K:1 + 2 * K].bool()], 2)
            mm = has[..., None].expand(B, K, 3, S).reshape(B * K, 1, 1, 3 * S)
        sm = ok[:, :, None].expand(B, K, self.T).reshape(B, 1, 1, K * self.T)
        sm = sm | ~ok.any(1)[:, None, None, None]                                # hàng trống: tránh NaN
        for b in self.blocks:
            x = b(x, mem, mm, sm)
        delta = self.out(self.out_n(x[:, :, 0])).squeeze(-1)
        return base_logits(stat, aid) + delta.float().masked_fill(~ok, 0.0)


@torch.no_grad()
def board_latents(model, d: Dict[str, torch.Tensor], use_history: bool = True, rounds: int = 1) -> torch.Tensor:
    """Latent sau Brain của mọi bàn cờ trong d (board (B,M,64), ...) -> (B,M,72,D); bàn trống = 0."""
    B, M = d["mask"].shape
    sel = d["mask"].bool().view(-1).nonzero().squeeze(1)
    g = lambda k: d[k].reshape(B * M, *d[k].shape[2:])[sel]
    sq, rule = build_features(g("board"), g("castling"), g("ep"), g("check"))
    z = model.reason(model.encode(sq, rule), history_feats=g("hist") if use_history else None, rounds=rounds)
    out = z.new_zeros((B * M, *z.shape[1:]))
    return out.index_copy_(0, sel, z).view(B, M, *z.shape[1:])


def load_rethinker(path: str, device) -> tuple:
    """(module hoặc None, cấu hình {mode, frac, mix, margin}). module None = đối chứng: chỉ lấy lượt thăm làm prior."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    play = {"mode": "mid", "frac": 0.5, "mix": 0.75, "margin": 0.0, **ck.get("play", {})}
    if ck.get("model") is None:
        return None, play
    m = Rethinker(**ck["args"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), play
