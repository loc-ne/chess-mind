"""
G4 — dạy value SO các nước với nhau, không chỉ chấm từng thế.

Search chọn nước bằng HIỆU điểm giữa các thế anh em (thế sau từng nước ứng viên). Phase 1-G3 chấm từng thế riêng lẻ nên sai số
của hai anh em được phép lệch nhau. Ở đây mỗi mẫu đưa cả gia đình vào cùng một bước: gốc, tới K thế sau các nước MultiPV của
Stockfish, và 2 thế sâu hơn (PV1, biến phản đòn). Loss so nước (kind):
  diff: học đúng MỨC CHÊNH giữa các anh em (bình phương sai số sau khi trừ trung bình gia đình), riêng cho head value và head WDL.
  kl  : khớp softmax(điểm / 0.04). ĐÃ HỎNG khi chạy thật: chỉ cần co mọi điểm lại còn 30% là loss giảm quá nửa mà thứ tự không đổi,
        và nó kéo head WDL mạnh gấp ~18 lần CE. Giữ lại để đối chứng.
  ce  : không có loss so nước, chỉ thêm các thế anh em làm dữ liệu.

Mỗi micro-batch có đúng N bàn cờ (đệm cho đủ) để torch.compile chỉ biên dịch một kích thước.
"""
from __future__ import annotations
import random
from typing import Dict, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from .features import build_features, wdl_target
from .losses import cp_to_win_prob, hl_gauss_target

K_SIB = 5
SLOTS = K_SIB + 3                     # gốc, K anh em, PV sâu, phản đòn sâu
W_DIFF = {"diff": 30.0, "diff200": 200.0}
W_SLOT = (1.0,) + (0.5,) * (K_SIB + 2)
FLAT = ("board", "castling", "ep", "check", "cp", "mate", "act")


class CompareDataset(IterableDataset):
    """Gói hàng parquet thành micro-batch N bàn cờ. hot_frac: phần bàn cờ lấy từ dữ liệu nóng."""

    def __init__(self, files, n_boards: int, hot_files=(), hot_frac: float = 0.0, seed: int = 0, shuffle: bool = True, max_batches: int = 0):
        self.files, self.hot = sorted(files), sorted(hot_files)
        self.n_hot = int(n_boards * hot_frac) if self.hot else 0
        self.n_gold = n_boards - self.n_hot
        self.seed, self.shuffle, self.max_batches = seed, shuffle, max_batches

    def _groups(self, files, rng, share: bool, forever: bool):
        import pyarrow.parquet as pq
        w = get_worker_info()
        jobs = [(f, g) for f in files for g in range(pq.ParquetFile(f).metadata.num_row_groups)]
        mine = random.Random(self.seed)
        if self.shuffle:
            mine.shuffle(jobs)             # cùng thứ tự ở mọi worker rồi mới chia phần
        if share and w is not None:
            jobs = jobs[w.id::w.num_workers] or jobs
        while True:
            if self.shuffle:
                rng.shuffle(jobs)
            yield from jobs
            if not forever:
                return

    def _parts(self, files, n: int, rng, share=True, forever=True) -> Iterator[Dict[str, np.ndarray]]:
        """Từng phần đúng <= n bàn cờ, giữ trọn gia đình. Phần dư cuối row group bị bỏ."""
        from chess_wm_loader import load_compare
        for f, g in self._groups(files, rng, share, forever):
            d = load_compare(f, g, K_SIB, rng.getrandbits(62) if self.shuffle else g)
            cum = np.concatenate([[0], np.cumsum(d["count"])])
            s = 0
            while s < len(d["count"]):
                e = int(np.searchsorted(cum, cum[s] + n, "right")) - 1
                if e >= len(d["count"]) and s > 0:
                    break
                yield {k: v[s:e] for k, v in d.items()}
                s = e

    def __iter__(self):
        w = get_worker_info()
        rng = random.Random(self.seed * 1000 + (w.id if w else 0) + 1)
        gold = self._parts(self.files, self.n_gold, rng, share=self.shuffle, forever=self.shuffle)
        hot = self._parts(self.hot, self.n_hot, rng, share=False) if self.n_hot else None
        for i, g in enumerate(gold):
            if self.max_batches and i >= self.max_batches:
                return
            yield pack([g] + ([next(hot)] if hot else []), self.n_gold + self.n_hot)


def pack(parts, n: int) -> Dict[str, torch.Tensor]:
    """Trải các bàn cờ có thật thành (n, ...); row/slot cho biết bàn cờ thuộc gia đình nào. w = 0 ở phần đệm."""
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    r, s = np.nonzero(d["mask"])
    m = len(r)
    assert m <= n, (m, n)
    out = {}
    for k in FLAT:
        x = d[k][r, s]
        out[k] = torch.from_numpy(np.concatenate([x, np.repeat(x[:1], n - m, 0)]))
    w = np.zeros(n, np.float32)
    w[:m] = np.array(W_SLOT, np.float32)[s]
    out.update(w=torch.from_numpy(w), row=torch.from_numpy(np.pad(r, (0, n - m))), slot=torch.from_numpy(np.pad(s, (0, n - m))),
               sib_act=torch.from_numpy(d["sib_act"]), sib_p=torch.from_numpy(d["sib_p"]))
    return out


def play_value(model, out: Dict[str, torch.Tensor], mix: float) -> torch.Tensor:
    """Value mà search dùng ở lá, góc nhìn bên đi."""
    v = model.heads.value_head.expected_win_prob(out["value_logits"]).float()
    return (1 - mix) * v + mix * model.heads.wdl_head.expected_score(out["wdl_logits"]).float()


def family(b: Dict[str, torch.Tensor], v: torch.Tensor, mix: float):
    """(s, t, ok) cỡ (R, K): điểm của model và của Stockfish cho từng nước ở gốc, cùng thang play_value.
    Nước kết thúc ván không qua mạng: s = t (search cũng chấm chính xác)."""
    R, K = b["sib_act"].shape
    ok = b["sib_act"] >= 0
    wdl = wdl_target(b["cp"], b["mate"], b["board"])
    p = cp_to_win_prob(b["cp"], b["mate"])
    t_flat = (1 - mix) * p + mix * (wdl[:, 0] + 0.5 * wdl[:, 1])
    sib = (b["w"] > 0) & (b["slot"] >= 1) & (b["slot"] <= K)
    at = b["row"][sib] * K + b["slot"][sib] - 1
    t = b["sib_p"].float().reshape(-1).index_copy(0, at, 1 - t_flat[sib])
    s = t.index_copy(0, at, 1 - v[sib])
    return s.view(R, K), t.view(R, K), ok


def compare_loss(model, out: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], cfg, mix: float = 0.5, tau: float = 0.04,
                 w_rank: float = 1.0, w_wdl: float = 0.25, kind: str = "diff"):
    """out: policy/value/wdl logits của mọi bàn cờ (N, ...). Trả (loss, số đo)."""
    w = b["w"]
    R = b["sib_act"].shape[0]
    logp = F.log_softmax(out["policy_logits"].float(), -1)
    # Policy: gốc theo điểm MultiPV, các thế khác theo nước kế tiếp của biến
    ok = b["sib_act"] >= 0
    q = torch.softmax((b["sib_p"].float() / cfg.soft_q_temperature).masked_fill(~ok, -1e9), -1)
    root = ((w > 0) & (b["slot"] == 0)).nonzero().squeeze(1)          # đúng thứ tự hàng
    pol = -(q * logp[root].gather(1, b["sib_act"].clamp(min=0).long()).masked_fill(~ok, 0.0)).sum()
    a = w * ((b["slot"] > 0) & (b["act"] >= 0))
    pol_deep = -(logp.gather(1, b["act"].clamp(min=0).long()[:, None]).squeeze(1) * a).sum()
    l_pol = (pol + pol_deep) / (R + a.sum())
    # Value và WDL của từng thế
    y = hl_gauss_target(cp_to_win_prob(b["cp"], b["mate"]), cfg.num_value_bins, cfg.hl_gauss_sigma)
    l_val = (-(y * F.log_softmax(out["value_logits"].float(), -1)).sum(-1) * w).sum() / w.sum()
    yw = wdl_target(b["cp"], b["mate"], b["board"])
    l_wdl = (-(yw * F.log_softmax(out["wdl_logits"].float(), -1)).sum(-1) * w).sum() / w.sum()
    # So nước
    if kind in W_DIFF:
        l_rank = 0.0
        for m in (0.0, 1.0):
            s, t, ok = family(b, play_value(model, out, m), m)
            n, fam = ok.sum(1, keepdim=True).clamp(min=1), ok.sum(1) >= 2
            e = (s - t) * ok
            e = (e - e.sum(1, keepdim=True) / n) * ok
            l_rank = l_rank + W_DIFF[kind] * (e.square().sum(1) * fam).sum() / fam.sum().clamp(min=1)
        loss = l_pol + l_val + w_wdl * l_wdl + w_rank * l_rank
        return loss, {"pol": pol.detach() / R, "val": l_val.detach(), "wdl": l_wdl.detach(), "so": l_rank.detach()}
    s, t, ok = family(b, play_value(model, out, mix), mix)
    fam = ok.sum(1) >= 2
    lt = torch.log_softmax((t / tau).masked_fill(~ok, -1e9), -1)
    ls = torch.log_softmax((s / tau).masked_fill(~ok, -1e9), -1)
    kl = (lt.exp() * (lt - ls).masked_fill(~ok, 0.0)).sum(-1)
    l_rank = (kl * fam).sum() / fam.sum().clamp(min=1)
    loss = l_pol + l_val + w_wdl * l_wdl + (w_rank * l_rank if kind == "kl" else 0.0)
    return loss, {"pol": pol.detach() / R, "val": l_val.detach(), "wdl": l_wdl.detach(), "so": l_rank.detach()}


def inputs(b: Dict[str, torch.Tensor]):
    return build_features(b["board"], b["castling"], b["ep"], b["check"])


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype: Optional[torch.dtype], mix: float) -> Optional[dict]:
    """regret_v: chọn nước chỉ bằng value của thế sau nước đó (1 nước nhìn trước) thì mất bao nhiêu xác suất thắng;
    pair: tỉ lệ xếp đúng thứ tự hai nước chênh >= 2%; top1/regret_p: policy ở gốc; mae: |value - Stockfish| mọi thế."""
    each = []
    tot = torch.zeros(8, device=device, dtype=torch.float64)
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast(device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            out = {k: v[0] for k, v in model.forward_play(*inputs(b), 1).items()}
        s, _, ok = family(b, play_value(model, out, mix), mix)
        p = b["sib_p"].float()
        best = p.masked_fill(~ok, -1).max(1).values
        fam = ok.sum(1) >= 2
        i = s.masked_fill(~ok, -9).argmax(1)
        rv = (best - p.gather(1, i[:, None]).squeeze(1)) * fam
        each.append(rv[fam].cpu())
        dp, ds = p[:, :, None] - p[:, None, :], s[:, :, None] - s[:, None, :]
        pr = (dp >= 0.02) & ok[:, :, None] & ok[:, None, :]
        root = ((b["w"] > 0) & (b["slot"] == 0)).nonzero().squeeze(1)
        lg = out["policy_logits"][root].float().gather(1, b["sib_act"].clamp(min=0).long()).masked_fill(~ok, -1e9)
        j = lg.argmax(1)
        rp = best - p.gather(1, j[:, None]).squeeze(1)
        e = (model.heads.value_head.expected_win_prob(out["value_logits"]).float() - cp_to_win_prob(b["cp"], b["mate"])).abs()
        live = b["w"] > 0
        tot += torch.stack([rv.sum(), fam.sum(), ((ds > 0) & pr).sum(), pr.sum(), (rp * fam).sum(), ((rp <= 1e-4) & fam).sum(),
                            (e * live).sum(), live.sum()]).double()
    if not tot[1]:
        return None
    t = tot.tolist()
    return {"regret_v": t[0] / t[1], "pair": t[2] / max(1, t[3]), "regret_p": t[4] / t[1], "top1": t[5] / t[1], "mae": t[6] / t[7], "n": int(t[1]), "each": torch.cat(each)}

