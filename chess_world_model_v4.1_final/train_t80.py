"""
Train tiếp G3 trên data test80 của Leela. Dynamics (k=6) ĐÓNG BĂNG và không chạy: search puct chỉ dùng Encoder -> Brain 1 vòng -> policy/value/WDL.

  python train_t80.py --init-from ckpt_g3_final.pt --t80 DIR --limit 50000000 --golden "DIR/train_*.parquet" --out-dir OUT
Mỗi bước con: --batch-size thế Leela + --golden-batch mẫu Stockfish (mỗi mẫu 3 thế thật), gộp MỘT lượt GPU.
  * Leela     -> policy (phân phối lượt thăm) + head WDL (q search trộn kết quả ván).
  * Stockfish -> policy + head value. Hai thang điểm khác nhau nên mặc định mỗi head chỉ học một nguồn.
  * --w-value-leela > 0: head value học THÊM nhãn Leela, quy về thang Stockfish bằng bảng dựng từ chính model lúc bắt đầu
    (head WDL = thang Leela, head value = thang Stockfish, chấm cùng 100k thế Leela; lưu OUT/calib.pt để train tiếp vẫn cùng bảng).
Encoder đổi mà Dynamics không học theo => checkpoint ra KHÔNG dùng được cho mcts/voc (latent), và module nghĩ lại của G3 phải train lại.
--t80 "" = CHỈ data Stockfish (--golden): policy + value + WDL đều học nhãn Stockfish, --limit tính theo mẫu (mỗi mẫu 3 thế).
Chạy lại cùng lệnh => tiếp tục từ ckpt_latest.pt.
"""
from __future__ import annotations
import argparse
import copy
import glob
import json
import math
import os
import queue
import threading
import time

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from chess_wm import ChessWorldModelV4, WorldModelConfig
from chess_wm.dataset import ChessWorldModelParquetDataset
from chess_wm.features import build_features
from chess_wm.losses import hl_gauss_target
from chess_wm.play_loss import play_loss, play_positions
from chess_wm.t80 import REC, unpack
from scripts.eval_offline import score
from train_phase1 import build_optimizer, count_rows, get_lr, move_batch

TRAINED = ("encoder.", "reasoning.", "heads.policy_head.", "heads.value_head.", "heads.wdl_head.")
UNUSED = ("reasoning.round_", "reasoning.history_proj.")      # vòng Brain thứ 2 và lịch sử ván: không chạy ở đây


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--init-from", required=True)
    p.add_argument("--t80", default="", help="Thư mục shard của scripts/t80_build.py ('' = chỉ data Stockfish)")
    p.add_argument("--limit", type=int, default=50_000_000, help="Số thế Leela dùng (các shard đầu tiên)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--golden", default="", help="Parquet Stockfish giữ thang value ('' = không trộn)")
    p.add_argument("--golden-batch", type=int, default=128)
    p.add_argument("--sf-deep", default="all", choices=["all", "refute", "none"],
                   help="Ngoài thế gốc: all = mỗi mẫu thêm 1 thế PV + 1 thế phản đòn; refute = chỉ thế phản đòn, cho 1/4 số mẫu; none = không")
    p.add_argument("--hours", type=float, default=0, help="Trần giờ train: đo tốc độ thật ở bước 150-300 rồi rút số bước (và lịch LR) cho vừa. 0 = học hết data")
    p.add_argument("--allow-no-bf16", action="store_true", help="Cho chạy trên GPU không có bf16 thật (T4): chỉ để thử code")
    p.add_argument("--sf-weight", type=float, default=0.0, help="Trọng số loss Stockfish so với Leela = 1 khi trộn (0 = theo số thế)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", default="ckpt_t80_final.pt")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--q-mix", type=float, default=0.7, help="Nhãn WDL = q_mix * search + (1 - q_mix) * kết quả ván")
    p.add_argument("--w-wdl", type=float, default=1.0)
    p.add_argument("--w-value-leela", type=float, default=0.0, help="Trọng số loss head value trên thế Leela (nhãn quy về thang Stockfish). 0 = tắt")
    p.add_argument("--calib-min-corr", type=float, default=0.8, help="Dừng nếu head value và head WDL của model gốc tương quan thấp hơn")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-rust", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--val-sf", action="append", default=[], help="tên=parquet: tập val nhãn Stockfish, so từng thế với model gốc ngay lúc train (lặp lại được)")
    p.add_argument("--val-sf-rows", type=int, default=20_000)
    p.add_argument("--max-steps", type=int, default=0, help="Dừng sớm để thử; không đổi lịch LR")
    p.add_argument("--seed", type=int, default=80)
    return p.parse_args()


def load_rows(d: str, limit: int) -> np.ndarray:
    """Nạp hẳn vào RAM (50M thế = 7 GB). Đọc thẳng từng shard vào mảng đích, không nhân đôi bộ nhớ."""
    files, n, take = sorted(glob.glob(f"{d}/train_*.npy")), 0, []
    for f in files:
        if n >= limit:
            break
        m = min(len(np.load(f, mmap_mode="r")), limit - n)
        take.append((f, m))
        n += m
    if n < limit:
        raise SystemExit(f"LỖI: {d} chỉ có {n:,} thế, cần {limit:,}. Chạy tiếp scripts/t80_build.py hoặc giảm --limit")
    out, at = np.empty((n, REC.itemsize), np.uint8), 0
    for f, m in take:
        x = np.load(f)[:m]
        out[at:at + m] = x.view(np.uint8).reshape(m, -1)[:, :REC.itemsize]      # shard có ngữ cảnh ván (474 byte): 140 byte đầu y hệt
        at += m
    return out


def batches(rows: np.ndarray, bs: int, start: int, seed: int, pin: bool, stop: threading.Event):
    """Luồng nền: xáo trộn toàn bộ mỗi epoch, bắt đầu từ lô thứ `start` (để resume không lặp thế)."""
    q: queue.Queue = queue.Queue(8)
    per = len(rows) // bs

    def work():
        try:
            k, perm, cur = start, None, -1
            while not stop.is_set():
                ep, i = divmod(k, per)
                if ep != cur:
                    perm, cur = np.random.default_rng([seed, ep]).permutation(len(rows)), ep
                x = torch.from_numpy(rows[perm[i * bs:(i + 1) * bs]])
                x = x.pin_memory() if pin else x
                while not stop.is_set():
                    try:
                        q.put(x, timeout=1)
                        break
                    except queue.Full:
                        pass
                k += 1
        except Exception as e:
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if isinstance(x, Exception):
            raise x
        yield x


def golden_batches(args, cfg, start: int, pin: bool):
    ds = ChessWorldModelParquetDataset(args.golden, batch_size=args.golden_batch, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k,
                                       max_soft_q=cfg.max_soft_q_moves, use_rust=not args.no_rust, shuffle_row_groups=True, seed=args.seed)
    ep, ds.skip_batches = divmod(start, max(1, count_rows(args.golden) // args.golden_batch))      # resume đúng chỗ, không học lặp
    while True:
        ds.set_epoch(ep)
        n = 0
        for b in DataLoader(ds, batch_size=None, num_workers=args.num_workers, pin_memory=pin):
            n += 1
            yield b
        if not n:
            if not ds.skip_batches:
                raise SystemExit("LỖI: data Stockfish không đủ một batch")
        ep, ds.skip_batches = ep + 1, 0


def load_sf_val(path: str, rows: int, cfg, no_rust: bool) -> list:
    """Các thế gốc của tập val Stockfish, giữ trong RAM: lần đo nào cũng cùng thế => so theo cặp được."""
    ds = ChessWorldModelParquetDataset(path, batch_size=256 if rows >= 256 else rows, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k, max_soft_q=cfg.max_soft_q_moves,
                                       use_rust=not no_rust, shuffle_row_groups=True, seed=123, max_batches=max(1, rows // 256))
    first, whole = ("sq_feats_all", "rule_feats_all", "legal_masks_packed", "pv_actions"), ("soft_q_actions", "soft_q_win_probs", "soft_q_mask", "eval_cp", "is_mate")
    out = [{**{k: b[k][:, :1].clone() for k in first}, **{k: b[k].clone() for k in whole}}
           for b in DataLoader(ds, batch_size=None, num_workers=1)]      # đọc ở tiến trình con: Rust chạy ở tiến trình chính rồi mới fork thì treo
    if not out:
        raise SystemExit(f"LỖI: {path} không đủ một batch")
    return out


def sf_positions(g, cfg, deep: str):
    """Thế Stockfish của mỗi mẫu. play_positions xếp [gốc x B, PV x B, phản đòn x B]; gốc có nhãn MultiPV nên luôn giữ đủ."""
    pos, n = play_positions(g, cfg), len(g["pv_actions"])
    if deep == "all":
        return pos
    k = n // 4 if deep == "refute" else 0
    return {a: torch.cat([v[:n], v[2 * n:2 * n + k]]) for a, v in pos.items()}


def interp(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Nội suy tuyến tính theo bảng (xs tăng dần), ngoài bảng thì kẹp."""
    i = torch.searchsorted(xs, x.clamp(xs[0], xs[-1]).contiguous()).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * ((x - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0, 1)


@torch.no_grad()
def calibrate(model, rows: np.ndarray, dev, cast, n: int = 100_000, bins: int = 64):
    """Bảng quy đổi điểm kỳ vọng thang Leela (W + D/2) -> xác suất thắng thang Stockfish, qua hai head của chính model trên cùng thế Leela.
    Khớp PHÂN VỊ: điểm WDL ở phân vị k -> value ở phân vị k. Giữ nguyên độ phân tán của head value; lấy trung bình value theo từng
    ô điểm WDL thì bị kéo về 0.5 (hai head không đồng ý hoàn toàn), head value học lâu sẽ bớt dứt khoát."""
    pick = np.random.default_rng(7).choice(len(rows), min(n, len(rows)), replace=False)
    e, v = [], []
    for i in range(0, len(pick), 1024):
        b = unpack(torch.from_numpy(rows[np.sort(pick[i:i + 1024])]).to(dev))
        with cast():
            out = model.forward_play(*build_features(b["board"], b["castling"], b["ep"], b["check"]), 1)
        e.append(model.heads.wdl_head.expected_score(out["wdl_logits"][0]).float())
        v.append(model.heads.value_head.expected_win_prob(out["value_logits"][0]).float())
    e, v = torch.cat(e).cpu(), torch.cat(v).cpu()
    qs = (torch.arange(bins) + 0.5) / bins
    xs, ys = torch.quantile(e, qs), torch.quantile(v, qs)
    xs = torch.cat([torch.tensor([0.0]), xs, torch.tensor([1.0])])
    ys = torch.cat([torch.tensor([min(0.005, float(ys[0]))]), ys, torch.tensor([max(0.995, float(ys[-1]))])])
    keep = torch.cat([torch.tensor([True]), xs[1:] > xs[:-1] + 1e-6])       # xs phải tăng hẳn (ys tăng sẵn vì cùng phân vị)
    corr = float(torch.corrcoef(torch.stack([e, v]))[0, 1])
    return xs[keep], ys[keep], corr


def t80_loss(out, b):
    """(CE policy, CE WDL, trùng nước nhiều lượt thăm nhất), trung bình."""
    lp = F.log_softmax(out["policy_logits"].float(), -1)
    pol = -(b["pi"] * lp.gather(1, b["aids"].clamp(min=0))).sum(-1).mean()
    wdl = -(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), -1)).sum(-1).mean()
    return pol, wdl, (lp.argmax(-1) == b["aids"][:, 0]).float().mean().detach()


def main():
    args = parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        if not args.allow_no_bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise SystemExit("GPU này không hỗ trợ bf16: dùng A100 hoặc L4")
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = WorldModelConfig(**ck["cfg"])
    if not cfg.use_wdl:
        raise SystemExit("LỖI: --init-from phải là model G3 (có head WDL)")
    model = ChessWorldModelV4(cfg)
    model.load_state_dict(ck["model"])
    model.to(dev)
    ema_encoder = ck["ema_encoder"]
    del ck
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(TRAINED) and not n.startswith(UNUSED))
    live = [p for p in model.parameters() if p.requires_grad]
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, fused=amp)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    avg_p = [q.data for p, q in zip(model.parameters(), avg.parameters()) if p.requires_grad]
    raw_p = [p.data for p in live]

    t = time.time()
    if args.t80:
        rows = load_rows(args.t80, args.limit)
        val = np.load(f"{args.t80}/val.npy")[:50_000]
        val = torch.from_numpy(val.view(np.uint8).reshape(len(val), -1))
        n_rows, bs = len(rows), args.batch_size
    else:
        if not args.golden:
            raise SystemExit("LỖI: không có --t80 thì phải có --golden")
        n_rows, bs = min(args.limit, count_rows(args.golden)), args.golden_batch
    eff = bs * args.grad_accum
    total = int(args.epochs * n_rows) // eff
    if not total or n_rows < bs:
        raise SystemExit("LỖI: ít data hơn một bước")
    warmup = min(args.warmup_steps, max(1, total // 10))
    calib = None
    if args.w_value_leela and args.t80:
        cpath = f"{args.out_dir}/calib.pt"
        if os.path.exists(cpath):
            calib = torch.load(cpath)
        else:                                                    # dựng từ model GỐC, một lần; train tiếp dùng lại cùng bảng
            model.eval()
            calib = calibrate(model, rows, dev, lambda: torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp))
            torch.save(calib, cpath)
        xs, ys, corr = calib
        if corr < args.calib_min_corr:
            raise SystemExit(f"LỖI: head value và head WDL của model gốc chỉ tương quan {corr:.2f} trên thế Leela, quy đổi không đáng tin")
        pts = ", ".join(f"{float(x):.2f}->{float(interp(torch.tensor([x]), xs, ys)[0]):.2f}" for x in (0.1, 0.3, 0.5, 0.7, 0.9))
        print(f"Quy đổi điểm Leela -> thang Stockfish (hai head tương quan {corr:.3f}; head value học nhãn Leela, trọng số {args.w_value_leela}): {pts}", flush=True)
        calib = (xs.to(dev), ys.to(dev))
    sig = {"limit": args.limit, "total": total, "eff": eff, "golden": args.golden_batch * args.grad_accum if args.golden else 0, "sf_weight": args.sf_weight, "deep": args.sf_deep,
           **({"w_value_leela": args.w_value_leela} if args.w_value_leela else {})}
    print(f"Học {sum(p.numel() for p in live) / 1e6:.1f}M tham số, đóng băng {sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6:.1f}M (Dynamics...) | "
          + (f"{n_rows:,} thế Leela ({rows.nbytes / 1e9:.1f} GB, nạp {time.time() - t:.0f}s) x {args.epochs} lượt = {total:,} bước | "
             f"mỗi bước {eff} thế Leela + {args.golden_batch * args.grad_accum if args.golden else 0} mẫu Stockfish" if args.t80 else
             f"CHỈ Stockfish: {n_rows:,} mẫu x {args.epochs} lượt = {total:,} bước x {eff} mẫu "), flush=True)

    planned = not args.hours                                             # đã chốt số bước theo --hours chưa
    step, latest = 0, f"{args.out_dir}/ckpt_latest.pt"
    if os.path.exists(latest):
        c = torch.load(latest, map_location="cpu", weights_only=False)
        if c["sig"] != sig:
            raise SystemExit(f"LỖI: {latest} thuộc lượt train khác {c['sig']}. Dùng --out-dir khác.")
        model.load_state_dict(c["raw_model"])
        avg.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        step, total, planned = c["step"], c["total"], c["planned"]
        del c
        print(f"Tiếp tục từ bước {step}", flush=True)

    fwd = torch.compile(model.forward_play) if args.compile else model.forward_play
    cast = lambda: torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp)
    log_path = f"{args.out_dir}/train_log.jsonl"

    @torch.no_grad()
    def run_val():
        if not args.t80:
            return
        tot, n = torch.zeros(3, device=dev), 0
        for i in range(0, len(val), 1024):
            b = unpack(val[i:i + 1024].to(dev), args.q_mix)
            with cast():
                out = avg.forward_play(*build_features(b["board"], b["castling"], b["ep"], b["check"]), 1)
            k = len(b["board"])
            tot += torch.stack(t80_loss({a: v[0] for a, v in out.items()}, b)) * k
            n += k
        pol, wdl, top = (tot / n).tolist()
        print(f"  >>> VAL Leela @ {step}: CE policy {pol:.4f} | trùng nước Leela {top:.2%} | CE WDL {wdl:.4f}", flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "val": {"pol": pol, "top1": top, "wdl": wdl}}) + "\n")

    sf_val = {}
    for spec in args.val_sf:
        name, path = spec.split("=", 1)
        sf_val[name] = load_sf_val(path, args.val_sf_rows, cfg, args.no_rust)
    base_path = f"{args.out_dir}/val_base.pt"
    base = torch.load(base_path) if os.path.exists(base_path) else {}

    def run_sf_val():
        """Thước chung với G3: regret = nước policy chọn (không search) kém nước tốt nhất của Stockfish bao nhiêu xác suất thắng."""
        for name, bs in sf_val.items():
            x = torch.cat([score(avg, b, dev) for b in bs])
            m = x.mean(0).tolist()
            if name not in base:
                if step:
                    raise SystemExit(f"LỖI: thiếu {base_path}, không có mốc để so")
                base[name] = x
                torch.save(base, base_path)
                print(f"  >>> MỐC {name} (model gốc, {len(x):,} thế): regret {m[0]:.4f} | sai số value {m[1]:.4f} | đúng nước 1 {m[2]:.2%}", flush=True)
                continue
            d = x - base[name]
            mu, ci = d.mean(0).tolist(), (1.96 * d.std(0) / len(d) ** 0.5).tolist()
            word = lambda i: "TỐT HƠN" if mu[i] < -ci[i] else "KÉM HƠN" if mu[i] > ci[i] else "chưa rõ"
            print(f"  >>> VAL {name} @ {step}, so với gốc: regret {m[0]:.4f} ({mu[0]:+.4f} ±{ci[0]:.4f}, {word(0)}) | "
                  f"sai số value {m[1]:.4f} ({mu[1]:+.4f} ±{ci[1]:.4f}, {word(1)}) | đúng nước 1 {m[2]:.2%} ({mu[2]:+.2%})", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "val_sf": name, "mean": m, "delta": mu, "ci": ci}) + "\n")

    def save(path, final=False):
        d = {"version": "t80", "step": step, "epoch": 0, "cfg": cfg.__dict__, "model": avg.state_dict(), "ema_encoder": ema_encoder,
             "dynamics_stale": True, "sig": sig, "total": total, "planned": planned}
        if not final:
            d.update(raw_model=model.state_dict(), optimizer=opt.state_dict())
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)

    if step == 0:
        run_val()
        run_sf_val()
    model.train()
    stop = threading.Event()
    leela = batches(rows, args.batch_size, step * args.grad_accum, args.seed, amp, stop) if args.t80 else None
    golden = golden_batches(args, cfg, step * args.grad_accum, amp) if args.golden else None
    run, run_n, bad, t0 = {}, 0, 0, time.time()
    end = min(total, args.max_steps or total)
    w0 = t_begin = time.time()
    while step < end:
        for _ in range(args.grad_accum):
            if leela is None:
                g = move_batch(next(golden), dev)
                pos = sf_positions(g, cfg, args.sf_deep)
                with cast():
                    out = fwd(pos["sq"], pos["rule"], 1)
                loss, log = play_loss(out, pos, g, cfg)
            else:
                b = unpack(next(leela).to(dev, non_blocking=True), args.q_mix)
                sq, rule = build_features(b["board"], b["castling"], b["ep"], b["check"])
                n = len(sq)
                if golden:
                    g = move_batch(next(golden), dev)
                    pos = sf_positions(g, cfg, args.sf_deep)
                    sq, rule = torch.cat([sq, pos["sq"].to(sq)]), torch.cat([rule, pos["rule"].to(rule)])
                with cast():
                    out = fwd(sq, rule, 1)
                pol, wdl, top = t80_loss({k: v[0, :n] for k, v in out.items()}, b)
                loss, log = pol + args.w_wdl * wdl, {"pol": pol.detach(), "wdl": wdl.detach(), "top1": top}
                if calib is not None:                                    # head value học nhãn Leela, đã quy về thang Stockfish
                    tgt = hl_gauss_target(interp(b["wdl"][:, 0] + 0.5 * b["wdl"][:, 1], *calib), cfg.num_value_bins, cfg.hl_gauss_sigma)
                    lval = -(tgt * F.log_softmax(out["value_logits"][0, :n].float(), -1)).sum(-1).mean()
                    loss = loss + args.w_value_leela * lval
                    log["lval"] = lval.detach()
                if golden:
                    gl, glog = play_loss({k: v[:, n:] for k, v in out.items()}, pos, g, cfg, w_wdl=0.0)
                    # trọng số theo số thế: 1024 thế Leela và 128 mẫu Stockfish (384 thế)
                    f = args.sf_weight or len(pos["sq"]) / n
                    loss = (loss + f * gl) / (1 + f)
                    log.update(sf_pol=glog["pol1"], sf_val=glog["val1"])
            (loss / args.grad_accum).backward()
            for k, v in log.items():
                s, c = run.get(k, (0.0, 0))
                run[k] = (s + v.float(), c + 1)
        lr = get_lr(step, warmup, total, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        gn = torch.nn.utils.clip_grad_norm_(live, 1.0)
        if torch.isfinite(gn):
            opt.step()
            bad = 0
        else:
            bad += 1
            print(f"  Bước {step}: gradient không hữu hạn, bỏ qua ({bad} liên tiếp)", flush=True)
            if bad >= 10:
                raise SystemExit("LỖI: gradient hỏng 10 bước liền")
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(avg_p, raw_p, 1.0 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        run_n += 1
        if not planned and step in (150, 300):               # trước 150: còn biên dịch. LR lúc này vẫn đang warmup nên đổi lịch không gây gãy
            if amp:
                torch.cuda.synchronize()
            if step == 150:
                w0 = time.time()
            elif w0 != t_begin:
                sec = (time.time() - w0) / 150
                fit = step + int((args.hours * 3600 * 0.95 - (time.time() - t_begin)) / sec)      # 5% cho val và lưu
                full, total, planned = total, max(warmup * 2, min(total, fit)), True
                end = min(total, args.max_steps or total)
                print(f">>> Tốc độ thật {eff / sec:,.0f} thế/s: học hết data mất {full * sec / 3600:.1f} giờ, trần {args.hours} giờ => "
                      f"{total:,}/{full:,} bước ({total / full:.0%} data)", flush=True)
        if step % args.log_every == 0:
            a = {k: float(s) / c for k, (s, c) in run.items()}
            dt = time.time() - t0
            if not math.isfinite(sum(a.values())):
                raise SystemExit(f"LỖI: loss không hữu hạn ở bước {step}: {a}")
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if amp else 0
            print(f"[Bước {step:6d}/{total}] lr={lr:.1e} | {run_n * eff / dt:6.0f} {'thế' if args.t80 else 'mẫu'}/s | còn ~{(total - step) * dt / run_n / 3600:.1f} giờ | "
                  + " | ".join(f"{k} {v:.3f}" for k, v in a.items()) + f" | VRAM {mem:.1f}GB", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "lr": lr, **a}) + "\n")
            run, run_n, t0 = {}, 0, time.time()
        if step % args.save_every == 0 or (step % args.val_every == 0 and step < end):
            t1 = time.time()
            if step % args.save_every == 0:
                save(latest)
            if step % args.val_every == 0 and step < end:
                run_val()
                run_sf_val()
            t0 += time.time() - t1
    stop.set()
    run_val()
    run_sf_val()
    save(latest)
    if step >= total:
        save(f"{args.out_dir}/{args.name}", final=True)
        print(f"Train xong: {args.out_dir}/{args.name}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError as e:
        print(f"HẾT VRAM: {str(e)[:300]}", flush=True)
        raise SystemExit(3)
