"""
G4 — tinh chỉnh G3 để value SO được các nước với nhau (chess_wm/compare.py). Chạy bởi colab_g4.py.

Train Encoder + Brain (1 vòng) + policy/value/WDL: đúng những phần search dùng. Dynamics và các head vật lý đứng yên, nên model ra
KHÔNG còn dùng được làm world model (muốn thì train lại Dynamics theo Encoder mới); search trên bàn cờ thật không cần chúng.
Lịch học tính theo GIỜ (--hours), không theo số bước: máy nhanh hay chậm cũng xong đúng hẹn.
Chạy lại cùng lệnh => tiếp tục từ ckpt_latest.pt. Mã thoát 3 = hết VRAM.
"""
from __future__ import annotations
import argparse
import copy
import glob
import json
import math
import os
import time

os.environ.setdefault("RAYON_NUM_THREADS", "2")

import torch
from torch.utils.data import DataLoader

from chess_wm import ChessWorldModelV4, WorldModelConfig
from chess_wm.compare import CompareDataset, compare_loss, evaluate, inputs
from train_phase1 import build_optimizer

TRAINED = ("encoder.", "reasoning.", "heads.policy_head.", "heads.value_head.", "heads.wdl_head.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--golden", required=True, help="Thư mục có train_*.parquet, val_*.parquet")
    ap.add_argument("--hot-dir", default="", help="Thư mục có train_*.parquet, val_*.parquet của dữ liệu nóng")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hours", type=float, default=1.2)
    ap.add_argument("--boards", type=int, default=1024, help="số bàn cờ mỗi micro-batch")
    ap.add_argument("--accum", type=int, default=3)
    ap.add_argument("--hot-frac", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--rank", type=float, default=1.0, help="trọng số loss so nước")
    ap.add_argument("--kind", default="diff", choices=["diff", "diff200", "kl", "ce"], help="loss so nước, xem chess_wm/compare.py")
    ap.add_argument("--val-at", default="0.25,0.5,0.75")
    ap.add_argument("--guard", type=float, default=0.0, help=">0: từ phần thời gian này, VAL và VAL-NÓNG cùng kém G3 rõ thì dừng (mã 4)")
    ap.add_argument("--mix", type=float, default=0.5, help="WDL mix mà search sẽ dùng")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--val-batches", type=int, default=30)
    ap.add_argument("--log-min", type=float, default=2.0)
    ap.add_argument("--save-min", type=float, default=12.0)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.bfloat16 if dev.type == "cuda" else None
    if amp and not torch.cuda.is_bf16_supported():
        raise SystemExit("LỖI: GPU này không có bf16, dùng A100 hoặc L4")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(4004)
    os.makedirs(args.out_dir, exist_ok=True)

    src = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = WorldModelConfig(**src["cfg"])
    if not cfg.use_wdl:
        raise SystemExit("LỖI: model gốc không có head WDL (cần model G3)")
    model = ChessWorldModelV4(cfg)
    model.load_state_dict(src["model"])
    model.to(dev)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(TRAINED) and "round_" not in n and "history_proj" not in n)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    opt = build_optimizer(model, lr=args.lr, weight_decay=0.05, fused=dev.type == "cuda")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    raw_p, avg_p = ([dict(m.named_parameters())[n].data for n in names] for m in (model, avg))
    step, used = 0, 0.0
    latest = f"{args.out_dir}/ckpt_latest.pt"
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["raw_model"])
        avg.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, used = ck["step"], ck["used"]
        del ck
        print(f"Tiếp tục từ bước {step} ({used / 60:.0f} phút đã train)", flush=True)

    gold, gval = (sorted(glob.glob(f"{args.golden}/{x}_*.parquet")) for x in ("train", "val"))
    hot, hval = (sorted(glob.glob(f"{args.hot_dir}/{x}_*.parquet")) if args.hot_dir else [] for x in ("train", "val"))
    if not gold or not gval:
        raise SystemExit(f"LỖI: thiếu dữ liệu golden trong {args.golden}")
    workers = args.workers or max(2, (os.cpu_count() or 4) // 2)
    kw = dict(batch_size=None, pin_memory=dev.type == "cuda")
    loader = DataLoader(CompareDataset(gold, args.boards, hot, args.hot_frac, seed=step + 7), num_workers=workers, prefetch_factor=4,
                        persistent_workers=True, **kw)
    vals = [(t, DataLoader(CompareDataset(f, args.boards, shuffle=False, max_batches=args.val_batches), num_workers=1, **kw))
            for t, f in (("VAL", gval), ("VAL-NÓNG", hval)) if f]
    total = args.hours * 3600
    print(f"G4 so nước ({args.kind}): {sum(p.numel() for p in raw_p) / 1e6:.2f}M tham số học | {args.hours} giờ | {args.accum} x {args.boards} bàn cờ mỗi bước | "
          f"{len(gold)} file golden, {len(hot)} file nóng ({args.hot_frac:.0%}) | {workers} worker", flush=True)

    first = {}

    def run_val():
        worse = []
        for tag, vl in vals:
            m = evaluate(avg, vl, dev, amp, args.mix)
            if not m:
                continue
            b = first.setdefault(tag, m)
            d = m["each"] - b["each"]          # cùng các thế: so từng thế một nên ít nhiễu
            ci = 1.96 * float(d.std()) / len(d) ** 0.5
            worse.append(float(d.mean()) > ci)
            print(f"  >>> {tag} @ {step} | SO NƯỚC bằng value: regret {m['regret_v']:.4f} (so với G3 {float(d.mean()) / b['regret_v']:+.1%} ±{ci / b['regret_v']:.1%}), xếp đúng "
                  f"{m['pair']:.2%} | policy: đúng nước 1 {m['top1']:.2%}, regret {m['regret_p']:.4f} | sai số value {m['mae']:.4f}", flush=True)
            with open(f"{args.out_dir}/train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "set": tag, "kind": args.kind, "diff": float(d.mean()), "ci": ci, **{k: v for k, v in m.items() if k != "each"}}) + "\n")

        if worse and all(worse) and args.guard and used >= args.guard * total:
            print("DỪNG SỚM: kém G3 rõ ở mọi bộ VAL, train tiếp chỉ tốn đơn vị.", flush=True)
            os._exit(4)

    def save(path, final=False):
        d = {"version": "g4", "step": step, "epoch": 0, "cfg": cfg.__dict__, "model": avg.state_dict(), "used": used, "first": first}
        if final:
            d["ema_encoder"] = src["ema_encoder"]  # giữ định dạng checkpoint; chỉ dùng khi train Dynamics
        else:
            d.update(raw_model=model.state_dict(), optimizer=opt.state_dict())
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)

    if os.path.exists(latest):
        first.update(torch.load(latest, map_location="cpu", weights_only=False).get("first", {}))
    if not first:
        run_val()
    fwd = model.forward_play
    if not args.no_compile and dev.type == "cuda":
        fwd = torch.compile(model.forward_play, dynamic=False)
    model.train()
    run, n_run, micro, bad, rows = {}, 0, 0, 0, 0
    val_at = [f * total for f in map(float, args.val_at.split(","))]
    val_at = [x for x in val_at if x > used]
    t_last = t_log = t_save = time.time()
    u_log = used
    it = iter(loader)
    while used < total:
        b = {k: v.to(dev, non_blocking=True) for k, v in next(it).items()}
        try:
            with torch.autocast(dev.type, dtype=amp or torch.bfloat16, enabled=amp is not None):
                out = {k: v[0] for k, v in fwd(*inputs(b), 1).items()}
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            if fwd is model.forward_play or step:
                raise
            print(f"torch.compile không chạy được ({type(e).__name__}) => train không compile", flush=True)
            fwd = model.forward_play
            continue
        loss, log = compare_loss(model, out, b, cfg, args.mix, w_rank=args.rank, kind=args.kind)
        (loss / args.accum).backward()
        for k, v in log.items():
            run[k] = run.get(k, 0.0) + v
        n_run, micro, rows = n_run + 1, micro + 1, rows + b["sib_act"].shape[0]
        if micro % args.accum:
            continue
        lr = max(args.min_lr, args.lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, used / total))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
        if torch.isfinite(gn):
            opt.step()
            bad = 0
        else:
            bad += 1
            if bad >= 10:
                raise SystemExit("LỖI: gradient hỏng 10 bước liền")
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(avg_p, raw_p, 1.0 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        now = time.time()
        # Lần biên dịch đầu (có thể vài phút) không tính vào giờ train
        used += min(now - t_last, 30.0)
        t_last = now
        if now - t_log > args.log_min * 60 or used >= total:
            a = {k: float(v) / n_run for k, v in run.items()}
            if not math.isfinite(sum(a.values())):
                raise SystemExit(f"LỖI: loss không hữu hạn ở bước {step}: {a}")
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if amp else 0
            sec = max(1e-6, used - u_log)
            print(f"[Bước {step:6d}] lr={lr:.1e} | {n_run * args.boards / sec:6.0f} bàn cờ/s, {rows / sec:5.0f} mẫu/s | còn ~{(total - used) / 60:.0f} phút | "
                  f"pol {a['pol']:.3f} | val {a['val']:.3f} | wdl {a['wdl']:.3f} | so nước {a['so']:.4f} | VRAM {mem:.1f}GB", flush=True)
            run, n_run, rows, t_log, u_log = {}, 0, 0, time.time(), used
        if val_at and used >= val_at[0]:
            val_at.pop(0)
            run_val()
            t_last = time.time()
        if now - t_save > args.save_min * 60:
            save(latest)
            t_save = t_last = time.time()
    run_val()
    save(f"{args.out_dir}/ckpt_g4_final.pt", final=True)
    print(f"Train G4 xong: {args.out_dir}/ckpt_g4_final.pt", flush=True)
    os._exit(0)  # worker đọc dữ liệu chạy vô tận: thoát thẳng, không chờ chúng


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError as e:
        print(f"HẾT VRAM: {str(e)[:300]}", flush=True)
        raise SystemExit(3)
