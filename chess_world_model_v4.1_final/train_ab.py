"""
Train A/B cho quy trình kiến trúc (QUY_TRINH_KIEN_TRUC.md, bước 0b): model_v5 TỪ ĐẦU trên shard Leela (t80/test91/BT4).

  python train_ab.py --t80 DATA --limit 5000000 --preset mini --name goc_s1 --seed 1
  python train_ab.py --t80 DATA --limit 5000000 --preset mini --name AC --flag use_gated_attn=1

* Cùng --data-seed => cùng thứ tự data giữa các bản (so theo cặp). --seed chỉ đổi khởi tạo model (đo σ ở bước 0e).
* Độ chính xác: bf16 nếu GPU có (A100/L4/H100), không thì fp16 + GradScaler (Kaggle T4). Ghi vào metrics để biết.
* Loss: policy (phân phối lượt thăm) + WDL (q_mix * q search + phần còn lại kết quả ván). Head value CHƯA học (cần nhãn thang Stockfish).
* Ra: ab/<name>/metrics.json, train_log.jsonl, ckpt.pt; thêm một dòng vào ab/KET_QUA.md.
* Ngắt giữa chừng: chạy lại đúng lệnh cũ, tự tiếp tục từ ab/<name>/ckpt_latest.pt.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from chess_wm.features import build_features
from chess_wm.model_v5 import ChessModelV5, make_config, PRESETS
from chess_wm.t80 import unpack
from train_phase1 import build_optimizer, get_lr
from train_t80 import batches, load_rows, t80_loss


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--t80", required=True, help="Thư mục shard (train_*.npy + val.npy), 140 hoặc 474 byte/thế")
    p.add_argument("--limit", type=int, default=5_000_000, help="Số thế đầu tiên dùng để train")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--preset", default="mini", choices=list(PRESETS))
    p.add_argument("--flag", action="append", default=[], help="cờ ý của model_v5, dạng tên=giá_trị (lặp lại được)")
    p.add_argument("--name", required=True, help="tên lượt: ab/<name>/")
    p.add_argument("--ab-dir", default="ab")
    p.add_argument("--note", default="")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--q-mix", type=float, default=0.7)
    p.add_argument("--w-wdl", type=float, default=1.0)
    p.add_argument("--val-rows", type=int, default=50_000)
    p.add_argument("--val-every", type=int, default=0, help="0 = chỉ đo ở cuối")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1, help="khởi tạo model")
    p.add_argument("--data-seed", type=int, default=91, help="thứ tự data: GIỮ NGUYÊN giữa các bản cần so")
    p.add_argument("--max-steps", type=int, default=0, help="dừng sớm để thử (không đổi lịch LR)")
    return p.parse_args(argv)


def parse_flags(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        out[k] = {"1": True, "true": True, "0": False, "false": False}.get(v.lower(), v)
        if isinstance(out[k], str):
            try:
                out[k] = float(v) if "." in v else int(v)
            except ValueError:
                pass
    return out


@torch.no_grad()
def evaluate(model, val, dev, cast, q_mix, bs=1024):
    """Thước dùng sàng lọc: CE policy, trùng nước nhiều lượt thăm nhất, CE WDL (val Leela)."""
    model.eval()
    tot, n = torch.zeros(3, dtype=torch.float64), 0
    for i in range(0, len(val), bs):
        b = unpack(val[i:i + bs].to(dev), q_mix)
        with cast():
            out = model(*build_features(b["board"], b["castling"], b["ep"], b["check"]))
        pol, wdl, top = t80_loss(out, b)
        k = len(b["board"])
        tot += torch.tensor([pol.item(), wdl.item(), top.item()], dtype=torch.float64) * k
        n += k
    model.train()
    pol, wdl, top = (tot / n).tolist()
    return {"ce_policy": pol, "ce_wdl": wdl, "top1": top}


def main(argv=None):
    args = parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prec = args.precision
    if prec == "auto":
        prec = "fp32" if dev.type != "cuda" else ("bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[prec]
    cast = lambda: torch.autocast(device_type=dev.type, dtype=dtype, enabled=prec != "fp32")
    scaler = torch.amp.GradScaler("cuda", enabled=prec == "fp16")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = os.path.join(args.ab_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    flags = parse_flags(args.flag)
    cfg = make_config(args.preset, **flags)
    torch.manual_seed(args.seed)
    model = ChessModelV5(cfg).to(dev)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, fused=dev.type == "cuda")
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())

    t = time.time()
    rows = load_rows(args.t80, args.limit)
    val = np.load(f"{args.t80}/val.npy")[: args.val_rows]
    val = torch.from_numpy(np.ascontiguousarray(val.view(np.uint8).reshape(len(val), -1)[:, :140]))
    total = int(args.epochs * len(rows)) // args.batch_size
    if total < 1:
        raise SystemExit("LỖI: ít data hơn một bước")
    warmup = min(args.warmup_steps, max(1, total // 10))
    sig = {"limit": args.limit, "epochs": args.epochs, "preset": args.preset, "flags": flags, "bs": args.batch_size,
           "lr": args.lr, "seed": args.seed, "data_seed": args.data_seed}
    print(f"[{args.name}] {args.preset} {model.count_parameters() / 1e6:.2f}M | cờ {flags or 'không (bản gốc)'} | {prec} | "
          f"{len(rows):,} thế (nạp {time.time() - t:.0f}s) x {args.epochs} = {total:,} bước x {args.batch_size}", flush=True)

    step, latest = 0, f"{out_dir}/ckpt_latest.pt"
    if os.path.exists(latest):
        c = torch.load(latest, map_location="cpu", weights_only=False)
        if c["sig"] != sig:
            raise SystemExit(f"LỖI: {latest} thuộc lượt khác {c['sig']}. Dùng --name khác.")
        model.load_state_dict(c["raw"]); avg.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"]); step = c["step"]
        print(f"Tiếp tục từ bước {step}", flush=True)

    def save(path):
        torch.save({"sig": sig, "cfg": model.config_dict(), "step": step, "model": avg.state_dict(), "raw": model.state_dict(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict()}, path + ".tmp")
        os.replace(path + ".tmp", path)

    fwd = torch.compile(model) if args.compile else model
    stop = __import__("threading").Event()
    data = batches(rows, args.batch_size, step, args.data_seed, dev.type == "cuda", stop)
    end = min(total, args.max_steps or total)
    log_path, run, run_n, t0, t_begin, bad = f"{out_dir}/train_log.jsonl", {}, 0, time.time(), time.time(), 0
    curve = []
    model.train()
    while step < end:
        b = unpack(next(data).to(dev, non_blocking=True), args.q_mix)
        with cast():
            out = fwd(*build_features(b["board"], b["castling"], b["ep"], b["check"]))
        pol, wdl, top = t80_loss(out, b)
        loss = pol + args.w_wdl * wdl
        scaler.scale(loss).backward()
        lr = get_lr(step, warmup, total, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):
            scaler.step(opt)
            bad = 0
        else:
            bad += 1                                  # fp16: GradScaler tự giảm hệ số; vài bước đầu bỏ qua là bình thường
            if bad >= 20:
                raise SystemExit("LỖI: gradient hỏng 20 bước liền")
        scaler.update()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_([q.data for q in avg.parameters()], [p.data for p in params],
                                 1.0 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        run_n += 1
        for k, v in (("pol", pol), ("wdl", wdl), ("top1", top)):
            run[k] = run.get(k, 0.0) + v.detach().float()
        if step % args.log_every == 0 or step == end:
            a = {k: float(v) / run_n for k, v in run.items()}
            if not all(math.isfinite(v) for v in a.values()):
                raise SystemExit(f"LỖI: loss không hữu hạn ở bước {step}: {a}")
            dt = time.time() - t0
            print(f"[{step:6d}/{total}] lr {lr:.1e} | {run_n * args.batch_size / dt:6.0f} thế/s | "
                  + " | ".join(f"{k} {v:.4f}" for k, v in a.items()), flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "lr": lr, **a}) + "\n")
            run, run_n, t0 = {}, 0, time.time()
        if args.val_every and step % args.val_every == 0 and step < end:
            m = evaluate(avg, val, dev, cast, args.q_mix)
            curve.append({"step": step, "seen": step * args.batch_size, **m})
            print(f"  >>> VAL @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        if step % args.save_every == 0:
            save(latest)
    stop.set()
    save(latest)
    secs = time.time() - t_begin
    m = evaluate(avg, val, dev, cast, args.q_mix)
    curve.append({"step": step, "seen": step * args.batch_size, **m})
    print(f"  >>> VAL cuối @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
    if step < total:
        print(f"Dừng sớm ở bước {step}/{total} (--max-steps): KHÔNG ghi KET_QUA.md", flush=True)
        return m
    torch.save({"cfg": model.config_dict(), "model": avg.state_dict(), "sig": sig}, f"{out_dir}/ckpt.pt")
    gpu = torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"
    res = {"name": args.name, **sig, "params": model.count_parameters(), "precision": prec, "gpu": gpu,
           "train_seconds_this_session": round(secs), "val": m, "curve": curve, "note": args.note}
    with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    kq = os.path.join(args.ab_dir, "KET_QUA.md")
    if not os.path.exists(kq):
        with open(kq, "w", encoding="utf-8") as f:
            f.write("| lượt | preset | cờ | thế | seed | CE policy | trùng nước | CE WDL | giây | GPU | ghi chú |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    with open(kq, "a", encoding="utf-8") as f:
        f.write(f"| {args.name} | {args.preset} | {json.dumps(flags) if flags else 'gốc'} | {args.limit:,} | {args.seed} | {m['ce_policy']:.4f} | "
                f"{m['top1']:.2%} | {m['ce_wdl']:.4f} | {round(secs)} | {gpu} | {args.note} |\n")
    print(f"Xong: {out_dir}/metrics.json, thêm dòng vào {kq}", flush=True)
    return m


if __name__ == "__main__":
    main()
