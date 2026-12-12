"""
G3 — train Brain lặp + head WDL trên bàn cờ thật, từ checkpoint Phase 1 / G2. Chạy bởi scripts/g3_pipeline.py.

Mỗi bước (batch B mẫu x grad-accum):
  * Nhánh CHƠI (mọi mẫu): 3 thế thật mỗi mẫu qua Encoder -> Brain 2 hoặc 3 vòng -> policy/value/WDL (chess_wm/play_loss.py).
    Đây đúng là đường tính mà search puct dùng.
  * Nhánh WORLD MODEL (1/4 số mẫu): trọn loss Phase 1 (Dynamics, vật lý, Off-PV, regret, VoC) để Dynamics theo kịp Encoder.
Trọng số đem đi thi đấu là bản trung bình trượt (EMA) của model, không phải bản cuối thô.
Chạy lại cùng lệnh => tiếp tục từ ckpt_latest.pt.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import time

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import torch
from torch.utils.data import DataLoader

from chess_wm import ChessWorldModelV4, EMAEncoder, Phase1LossV4, WorldModelConfig, cp_to_win_prob, unpack_legal_mask_torch
from chess_wm.dataset import ChessWorldModelParquetDataset, MixedParquetDataset
from chess_wm.features import wdl_target
from chess_wm.losses import sample_brain_picks
from chess_wm.play_loss import play_loss, play_positions
from train_phase1 import build_optimizer, count_rows, evaluate, get_lr, move_batch

NEW_KEYS = ("reasoning.round_emb", "reasoning.round_alpha", "heads.wdl_head.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--init-from", required=True)
    p.add_argument("--train-parquet", required=True)
    p.add_argument("--val-parquet", required=True)
    p.add_argument("--hot-parquet", default=None)
    p.add_argument("--hot-val-parquet", default=None)
    p.add_argument("--hot-passes", type=float, default=4.0, help="Số lượt qua dữ liệu nóng trong cả lượt train")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=float, default=1.0, help="Số epoch golden (được phép lẻ)")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--brain-rounds", type=int, default=2, choices=[2, 3])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--wm-frac", type=float, default=0.25, help="Phần mẫu chạy thêm nhánh world model")
    p.add_argument("--wm-weight", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--new-lr-mult", type=float, default=5.0, help="LR của vòng lặp Brain và head WDL so với phần đã train")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-rust", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-backend", default="inductor", help="aot_eager: để test trên máy không có Triton")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-batches", type=int, default=40)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=3003)
    return p.parse_args()


def load_base(path: str, rounds: int, device):
    """Model G3 từ checkpoint cũ: chỉ các tham số mới được phép thiếu, và chúng không đổi đầu ra ở bước 0."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = WorldModelConfig(**{**ck["cfg"], "brain_rounds": rounds, "use_wdl": True})
    cfg.rollout_k = cfg.offpv_k = 6
    model = ChessWorldModelV4(cfg)
    if ck["cfg"].get("brain_rounds", 1) == rounds and ck["cfg"].get("use_wdl"):
        model.load_state_dict(ck["model"])
    else:
        miss, unexp = model.load_state_dict(ck["model"], strict=False)
        bad = [k for k in miss if not k.startswith(NEW_KEYS)]
        if bad or unexp:
            raise SystemExit(f"LỖI: checkpoint gốc không khớp: thiếu {bad[:5]}, thừa {list(unexp)[:5]}")
    model.to(device)
    ema_enc = EMAEncoder(model.encoder, decay=0.996).to(device)
    ema_enc.load_state_dict(ck["ema_encoder"])
    return model, ema_enc, cfg


@torch.no_grad()
def evaluate_play(model, loader, device, amp_dtype, use_amp, rounds: int, max_batches: int):
    """Từng vòng Brain trên thế gốc VAL: trùng PV1, regret của nước argmax hợp lệ, |sai số value|, |sai số E[WDL]|."""
    model.eval()
    tot, n = torch.zeros(rounds, 4, device=device), 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        b = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_play(b["sq_feats_all"][:, 0], b["rule_feats_all"][:, 0], rounds)
        legal = unpack_legal_mask_torch(b["legal_masks_packed"][:, 0]) > 0
        mask, p = b["soft_q_mask"].bool(), b["soft_q_win_probs"].float()
        best = p.masked_fill(~mask, -1.0).max(-1).values
        worst = p.masked_fill(~mask, 2.0).min(-1).values
        y = cp_to_win_prob(b["eval_cp"], b["is_mate"])
        w = wdl_target(b["eval_cp"], b["is_mate"], b["square_targets"][:, 0])
        for r in range(rounds):
            a = out["policy_logits"][r].float().masked_fill(~legal, -1e9).argmax(-1)
            hit = (b["soft_q_actions"] == a[:, None]) & mask
            mine = torch.where(hit.any(-1), (p * hit).sum(-1), worst)
            v = model.heads.value_head.expected_win_prob(out["value_logits"][r]).float()
            e = model.heads.wdl_head.expected_score(out["wdl_logits"][r])
            tot[r] += torch.stack([(a == b["pv_actions"][:, 0]).float().sum(), (best - mine).sum(), (v - y).abs().sum(),
                                   (e - w[:, 0] - 0.5 * w[:, 1]).abs().sum()])
        n += p.shape[0]
    model.train()
    return (tot / max(1, n)).tolist() if n else None


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("GPU này không hỗ trợ bf16: dùng A100 hoặc L4")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    B, R = args.batch_size, args.brain_rounds
    eff = B * args.grad_accum
    n_rows, n_hot = count_rows(args.train_parquet), count_rows(args.hot_parquet) if args.hot_parquet else 0
    total = args.max_steps or math.ceil(args.epochs * n_rows / eff)
    hot_bs = min(B // 4, max(1, round(n_hot * args.hot_passes / (total * args.grad_accum)))) if n_hot else 0
    golden_bs = B - hot_bs
    per_epoch = max(1, n_rows // (golden_bs * args.grad_accum))
    warmup = min(args.warmup_steps, max(1, total // 10))
    wm_rows = max(1, int(B * args.wm_frac))

    model, ema_enc, cfg = load_base(args.init_from, R, device)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, fused=use_amp)
    # Tham số mới (khởi tạo 0 / ngẫu nhiên) học nhanh hơn phần đã train: tách thành nhóm LR riêng
    fresh = {id(p) for n, p in model.named_parameters() if n.startswith(NEW_KEYS)}
    for pg in opt.param_groups[:]:
        new = [p for p in pg["params"] if id(p) in fresh]
        pg["params"] = [p for p in pg["params"] if id(p) not in fresh]
        pg["mult"] = 1.0
        if new:
            opt.add_param_group({"params": new, "weight_decay": pg["weight_decay"], "mult": args.new_lr_mult})
    avg_model = copy.deepcopy(model).eval().requires_grad_(False)
    crit = Phase1LossV4(cfg).to(device)
    step = 0
    latest = os.path.join(args.out_dir, "ckpt_latest.pt")
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        if ck["total_steps"] != total:
            print(f"Lưu ý: lịch cũ {ck['total_steps']} bước, giờ là {total} bước => LR theo lịch mới", flush=True)
        model.load_state_dict(ck["raw_model"])
        avg_model.load_state_dict(ck["model"])
        ema_enc.load_state_dict(ck["ema_encoder"])
        opt.load_state_dict(ck["optimizer"])
        step = int(ck["step"])
        del ck
        print(f"Tiếp tục từ bước {step}", flush=True)

    pc = model.count_parameters()
    print(f"G3: {pc['total'] / 1e6:.2f}M tham số | Brain {R} vòng | {total:,} bước x {eff} mẫu ({args.epochs} epoch của {n_rows:,}) | "
          f"batch {golden_bs} golden + {hot_bs} nóng ({n_hot:,} mẫu nóng) | world model {wm_rows}/{B} mẫu", flush=True)

    avg_p = [p.data for p in avg_model.parameters()]
    raw_p = [p.data for p in model.parameters()]
    play_fwd, wm_fwd, ema_fwd = model.forward_play, model, ema_enc
    if args.compile:
        play_fwd, wm_fwd, ema_fwd, crit_c = (torch.compile(f, backend=args.compile_backend)
                                             for f in (model.forward_play, model, ema_enc, crit))
        import torch._dynamo as _dynamo
        for k in ("recompile_limit", "cache_size_limit"):
            if hasattr(_dynamo.config, k):
                setattr(_dynamo.config, k, 64)
    else:
        crit_c = crit

    def make_ds(path, bs, **kw):
        return ChessWorldModelParquetDataset(path, batch_size=bs, rollout_k=cfg.rollout_k, offpv_k=cfg.offpv_k,
                                             max_soft_q=cfg.max_soft_q_moves, use_rust=not args.no_rust, **kw)

    epoch = step // per_epoch
    ds = make_ds(args.train_parquet, golden_bs, shuffle_row_groups=True, seed=args.seed,
                 skip_batches=(step - epoch * per_epoch) * args.grad_accum)
    if hot_bs:
        ds = MixedParquetDataset(ds, make_ds(args.hot_parquet, hot_bs, shuffle_row_groups=True, seed=args.seed + 1,
                                             shard_by_worker=False), hot_seed=step)
    loader = DataLoader(ds, batch_size=None, num_workers=args.num_workers, pin_memory=use_amp)
    vals = []
    for tag, path in (("VAL", args.val_parquet), ("VAL-NÓNG", args.hot_val_parquet)):
        if path:
            vals.append((tag, DataLoader(make_ds(path, B, shuffle_row_groups=False, max_batches=args.val_batches),
                                         batch_size=None, num_workers=1, pin_memory=use_amp)))
    log_path = os.path.join(args.out_dir, "train_log.jsonl")

    def run_val():
        for tag, vl in vals:
            m = evaluate_play(avg_model, vl, device, amp_dtype, use_amp, R, args.val_batches)
            if m is None:
                continue
            for r, (top1, reg, mae, wm) in enumerate(m):
                print(f"  >>> {tag} @ {step} | nghĩ {r + 1} vòng: đúng nước 1 {top1:.2%} | regret {reg:.4f} | sai số value {mae:.4f} "
                      f"| sai số WDL {wm:.4f}", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "set": tag, "rounds": m}) + "\n")
        wm = evaluate(avg_model, ema_enc, crit, vals[0][1], device, amp_dtype, use_amp, cfg.rollout_k, args.val_batches // 4)
        avg_model.eval()
        if wm:
            print(f"  >>> World model @ {step}: bàn cờ đúng sau 1 nước {wm['val_exact_board_t1']:.2%}, sau 6 nước "
                  f"{wm['val_exact_board_t6']:.2%}", flush=True)

    def save(path, final=False):
        d = {"version": "g3", "step": step, "epoch": 0, "cfg": cfg.__dict__, "model": avg_model.state_dict(),
             "ema_encoder": ema_enc.state_dict(), "total_steps": total}
        if not final:
            d.update(raw_model=model.state_dict(), optimizer=opt.state_dict())
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)

    if step == 0:
        run_val()
    model.train()
    run, run_n, micro, bad, t0 = {}, 0, 0, 0, time.time()
    while step < total:
        ds.set_epoch(epoch)
        n_seen = 0
        for batch in loader:
            n_seen += 1
            b = move_batch(batch, device)
            rounds = 2 if R == 2 or random.random() < 0.7 else 3
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pos = play_positions(b, cfg)
                loss, log = play_loss(play_fwd(pos["sq"], pos["rule"], rounds), pos, b, cfg)
            (loss / args.grad_accum).backward()  # backward riêng từng nhánh: đỉnh VRAM = nhánh lớn hơn, không phải tổng
            del pos
            at = (torch.arange(wm_rows, device=device) + random.randrange(B)) % B
            w = {k: v[at] for k, v in b.items()}
            ts = random.randint(1, cfg.rollout_k)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = wm_fwd(w["sq_feats_all"][:, 0], w["rule_feats_all"][:, 0], w["pv_actions"],
                             off_pv_actions=w["off_pv_actions"], brain_picks=sample_brain_picks(w, cfg.rollout_k, cfg.offpv_k))
                with torch.no_grad():
                    z = ema_fwd(w["sq_feats_all"][:, ts], w["rule_feats_all"][:, ts])
                wl = crit_c(out, w, ema_z_target=z, ema_step_idx=ts,
                            tactical_scale=torch.tensor(cfg.tactical_min_scale, device=device))
            (args.wm_weight * wl["total"] / args.grad_accum).backward()
            for k, v in {**log, "wm": wl["total"].detach(), "square": wl["square"]}.items():
                s, c = run.get(k, (0.0, 0))
                run[k] = (s + v.float(), c + 1)
            micro += 1
            if micro % args.grad_accum:
                continue

            lr = get_lr(step, warmup, total, args.lr, args.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr * pg["mult"]
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
            ema_enc.update(model.encoder)
            step += 1
            run_n += 1

            if step % args.log_every == 0:
                dt = time.time() - t0
                a = {k: float(s) / c for k, (s, c) in run.items()}
                if not math.isfinite(sum(a.values())):
                    raise SystemExit(f"LỖI: loss không hữu hạn ở bước {step}: {a}")
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if use_amp else 0
                print(f"[Bước {step:6d}/{total}] lr={lr:.1e} | {run_n * eff / dt:6.0f} mẫu/s | còn ~{(total - step) * dt / run_n / 3600:.1f} giờ | "
                      f"pol {a['pol1']:.3f}->{a['pol2']:.3f} | val {a['val1']:.3f}->{a['val2']:.3f} | wdl {a['wdl2']:.3f} | "
                      f"wm {a['wm']:.3f} sq {a['square']:.4f} | VRAM {mem:.1f}GB", flush=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "lr": lr, **a}) + "\n")
                run, run_n, t0 = {}, 0, time.time()
            if step % args.save_every == 0:
                save(latest)
                t0 += 0 if run_n else time.time() - t0
            if step % args.val_every == 0 and step < total:
                run_val()
                model.train()
                run, run_n, t0 = {}, 0, time.time()
            if step >= total:
                break
        if n_seen == 0:
            raise SystemExit("LỖI: loader không trả batch nào")
        epoch += 1
        ds.skip_batches = 0

    run_val()
    save(os.path.join(args.out_dir, "ckpt_g3_final.pt"), final=True)
    print(f"Train G3 xong: {os.path.join(args.out_dir, 'ckpt_g3_final.pt')}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError as e:
        print(f"HẾT VRAM: {str(e)[:300]}", flush=True)
        raise SystemExit(3)  # g3_pipeline.py hạ batch một nửa rồi chạy tiếp
    except Exception as e:
        if not type(e).__module__.startswith(("torch._dynamo", "torch._inductor")):
            raise
        print(f"torch.compile HỎNG: {type(e).__name__}: {str(e)[:500]}", flush=True)
        raise SystemExit(4)  # g3_pipeline.py chạy lại không compile
