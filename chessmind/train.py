"""Training from scratch.

    python -m chessmind.train --config configs/base.toml --data data/train --val data/val.npy --name base

Every [train] entry of the config file can be overridden on the command line, e.g. --steps 5000 --batch-size 1024.
Interrupted runs resume from the last checkpoint and see exactly the data they would have seen.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import threading
import time
import tomllib
from dataclasses import asdict, dataclass, fields

import torch

from .checkpoint import save
from .config import ABLATIONS, ModelConfig, make_config
from .data import batch_stream, discover_shards, load_rows
from .evaluate import evaluate
from .losses import LossSuite
from .model import ChessMindNet
from .optim import MuonAdamW, wsd_lr_scale
from .pipeline import Prefetcher, compute_loss


@dataclass
class TrainConfig:
    steps: int = 90_000
    stop_after: int = 0  # end early but keep the schedule of `steps`, for ablations; 0 = run to the end
    batch_size: int = 2048
    positions: int = 256_000_000  # size of the training pool
    lr_muon: float = 5e-3
    lr_adam: float = 5e-4
    weight_decay: float = 0.05
    muon_weight_decay: float = 0.01
    lr_decay_shape: str = "sqrt"  # shape of the final decay: "sqrt" or "cos"
    lr_decay_frac: float = 0.2  # fraction of the run spent decaying
    lr_final: float = 0.01  # final learning rate relative to the peak
    ema: float = 0.999
    q_mix: float = 0.9  # value target: q_mix * search value + (1 - q_mix) * game result
    w_mirror: float = 0.08
    bellman_start: float = 0.15
    prioritise_hard: bool = False
    seed: int = 1
    data_seed: int = 91
    val_positions: int = 50_000
    val_every: int = 5_000
    save_every: int = 1_000
    log_every: int = 100
    in_ram_gb: float = 24.0
    workers: int = 5
    compile: bool = True


def policy_weight(cfg: ModelConfig, step: int, total: int, lr_scale: float, decay_frac: float) -> float:
    """1 for most of the run, then rises to cfg.final_policy_weight while the learning rate falls."""
    if step < total * (1.0 - decay_frac):
        return 1.0
    return 1.0 + (cfg.final_policy_weight - 1.0) * (1.0 - lr_scale)


class GradientGuard:
    """Skips steps with non-finite gradients without ever making the CPU wait for the GPU.

    The optimizer receives the check as a GPU tensor and turns the step into a no-op by itself; the verdict
    is read one
    step later, when it is already available.
    """

    def __init__(self, opt: MuonAdamW, patience: int = 20):
        self.opt, self.patience, self.pending, self.bad = opt, patience, [], 0

    def step(self, grad_norm: torch.Tensor):
        """Runs the optimizer. Returns the previous step's gradient norm, if known and finite."""
        grad_norm = grad_norm.detach()
        self.opt.ok = torch.isfinite(grad_norm)
        self.opt.step()
        event = torch.cuda.Event() if grad_norm.is_cuda else None
        self.pending.append((grad_norm.to("cpu", non_blocking=True), event))
        if event is not None:
            event.record()
        if len(self.pending) < 2:
            return None
        value, event = self.pending.pop(0)
        if event is not None:
            event.synchronize()
        if math.isfinite(float(value)):
            self.bad = 0
            return float(value)
        self.bad += 1
        self.opt.rewind_step_count()
        print(f"  non-finite gradient, step skipped ({self.bad} in a row)", flush=True)
        if self.bad >= self.patience:
            raise SystemExit(f"non-finite gradients for {self.patience} consecutive steps")
        return None


def train(model_cfg: ModelConfig, tc: TrainConfig, data_dirs, val_path: str, out_dir: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise SystemExit("training needs a GPU with native bfloat16")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    cast = (lambda: torch.autocast("cuda", torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(tc.seed)
    model = ChessMindNet(model_cfg).to(device)
    ema = model.ema_copy()
    model.sorted_path = ema.sorted_path = True
    opt = MuonAdamW(
        model,
        lr_muon=tc.lr_muon,
        lr_adam=tc.lr_adam,
        weight_decay=tc.weight_decay,
        muon_weight_decay=tc.muon_weight_decay,
        width_mult=model_cfg.width_mult,
    )
    criterion = LossSuite(prioritise_hard=tc.prioritise_hard, bellman_start=tc.bellman_start).to(device)
    guard, params, ema_params = GradientGuard(opt), list(model.parameters()), list(ema.parameters())

    shards = discover_shards(data_dirs, tc.positions)
    val_rows = torch.from_numpy(load_rows(val_path, tc.val_positions))
    signature = {
        "model": model_cfg.to_dict(),
        "train": {k: v for k, v in asdict(tc).items() if k not in _RESUMABLE},
        "rows": shards.rows,
    }
    print(
        f"{model.count_parameters() / 1e6:.1f}M parameters ({model.count_parameters(True) / 1e6:.1f}M to play) | {shards.rows:,} positions | {tc.steps:,} steps",
        flush=True,
    )

    step, best, latest = 0, float("inf"), f"{out_dir}/ckpt_latest.pt"
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        if json.dumps(ck["signature"], sort_keys=True) != json.dumps(signature, sort_keys=True):
            raise SystemExit(f"{latest} was written by a run with different settings; choose another --name")
        model.load_state_dict(ck["raw"])
        ema.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}", flush=True)
    if tc.compile:
        # Batch and move-list sizes change from step to step; without dynamic shapes this would recompile forever.
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        model.compile_blocks()
        ema.compile_blocks()

    def validate() -> dict:
        nonlocal best
        m = evaluate(ema, val_rows, device, cast)
        if m["ce_policy"] < best:
            best = m["ce_policy"]
            meta = {"config": model_cfg.to_dict(), "step": step, "val": m}
            save({**meta, "model": ema.state_dict()}, f"{out_dir}/ckpt_best.pt")
            save({**meta, "model": ema.inference_state_dict()}, f"{out_dir}/ckpt_best_infer.pt")
        log({"step": step, "positions": step * tc.batch_size, "val": m})
        print(f"  >>> VAL @ {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        return m

    def log(record: dict) -> None:
        with open(f"{out_dir}/log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def checkpoint() -> None:
        state = {"signature": signature, "config": model_cfg.to_dict(), "step": step, "best": best}
        save({**state, "model": ema.state_dict(), "raw": model.state_dict(), "opt": opt.state_dict()}, latest)

    def lr_scale(s: int) -> float:
        return wsd_lr_scale(
            max(s, 0), tc.steps, decay_frac=tc.lr_decay_frac, min_ratio=tc.lr_final, shape=tc.lr_decay_shape
        )

    last = min(tc.steps, tc.stop_after or tc.steps)
    stop = threading.Event()
    raw = batch_stream(shards, tc.batch_size, step, tc.data_seed, stop, tc.in_ram_gb)
    prepare = dict(
        cfg=model_cfg,
        q_mix=tc.q_mix,
        total_steps=tc.steps,
        seed=tc.data_seed,
        w_bellman=criterion.w_bellman,
        bellman_start=tc.bellman_start,
        w_mirror=tc.w_mirror,
    )
    batches = iter(Prefetcher(raw, step, stop, pin=device.type == "cuda", workers=tc.workers, **prepare))

    model.train()
    running: dict = {}
    metrics, n, t0 = None, 0, time.time()
    try:
        while step < last:
            # Everything random is a function of the step, so a resumed run repeats an uninterrupted one
            torch.manual_seed(tc.seed * 1_000_003 + step)
            criterion.policy_scale = policy_weight(model_cfg, step - 1, tc.steps, lr_scale(step - 1), tc.lr_decay_frac)
            loss, logs = compute_loss(
                model, ema, criterion, next(batches), step, tc.steps, cast=cast, w_mirror=tc.w_mirror, device=device
            )
            loss.backward()
            opt.set_lr_scale(lr_scale(step))
            grad_norm = guard.step(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                decay = min(tc.ema, (1.0 + step) / (10.0 + step))
                torch._foreach_lerp_([p.data for p in ema_params], [p.data for p in params], 1.0 - decay)
            step, n = step + 1, n + 1
            if grad_norm is not None:
                logs["grad_norm"] = grad_norm
            for k, v in logs.items():
                running[k] = running.get(k, 0.0) + v

            if step % tc.log_every == 0 or step == last:
                mean = {k: float(v) / n for k, v in running.items()}
                if not all(math.isfinite(v) for v in mean.values()):
                    raise SystemExit(f"non-finite loss at step {step}: {mean}")
                speed = n * tc.batch_size / max(time.time() - t0, 1e-6)
                log({"step": step, "lr_scale": lr_scale(step - 1), "positions_per_second": round(speed, 1), **mean})
                print(
                    f"[{step:6d}/{tc.steps}] lr x{lr_scale(step - 1):.2f} | {speed:6.0f} pos/s | "
                    + " | ".join(f"{k} {mean[k]:.4f}" for k in ("policy", "wdl", "value", "top1") if k in mean),
                    flush=True,
                )
                running, n, t0 = {}, 0, time.time()
            if step % tc.val_every == 0 or step == last:
                metrics = validate()
                t0 = time.time()
            if step % tc.save_every == 0 or step == last:
                checkpoint()
    finally:
        stop.set()
    return metrics or validate()


# Settings that may change between a run and its continuation without changing the result
_RESUMABLE = {"stop_after", "val_every", "save_every", "log_every", "in_ram_gb", "workers", "compile", "val_positions"}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/base.toml")
    p.add_argument("--data", action="append", required=True, help="directory with train_*.npy shards (repeatable)")
    p.add_argument("--val", required=True, help="validation shard")
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--ablation", choices=sorted(ABLATIONS), help="switch groups of modules off")
    for f in fields(TrainConfig):
        kind = {"int": int, "float": float, "str": str}.get(f.type)
        flag = "--" + f.name.replace("_", "-")
        if kind:
            p.add_argument(flag, type=kind, dest=f.name)
        else:
            p.add_argument(flag, action=argparse.BooleanOptionalAction, dest=f.name)
    a = p.parse_args(argv)
    with open(a.config, "rb") as fh:
        file = tomllib.load(fh)
    overrides = {f.name: getattr(a, f.name) for f in fields(TrainConfig) if getattr(a, f.name) is not None}
    model = dict(file.get("model", {}))
    cfg = make_config(
        model.pop("preset", "base"),
        a.ablation or model.pop("ablation", "full"),
        **{k: v for k, v in model.items() if k != "ablation"},
    )
    train(cfg, TrainConfig(**{**file.get("train", {}), **overrides}), a.data, a.val, os.path.join(a.out, a.name))


if __name__ == "__main__":
    main()
