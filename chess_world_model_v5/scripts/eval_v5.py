"""
[AK, AJ, J] Comprehensive V5 Checkpoint Evaluator:
  - Leela Val (--val): ce_policy, top1, ce_wdl
  - Hot Stockfish MultiPV (.parquet/.npz, --hot): regret, tail05, tail10 [AJ], out_top3 [AK], top1, val_mae
  - Counterfactual Pairs (.npz, --pairs-val) [J]: cf_delta_mae, cf_sign_acc
  - Inference latency: ms / 1024 positions
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_v5.chess_ops import extract_all_batch  # noqa: E402
from chess_v5.config import V5Config  # noqa: E402
from chess_v5.features import build_features, cp_to_win_prob  # noqa: E402
from chess_v5.golden import GoldenMultiPVStream  # noqa: E402
from chess_v5.model import ChessModelV5  # noqa: E402
from chess_v5.t80 import unpack_ctx  # noqa: E402


@torch.no_grad()
def eval_leela_val(model: ChessModelV5, val_path: str, cfg: V5Config, dev: torch.device, max_rows: int = 10_000) -> Dict[str, float]:
    arr = np.load(val_path)[:max_rows]
    raw = torch.from_numpy(np.ascontiguousarray(arr.view(np.uint8).reshape(len(arr), -1)))
    bs = 256
    pol_s, wdl_s, top_s, n = 0.0, 0.0, 0.0, 0
    for i in range(0, len(raw), bs):
        b = unpack_ctx(raw[i:i + bs].to(dev))
        ext = extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False, device=dev)
        b.update(ext)
        sq_cur, sq_hist, rule = build_features(
            b["board"], b["castling"], b["ep"], b["check"],
            hist_boards=b.get("hist_boards") if cfg.use_history else None,
            rep_bits=b.get("rep_bits") if cfg.use_history else None,
            nhist=b.get("nhist") if cfg.use_history else None,
        )
        out = model(
            sq_cur, rule,
            sq_hist=sq_hist if cfg.use_history else None,
            atk_bits=b.get("atk_bits") if cfg.use_attack_bias else None,
            move_aid=b.get("move_aid") if cfg.use_move_reasoning else None,
            move_src=b.get("move_src") if cfg.use_move_reasoning else None,
            move_dst=b.get("move_dst") if cfg.use_move_reasoning else None,
            move_mask=b.get("move_mask") if cfg.use_move_reasoning else None,
            move_feats=b.get("move_feats") if cfg.use_move_reasoning else None,
        )
        logp = F.log_softmax(out["policy_logits"].float(), dim=-1)
        sa = b["aids"].clamp(min=0)
        va = (b["aids"] >= 0).float()
        pol_s += float((-(b["pi"] * logp.gather(1, sa) * va).sum(-1)).sum())
        wdl_s += float((-(b["wdl"] * F.log_softmax(out["wdl_logits"].float(), -1)).sum(-1)).sum())
        top_s += float((out["policy_logits"].argmax(-1) == b["aids"][:, 0]).float().sum())
        n += len(b["board"])
    return {"ce_policy": pol_s / n, "ce_wdl": wdl_s / n, "top1": top_s / n}


@torch.no_grad()
def eval_hot_multipv(
    model: ChessModelV5,
    hot_path: str,
    cfg: V5Config,
    dev: torch.device,
    max_positions: int = 50_000,
    bs: int = 256,
) -> Dict[str, float]:
    """[AK, AJ] Evaluate prior regret, tail05/tail10, out_top3, top1, and HLGauss val_mae on Stockfish MultiPV."""
    stream = GoldenMultiPVStream(hot_path, batch_size=bs, shuffle=False)
    reg_s, t05_s, t10_s, out3_s, top1_s, vmae_s, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for b in stream.iter_batches(max_positions=max_positions):
        b = {k: v.to(dev) for k, v in b.items()}
        ext = extract_all_batch(b["board"], b["flags"], b["ep"], max_moves=256, with_concepts=False, device=dev)
        b.update(ext)
        sq_cur, sq_hist, rule = build_features(b["board"], b["castling"], b["ep"], b["check"])
        out = model(
            sq_cur, rule,
            sq_hist=sq_hist if cfg.use_history else None,
            atk_bits=b.get("atk_bits") if cfg.use_attack_bias else None,
            move_aid=b.get("move_aid") if cfg.use_move_reasoning else None,
            move_src=b.get("move_src") if cfg.use_move_reasoning else None,
            move_dst=b.get("move_dst") if cfg.use_move_reasoning else None,
            move_mask=b.get("move_mask") if cfg.use_move_reasoning else None,
            move_feats=b.get("move_feats") if cfg.use_move_reasoning else None,
        )

        # Build legal 1858 mask from Rust move_aid & move_mask (scatter_add_ preserves aid=0 under padding)
        B = len(b["board"])
        legal_cnt = torch.zeros((B, 1858), dtype=torch.int16, device=dev)
        legal_cnt.scatter_add_(1, b["move_aid"].clamp(0, 1857), b["move_mask"].to(torch.int16))
        legal_1858 = legal_cnt > 0
        lg = out["policy_logits"].float().masked_fill(~legal_1858, -1e9)
        a_pred = lg.argmax(dim=-1)

        mask = b["soft_q_mask"].bool()
        acts = b["soft_q_actions"]
        winp = b["soft_q_win_probs"].float()
        best_v = winp.masked_fill(~mask, -1.0).max(dim=-1).values
        worst_v = winp.masked_fill(~mask, 2.0).min(dim=-1).values
        hit = (acts == a_pred.unsqueeze(-1)) & mask
        pred_v = torch.where(hit.any(dim=-1), (winp * hit.float()).sum(dim=-1), worst_v)
        reg = (best_v - pred_v).clamp(min=0.0)

        best_a = acts.gather(1, winp.masked_fill(~mask, -1.0).argmax(dim=-1, keepdim=True))
        out3 = ~(lg.topk(3, dim=-1).indices == best_a).any(dim=-1)

        v_true = cp_to_win_prob(b["eval_cp"], b["is_mate"])
        v_pred = model.value_head.expected_win_prob(out["value_logits"])

        reg_s += float(reg.sum())
        t05_s += float((reg >= 0.05).float().sum())
        t10_s += float((reg >= 0.10).float().sum())
        out3_s += float(out3.float().sum())
        top1_s += float((a_pred == b["pv1"]).float().sum())
        vmae_s += float((v_pred - v_true).abs().sum())
        n += B

    n = max(1, n)
    return {
        "regret": reg_s / n,
        "tail05": t05_s / n,
        "tail10": t10_s / n,
        "out_top3": out3_s / n,
        "hot_top1": top1_s / n,
        "val_mae": vmae_s / n,
    }


@torch.no_grad()
def eval_counterfactuals(model: ChessModelV5, pairs_path: str, cfg: V5Config, dev: torch.device, bs: int = 256) -> Dict[str, float]:
    d = np.load(pairs_path)
    b1_all = torch.from_numpy(d["board1"])
    f1_all = torch.from_numpy(d["flags1"])
    e1_all = torch.from_numpy(d["ep1"])
    b2_all = torch.from_numpy(d["board2"])
    f2_all = torch.from_numpy(d["flags2"])
    e2_all = torch.from_numpy(d["ep2"])
    v1_all = torch.from_numpy(d["v1"]).float()
    v2_all = torch.from_numpy(d["v2"]).float()

    def _pred_v(b_cpu, f_cpu, e_cpu):
        preds = []
        for i in range(0, len(b_cpu), bs):
            b = b_cpu[i:i + bs].to(dev)
            f = f_cpu[i:i + bs].to(dev)
            e = e_cpu[i:i + bs].to(dev)
            cast = torch.stack([(f >> k) & 1 for k in range(4)], dim=-1)
            chk = (f >> 4) & 1
            ext = extract_all_batch(b, f, e, max_moves=256, with_concepts=False, device=dev)
            sq_cur, sq_hist, rule = build_features(b, cast, e, chk)
            out = model(
                sq_cur, rule,
                sq_hist=sq_hist if cfg.use_history else None,
                atk_bits=ext.get("atk_bits") if cfg.use_attack_bias else None,
                value_only=True,
            )
            w = F.softmax(out["wdl_logits"].float(), dim=-1)
            preds.append((w[:, 0] + 0.5 * w[:, 1]).cpu())
        return torch.cat(preds, dim=0)

    p1 = _pred_v(b1_all, f1_all, e1_all)
    p2 = _pred_v(b2_all, f2_all, e2_all)
    dv_pred = p1 - p2
    dv_true = v1_all - v2_all
    mae = float((dv_pred - dv_true).abs().mean())
    pos = dv_true.abs() >= 0.20
    sign_acc = float(((dv_pred[pos] * dv_true[pos]) > 0).float().mean()) if pos.any() else 1.0
    return {"cf_delta_mae": mae, "cf_sign_acc": sign_acc}


@torch.no_grad()
def measure_latency(model: ChessModelV5, cfg: V5Config, dev: torch.device, bs: int = 256, reps: int = 10) -> float:
    sq_cur = torch.rand(bs, 64, cfg.in_square_dim, device=dev)
    sq_hist = torch.rand(bs, 64, cfg.in_hist_dim, device=dev) if cfg.use_history else None
    rule = torch.rand(bs, cfg.in_rule_dim, device=dev)
    atk = torch.zeros(bs, cfg.n_atk_channels, 64, dtype=torch.int64, device=dev) if cfg.use_attack_bias else None
    M = 36
    m_aid = torch.zeros(bs, M, dtype=torch.long, device=dev)
    m_src = torch.zeros(bs, M, dtype=torch.long, device=dev)
    m_dst = torch.ones(bs, M, dtype=torch.long, device=dev)
    m_msk = torch.ones(bs, M, dtype=torch.bool, device=dev)
    m_fts = torch.rand(bs, M, cfg.move_feat_dim, device=dev)

    for _ in range(3):
        model(sq_cur, rule, sq_hist=sq_hist, atk_bits=atk, move_aid=m_aid, move_src=m_src, move_dst=m_dst, move_mask=m_msk, move_feats=m_fts)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        model(sq_cur, rule, sq_hist=sq_hist, atk_bits=atk, move_aid=m_aid, move_src=m_src, move_dst=m_dst, move_mask=m_msk, move_feats=m_fts)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / reps
    return dt * (1024.0 / bs) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--val", default="")
    ap.add_argument("--hot", default="", help="Glob parquet or .npz of Stockfish MultiPV hot set")
    ap.add_argument("--pairs-val", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = V5Config(**ck["cfg"])
    model = ChessModelV5(cfg).to(dev).eval()
    model.load_state_dict(ck["model"], strict=False)

    res: Dict[str, float] = {"ms_per_1024": measure_latency(model, cfg, dev)}
    if args.val:
        res.update(eval_leela_val(model, args.val, cfg, dev))
    if args.hot:
        res.update(eval_hot_multipv(model, args.hot, cfg, dev))
    if args.pairs_val:
        res.update(eval_counterfactuals(model, args.pairs_val, cfg, dev))
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
