# Chess World Model v4.1 Final (20M Multi-PV + Soft-Q + Batched MCTS)

Complete production codebase for **Chess World Model v4.1 Final**, resolving every bottleneck audited from v3 and initial v4 drafts:

## What Is Fixed & Finalized in v4.1 Final
1. **Zero Dead Input Channels in Frozen Encoder**:
   - Tier 1 `Encoder` uses clean **19-ch square & 16-ch `[RULE]`** inputs (100% populated by Lichess 4-field FENs).
   - 50-move & 3-fold draw rules are enforced exactly at the MCTS/Arena level and optionally injected via a **Zero-Init 3-dim `history_proj`** inside unlocked **Tier 3 `ReasoningBrain`** during Phase 2 RL.
2. **2-Pass Rust Dataset Builder (`rust/chess_wm_builder`)**:
   - **Pass 1**: Exact Zobrist deduplication, **short Mate-in-1..5 preservation** (`pv_len` dynamic masking), stratified phase quotas (15% opening / 55% middlegame / 30% endgame), Multi-PV Top-5 Soft-Q extraction, `cliff_delta_v`, and deterministic `val_wm.parquet` split.
   - **Pass 2**: **1-Ply Human Blunder Mining** (~1.5M–2M real human blunders mined free from the 20M Zobrist table) + **0% 1-Ply Train/Val Leakage Guard**.
3. **High-Speed Rust PyO3 DataLoader (`rust/chess_wm_loader`)**:
   - Compiled `maturin` + `rayon` + `shakmaty` crate streaming v4.1 Parquet row groups directly into zero-copy NumPy arrays (with full `python-chess` fallback).
4. **Multi-PV Soft-Q Policy Distillation (`chess_wm/losses.py`)**:
   - Replaces hard One-Hot CE at root $t=0$ with temperature-scaled Soft-Q over Stockfish Multi-PV + mined human blunders (reduces identically to One-Hot when Single-PV).
5. **Terminal-Aware VoC Inference + Recall Calibrator (`model.py`, `scripts/calibrate_voc.py`)**:
   - `infer_voc()` checks `term_logits` at every latent ply, freezes terminal beams at exact checkmate/draw values, and ranks by **final leaf value** (no diluted averaging).
   - `scripts/calibrate_voc.py` sweeps thresholds on `val_wm.parquet` to lock in **Recall $\ge 95\%$** on sharp positions.
6. **GPU-Batched Parallel Latent MCTS (`chess_wm/mcts.py`, `train_phase2.py`)**:
   - `BatchedLatentMCTS` runs 32–64 self-play games simultaneously in lockstep with a single `[B, 72, D]` GPU call per simulation step (15–40x faster Phase 2 RL).

## Presets
| Preset | Total Params | Encoder | Dynamics | Reasoning Brain | Heads | Target Dataset |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `compact` | **21.09M** | 7.47M | 6.99M | 6.09M (28.9%) | 0.55M | Fast T4 / L4 prototype |
| `pro` | **38.51M** | 13.76M | 12.59M | 11.24M (29.2%) | 0.93M | **20M Multi-PV (Sweet-Spot)** |
| `frontier` | **75.42M** | 27.16M | 24.36M | 22.21M (29.4%) | 1.69M | 30M–40M Multi-PV |

## Quickstart
```bash
# 1. Verify environment & run full 10-point unit test suite
pip install -r requirements.txt
python tests/test_v4_smoke.py

# 2. Build Rust 2-Pass Builder & PyO3 DataLoader
cd rust/chess_wm_builder && cargo build --release && cd ../..
cd rust/chess_wm_loader && pip install maturin && maturin develop --release && cd ../..

# 3. Extract 20M Multi-PV Train Shards + Leakage-Free Val Set
python scripts/download_20m_shards.py

# 4. Phase 1 Pretraining
python train_phase1.py \
  --train-parquet /content/drive/MyDrive/chess_wm_v4_1_shards_20m/train \
  --val-parquet   /content/drive/MyDrive/chess_wm_v4_1_shards_20m/val_wm.parquet \
  --preset pro --rollout-k 6 --offpv-k 6 \
  --batch-size 128 --grad-accum 8 --lr 3e-4 --precision bf16 \
  --out-dir ./ckpt_v4_1_pro

# 5. Calibrate VoC Thresholds (Recall >= 95% on sharp positions)
python scripts/calibrate_voc.py \
  --ckpt ./ckpt_v4_1_pro/ckpt_v4_phase1_final.pt \
  --val-parquet /content/drive/MyDrive/chess_wm_v4_1_shards_20m/val_wm.parquet \
  --out-json voc_calibrated.json

# 6. Phase 2 Batched Parallel RL (Frozen Enc+Dyn, Unlocked ReasoningBrain)
python train_phase2.py \
  --phase1-ckpt ./ckpt_v4_1_pro/ckpt_v4_phase1_final.pt \
  --parallel-games 32 --batches-per-iter 2 --mcts-sims 32 \
  --lr 1.5e-5 --kl-coef 0.05 --kl-target 0.04 \
  --out-dir ./ckpt_v4_1_phase2

# 7. Fair Arena Evaluation
python eval_arena.py \
  --ckpt-a ./ckpt_v4_1_phase2/ckpt_phase2_iter_10.pt --mode-a voc --voc-config-a voc_calibrated.json \
  --ckpt-b ./ckpt_v4_1_pro/ckpt_v4_phase1_final.pt --mode-b 0-search \
  --games 50
```
