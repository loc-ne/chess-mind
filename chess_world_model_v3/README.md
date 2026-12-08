# Chess World Model v3 Final (Phase 1 Pretraining)

Full production codebase for training and verifying **Chess World Model v3 Final** ($K=6$ half-move latent rollout) on your 10M Stockfish trajectory dataset before advancing to Phase 2 (RL / Latent MCTS).

## Architecture Highlights
- **72 Tensor-Core-Aligned Tokens:** `64` board squares + `1` `[RULE]` token + `7` `[REG]` tactical register tokens.
- **Dynamic Geometric Attention Bias (GAB):** 18 chess geometric relation planes dynamically modulated by current board state.
- **Action-Localized Gated Dynamics ($g_\theta$):** Purely conditioned on canonical Action ID `(u, v, promo)` with `src -> dst` physical piece copy shortcut, Asymmetric GLU, RMSNorm, and Latent Jitter Noise.
- **Exact Perspective Involution ($\Pi_{\text{flip}} \circ S$):** 0-parameter vertical flip + channel swap (`me <-> opp`) preserving residual connections across half-moves.
- **Spatial Bilinear-to-1858 Gather Head:** Exact 1,858 canonical action space for both Policy and bitpacked Legal Mask.
- **HL-Gauss Distributional Value Head:** 64-bin Win-Probability Cross-Entropy.
- **Explicit Tactical-Graph Supervision:** Bitboard Attack/Defense/Pin/Hanging auxiliary maps (0 inference cost).
- **Off-PV Counterfactual Branch + Sampled EMA Anti-Drift:** Prevents OOD collapse for Phase 2 RL while cutting EMA overhead by ~5x.

---

## Step-by-Step Workflow on Kaggle

### Step 1: Global Shuffle & 98/2 Split with DuckDB
Run right after your Rust scraper finishes `chess_wm_10m.parquet`:
```bash
python scripts/shuffle_split_duckdb.py \
    --input /kaggle/working/chess_wm_10m.parquet \
    --out-dir /kaggle/working/dataset_split \
    --val-ratio 0.02
```

### Step 2: Build the Rust PyO3 DataLoader (Recommended, ~20x faster CPU)
```bash
pip install maturin pyarrow duckdb python-chess
cd rust_loader && maturin develop --release && cd ..
```
*(If you skip this step, `chess_wm/dataset.py` automatically falls back to `python-chess`.)*

### Step 3: Train Phase 1
**On Kaggle GPU (T4 / 2xT4) — 60M Sweet-Spot preset:**
```bash
python train_phase1.py \
    --train-parquet /kaggle/working/dataset_split/train_wm.parquet \
    --val-parquet   /kaggle/working/dataset_split/val_wm.parquet \
    --preset 60m \
    --batch-size 64 \
    --grad-accum 4 \
    --lr 3e-4 \
    --precision fp16 \
    --num-workers 2 \
    --out-dir /kaggle/working/checkpoints_v3
```

**On Kaggle TPU (`bf16`) — 60M or 100M preset:**
```bash
XLA_USE_BF16=1 python train_phase1.py \
    --train-parquet /kaggle/working/dataset_split/train_wm.parquet \
    --val-parquet   /kaggle/working/dataset_split/val_wm.parquet \
    --preset 100m \
    --batch-size 128 \
    --grad-accum 2 \
    --lr 4e-4 \
    --tpu \
    --num-workers 4 \
    --out-dir /kaggle/working/checkpoints_v3
```

### Step 4: Phase 1 Acceptance Suite (Nghiệm thu trước khi sang Phase 2)
```bash
python eval_rollout.py \
    --checkpoint /kaggle/working/checkpoints_v3/ckpt_phase1_final.pt \
    --val-parquet /kaggle/working/dataset_split/val_wm.parquet \
    --max-batches 100
```

**Ngưỡng nghiệm thu đạt chuẩn để sang Phase 2 (RL):**
- `Exact Board Acc (t=1)` $\ge$ **99.5%** và `Exact Board Acc (t=6)` $\ge$ **95.0%** (Per-Square Acc $\ge$ **99.8%**)
- `Off-PV Counterfactual Exact Board Acc` $\ge$ **97.0%**
- `Root Policy Top-1 (t=0)` $\ge$ **50–58%** (Stockfish depth 32 PV) và `Top-5` $\ge$ **85%+**
- `Legal Mask F1` $\ge$ **99.0%**
- `Root Value Win-Prob MAE` $\le$ **0.05**
