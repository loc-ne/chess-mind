# Chess World Model v3.1 (Phase 1 Pretraining — Rollout Curriculum Edition)

Production codebase for training and verifying **Chess World Model v3.1** on your 10M Stockfish trajectory dataset before advancing to Phase 2 (RL / Latent MCTS).

## What's New in v3.1
1. **Rollout Curriculum (`--rollout-k 1 -> 2 -> 6` + `--reset-optim`):** Prove `K=1` single-step dynamics first, then expand seamlessly to `K=2` and `K=6` without wasting GPU hours on early noisy rollouts.
2. **Special-Rule Evaluation Breakdown (`eval_rollout.py`):** Separately measures `Exact Board 64/64` and `Per-Sq Acc` for **Castling**, **En Passant**, **Promotion**, and **In-Check** transitions so average accuracy never hides rare-rule errors.
3. **Full Legal-Move Diagnostics:** Reports **Precision, Recall, F1, and False Negative Rate (FNR)** on both PV and Off-PV branches.
4. **Built-in K=1 Special-Rule Sanity Test (`scripts/sanity_test_special_rules.py`):** Verifies pure `(u, v, promo)` Action Injection learns Castling (King+Rook), En Passant (3rd-square capture), and Underpromotions to 64/64 exactness.

---

## Step-by-Step Workflow (Colab / Kaggle)

### Step 0: Run K=1 Special-Rule Sanity Test (~15s on CPU / ~3s on GPU)
```bash
python scripts/sanity_test_special_rules.py --steps 150
```

### Step 1: Global Shuffle & 98/2 Split with DuckDB
```bash
python scripts/shuffle_split_duckdb.py \
    --input /content/chess_wm_10m.parquet \
    --out-dir /content/dataset_split \
    --val-ratio 0.02
```

### Step 2: Build the Rust PyO3 DataLoader (Recommended)
```bash
pip install -q maturin pyarrow duckdb python-chess
cd rust_loader && maturin develop --release && cd ..
```
*(If Rust build fails or is skipped, `chess_wm/dataset.py` automatically falls back to `python-chess`.)*

### Step 3: Phase 1 Rollout Curriculum (`K=1 -> K=2 -> K=6`)

**Stage 1 — Prototype & Throughput Benchmark (`K=1`, prove dynamics first):**
```bash
python train_phase1.py \
    --train-parquet /content/dataset_split/train_wm.parquet \
    --val-parquet   /content/dataset_split/val_wm.parquet \
    --preset compact --rollout-k 1 \
    --batch-size 128 --grad-accum 2 --lr 3e-4 --precision fp16 \
    --max-steps 4000 --val-every 500 \
    --out-dir /content/checkpoints_k1
```

**Stage 2 — Multi-Step Stability (`K=2`, resume from `K=1`):**
```bash
python train_phase1.py \
    --train-parquet /content/dataset_split/train_wm.parquet \
    --val-parquet   /content/dataset_split/val_wm.parquet \
    --preset compact --rollout-k 2 \
    --resume /content/checkpoints_k1/ckpt_k1_final.pt --reset-optim \
    --batch-size 64 --grad-accum 4 --lr 2e-4 --precision fp16 \
    --max-steps 6000 --val-every 1000 \
    --out-dir /content/checkpoints_k2
```

**Stage 3 — Full Trajectory Pretraining (`K=6`, resume from `K=2` or scale to `--preset 60m`):**
```bash
python train_phase1.py \
    --train-parquet /content/dataset_split/train_wm.parquet \
    --val-parquet   /content/dataset_split/val_wm.parquet \
    --preset 60m --rollout-k 6 \
    --batch-size 64 --grad-accum 4 --lr 3e-4 --precision fp16 \
    --out-dir /content/checkpoints_k6
```

### Step 4: Phase 1 Acceptance Report (Nghiệm thu trước khi sang Phase 2)
```bash
python eval_rollout.py \
    --checkpoint /content/checkpoints_k6/ckpt_k6_final.pt \
    --val-parquet /content/dataset_split/val_wm.parquet \
    --max-batches 100
```
