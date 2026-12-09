# Chess World Model — Phase 2 (v3.2 Parity-Verified & Go-Live Ready)

Giải nén thư mục `phase2_rl/` ngang cấp với `chess_wm/` trong repo Phase 1 của bạn.

## Những điểm đã khóa khớp 100% với Phase 1
- **Thứ tự kênh `sq_feats (64x18)` & `rule_feats (16)` & `square_targets (0=empty, 1..6=own, 7..12=opp)`:** Khớp tuyệt đối 1-1 với `chess_wm/dataset.py` và `rust_loader/src/features.rs` (đã test Snap-to-Manifold round-trip sai số `0.0`).
- **Action Space `1858`:** Gọi trực tiếp `uci_to_action_id`, `action_id_to_uci`, `unpack_legal_mask` từ `chess_wm/action_space.py`.
- **Rust DataLoader + Async Stockfish:** `Phase2RootParquetDataset` tái sử dụng trực tiếp Rust `chess_wm_loader` ở tốc độ tối đa, đồng thời xuất kèm danh sách `fens` gốc để đẩy top 8% thế cờ bất định cao & Illusion Traps sang `AsyncStockfishOracle` trên CPU.
- **Model-Agnostic LLM Bridge (`train_qwen_bridge.py`):** Đã có sẵn khung 2 giai đoạn (`--stage adapter` và `--stage lora`), tự nhận diện `hidden_size` của bất kỳ model HuggingFace CausalLM nào (`Qwen2.5-3B/7B`, `Qwen3`, v.v.).

## Lệnh chạy nhanh trên Colab A100

```bash
# 1. Chạy Phase 2 RL (Gumbel MCTS 32 sims + Rust Loader + Async Stockfish)
python -m phase2_rl.train_phase2 \
    --phase1-ckpt /content/drive/MyDrive/chess_wm/ckpt_k6_final.pt \
    --train-parquet /content/train_wm.parquet \
    --val-parquet /content/val_wm.parquet \
    --stockfish-path /usr/games/stockfish \
    --preset compact --sims 32 --batch-games 128 --max-steps 5000 \
    --out-dir /content/drive/MyDrive/chess_wm/phase2_v3.2

# 2. Đánh giá Elo (0-Search & MCTS) vs Phase 1 (Opening Suite + Đổi màu + 95% CI)
python -m phase2_rl.eval_arena \
    --phase1-ckpt /content/drive/MyDrive/chess_wm/ckpt_k6_final.pt \
    --phase2-ckpt /content/drive/MyDrive/chess_wm/phase2_v3.2/ckpt_phase2_final.pt \
    --preset compact --pairs 16 --mcts-sims 32

# 3. (Sau khi chốt LLM) Khung train Bridge Stage A (Adapter) -> Stage B (LoRA)
python -m phase2_rl.train_qwen_bridge \
    --wm-ckpt /content/drive/MyDrive/chess_wm/phase2_v3.2/ckpt_phase2_final.pt \
    --llm-model Qwen/Qwen2.5-7B-Instruct \
    --train-jsonl ./data/chess_qa_grounded.jsonl \
    --stage adapter --out-dir ./checkpoints_llm_bridge
```
