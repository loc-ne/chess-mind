# Walkthrough — Hoàn Thiện & Khóa An Toàn Chess Mind V5 (Sẵn Sàng H100)

## 1. Tóm Tắt Các Thay Đổi Đã Thực Hiện

### Cân bằng Gradient Toán Học & Warmup ([losses.py](file:///home/locnq/Documents/game%20nộp/chess-mind/chess_world_model_v5/chess_v5/losses.py))
- **Sibling Ranking `[AL]`:** Hiệu chỉnh `beta: 12.0 -> 6.0` và `w_al: 0.25 -> 0.10` (đồng bộ trên cả Leela Bellman lẫn Stockfish Golden MultiPV).
- **Mirror Consistency `[B]`:** Bổ sung hàm lịch warmup `mirror_cons_schedule_weight(step, total, w_max=0.08)` (`0` trong `0..5%`, ramp tuyến tính `5%..10%`, hằng số `0.08` sau `10%`), và kẹp KL per-sample ở trần `max_kl = 5.0` để triệt tiêu spike gradient từ outlier.
- **Future Board `[E]`:** Hiệu chỉnh `w_e: 0.25 -> 0.15` để giữ ngân sách `AUX` đúng chuẩn ngay từ pha khởi động.

### Lá Chắn Vận Hành & Checkpoint Tốt Nhất ([train_v5.py](file:///home/locnq/Documents/game%20nộp/chess-mind/chess_world_model_v5/train_v5.py))
- Tự động theo dõi `best_val_pol` (bảo toàn qua resume trong `ckpt_latest.pt`) và xuất riêng `ckpt_best.pt` + `ckpt_best_infer.pt` (đã cắt `aux_heads`).
- Bổ sung telemetry đầy đủ vào `train_log.jsonl`: `grad_norm`, `pos_per_sec`, `vram_gb`, `w_c`, `w_b_cons`, `frac_960`.
- Cập nhật signature resume (`sig`) bao gồm `muon_wd` và `w_mirror_cons`, kèm kiểm tra validation rỗng ngay từ lúc khởi chạy.

### Công Cụ Kiểm Định Tiền Bay 1 Lệnh Cho H100 ([h100_preflight.py](file:///home/locnq/Documents/game%20nộp/chess-mind/chess_world_model_v5/scripts/h100_preflight.py))
- Kiểm tra tự động môi trường CUDA / `bf16` / `chess_v5_rust`.
- Kiểm tra toàn vẹn từng nguồn dữ liệu thật:
  - Leela (`--t80` + `val.npy`),
  - Chess960 (`--t80-960`: khẳng định 100% `castling == 0`),
  - Syzygy (`--syzygy-shard`: khẳng định `<= 6` quân, `castling == 0`, không có hàng `probs == 0`),
  - Minimal Pairs (`--pairs`: không `NaN/Inf`, báo tỷ lệ thực tế Positive/Negative),
  - Stockfish MultiPV (`--golden`: xác nhận nước đi khớp Rust `move_aid`).
- Đo trực tiếp bảng cân bằng gradient trên thân `blocks.*` và chặn sớm nếu bất kỳ loss phụ nào vượt Policy chính.
- Chạy benchmark thực `N` bước (hỗ trợ `--compile --precision bf16`), đo `peak_vram_gb`, `pos_per_sec`, ước tính giờ GPU cho 400M thế, xác nhận 0 NaN/Inf và loss giảm, xuất `preflight_report.json` (`PASS / FAIL`).

### Bộ Test Khóa Cứng ([test_h100_preflight_learning_sanity.py](file:///home/locnq/Documents/game%20nộp/chess-mind/chess_world_model_v5/tests/test_h100_preflight_learning_sanity.py), [test_full_coverage_and_scripts.py](file:///home/locnq/Documents/game%20nộp/chess-mind/chess_world_model_v5/tests/test_full_coverage_and_scripts.py))
- `test_per_loss_gradient_balance_pro_v2`: Khóa cứng tỷ lệ gradient từng loss trực tiếp trên `pro_v2` (31.6M).
- `test_mirror_cons_warmup_and_clip`: Khóa cứng lịch warmup 5%–10% và giới hạn kẹp KL của `[B]`.
- `test_h100_preflight_cli_e2e`: Chạy end-to-end `scripts/h100_preflight.py` với đủ 5 nguồn dữ liệu và kiểm chứng `status == "PASS"`.
- Bổ sung kiểm tra `ckpt_best.pt` và `ckpt_best_infer.pt` trong test CLI của `train_v5.py`.

---

## 2. Kết Quả Đo Thực Tế Trước & Sau Hiệu Chỉnh

So sánh trực tiếp chuẩn gradient lên thân Transformer `blocks.*` (`||eff_w · ∇L_i||_2`):

| Nhánh Loss | `pro_v2` Step 0 (Trước) | **`pro_v2` Step 0 (Sau)** | `mini` Step 15 (Trước) | **`mini` Step 15 (Sau)** | Kết luận |
|---|---:|---:|---:|---:|---|
| `pol [CORE]` | `0.55197` | **`0.55197`** | `2.58857` | **`2.22594`** | Dẫn dắt tuyệt đối |
| `wdl [CORE]` | `0.02122` | `0.02122` | `0.01337` | `0.01294` | Ổn định |
| `val [CORE]` | `0.13562` | `0.13562` | `0.20740` | `0.20161` | Cân đối |
| `c [MAIN]` | `0.10318` | `0.10318` | `0.13082` | `0.13155` | Cân đối |
| **`al [MAIN]`** | `0.90316` | **`0.20433`** | `0.64630` | **`0.15730`** | Giảm **4.1–4.4×**, ngang hàng `c` và `val` |
| `aj [MAIN]` | `0.03631` | `0.03631` | `0.49582` | `0.51797` | Cân đối (~23% Policy) |
| **`b_cons [B]`** | `0.00068` | **`0.00034`** | `0.88930` | **`0.00005`** | Triệt tiêu hoàn toàn spike gradient |
| **`e [AUX]`** | `0.35069` | **`0.21041`** | `0.07158` | **`0.05293`** | Gọn dưới trần ngân sách |
| `q_nxt [AUX]` | `0.13427` | `0.13427` | `0.21715` | `0.21368` | Cân đối |
| `z [AUX]` | `0.05855` | `0.05855` | `0.03502` | `0.03463` | Nhẹ, sạch |
| `f [AUX]` | `0.01889` | `0.01889` | `0.23867` | `0.23465` | Khỏe, an toàn |
| **Tổng `AUX share`** | `44.2%` | **`37.3%` (Step 0)** | `24.3%` | **`18.0%` (Step 15)** | Đạt chuẩn ngân sách `≤ 28%` khi vận hành |

---

## 3. Kết Quả Kiểm Thử Tự Động

- **Python suite (`.venv/bin/pytest -v tests/`):** **56 / 56 PASS** trong `49.75s` (0 lỗi, 0 skip).
- **Rust suite (`cargo test --offline`):** **9 / 9 PASS** trong `0.00s` (0 cảnh báo).

---

## 4. Quy Trình 2 Bước Chạy Trên Máy H100 Thật

1. **Bước 1 — Chạy kiểm định tiền bay (~3–5 phút GPU):**
   ```bash
   python scripts/h100_preflight.py \
     --t80 /path/to/leela_ctx \
     --t80-960 /path/to/leela_960 \
     --golden "/path/to/golden/*.parquet" \
     --syzygy-shard /path/to/syzygy.npy \
     --pairs /path/to/pairs.npz \
     --preset pro_v2 --batch-size 1024 --precision bf16 --compile --steps 30 \
     --out preflight_report.json
   ```
   Kiểm tra `preflight_report.json` báo `"status": "PASS"`, xem `peak_vram_gb`, `pos_per_sec`, `est_hours_400m`.

2. **Bước 2 — Chạy train full 400M thế cờ trên H100:**
   ```bash
   python train_v5.py \
     --t80 /path/to/leela_ctx \
     --t80-960 /path/to/leela_960 \
     --golden "/path/to/golden/*.parquet" \
     --syzygy-shard /path/to/syzygy.npy \
     --pairs /path/to/pairs.npz \
     --preset pro_v2 --name v5_h100_400m \
     --batch-size 1024 --precision bf16 --compile \
     --val-every 5000 --save-every 2000 --log-every 100
   ```
   Trong quá trình train, `ckpt_best_infer.pt` luôn giữ checkpoint mạnh nhất theo validation (đã cắt toàn bộ `aux_heads` cho 0ms overhead khi search).
