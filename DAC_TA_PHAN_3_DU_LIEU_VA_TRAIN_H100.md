# ĐẶC TẢ KỸ THUẬT PHẦN 3 — DỮ LIỆU & ĐỘNG CƠ TRAIN H100 (CHESS MIND V5)

- **Ngày chốt đặc tả:** 16/12/2026
- **Phạm vi:** 7 thành phần Phần 3 (`B, G, I, J, Y, X, AG`) trong [CHOT_KIEN_TRUC.md](file:///home/locnq/Documents/game%20n%E1%BB%99p/chess-mind/CHOT_KIEN_TRUC.md).
- **Mục tiêu tối thượng:** Tối đa hóa hiệu suất dữ liệu và tốc độ hội tụ trên H100 — khai thác đối xứng toán học, oracle tàn cuộc tuyệt đối, học nhân quả từ cặp thế tối thiểu, chống học vẹt khai cuộc, kết hợp động cơ tối ưu Muon + µP để **đạt sức mạnh vượt Leela chỉ với 400M thế**.

---

## PHẦN A — REVIEW PHẢN BIỆN & CHỐT CẤP ĐỘ CHO 7 Ý

| # | Ý | Tại sao làm? | Tác dụng / Đột phá | Có chứng minh được không? | Phán quyết chốt |
|---|---|---|---|---|---|
| 1 | **B** (Đối xứng gương `a↔h`) | Khi `castling==0` (~40–60% data), thế lật cột đẳng cấu 100% về luật; không dùng là vứt nửa hiệu quả data ở trung/tàn cuộc. | Bước 1: nhân đôi độ đa dạng data miễn phí. Bước 2: ép latent space đồng biến, giảm phương sai value trong MCTS. | **CHỨNG MINH TOÁN HỌC TUYỆT ĐỐI** (exact symmetry của cờ vua) + thực nghiệm Go/NNUE. A/B rẻ so Bước 1 vs Bước 1+2. | **CHỐT CỨNG** *(Bước 1 mặc định; Bước 2 có cờ A/B 20M)* |
| 2 | **G** (Tablebase Syzygy ≤5 quân) | Neural net thuần luôn mù thắng/hòa kỹ thuật tàn cuộc -> gây lỗi `THẮNG_MÀ_KHÔNG_CHUYỂN_HÓA` & `THUA_TỪ_TỪ`. | Nguồn nhãn hoàn hảo 0% nhiễu, vô hạn; đồng bộ chính xác cả 2 thang `WDLHead` & `HLGaussValueHead`. | **ĐÃ CHỨNG MINH THỰC NGHIỆM** (Lc0 Endgame Net / TalkChess); đo trực tiếp trên bộ test tàn cuộc ≤6 quân. | **CHỐT CỨNG** *(bắt buộc dùng DTZ-optimal policy + 60% thế tàn cuộc thật, trộn 3–5%)* |
| 3 | **I** (Chess960 / DFRC) | `t80_build.py` đang vứt ~25% file BT4; cờ chuẩn chỉ có 1 vị trí đầu nên mạng dễ học vẹt khai cuộc. | Ép mạng hiểu bản chất phối hợp quân qua **A + D** thay vì thuộc tọa độ khai cuộc. | **CHƯA CÓ A/B CHÍNH THỨC TRÊN TRANSFORMER** (có tranh cãi về làm loãng khai cuộc cờ chuẩn). Cần chứng minh qua A/B 20M. | **CHỐT CÓ ĐIỀU KIỆN A/B** *(chỉ lấy thế `castling==0`, trộn 5–10%, cooldown về 0% ở cuối)* |
| 4 | **J** (Minimal Pairs nhân quả) | Mạng thuần chỉ học tương quan thống kê trên thế độc lập -> tốn hàng trăm triệu thế mới ngẫu nhiên gặp ngoại lệ 1 ô. | **PHÁT MINH LÕI #5:** Dạy trực tiếp **quan hệ nhân quả** (khác đúng 1 quân/ô nhưng `|ΔV| ≥ 0.20`). **0ms overhead khi search.** | **PHÁT MINH MỚI TRONG CỜ VUA:** Tương đương Counterfactuals trong NLP/Vision; chứng minh trực tiếp bằng bộ test `val_counterfactual` + tập nóng G2. | **CHỐT CỨNG** *(bắt buộc kèm 20% cặp âm tính `|ΔV|≤0.03` chống nhạy cảm giả!)* |
| 5 | **Y** (Optimizer Muon) | AdamW cập nhật đường chéo độc lập, bỏ qua cấu trúc ma trận 2D của Linear -> tốn ~2× bước/data để hội tụ. | Đạt cùng mức loss với **~48–52% compute/data** trên H100 ở đúng cỡ 30M–200M. | **ĐÃ CHỨNG MINH CỰC MẠNH:** NanoGPT, arXiv 2509.24406, Moonlight/Kimi K2. A/B rẻ nhất dự án. | **CHỐT CỨNG** *(Muon chỉ cho hidden 2D tách Q/K/V & gate/up; AdamW cho phần còn lại)* |
| 6 | **X** (Policy Surprise Weighting) | ~60–70% thế trong ván là thế dễ/hiển nhiên -> học đều mọi thế là lãng phí phần lớn gradient H100. | Dồn sức học vào thế khó/bất ngờ mà không cần priority queue 400M phần tử. | **ĐÃ CHỨNG MINH MẠNH:** KataGo & arXiv 2609.37447. | **CHỐT CỨNG** *(Online Within-Batch Clipped Weighting `[0.5, 2.5]`, 0ms & 0 RAM overhead)* |
| 7 | **AG** (µP + Depth-µP) | A/B tìm siêu tham số ở `mini` (d=256, L=8) nhưng train thật trên H100 ở `pro_v2` (d=512, L=10). | Đảm bảo **zero-shot hyperparameter transfer** từ `mini` -> `pro_v2` -> thầy 100M (`[AI]`). | **ĐÃ CHỨNG MINH TOÁN HỌC & CÔNG NGHIỆP** (Tensor Programs V/VI, Depth-µP, Moonlight Muon-µP); kiểm bằng Coord Check trong 2 phút. | **CHỐT CỨNG** *(xây ngay từ ngày 1 trước vòng A/B đầu tiên)* |

---

## PHẦN B — ĐẶC TẢ CHI TIẾT TỪNG THÀNH PHẦN

### 1. `[B]` Đối xứng gương đồng bộ toàn hệ thống (GPU-Native Mirror Equivariance)
- **Điều kiện hợp lệ tuyệt đối:**
  $$\text{can\_flip}[b] = \big(\text{castling}[b].\text{sum}() == 0\big)$$
  *(Nếu bất kỳ bên nào còn ít nhất 1 quyền nhập thành -> tuyệt đối không lật).*
- **Bảng ánh xạ tĩnh (khởi tạo 1 lần trên GPU):**
  - `SQ_MIRROR[sq] = sq ^ 7` (lật cột `a↔h`, giữ nguyên hàng `rank`: `r*8 + (7 - f)`).
  - `ACTION_MIRROR[1858]`: với mỗi `aid` ứng với `(u, v, promo)` trong `action_space.py`, gán `ACTION_MIRROR[aid] = MOVE_TO_ACTION_ID[(u ^ 7, v ^ 7, promo)]`.
- **Bước 1 — Random Mirror Augmentation (trên GPU ngay sau `unpack`, ~0ms):**
  - Chọn mask `flip = can_flip & (rand(B) < 0.5)`. Với mọi mẫu `flip == True`, lật **ĐỒNG BỘ 100%** các trường sau:
    1. `board` -> `board[:, SQ_MIRROR]`
    2. `hist_boards` `[W]` -> `hist_boards[:, :, SQ_MIRROR]`
    3. `ep` -> `where(ep < 8, 7 - ep, 8)`
    4. `aids` (policy targets), `nxt[:, 1..3]` `[Q]` -> `where(x >= 0, ACTION_MIRROR[x], -1)`
    5. `move_aid` `[D]` -> `ACTION_MIRROR[move_aid]`; `move_src ^= 7`; `move_dst ^= 7` *(31 đặc trưng `move_feats` **bất biến 100%**, không cần đổi!)*
    6. `atk_adj` `[A]` -> `atk_adj[:, :, SQ_MIRROR, :][:, :, :, SQ_MIRROR]`
    7. `fut_board` `[E]` -> `fut_board[:, :, SQ_MIRROR]`
    8. `concepts_spatial` `[Z]` -> `concepts_spatial[:, SQ_MIRROR, :]` *(16 đặc trưng `concepts_global` **bất biến 100%**!)*
    9. `wdl`, `value`, `q_targets` -> **bất biến 100%**.
- **Bước 2 — Mirror Consistency Loss (cờ A/B `w_mirror_cons`, mặc định `0.15` trên `B_sub = B // 10` mẫu `can_flip`):**
  - Chạy thêm forward trên bản lật `x_flip` của `B_sub` mẫu, lật ngược đầu ra policy về hệ tọa độ gốc: `p_flip = softmax(logits_flip)[:, ACTION_MIRROR]`, `w_flip = softmax(wdl_flip)`.
  - Dùng **Symmetric KL (Jensen-Shannon với stop-grad 2 chiều)** để không kéo phân phối về uniform:
    $$\mathcal{L}_{B,\text{cons}} = \frac{1}{2}\Big[\text{KL}\big(\text{sg}(p) \,\|\, p_{\text{flip}}\big) + \text{KL}\big(\text{sg}(p_{\text{flip}}) \,\|\, p\big)\Big] + \frac{1}{2}\Big[\text{KL}\big(\text{sg}(w) \,\|\, w_{\text{flip}}\big) + \text{KL}\big(\text{sg}(w_{\text{flip}}) \,\|\, w\big)\Big]$$

---

### 2. `[G]` Bộ sinh dữ liệu Tablebase Syzygy (Exact Endgame Oracle)
- **Nguồn:** Thư mục Syzygy 3–4–5 quân (WDL ~380 MB + DTZ ~560 MB từ `scripts/download_syzygy.py`; mở rộng 6 quân nếu có ổ đĩa).
- **Script sinh shard Rust/Python (`scripts/build_syzygy_shard.py` gọi `shakmaty-syzygy` trong Rust, đóng đúng chuẩn `REC` / `REC_CTX` với `nhist=0, fmask=0`):**
  - **Cơ cấu phân phối thế (tổng ~5M–10M thế độc nhất, không trùng lặp):**
    - **60% Thế tàn cuộc thật:** Rút toàn bộ thế ≤ 5 quân xuất hiện trong các ván Leela/Lichess + đi thêm ngẫu nhiên 1–3 nước hợp lệ từ đó (giữ đúng cấu trúc vị trí Vua/Tốt thực chiến).
    - **30% Tàn cuộc kỹ thuật kinh điển (nhắm thẳng lỗi không chuyển hóa ưu thế):** Sinh có trọng số cho `KPvK`, `KPPvKP`, `KRvKP`, `KRvKB`, `KRvKN`, `KQvKP`, `KQvKR`, `KBNvK`, `KBBvKN`, `KRBvKR`.
    - **10% Ngẫu nhiên hợp lệ ≤ 5 quân:** Cân bằng lớp `Win : Draw : Loss ≈ 40% : 30% : 30%`.
  - **Thuật toán gán nhãn WDL & DTZ-Optimal Policy (chính xác 100%):**
    1. Với thế `pos` (`r50 = 0`), duyệt mọi nước hợp lệ `m`, tra `shakmaty-syzygy` trên `pos_child`:
       - `w_m = -child_wdl` (`+2 = Win, +1 = CursedWin, 0 = Draw, -1 = BlessedLoss, -2 = Loss`).
       - `dtz_m = -child_dtz`.
    2. Tìm `w_best = max_m w_m`:
       - **WDL mục tiêu (thống nhất cho cả `WDLHead` & `HLGaussValueHead`):**
         - `w_best == +2` -> `[1.0, 0.0, 0.0]` (`v = 0.995`)
         - `w_best ∈ {+1, 0, -1}` -> `[0.0, 1.0, 0.0]` (`v = 0.500`, vì `CursedWin/BlessedLoss` hòa theo luật 50 nước nếu đối thủ đánh đúng)
         - `w_best == -2` -> `[0.0, 0.0, 1.0]` (`v = 0.005`)
       - **Policy mục tiêu (DTZ-optimal):**
         - Lọc tập nước giữ đúng `w_best`: $\mathcal{M}^* = \{m : w_m == w_{\text{best}}\}$.
         - Nếu `w_best == +2` (đang Thắng): ưu tiên nước **bắt quân / đẩy tốt** nằm trong $\mathcal{M}^*$ (reset `r50`), nếu không thì lấy mọi nước có `dtz_m <= min(dtz) + 2` (dứt điểm nhanh nhất, không đi lòng vòng!).
         - Nếu `w_best == -2` (đang Thua): lấy các nước có `|dtz_m| >= max(|dtz|) - 2` (kháng cự lâu nhất!).
         - Nếu hòa: giữ toàn bộ $\mathcal{M}^*$.
         - Gán xác suất đồng đều lên tập nước được chọn.
       - **Nhãn `Q_wdl(s, m)` cho `[R]`:** Có sẵn WDL tuyệt đối cho **100% nước hợp lệ** trong thế cờ -> nguồn siêu sạch cho `R`, `AL`, `AJ`!
  - **Tỷ lệ trộn vào batch train H100:** **3–5%** số mẫu/batch (ví dụ 32–48 thế / batch 1024).

---

### 3. `[I]` Tận dụng Chess960 / DFRC (Lọc sạch `castling == 0`)
- **Chỉnh sửa `scripts/t80_build.py`:**
  - Thêm chế độ `--export-960-dir DIR`: thay vì vứt bỏ các ván `!t80.is_standard(g)`, trích riêng các thế trong ván đó thỏa **`(flags & 0x0F) == 0`** (cả 2 bên đã hết quyền nhập thành — thường từ nước ~10–15 trở đi).
  - Lưu thành shard `REC_CTX` bình thường (vẫn giữ nguyên `hist`, `fut`, `nxt`, `fmask`, `rep`).
  - *Ưu điểm tuyệt đối:* Luật cờ ở mọi thế này **giống 100% cờ chuẩn**, không cần đổi 1 bit nào trong `build_features()`, tương thích 100% với **A, B, D, E, Q, Z**.
- **Lịch trộn (Curriculum Cooldown) khi train 400M trên H100:**
  - `0% -> 85%` tổng số bước: trộn **8%** thế Chess960 (`castling == 0`).
  - `85% -> 100%` (giai đoạn cooldown cuối): giảm dần về **0%** để model hội tụ 100% về phân phối cờ chuẩn thi đấu.

---

### 4. `[J]` Cặp thế "gần giống nhau" (Minimal Pairs / Counterfactuals — Phát minh lõi #5)
- **Pipeline sinh dữ liệu offline bằng Rust + Stockfish (`scripts/build_minimal_pairs.py`, ~500K–1M cặp vàng):**
  1. **Chọn thế gốc `s_1`:** Lấy ngẫu nhiên thế trung cuộc & tàn cuộc thật từ data Leela (`10 <= total_pieces <= 28`, không đang chiếu hết, `|V_leela| < 0.85`).
  2. **Sinh ứng viên `s_2` bằng 3 phép đột biến tinh tế (`shakmaty`, kiểm tra hợp lệ 100%):**
     - *Phép 1 (45% — Dịch 1 ô):* Chọn 1 quân (ưu tiên Tốt gần Vua, Tốt trung tâm, Vua, hoặc quân nhẹ) dịch sang 1 ô trống kề cạnh (Chebyshev = 1).
     - *Phép 2 (35% — Cấu trúc Tốt):* Bỏ 1 con Tốt hoặc thêm 1 con Tốt vào ô trống hàng 2–7 (kiểm tra tổng Tốt mỗi bên ≤ 8).
     - *Phép 3 (20% — Hoán đổi tương đương vật chất):* Đổi Tượng ↔ Mã ở cùng 1 ô (dạy tinh tế chiến lược ô màu / thế cờ đóng-mở).
     - *(Bắt buộc bỏ qua các đột biến khiến bên đi ăn được Vua đối thủ hoặc làm thế phạm luật).*
  3. **Chấm & Lọc bằng Stockfish (depth 10–12, MultiPV=2, ~1.5 ms/thế):**
     - Tính $v_1 = \text{win\_prob}(s_1)$, $v_2 = \text{win\_prob}(s_2)$, $\Delta v = v_1 - v_2$.
     - **Lọc cân bằng (tránh nhạy cảm giả!):**
       - **80% Positive Causal Pairs:** giữ cặp thỏa **$|\Delta v| \ge 0.20$** (thay đổi cực nhỏ 1 ô nhưng lật ngược thế cờ!).
       - **20% Hard Negative Pairs:** giữ cặp thỏa **$|\Delta v| \le 0.03$** (thay đổi 1 ô nhưng cục diện gần như không đổi -> dạy mạng biết cái gì *không* quan trọng!).
     - Lưu cặp `(s_1, s_2, v_1, v_2, wdl_1, wdl_2, best_move_1, best_move_2, mutation_type)` ra file parquet/npy; trích riêng **5,000 cặp** làm tập đánh giá `val_counterfactual`.
- **Cách đưa vào batch train H100 & Hàm Loss:**
  - Mỗi batch 1024 thế chứa **16–24 cặp** (`32–48` thế, ~3–4.5% batch), luôn đặt `s_1` và `s_2` cạnh nhau trong cùng 1 lượt forward.
  - Loss trên mỗi cặp:
    $$\mathcal{L}_J = \mathcal{L}_{\text{std}}(s_1) + \mathcal{L}_{\text{std}}(s_2) + 2.0 \cdot \text{SmoothL1}\Big(\big(\hat{V}(s_1) - \hat{V}(s_2)\big),\; (v_1 - v_2)\Big)$$
    *(Áp Delta Loss lên cả expected WinProb của `WDLHead` lẫn `HLGaussValueHead`)*.

---

### 5. `[Y]` Optimizer Muon + `[AG]` µP / Depth-µP (Động cơ Train H100)

#### 5.1. Quy tắc tham số hóa `[AG]` (µP + Depth-µP)
Chọn `mini` (`d_base = 256`, `L_base = 8`) làm điểm neo (`m_w = d_model / 256`, `m_L = n_sq_layers / 8`):
- **Chiều rộng head cố định `[AE]`:** `d_head = 32` giữ nguyên ở cả `mini` và `pro_v2` -> SDPA `scale = 32 ** -0.5` bất biến.
- **Khởi tạo chuẩn µP:**
  | Nhóm lớp | Khởi tạo weight | Residual / Output scale |
  |---|---|---|
  | Input (`sq_proj`, `rule_proj`, `sq_pos`, `reg`, `learned_basis`) | `N(0, 0.02)` (`sq_proj_hist = 0`) | `1.0` |
  | Hidden 2D (`W_q, W_k, W_v, proj, W_gate, W_up, W_down`, Move-Reasoning hidden) | `N(0, 0.02 / sqrt(m_w))` | Nhánh dư Attention & FFN nhân `1 / sqrt(m_L)` (Depth-µP) |
  | Zero-init gates & biases (`AC gate`, `A W_atk`, `F alpha`, `D delta_policy`, `V mlp_out`) | `0` (exact Step-0 identity) | `1.0` |
  | Output Heads (`BilinearActionHead`, `WDLHead`, `HLGaussValueHead`, `Q_wdl`, `aux_heads`) | `N(0, 0.02 / m_w)` (hoặc `0` cho `delta_policy`) | `1 / m_w` ở đầu ra hoặc `lr / m_w` |

#### 5.2. Phân chia 2 nhóm Optimizer cho `[Y]` (Muon + AdamW Hybrid)
- **Tách ma trận gộp trước khi chạy Muon (BẮT BUỘC):**
  - Trong `V5CoreBlock` và `MoveReasoningHead`, tách riêng `w_q, w_k, w_v` (thay vì 1 ma trận `qkv` chung) và `w_gate, w_up` (thay vì `w_gate_up` chung) — hoặc chạy Newton-Schulz **riêng trên từng lát cắt** (`chunk`) -> đảm bảo trực giao hóa đúng từng phép chiếu tuyến tính!
- **Nhóm 1 — Muon (Newton-Schulz 5 bước, `bf16`, `momentum=0.95`, `nesterov=True`, decoupled `wd=0.05`):**
  - Áp cho **toàn bộ ma trận trọng số 2D ẩn** trong Square Backbone, Move-Reasoning và lớp ẩn GAB MLP.
  - **RMS-Aligned Muon Scaling (tương thích µP 100%):**
    $$G_{\text{orth}} = \text{NewtonSchulz}_5(M_t), \qquad W_{t+1} = (1 - \eta \lambda) W_t - \eta_{\text{muon}} \cdot \Big(0.2 \cdot \sqrt{\max(d_{\text{out}}, d_{\text{in}})}\Big) \cdot G_{\text{orth}}$$
    *(Với hệ số scaling theo $\sqrt{d_{\text{out}} / d_{\text{in}}}$ chuẩn Moonlight-µP, cùng một `lr_muon` tối ưu trên `mini` chuyển thẳng sang `pro_v2` không cần tune lại!)*
- **Nhóm 2 — AdamW (`betas=(0.9, 0.95)`, `eps=1e-8`, fused CUDA):**
  - Nhóm `adamw_input` (`lr = lr_adam`): `sq_proj`, `sq_proj_hist`, `rule_proj`, `sq_pos`, `reg`, `RMSNorm`, `v_mix`, `W_atk`, `alpha`, `gate`, `learned_basis` (no weight decay cho 1D/norm/pos/alpha).
  - Nhóm `adamw_head` (`lr = lr_adam / m_w`): toàn bộ lớp chiếu cuối của `policy_head`, `wdl_head`, `value_head`, `q_wdl_head`, `aux_heads`.
- **Lịch LR (WSD — Warmup-Stable-Decay cho H100):**
  - Thay vì Cosine cứng (khó train tiếp nếu muốn kéo dài), dùng **WSD**: `5%` Warmup tuyến tính -> `80%` giữ LR ổn định (có thể checkpoint và nhánh ra bất cứ lúc nào) -> `15%` Decay cosine/linear về `0.05 * lr` (trùng đúng pha cooldown 0% Chess960!).

---

### 6. `[X]` Online Clipped Policy Surprise Weighting (0ms / 0 RAM Overhead)
- **Mục tiêu:** Tập trung gradient vào các thế cờ khó/bất ngờ mà không phải lưu bảng ưu tiên 400M phần tử và không bị outlier làm hỏng train.
- **Công thức thực thi ngay trên batch GPU (sau warmup `step >= 0.05 * total_steps`):**
  1. Từ loss chưa rút gọn (per-sample, `detach()` hoàn toàn) của Policy (đã khử nhiễu `AM`) và WDL:
     $$s_b = \text{KL}\big(\pi_b \,\|\, p_\theta(\cdot|s_b)\big) + 0.5\,\text{KL}\big(\text{wdl}_b \,\|\, \hat{w}_\theta(s_b)\big)$$
  2. Tính trọng số kẹp trong biên an toàn `[0.5, 2.5]` và chuẩn hóa trung bình = `1.0`:
     $$\tilde{w}_b = \text{clip}\!\left(0.5 + 0.5 \cdot \frac{s_b}{\text{mean}(s) + 10^{-6}},\; 0.5,\; 2.5\right), \qquad w_b = \frac{\tilde{w}_b}{\text{mean}(\tilde{w})}$$
  3. Nhân `w_b` vào loss chính (`L_pol`, `L_wdl`, `L_E`, `L_Q_nxt`) của từng mẫu trong batch.
- **Bảo vệ chống lỗi:**
  - Sàn `0.5` đảm bảo luôn giữ ≥ 50% trọng số cho lấy mẫu đều -> không quên thế cơ bản.
  - Trần `2.5` chặn tuyệt đối outlier/nhãn lỗi làm nổ hoặc lệch gradient.
  - Không áp lên batch **G** (Syzygy) và **J** (Minimal Pairs) vì các nhóm này vốn đã là dữ liệu tinh tuyển có trọng số cố định.

---

## PHẦN C — CƠ CẤU 1 BATCH CHUẨN TRÊN H100 (`B = 1024`)

| Nguồn dữ liệu trong 1 batch (1024 thế) | Số mẫu | Tỷ lệ | Các loss kích hoạt |
|---|---|---|---|
| **Leela `REC_CTX`** (BT4 V7 + test91 V6) | ~820 | ~80% | `Policy(AM)`, `WDL`, `E`, `Q_nxt`, `Z`, `F`, `X`, `B`, và `C + AL + AJ` trên 128 thế con |
| **Stockfish Golden MultiPV** (`parquet`) | ~80 | ~7.8% | `Policy(Soft-Q)`, `HLGauss Value`, `WDL`, `R`, `AL`, `AJ`, `Z`, `B` *(nhist=0)* |
| **Chess960 `castling==0`** `[I]` *(0% ở 15% bước cuối)* | ~60 | ~5.8% | Giống Leela `REC_CTX` + luôn hợp lệ cho `B` |
| **Tablebase Syzygy** `[G]` | ~32 | ~3.1% | `Policy(DTZ)`, `WDL`, `HLGauss Value`, `R`, `AL`, `AJ`, `Z`, `B` *(nhist=0)* |
| **Minimal Pairs** `[J]` (16 cặp = 32 thế) | ~32 | ~3.1% | `Policy`, `WDL`, `HLGauss Value`, `Delta Loss J`, `Z`, `B` *(nhist=0)* |

---

## PHẦN D — KIỂM ĐỊNH & TIÊU CHUẨN CHỨNG MINH (FALSIFICATION)

### 1. Unit Tests bắt buộc (`tests/test_phase3_train_engine.py`)
1. `test_mirror_full_consistency`: Lật một mẫu `REC_CTX` đầy đủ (`board, hist, ep, aids, nxt, fut, atk_bits, move_aid/src/dst/feats, concepts`) -> so kết quả tính lại từ Rust trên bàn cờ đã lật khớp **100% bit-for-bit** với hàm lật GPU!
2. `test_mup_coord_check`: Chạy 10 bước train với `d_model ∈ {128, 256, 512, 1024}` (cùng 1 `lr_muon` & `lr_adam` chuẩn) -> kiểm tra độ lớn activation trung bình của các lớp ẩn & đầu ra logit không đổi quá ±20% theo chiều rộng!
3. `test_muon_param_partition`: Đảm bảo 100% tham số `requires_grad=True` nằm trong đúng 1 nhóm (không sót, không trùng), và mọi tham số `ndim != 2` / embedding / head / norm tuyệt đối không rơi vào Muon.
4. `test_syzygy_dtz_policy_no_50move_loop`: Kiểm tra các thế thắng kinh điển (`KRvK`, `KQvK`, `KBNvK`, `KPvK`) -> policy sinh ra giảm nghiêm ngặt `|DTZ|` tới chiếu hết/đẩy tốt.
5. `test_minimal_pairs_legality_and_balance`: Kiểm tra 100% cặp sinh ra là thế cờ hợp lệ theo luật FIDE và đúng tỷ lệ 80% positive (`|ΔV|≥0.20`) / 20% negative (`|ΔV|≤0.03`).
6. `test_surprise_weight_bounds`: Mọi trọng số `w_b` thỏa `mean(w_b) ≈ 1.0`, không vượt biên sau chuẩn hóa và không mang gradient (`w_b.requires_grad == False`).

### 2. Thứ tự A/B kiểm chứng Phần 3 (mini 5M -> 20M)
1. **Ngay ở Bước 0 (Hạ tầng):** Bật **`AG` (µP + Coord Check)** -> chạy A/B **`Y` (Muon vs AdamW)** đầu tiên (rẻ nhất, kỳ vọng thắng đậm ngay ở 5M!).
2. **Vòng kế tiếp:** **`B` (Bước 1 flip -> Bước 2 consistency)** -> **`X` (Online Surprise Weighting)**.
3. **Vòng dữ liệu đặc biệt:** **`G` (Syzygy)** -> **`J` (Minimal Pairs + đo `val_counterfactual`)** -> **`I` (Chess960 `castling==0` + cooldown — cắt nếu làm xấu khai cuộc cờ chuẩn > 2σ)**.
