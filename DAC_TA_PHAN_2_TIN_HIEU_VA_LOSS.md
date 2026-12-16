# ĐẶC TẢ KỸ THUẬT PHẦN 2 — SIÊU TÍN HIỆU GIÁM SÁT & MỤC TIÊU LOSS (CHESS MIND V5 / H100)

- **Ngày chốt đặc tả:** 16/12/2026
- **Phạm vi:** 8 thành phần Phần 2 (`E, Q, Z, C, AL, AJ, AK, AM`) trong [CHOT_KIEN_TRUC.md](file:///home/locnq/Documents/game%20n%E1%BB%99p/chess-mind/CHOT_KIEN_TRUC.md).
- **Mục tiêu tối thượng:** Bơm mật độ tín hiệu dày gấp nhiều lần Leela vào mỗi thế cờ lúc train trên H100 (từ ~5 bit/thế lên hàng trăm bit không gian + chiến thuật + nhân quả) với **0ms overhead khi suy luận / search**.
- **Nguyên tắc điều phối Multi-Task:** Tổng gradient từ các đầu phụ trợ bị khóa trần ở **≤ 30%** để nuôi dưỡng biểu diễn lõi mà **không bao giờ lấn át Policy / Value / `Q(s, a)` chính**.

---

## PHẦN A — REVIEW PHẢN BIỆN & CHỐT CẤP ĐỘ CHO 8 Ý

| # | Ý | Tại sao làm? | Tác dụng / Đột phá | Có chứng minh được không? | Phán quyết chốt |
|---|---|---|---|---|---|
| 1 | **E** (Đoán tương lai bàn cờ 8/16/32 ply) | Nhãn cờ chuẩn cực thưa (1 WDL + 1 policy). Mạng 30M dễ học mẫu nông mà không hiểu quỹ đạo chiến lược dài hạn. | **PHÁT MINH LÕI #3:** Tương đương Ownership head của KataGo trong cờ vua; ép Encoder thành Implicit World Model. **0ms khi search.** | **BẰNG CHỨNG GIÁN TIẾP CỰC MẠNH:** KataGo (1902.10565) tăng sample efficiency **≥ 10×**. Data `fut(3,32)` đã có sẵn trong `REC_CTX` -> chứng minh trực tiếp ngay ở A/B 5M/20M. | **CHỐT CỨNG** *(tách 3 đích: 13-class giảm trọng số + King/Pawn siêu sạch + Survival)* |
| 2 | **Q** (Đoán 3–4 nửa nước tiếp theo) | **E** nhìn xa (8–32 ply) nhưng không ép mạng giải rõ trình tự nước đi chiến thuật ngay trước mắt (`t+1, t+2, t+3`). | Tương đương Multi-Token Prediction (Meta 2024): dạy thẳng biến chính 3 ply trong 1 lượt forward. **0ms khi search.** | **ĐÃ CHỨNG MINH MẠNH:** Leela tự học nhìn trước `t+2` vô thức (2406.00877); KataGo dùng opp-next-move; Meta 2024 chứng minh tăng mạnh sample efficiency. Sẵn `nxt(4,)` trong `REC_CTX`. | **CHỐT CỨNG** *(bắt buộc sửa bug lật góc nhìn `sq ^ 56` ở `k=1, 3`!)* |
| 3 | **Z** (Head khái niệm cờ) | AlphaZero (2111.09259) tốn rất nhiều triệu thế mới tự phát hiện an toàn Vua, tốt thông, độ cơ động, quân treo. | Bơm thẳng tri thức khái niệm cờ (tính trong ~1–2 µs bằng Rust) làm aux loss ngay từ step 1. **0ms khi search** + từ vựng cho Coach. | **GIÁN TIẾP TỐT -> KIỂM CHỨNG RẺ:** Chưa ai làm aux loss trên Chess Transformer lớn; cực rẻ để A/B 5M/20M. Trọng số nhỏ (`0.10`) để không kéo mạng về HCE cũ. | **CHỐT CỨNG** *(cờ A/B độc lập, giữ nếu đường học dịch trái > 2σ)* |
| 4 | **C** (Bellman `Q(s,a) ≈ -V_ema(s·a)`) | 400M thế Leela không có nhãn `Q(s, a)` từng nước -> head **R** trên Move Token của **D** bị đói nhãn trên 95% data! | **PHÁT MINH LÕI #4:** Đổi +10–12% H100 compute lấy 1-ply lookahead tự giám sát cho Top-K nước -> biến 400M thế thành >1.2 tỷ nhãn `Q(s,a)`! | **CƠ SỞ RL MẠNH:** Self-Consistent Values (NeurIPS 2021) + kết hợp **R** (+92 Elo). Chứng minh trực tiếp bằng A/B 20M (so `D+R` có vs không có `C`). | **CHỐT CỨNG** *(bắt buộc có Warmup 15% + Terminal exact override)* |
| 5 | **AL** (Xếp hạng anh em — Sibling Ranking) | MCTS chỉ cần đúng **thứ tự & khoảng cách tương đối** giữa các nước cùng cha; loss độc lập dễ đảo thứ tự cặp sát nút. | Ép Self-Attention giữa Move Tokens (**D**) học chính xác thứ hạng tương đối trên `Q(s, a)`. | **CHỨNG MINH TOÁN HỌC & RANKING RÕ:** Pairwise/ListNet ranking chuẩn; nhất quán với phát hiện Chessformer (+92 Elo chọn nước theo thứ tự value con). | **CHỐT CỨNG** *(gắn trực tiếp lên đầu `Q` của D+R+C)* |
| 6 | **AJ** (Phạt đuôi lỗi — Blunder Penalty) | CE trung bình coi lỗi 1% ở 10 thế dễ ngang 1 lỗi mất 10% ở thế quyết định, nhưng 1 cú blunder giết cả ván. | Phạt bình phương lượng xác suất policy dồn vào nước sai ≥ 5% WinProb -> nén mạnh đuôi lỗi mất Elo. | **ĐO TRỰC TIẾP ĐƯỢC:** Đo thẳng thước `% regret >= 0.05 / >= 0.10` trong `scripts/ab_eval.py` trên tập nóng G2. | **CHỐT CỨNG** |
| 7 | **AM** (Khử nhiễu nhãn Leela) | Self-play Leela bơm nhiễu Dirichlet ở gốc -> đuôi `pi` chứa các nước yếu ăn 1–3% visit. | Làm sạch nhãn policy trên toàn bộ 400M thế Leela, không tốn 1 tham số nào. | **GIÁN TIẾP MẠNH (KataGo Pruning) + A/B RẺ:** Chỉ cần kiểm chứng 2 siêu tham số (`p_min`, `tau_pi`) trên 5M, bắt buộc không làm xấu **AK**. | **CHỐT (qua A/B chọn ngưỡng nhẹ)** |
| 8 | **AK** (Không chôn nước tốt — Recall@Top-3) | PUCT chỉ cứu được nước đúng nếu prior đủ cao để lọt vào ngân sách node (không bị chôn ngoài top-3). | Không cần đẻ thêm loss phức tạp kiểu Soemers MCTS-in-loop. Dùng làm **thước đo phủ quyết** cho `AM / AJ / AL`. | **ĐÃ CÓ SẴN THƯỚC ĐO** trong `scripts/ab_eval.py` (`out_of_top3`). | **CHỐT LÀM THƯỚC ĐO PHỦ QUYẾT** *(không thêm loss thừa)* |

---

## PHẦN B — ĐẶC TẢ CHI TIẾT TỪNG HEAD PHỤ TRỢ & HÀM LOSS

> Mọi head trong mục **1, 2, 3** dưới đây đều nằm trong `self.aux_heads` (`nn.ModuleDict`), **chỉ chạy khi `return_aux=True` lúc train**, và **bị loại bỏ hoàn toàn khi export model thi đấu (0ms overhead)**.

### 1. `[E]` Multi-Horizon Future Board Head (`t + 8, t + 16, t + 32` nửa nước)
- **Dữ liệu đầu vào (sẵn trong `REC_CTX` của `chess_wm/t80.py`):**
  - `fut`: `(B, 3, 32)` uint8 packed nibble -> giải nén trên GPU thành `fut_board: (B, 3, 64)` giá trị `0..12` (cùng góc nhìn bên đi hiện tại vì 8, 16, 32 đều là số nửa nước chẵn!).
  - `fmask`: `(B, 3)` bool — bit `k` = 1 nếu ván chưa kết thúc tại mốc `t + FUT[k]`.
  - **Đồng bộ lật gương `[B]`:** Khi lật cột `a <-> h`, lật đồng bộ cả `fut_board[:, :, flip_idx]`!
- **Kiến trúc 3 nhánh nhỏ đọc từ `z_out` (`(B, 72, D)`):**
  1. **Nhánh 1 — Full Future Square (13 lớp/ô):**
     - `Linear(D -> 3 * 13)` trên `z_out[:, :64, :]` -> logits `(B, 3, 64, 13)`.
     - Loss: Cross-Entropy trung bình trên 64 ô, có trọng số giảm theo chân trời `h_w = [1.0, 0.40, 0.15]`:
       $$\mathcal{L}_{E,\text{sq}} = \frac{\sum_{b,k} fmask_{b,k} \cdot h_{w,k} \cdot \text{CE}(\hat{y}_{b,k}, \text{fut\_board}_{b,k})}{\sum_{b,k} fmask_{b,k} \cdot h_{w,k} + \epsilon}$$
  2. **Nhánh 2 — King & Pawn Structure (4 kênh siêu ổn định ở mốc xa):**
     - Đích rút thẳng trên GPU từ `fut_board`: `[fut==1 (own P), fut==7 (opp P), fut==6 (own K), fut==12 (opp K)]` -> `(B, 3, 64, 4)` float.
     - `Linear(D -> 3 * 4)` trên `z_out[:, :64, :]` -> BCEWithLogits, trọng số đều hơn cho mốc xa `[0.8, 1.0, 1.0]` (vì cấu trúc tốt & vị trí Vua cực kỳ bền vững qua 16–32 ply!).
  3. **Nhánh 3 — Piece Survival / Material Trajectory (12 loại quân):**
     - Đích rút trên GPU: đếm số lượng từng quân `1..12` còn sống ở `fut_board`, chia chuẩn hóa cho số tối đa `[8, 2, 2, 2, 1, 1, 8, 2, 2, 2, 1, 1]` -> `(B, 3, 12)` trong `[0, 1]`.
     - `Linear(2D -> 3 * 12)` đọc từ `[pooled(z_out), z_out[:, 64]]` -> SmoothL1Loss (trọng số `[0.5, 1.0, 1.0]`).
- **Tổng loss E:** $\mathcal{L}_E = \mathcal{L}_{E,\text{sq}} + 0.5\,\mathcal{L}_{E,\text{kp}} + 0.5\,\mathcal{L}_{E,\text{surv}}$.

---

### 2. `[Q]` Multi-Move Prediction Head (`nxt[1], nxt[2], nxt[3]`)
- **Dữ liệu đầu vào (sẵn trong `REC_CTX`):**
  - `nxt`: `(B, 4)` int16 trong `[-1..1857]`.
  - Bỏ qua `nxt[:, 0]` (đã được giám sát đầy đủ bởi phân phối `pi` ở thế gốc). Chỉ học **`k ∈ {1, 2, 3}`** với mask `valid_k = (nxt[:, k] >= 0)`.
- **Xử lý BẮT BUỘC về góc nhìn (Perspective Alignment):**
  - Trong `t80.py:35`, `nxt[:, k]` được mã hóa theo **góc nhìn bên đi tại thế `t + k`**.
  - Do đó:
    - `k = 2` (lượt mình): cùng góc nhìn với `z_out` -> dùng trực tiếp `z_board = z_out[:, :64, :]`.
    - **`k = 1, 3` (lượt đối thủ):** bàn cờ đã bị lật dọc `sq ^ 56`! Phải lấy `z_board_opp = z_out[:, flip_rank_idx, :]` (với `flip_rank_idx[sq] = sq ^ 56`) trước khi đưa vào head cho `k = 1` và `k = 3` để ô `src, dst` trong `BilinearActionHead` khớp đúng vị trí quân trên bàn cờ!
  - **Đồng bộ lật gương `[B]`:** Lật toàn bộ `nxt[:, 1..3]` theo bảng `MIRROR_ACTION_ID` (khi `castling == 0`).
- **Kiến trúc Head (nhẹ, không chạy Move-Reasoning):**
  - Dùng 3 `BilinearActionHead(D, d_proj=64)` độc lập cho `k = 1, 2, 3` (tổng chỉ ~200K params ở `pro_v2`, 0ms khi search).
- **Loss Q:**
  $$\mathcal{L}_Q = \frac{\sum_{k=1}^{3} \alpha_k \cdot \text{MaskedCE}\big(\text{logits}^{(k)},\, \text{nxt}[:, k],\, \text{valid}_k\big)}{\sum_{k=1}^{3} \alpha_k}, \quad \alpha = (0.50,\, 0.30,\, 0.15)$$

---

### 3. `[Z]` Chess Concepts Auxiliary Head (Tính bằng Bitboard Rust)
- **Mục tiêu:** Rút ngắn quá trình tự mò khái niệm cờ mà AlphaZero mất hàng chục triệu thế mới bật ra.
- **Hàm Rust bổ sung (`extract_concepts(boards, flags, ep)` — gộp chung vòng lặp `rayon` với A & D, ~1–2 µs/thế):**
  - **16 khái niệm toàn cục (`concepts_global: (B, 16)` float32, chuẩn hóa về `[-1, 1]` hoặc `[0, 1]`):**
    1. `mat_diff / 39.0` (chênh lệch vật chất)
    2. `phase = non_pawn_mat / 62.0` (giai đoạn ván cờ)
    3–4. `own_mobility / 60.0`, `opp_mobility / 60.0` (tổng số ô được kiểm soát/đi tới của quân phi-Tốt)
    5–6. `own_bishop_pair`, `opp_bishop_pair` (0 hoặc 1)
    7–8. `own_passed_pawns / 4.0`, `opp_passed_pawns / 4.0`
    9–10. `own_isolated_pawns / 4.0`, `opp_isolated_pawns / 4.0`
    11–12. `own_doubled_pawns / 4.0`, `opp_doubled_pawns / 4.0`
    13–14. `own_king_attackers / 6.0`, `opp_king_attackers / 6.0` (số quân địch tấn công vùng 3×3 quanh Vua)
    15–16. `own_center_ctrl / 12.0`, `opp_center_ctrl / 12.0` (số lần kiểm soát 4 ô trung tâm `d4, d5, e4, e5` + mở rộng)
  - **6 khái niệm không gian trên 64 ô (`concepts_spatial: (B, 64, 6)` float32 nhị phân):**
    - `0..1`: Ô có Tốt thông (mình / địch)
    - `2..3`: Ô tiền đồn / ô yếu không bị Tốt địch tấn công được (own outpost / opp outpost)
    - `4..5`: Quân đang bị tấn công nhưng **không được bảo vệ** — hanging piece (mình / địch)
  - **Đồng bộ lật gương `[B]`:** `concepts_global` **bất biến 100%** khi lật gương! `concepts_spatial` chỉ permute theo `sq ^ 7`.
- **Kiến trúc Head & Loss:**
  - Global head: `Linear(2D -> 16)` từ `[pooled(z_out), z_out[:, 64]]` -> `SmoothL1Loss`.
  - Spatial head: `Linear(D -> 6)` từ `z_out[:, :64]` -> `BCEWithLogitsLoss`.
  - $\mathcal{L}_Z = \mathcal{L}_{Z,\text{global}} + \mathcal{L}_{Z,\text{spatial}}$ (đặt trọng số tổng nhỏ `w_Z = 0.10` để định hình khái niệm sớm mà không ép mạng đi theo HCE cổ điển).

---

### 4. `[C]` Top-K Bellman Consistency trên Move Token (`Q_wdl(s, a) ≈ flip(WDL_ema(s·a))`)
- **Mục tiêu:** Tạo nhãn `Q_wdl(s, a)` cho hàng trăm triệu thế Leela bằng 1-ply lookahead trên H100 mà không cần thêm data.
- **Quy trình thực thi trong 1 training step (Batch size `B = 1024`):**
  1. **Warmup Gate (BẮT BUỘC chống bootstrapping collapse):**
     - Với `step < 0.15 * total_steps`: `w_C(step) = 0` (chưa bật **C** vì `EMA_model` chưa đủ chính xác).
     - Từ `0.15 -> 0.25 * total_steps`: ramp-up tuyến tính `w_C` từ `0 -> w_C_max (0.40)`.
  2. **Chọn tập con thế cờ để mở rộng (`B_sub = B // 8 = 128` thế/batch):**
     - Chọn ngẫu nhiên (hoặc ưu tiên thế có entropy cao / surprise cao `[X]`) `B_sub` thế trong batch.
  3. **Chọn `K = 3` nước ứng viên cho mỗi thế:**
     - Lấy `K = 3` nước hợp lệ có điểm cao nhất theo `pi_target` (hoặc trộn Top-2 của `pi_target` + Top-1 của `model_policy` để tự sửa các nước mà model đang hiểu sai!).
  4. **Sinh thế con `s·a` bằng Rust (`step_batch_positions`):**
     - Với mỗi `(s, a_k)` (`B_sub * K = 384` thế con):
       - Đẩy nước `a_k` bằng `shakmaty`, đổi góc nhìn sang bên đi mới, trượt cửa sổ `hist` 1 bước (`hist_child[0] = flip_rank(board_s)`, `hist_child[1..6] = flip_rank(hist_s[0..5])`), cập nhật `rep`, `flags`, `ep`, `atk_bits`.
       - Kiểm tra trạng thái kết thúc chính xác (`term_flag`: `0 = live`, `1 = checkmate`, `2 = draw`).
  5. **Đánh giá đích bằng `EMA_model` (`torch.no_grad()`, `bf16`):**
     - Chỉ chạy `EMA_model` (chỉ cần chạy Square Backbone -> `WDLHead`, **không cần chạy Move-Reasoning hay Aux Heads** -> cực nhanh!) trên các thế con `live` -> thu được `wdl_child = softmax(wdl_logits_ema)` `(384, 3)` `[W, D, L]`.
     - **Đảo góc nhìn về bên đi ở gốc `s`:** `q_target = [L_child, D_child, W_child]`.
     - **Terminal Exact Override:**
       - Nếu `term_flag == 1` (bên đi ở `s` vừa chiếu hết đối thủ): `q_target = [1.0, 0.0, 0.0]`.
       - Nếu `term_flag == 2` (pat / hòa thiếu quân / lặp 3 lần): `q_target = [0.0, 1.0, 0.0]`.
  6. **Tính Loss C:**
     $$\mathcal{L}_C = \text{CE}\Big(Q_{\text{wdl}}(s, a_k),\; \text{stop\_grad}(q_{\text{target}})\Big)$$
  - **Chi phí thực tế trên H100:** `384` forward no-grad không có backward/Move-head chỉ tương đương **~10–12% thời gian 1 step** nhưng tạo ra `384` nhãn lookahead chất lượng cao mỗi step!

---

### 5. `[AL]` Sibling Ranking Loss (Xếp hạng anh em trên `Q(s, a)`)
- **Đầu vào:** Dự đoán scalar $\hat{q}_m = P_{\text{win}}(s, m) + 0.5\, P_{\text{draw}}(s, m)$ suy từ `softmax(Q_wdl(s, m))` của tầng **D + R**.
- **Nhãn chuẩn $v_m \in [0, 1]$ lấy từ 2 nguồn:**
  - *Nguồn 1 (Stockfish MultiPV golden):* `soft_q_win_probs` (có sẵn cho 2–5 nước + mined blunder).
  - *Nguồn 2 (Leela + Bellman C):* $v_m = q_{\text{target, win}} + 0.5\, q_{\text{target, draw}}$ trên `K = 3` nước con vừa chấm ở **C** (sau warmup).
- **Công thức Pairwise Margin-Weighted Logistic Loss (ổn định, không nhạy ngoại lai):**
  - Với mọi cặp nước anh em $(i, j)$ cùng 1 thế thỏa $v_i - v_j > \delta_{\min}$ ($\delta_{\min} = 0.02$ với Stockfish, $0.04$ với Bellman EMA):
    $$\mathcal{L}_{AL} = \frac{\sum_{i,j} (v_i - v_j) \cdot \log\!\Big(1 + \exp\big(-\beta (\hat{q}_i - \hat{q}_j)\big)\Big)}{\sum_{i,j} (v_i - v_j) + \epsilon}, \quad \beta = 12.0$$
  - Trọng số $(v_i - v_j)$ tự động nhân phạt mạnh khi mạng xếp sai nước thắng dưới nước thua, và phạt nhẹ khi 2 nước gần ngang nhau.

---

### 6. `[AJ]` Tail / Blunder-Weighted Policy Loss (Phạt đuôi lỗi)
- **Đầu vào:** Xác suất policy dự đoán trên các nước hợp lệ $p_\theta(m) = \text{softmax}(\text{policy\_logits}_{\text{legal}})$ và điểm chuẩn $v_m \in [0, 1]$ (từ Stockfish MultiPV hoặc Bellman Top-K **C**).
- **Định nghĩa độ hối tiếc (regret) từng nước:**
  $$r_m = \max(0,\; v^* - v_m), \quad v^* = \max_k v_k$$
- **Công thức Tail Regret Penalty (khả vi mượt, bị chặn trên, không bao giờ nổ gradient):**
  $$\mathcal{L}_{AJ} = \sum_{m \in \mathcal{M}_{\text{eval}}} p_\theta(m) \cdot \Big( r_m + \lambda_{\text{tail}} \cdot \max(0,\; r_m - 0.05)^2 \Big), \quad \lambda_{\text{tail}} = 10.0$$
- **Tác dụng:**
  - Khi $r_m = 0$ (nước tối ưu hoặc đồng tối ưu): phạt = `0`.
  - Khi $r_m = 0.03$ (hơi kém nhẹ): phạt tuyến tính nhẹ `0.03`.
  - Khi $r_m = 0.25$ (blunder chết người): phạt nhảy vọt lên `0.25 + 10 × 0.04 = 0.65` -> đẩy cực mạnh xác suất $p_\theta(m)$ về `0`!

---

### 7. `[AM]` Khử nhiễu nhãn Leela & `[AK]` Thước đo phủ quyết Recall@Top-3
- **Soft Pruning bảo toàn Top-3 trên nhãn `pi` của Leela (`unpack()` trong `t80.py`):**
  1. Với mỗi thế cờ Leela, sắp xếp giảm dần theo `pi` (đã sắp sẵn trong `REC["aids"]`, `REC["probs"]`).
  2. Giữ nguyên **ít nhất Top-3 nước** (bảo vệ **AK**, không bao giờ chôn nước tốt thứ 2–3).
  3. Từ vị trí thứ 4 trở đi (`idx >= 3`), cắt về `0` các nước có `pi_idx < p_min` (mặc định A/B thử `p_min ∈ {0.0, 0.015, 0.025}`).
  4. Áp nhiệt độ nhẹ `pi <- pi ** (1.0 / tau_pi)` (A/B thử `tau_pi ∈ {1.0, 0.90, 0.85}`), rồi chuẩn hóa lại `pi / sum(pi)`.
- **Quy tắc phủ quyết `[AK]`:**
  - Mọi cấu hình của `AM`, `AJ`, `AL` đều phải kiểm tra thước `out_of_top3` (`% nước tốt nhất SF nằm ngoài top-3 prior`) trong `scripts/ab_eval.py`. **Cấm giữ bất kỳ ngưỡng cắt nào làm tăng `out_of_top3` > 2σ** dù CE policy giảm!

---

## PHẦN C — NGÂN SÁCH TRỌNG SỐ TỔNG (TOTAL LOSS BUDGET)

Để 8 tín hiệu phối hợp cộng hưởng thay vì đánh nhau về gradient trên H100:

$$\mathcal{L}_{\text{total}} = \underbrace{1.0\,\mathcal{L}_{\text{pol}}^{(\text{AM})} + 1.0\,\mathcal{L}_{\text{wdl/val}} + 0.5\,\mathcal{L}_{Q}^{(R)} + w_C(t)\,\mathcal{L}_C + 0.25\,\mathcal{L}_{AL} + 0.5\,\mathcal{L}_{AJ}}_{\text{Nhóm Chính (~72–75\% ngân sách gradient)}} + \underbrace{0.25\,\mathcal{L}_E + 0.20\,\mathcal{L}_Q^{(\text{nxt})} + 0.10\,\mathcal{L}_Z + 0.15\,\mathcal{L}_F}_{\text{Nhóm Siêu tín hiệu Phụ trợ (~25–28\%, 0ms search)}}$$

- Lưu ý về **2 thang điểm Value** (đã có trong `train_t80.py`):
  - Data **Leela** (`t80/test91/BT4`): dạy `WDLHead` + `Q_wdl` (qua **C**) + `E` + `Q_nxt` + `Z` + `F`.
  - Data **Stockfish Golden MultiPV** (`parquet`): dạy `HLGaussValueHead` + `WDLHead` (theo `wdl_target` SF) + `Q_wdl` (qua **R**) + `AL` + `AJ` + `Z`.
  - Data **Tablebase Syzygy `[G]`** & **Minimal Pairs `[J]`**: dạy cả `WDLHead` và `HLGaussValueHead` (vì WDL tuyệt đối 1/0.5/0 thống nhất trên cả hai thang!).

---

## PHẦN D — KIỂM ĐỊNH & TIÊU CHUẨN CHỨNG MINH (FALSIFICATION)

### 1. Unit Tests bắt buộc (`tests/test_phase2_losses.py`)
1. `test_q_nxt_perspective_alignment`: Tạo thế cờ có nước đáp `nxt[1]` rõ ràng (vd Trắng đi `e2e4`, Đen đáp `e7e5` -> trong `REC_CTX` ghi là `e2e4` góc nhìn Đen) -> kiểm tra `z_board_opp = z_out[:, flip_rank_idx]` đặt đúng token ô `e7` vào chỉ số `src` của `nxt[1]`!
2. `test_e_fmask_zero_leak`: Với các thế cuối ván (`fmask == 0`), `L_E` bằng `0` chính xác, không sinh NaN.
3. `test_c_terminal_override`: Tạo nước chiếu hết 1 nước (`checkmate`) và nước gây pat (`stalemate`) -> xác nhận `C` gán đích exact `[1,0,0]` và `[0,1,0]`, không gọi `EMA_model`.
4. `test_c_warmup_schedule`: Ở `step < 0.15 * total_steps`, `w_C == 0` và không tốn forward `EMA_model`.
5. `test_aj_al_monotonicity`: Tăng xác suất vào nước blunder -> `L_AJ` tăng nghiêm ngặt; đảo thứ tự `q_hat` của 2 nước khác nhau `0.3` WinProb -> `L_AL` tăng mạnh.
6. `test_am_preserves_top3`: Với mọi `p_min`, Top-3 nước của Leela không bao giờ bị cắt về 0.

### 2. Thứ tự A/B sàng lọc Phần 2 (mini 5M -> 20M, 2 seed)
1. **Lượt 1 (Rẻ nhất, sẵn data `REC_CTX`):** `AM` -> `E` -> `Q` -> `E + Q` (kỳ vọng thấy đường học dịch sang trái rõ nhất ở đây).
2. **Lượt 2 (Cần Rust concepts + D/R từ Phần 1):** `Z` -> `AL + AJ` (trên golden MultiPV) -> `C` (Bellman Top-K sau warmup).
3. **Luật giữ/bỏ:** Mọi ý trong Phần 2 đều có **0ms overhead khi search**, nên chỉ cần thắng `> 2σ` trên ít nhất 1 thước chính (và không làm tệ `out_of_top3` của `AK` > 2σ) là **GIỮ**. Ý nào hòa trong `±2σ` ở 20M -> **BỎ để giữ vòng lặp train gọn và nhanh trên H100**.
