# Đặc tả Kiến trúc Phase 2 — Spatial-Causal Tensor-Backup World Model (SC-TBWM v5.0)

> **Trạng thái:** Bản chốt kiến trúc đột phá Phase 2 (12/2026). Kế thừa trực tiếp checkpoint Phase 1 `chess_world_model_v4.1_final` (preset `pro`, $38.51\text{M}$ tham số, $d = 480$, $8$ heads, $\text{FFN} = 1216$, $72$ token).
> **Tuyên ngôn Kiến trúc:** Phá bỏ 3 định đề 70 năm tuổi của AI cờ vua (Scalar Minimax Backup, Nhánh tìm kiếm cô lập, và Lọc thầy thụ động bằng CPU), biến chính không gian ẩn 64 ô cờ thành một **bộ máy truyền ngược nhân quả không-thời gian** chạy hoàn toàn trên GPU.
> **Mục tiêu kép:** (1) Đẩy sức cờ thực chiến từ $\approx 2600$ lên $3000\text{--}3150+$ UCI\_Elo; (2) Xuất **Đồ thị Chứng minh Nhân quả (Causal Proof Packet)** loại bỏ hoàn toàn hiện tượng LLM bịa cờ khi tích hợp **Chess Coach + Qwen**.

---

## 0. Điểm xuất phát (Số đo Thực nghiệm Phase 1)

| Hạng mục | Số đo Thực tế |
| :--- | :--- |
| **Backbone Phase 1** | Encoder $5\text{L}$ ($13.76\text{M}$) · Dynamics $4\text{L}$ ($12.59\text{M}$) · Brain $4\text{L}$ ($11.24\text{M}$, $29\%$) · Heads ($0.93\text{M}$) |
| **Biểu diễn Latent** | $72 \times 480$ ($64$ Square Tokens + $1$ `[RULE]` + $7$ `[REG]`), đối xứng góc nhìn 0 tham số ($\Pi_{\text{inv}}$) |
| **Hiệu năng Phase 1 (VAL)** | `pol_top1` $= 52.4\%$ · `exact_t6` $= 99.6\%\text{--}99.92\%$ · `regret_mae` $= 0.062$ · `voc_mae` $= 0.052$ |
| **Sức cờ (VoC, Ep 1)** | $\approx 2600\text{--}2659$ UCI\_Elo (`avg_voc_depth` $= 2.00$, $50$ ván tốn $295\text{s}$) |
| **Ablation Brain** | Tắt Brain: `pol_top1` $51.4\% \to 18.1\%$, `regret_mae` $0.056 \to 0.185$; `Dynamics` bất biến ($99.92\%$) |

---

## 1. Bốn Đột phá Phá vỡ Định đề Cũ

| Định đề Cũ (AlphaZero / Lc0 / v4.3) | Đột phá trong SC-TBWM v5.0 |
| :--- | :--- |
| **Scalar Backup:** Chỉ đẩy 1 con số vô hướng $V \in \mathbb{R}$ từ lá về gốc, vứt bỏ thông tin quân/ô gây họa. | **Spatial-Tensor Minimax Backup:** Đẩy ngược nguyên tensor $64$ ô cờ $\Delta_t \in \mathbb{R}^{72 \times 480}$ ngược dòng thời gian từ ply $K \to 0$. |
| **Nhánh Cô lập:** Các nhánh tìm kiếm unroll mù quáng tách rời nhau, không chia sẻ khám phá chiến thuật. | **Synchronized Wave Search:** Giao tiếp liên nhánh theo từng tầng sóng (Neural Killer + Soft Transposition) + Cắt tỉa Alpha-Beta khả vi. |
| **Lọc Thầy Thụ động:** Đốt CPU chạy Stockfish depth $8$ để lọc, tự khóa trần ở depth $16\text{--}18$, tự chơi đối xứng. | **Self-Contradiction Oracle & Red-Team Hunter:** Lọc 0-CPU bằng Mâu thuẫn Thời gian + Hoán vị Chu trình $\to$ dồn CPU chấm Stockfish depth $22\text{--}24$. |
| **Soft-Prompt Hộp đen:** Ném vector `[REG]` cho Qwen khiến LLM dễ ảo giác bịa lý do cờ vua. | **Neuro-Symbolic Causal Proof Graph:** Xuất Bản đồ Quy kết Nhân quả 64 ô chỉ đích danh ô/quân thủ phạm và bước đứt gãy $t^*$. |

---

## 2. Đột phá 1: Spatial-Tensor Minimax Backup (Truyền ngược Tín dụng Không-Thời gian)

Khác với Stockfish (không có latent 64 ô) hay MuZero (latent trừu tượng mất tọa độ), v5.0 tận dụng trực tiếp việc `Dynamics` giữ chuẩn vật lý $99.92\%$ qua $6$ ply để xây dựng phép **truyền ngược không gian khả vi**.

### 2.1. Kiến trúc `BackwardCreditPropagator` ($g_\phi^{\text{back}}$, $\approx 2.5\text{M}$ tham số)
Gồm $2$ lớp Cross-Attention nhẹ + **Inverse Action Router** (định tuyến ngược từ ô đích $v \to$ ô xuất phát $u$):

1. **Chiều xuôi (`Dynamics` đã đóng băng):**
   $$Z_0 \xrightarrow{a_0} \hat{Z}_1 \xrightarrow{a_1} \dots \xrightarrow{a_{K-1}} \hat{Z}_K$$
2. **Khởi tạo Tín hiệu Thảm họa tại nút lá ($t = K$):**
   $$\Delta_K = \text{LeafCredit}_\phi\big(H_K,\; V_K - V_{\text{sibling\_best}}\big) \in \mathbb{R}^{72 \times 480}$$
3. **Truyền ngược dòng thời gian ($t = K \to 0$):**
   Đẩy nguyên tensor cảnh báo qua từng nước đi đảo ngược $a_{t-1}^{-1}$ kèm phép lật góc nhìn 0 tham số $\Pi_{\text{inv}}$:
   $$\Delta_{t-1} = \Pi_{\text{inv}}\Big(g_\phi^{\text{back}}\big(\Delta_t,\; \hat{Z}_{t-1},\; a_{t-1}^{-1}\big)\Big)$$
4. **Phủ "Bóng ma Tương lai" lên 64 ô cờ hiện tại ($t = 0$):**
   $$H_0^{\text{causal}}[0:64] = H_0^{(0)}[0:64] + \gamma_{\text{back}} \odot \text{CrossAttn}_\phi\Big(Q = H_0^{(0)}[0:64],\; K, V = \big\{\Delta_0^{(i)}[0:64]\big\}\Big)$$
   với cổng khởi tạo **Zero-Init** ($\gamma_{\text{back}} = 0$ tại Step $0$) đảm bảo tương thích tuyệt đối với checkpoint Phase 1 ($\text{KL} = 0$).

**Hiệu ứng nổi:** Từng quân cờ ở $t = 0$ trực tiếp mang theo vector cảnh báo về hậu quả của chính nó sau $6$ nước (ví dụ: quân Xe ở `e1` nhận trực tiếp tín hiệu "mất hàng ngang 1 tại ply 6" dội ngược về đúng ô `e1`).

---

## 3. Đột phá 2: Synchronized Wave Search & Neural Killer/Transposition Memory

Thay vì unroll cố định $B = 4, R = 2$ độc lập, v5.0 vận hành $N$ nhánh hoạt động ($N \le 16$) **đồng bộ theo từng tầng sóng** ($t = 1, 2, \dots, K$) ngay trong một batch GPU.

### 3.1. Giao tiếp Liên nhánh theo Sóng (Wave-Level Inter-Branch Attention)
Sau mỗi bước `Dynamics` ở độ sâu $t$, $7$ token `[REG]` của toàn bộ $N$ nhánh đang sống trao đổi thông tin trực tiếp qua $1$ lớp Attention theo chiều `branch` ($\approx 1.2\text{M}$ tham số, tốn $< 0.2\text{ ms}$ trên A100):
$$R_t^{(1 \dots N)} \leftarrow R_t^{(1 \dots N)} + \gamma_{\text{wave}} \odot \text{MultiHeadAttn}_{\text{branch}}\big(R_t^{(1 \dots N)}\big)$$
* **Zero-Init:** $\gamma_{\text{wave}} = 0$ lúc khởi tạo.
* **Cơ chế nổi:** Hình thành tự động **Neural Killer Heuristic** (đòn chiến thuật phát hiện ở nhánh $A$ lập tức lan sang nhánh $B$) và **Soft Transposition Merging** (các thứ tự nước đi khác nhau dẫn về cùng cấu trúc cờ tự cộng hưởng giá trị mà không cần bảng băm CPU).

### 3.2. Cắt tỉa Alpha-Beta Khả vi (Dynamic Beam Reallocation)
Tại mỗi tầng sóng $t$, cổng cắt tỉa siêu nhẹ so sánh từng nhánh với ngưỡng mạnh nhất của các nhánh anh em:
$$g_t^{(i)} = \sigma\Big(\text{MLP}\big(R_t^{(i)},\; \max_{j} V_t^{(j)}\big)\Big)$$
Các nhánh có $g_t^{(i)} < \tau_{\text{prune}}$ bị cắt ngay ở ply $1\text{--}2$, **dồn toàn bộ ngân sách batch GPU** cho $1\text{--}2$ biến ép buộc sống còn đi sâu thẳng tới ply $6\text{--}8$ với tổng thời gian suy luận không đổi.

---

## 4. Đột phá 3: Self-Contradiction Oracle & Red-Team Blindspot Hunter

Giải quyết dứt điểm nút thắt CPU Labeler và phá vỡ trần Stockfish depth $16\text{--}18$ của v4.3.

### 4.1. Lọc Điểm Mù 0-CPU bằng Mâu thuẫn Nội tại (Zero-CPU Surprise Score)
Thay vì chạy Stockfish depth $8$ để lọc, chính World Model tự vạch mặt điểm mù trên GPU ($> 1000\text{ pos/s}$) bằng $2$ thước đo:

1. **Mâu thuẫn Thời gian (Temporal Discrepancy):**
   $$\mathcal{C}_{\text{time}}(s) = \big|V\big(H_0^{(0)}\big) - V\big(H_0^{\text{causal}}\big)\big|$$
   Đo độ xung đột giữa trực giác ban đầu và kết quả sau khi chạy Spatial-Tensor Backup.
2. **Mâu thuẫn Hoán vị Chu trình (Transposition Cycle Violation):**
   Với các bộ nước đi có thể đảo thứ tự $(a_1, b_1, a_2)$ và $(a_2, b_1, a_1)$ dẫn về cùng một bàn cờ thật:
   $$\mathcal{C}_{\text{cycle}} = \big\|\hat{Z}(a_1, b_1, a_2) - \hat{Z}(a_2, b_1, a_1)\big\|_2$$
   Định luật bất biến toán học tuyệt đối không cần Stockfish — $\mathcal{C}_{\text{cycle}}$ lớn báo hiệu điểm ảo giác của `Dynamics` + `Brain`.

**Routing Oracle:** Chỉ gửi **top $5\text{--}8\%$ thế cờ** có $\mathcal{C}_{\text{time}}$ hoặc $\mathcal{C}_{\text{cycle}}$ cao nhất sang CPU. Nhờ giảm $10\times$ lưu lượng, trên cùng $12$ nhân CPU ta nâng thẳng Stockfish Labeler lên **MultiPV 4, depth $22\text{--}24$**.

### 4.2. Asymmetric Red-Team Self-Play (Kẻ Săn Lỗ Hổng)
Thay $70\%$ tự chơi đối xứng bằng cấu trúc **50% Red-Team + 30% Đấu Stockfish ($2700\text{--}3000$) + 20% Tự chơi chuẩn**:
* **Bên A (Proposer):** Đánh tối ưu bình thường.
* **Bên B (Adversarial Hunter):** Chọn nước theo mục tiêu gài bẫy vào điểm mù của Bên A:
  $$a_{\text{hunter}} = \arg\max_{a} \Big[ Q(s, a) + \alpha \cdot \hat{u}_{\text{surprise}}(s, a) \Big]$$

---

## 5. Đột phá 4: Neuro-Symbolic Causal Proof Graph cho Qwen

Loại bỏ hoàn toàn hiện tượng LLM bịa lý do cờ vua bằng cách khai thác trực tiếp sản phẩm phụ 0-chi-phí của Đột phá 1:

### 5.1. Bản đồ Quy kết Nhân quả 64 Ô (Causal Blame Map)
$$c_0(sq) = \big\|\Delta_0^{\text{user}}[sq] - \Delta_0^{\text{best}}[sq]\big\|_2, \quad sq \in \{0 \dots 63\}$$

### 5.2. Gói Chứng minh Nhân quả (Causal Proof Packet) truyền sang Qwen
1. **Top-3 Ô cờ Thủ phạm tại $t = 0$:** Các ô có $c_0(sq)$ lớn nhất (chỉ đích danh quân quá tải, ô yếu, Vua hở).
2. **Quỹ đạo Đứt gãy (Cliff Ply $t^*$):** Chính xác bước $t^* = \arg\max_t |V_t - V_{t-1}|$ nơi thế cờ sụp đổ trong chuỗi phản đòn.
3. **Cặp Đối chứng Phản thực:** Nước đi của học viên $a_{\text{user}}$ + chuỗi phản đòn tối ưu + biên sụt $\Delta V$ đối chiếu với nước chuẩn.
4. **7 Soft-Prompt Tokens từ `[REG]` sau Wave Search:** Cung cấp ngữ cảnh chiến lược mềm đi kèm.
5. **Bộ lọc Sư phạm (`Decision-Theoretic VoC`):** Chỉ chọn $3\text{--}5$ bước ngoặt có $u^*(s) = \text{clip}\big(p_{\text{SF}}(s, a^*) - p_{\text{SF}}(s, a_0),\, 0,\, 1\big)$ cao nhất để Qwen giảng sâu.

---

## 6. Nền tảng Bổ trợ: Episodic Bypass & Self-Healing OOD Dynamics

1. **Episodic Bypass (Đánh thức kênh lịch sử `19--21`):**
   $$Z_0^{\text{hist}} = Z_0 + \alpha_{\text{hist}} \odot \text{MLP}_{\text{zero}}\big(e_{\text{rep1}},\, e_{\text{rep2}},\, e_{\text{hmc}},\, e_{\text{phase}}\big)$$
   Chỉ cộng vào `[RULE]` ($64$) và `[REG]` ($65 \dots 71$), $\alpha_{\text{hist}} = 0$ lúc khởi tạo. Học trực tiếp luật lặp 3 lần và đồng hồ 50 nước từ lịch sử thật của Actor, triệt tiêu lỗi `LẶP_KHI_ĐANG_HƠN`.
2. **Self-Healing OOD Dynamics (LoRA $r = 4$):**
   Actor kiểm tra ngẫu nhiên $10\%$ quỹ đạo $6$ ply tưởng tượng trên bàn cờ thật (`shakmaty`). Các ca `exact_t6 < 100%` hoặc `illegal_move_prob > 0.05` đi vào OOD Buffer; mỗi $500$ step chạy $10$ bước cập nhật **LoRA $r = 4$** trên `Dynamics` ($\text{lr} = 3 \times 10^{-6}$, trộn $50\%$ OOD + $50\%$ Phase 1).

---

## 7. Hàm Mất Mát & Ngân sách Tham số ($1 \times \text{A100}$ Colab)

### 7.1. Hàm Loss Phase 2
$$\mathcal{L}_{\text{v5}} = \mathcal{L}_{\pi}^{\text{SF}} + \lambda_V \mathcal{L}_V^{\text{SF}} + \lambda_u \mathcal{L}_{u^*} + \lambda_{\text{cycle}} \mathcal{C}_{\text{cycle}} + \beta(s)\, \text{KL}\big(\pi_\theta \,\|\, \pi_{\text{P1}}\big) + \lambda_{\text{P1}} \mathcal{L}_{\text{Phase1}}^{\text{replay}}$$
* **Adaptive-KL theo VoC:** $\beta(s) = \beta_{\max}(1 - \hat{u}_{\text{cal}}(s)) + \beta_{\min}\hat{u}_{\text{cal}}(s)$ — khóa chặt KL ở thế cờ êm, nới lỏng ở thế cờ vách đá.
* **Cycle Consistency Loss ($\mathcal{C}_{\text{cycle}}$):** Tự giám sát không cần Stockfish để ép `Dynamics` + `Brain` bất biến theo hoán vị nước đi.

### 7.2. Phân vùng Tham số (Tổng $\approx 42.7\text{M}$ — chỉ thêm $\approx 4.2\text{M}$ so với Phase 1)

| Thành phần kiến trúc | Trạng thái Phase 2 | Tham số Mở | Learning Rate & Ràng buộc |
| :--- | :--- | :---: | :--- |
| **Encoder $5\text{L}$ ($13.76\text{M}$)** | Đóng băng hoàn toàn | $0$ | Bảo toàn thị giác Phase 1 |
| **Dynamics $4\text{L}$ ($12.59\text{M}$) + Physical Heads** | Đóng băng + **LoRA $r = 4$** | $\approx 0.25\text{M}$ | $3 \times 10^{-6}$ (chỉ chạy trên OOD Buffer) |
| **`BackwardCreditPropagator` ($2\text{L}$)** | Mở mới (**Zero-Init** $\gamma_{\text{back}} = 0$) | $\approx 2.50\text{M}$ | $3 \times 10^{-5}$ (warmup $500$ step) |
| **`WaveInterBranchAttn` ($1\text{L}$)** | Mở mới (**Zero-Init** $\gamma_{\text{wave}} = 0$) | $\approx 1.20\text{M}$ | $3 \times 10^{-5}$ (warmup $500$ step) |
| **Pruning Gate + Episodic Bypass** | Mở mới (**Zero-Init** $\alpha_{\text{hist}} = 0$) | $\approx 0.50\text{M}$ | $5 \times 10^{-5}$ |
| **Brain $4\text{L}$ ($11.24\text{M}$) + Heads ($0.93\text{M}$)** | Mở toàn bộ | $\approx 12.17\text{M}$ | $1.0\text{--}1.5 \times 10^{-5}$, giữ $\text{KL} \in [0.02, 0.08]$ |

---

## 8. Lộ trình Triển khai & Tiêu chí Nghiệm thu

**Thước đo chuẩn:** `eval_arena.py --stockfish-elo 2600,2900,3100 --games 50 --sf-movetime 1`. Mọi giai đoạn chỉ được chốt nếu vượt mốc trước đó ngoài biên sai số.

| Giai đoạn | Nội dung Triển khai | Tiêu chí Nghiệm thu |
| :--- | :--- | :--- |
| **GĐ 0** | Chốt Phase 1 Epoch 2 | Vượt mốc `~2600–2659` UCI\_Elo |
| **GĐ 1** | Kích hoạt **Self-Contradiction Oracle** + **Red-Team Hunter** + Stockfish d22–24 + Episodic Bypass | $+80\text{--}120$ Elo; triệt tiêu lỗi `LẶP_KHI_ĐANG_HƠN` |
| **GĐ 2** | Cắm **`WaveInterBranchAttn`** + **Latent Alpha-Beta Pruning** + **Decision-Theoretic VoC** | Wave Search thắng VoC cũ ở cùng thời gian/nước |
| **GĐ 3** | Cắm **`BackwardCreditPropagator`** (Spatial-Tensor Backup) | Vượt mốc $2950\text{--}3100+$ UCI\_Elo; `Causal Blame Map` khớp $\ge 85\%$ ô chiến thuật |
| **GĐ 4** | Kết nối **Causal Proof Packet** sang **Qwen** | Tỷ lệ ảo giác cờ vua của Qwen $< 5\%$ trên tập kiểm thử sư phạm |