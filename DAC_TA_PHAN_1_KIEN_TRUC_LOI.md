# ĐẶC TẢ KỸ THUẬT PHẦN 1 — KIẾN TRÚC LÕI & ĐẦU VÀO (CHESS MIND V5 / H100)

- **Ngày chốt đặc tả:** 16/12/2026 *(Đã cập nhật sau review: chốt cứng F là Phát minh lõi #2, bỏ P khỏi Phase Train, đẩy T sang nhóm Scale sau)*
- **Phạm vi chốt cuối Phần 1:** **9 thành phần cốt lõi** (`W, V, A, AE, AC, AD, F, D, R`). *(2 thành phần ban đầu là `T` đã đẩy sang Phần 4 Scale sau, `P` đã loại khỏi Phase Train).*
- **Mục tiêu tối thượng:** Kiến trúc đột phá giúp mạng 28–30M active params **học và biểu diễn cờ vua vượt trội gấp nhiều lần Leela / Vanilla Transformer với ít data hơn hẳn** (400M thế trên H100 thay vì hàng tỷ thế).
- **Nguyên tắc kiểm định:** Không giữ ý chỉ vì "nghe hay". Mọi ý phải trả lời được 3 câu hỏi: *(1) Tại sao làm? (2) Đột phá gì? (3) Chứng minh được không? Nếu không chứng minh được trong A/B -> cắt bỏ.*

---

## PHẦN A — REVIEW PHẢN BIỆN & CHỐT CẤP ĐỘ CHO 11 Ý

| # | Ý | Tại sao làm? (Lỗ hổng bản gốc) | Tác dụng / Đột phá | Có chứng minh được không? | Phán quyết chốt |
|---|---|---|---|---|---|
| 1 | **W** (Lịch sử 7 thế) | Cờ vua không Markov 1 thế tĩnh; bản gốc mù lặp 3 lần & nhịp nước vừa đi. | Cấp thông tin động học ngắn hạn với **0 token phụ** (ghép vào `sq_proj`). | **ĐÃ CHỨNG MINH MẠNH:** Chessformer (arXiv 2605.19091) đo 0→7 thế tăng **54.0% → 55.4% top-1**. Data `REC_CTX` đã có sẵn `hist(7,32)`. | **CHỐT CỨNG** *(bắt buộc kèm History Dropout 15% để không sập trên G/J/puzzle)* |
| 2 | **V** (GAB kiểu Chessformer) | `DynamicGeometricBias` ở `layers.py:178` lấy `mean(64 ô)` -> mất vị trí quân; chỉ có 18 mặt phẳng cứng. | Giữ trọn vị trí 64 ô + học tự do `4096 × d3` quan hệ không gian cờ. | **ĐÃ CHỨNG MINH MẠNH:** Chessformer ablation 4M đạt **+83 ± 18 Elo**; trong Lc0 191M đạt **+112 ± 7 Elo**. | **CHỐT CỨNG** |
| 3 | **A** (Đồ thị tấn công thật) | Transformer thuần mất 2–4 lớp đầu chỉ để tự học lại ray-casting (đường bị chặn/mở, ghim, x-ray). | **PHÁT MINH LÕI #1:** Giải phóng 2–4 lớp đầu -> tăng chiều sâu tư duy hiệu dụng từ 10 lên ~13–14 lớp mà không tốn data học lại luật. | **CHƯA CÓ BÀI BÁO ENGINE LỚN -> CHỨNG MINH TRỰC TIẾP:** So `V` vs `V+A` ở 5M/20M (đo riêng lỗi chiến thuật & đường học dịch trái). Cực rẻ tham số (+1.1K params). | **CHỐT CỨNG** *(cờ A/B độc lập, giữ nếu thắng > 2σ và chậm <10% hoặc thắng >3σ)* |
| 4 | **AE** (16 head × 32) | Bản cũ `8 head × 60` thiếu kênh quan hệ và phải pad `60→64` cho SDPA. | 16 head chuyên biệt cho 16 kiểu quan hệ (tấn công, ghim, tốt, Vua...); `d_head=32` tối ưu kernel H100/L4. | **ĐÃ CHỨNG MINH MẠNH:** Chuẩn thực chiến của BT4 (32×32) & Chessformer (d_head=32). | **CHỐT CỨNG** *(mặc định của `pro_v2`)* |
| 5 | **AC** (Gated Attention) | Softmax attention bị "attention sink" khi ô không có mục tiêu đáng chú ý (rất nặng ở tàn cuộc ít quân). | Cho phép từng head tự tắt/mở dòng thông tin; train ổn định hơn, chịu LR cao hơn. | **ĐÃ CHỨNG MINH MẠNH:** NeurIPS 2025 Oral (arXiv 2505.06708), dùng trong Qwen3-Next; chậm <2%. | **CHỐT CỨNG** |
| 6 | **AD** (Value Residual) | Qua 10 lớp sâu, chi tiết quân cờ gốc (`v_1`) bị hòa loãng (over-smoothing). | Bơm trực tiếp `v_1` của lớp 1 vào mọi lớp sau -> bảo toàn chi tiết bàn cờ. | **ĐÃ CHỨNG MINH MẠNH:** ResFormer (arXiv 2410.17897) giảm **15–20% data** ở cùng mức loss, ~0ms chậm. | **CHỐT CỨNG** |
| 7 | **D** (Move Tokens + SEE) | `BilinearActionHead` (`q_u · k_v`) mù chuỗi đổi quân (SEE) và không thể so sánh các nước ứng viên với nhau. | **PHÁT MINH LÕI #2:** Biến Policy Head thành tầng phân tích chiến thuật có sự thật SEE + so sánh anh em trực tiếp. | **CƠ SỞ TOÁN HỌC + GIÁN TIẾP MẠNH:** Bilinear không biểu diễn được SEE đa bước; DeepMind/Chessformer chứng minh đánh giá trực tiếp hành động vượt xa policy mù (+92 Elo). Chứng minh trực tiếp qua A/B đuôi lỗi AJ. | **CHỐT CỨNG** *(bản tối ưu `d_move=256`, 1 lớp residual trên Bilinear để không chết tốc độ)* |
| 8 | **R** (Head `Q_wdl(s, a)`) | Policy chỉ cho xác suất, không cho biết nước thứ 2 thua nước nhất 0.1% hay 40% WinProb. | Xuất `Q_wdl(s, a)` cho từng nước hợp lệ ngay từ Move Token của **D** -> làm nền cho **C, AL, AJ** & FPU của MCTS. | **ĐÃ CHỨNG MINH MẠNH:** DeepMind (2402.04494): **83.3% vs 65.7%** puzzle; Chessformer: **+92 Elo** không search. Chi phí thêm ~0%. | **CHỐT CỨNG** |
| 9 | **F** (Mạch Prophylaxis) | Mạng thường chỉ hỏi "mình đi gì?", không tường minh hóa "đối thủ đang dọa gì?". | Tạo mạch phòng ngừa tường minh bên trong mạng (+ dùng lại cho Coach). | **CHƯA CÓ CHỨNG MINH -> RỦI RO ĐẦU ĐỘC BACKBONE:** Nếu dự đoán ở lớp 6 sai có thể làm nhiễu lớp 7–10, và null-move lỗi khi `check==1` / zugzwang. | **CHỐT CÓ ĐIỀU KIỆN (GATED):** A/B `mode="aux"` (0ms, an toàn) vs `mode="feedback"` (zero-init gate lớp 6→7). `feedback` không thắng `aux` > 1.5σ -> chỉ giữ `aux`. |
| 10 | **T** (MoE ở FFN) | Muốn dung lượng ~46–60M params mà active FLOPs chỉ như ~30M. | Chuyên biệt hóa FFN theo kiểu thế cờ (khai/chiến thuật/thế trận/tàn cuộc). | **BẰNG CHỨNG HỖN HỢP + RỦI RO TỐC ĐỘ SEARCH:** M2CTS (+122 Elo), DeepSeekMoE mạnh trên LLM. **NHƯNG** khi MCTS batch nhỏ (32–128), GPU vẫn phải đọc VRAM cả 4 expert -> có thể chậm như mạng dense to, và dễ xung đột Muon/µP. | **CHỐT CÓ ĐIỀU KIỆN (GATED):** Không khóa cứng! Chỉ bật ở bản Final nếu thắng > 3σ ở 20M **VÀ** đo `ms/1024` trên GPU thi đấu không bị chậm quá ngưỡng. Không đạt -> **CẮT BỎ**. |
| 11 | **P** (Uncertainty Head) | Mạng có `WDL`/`HL-Gauss` nhưng chưa tách rõ sai số kỳ vọng `|V - V_true|`. | Hỗ trợ MCTS phân bổ node vào nhánh khó đoán. **Không phải đột phá giúp ít data.** | **BẰNG CHỨNG YẾU/NHỎ:** Ergodice Lc0 chỉ báo ~+20 Elo; không có chứng minh cải thiện sample efficiency. | **PHỤ TRỢ SIÊU NHẸ:** Chỉ gắn 1 lớp Linear với `detach()` (hoặc `w=0.02`) để **tuyệt đối không làm nhiễu backbone**. Nếu không giúp MCTS -> cắt bỏ. |

---

## PHẦN B — KIẾN TRÚC TỔNG THỂ & NGÂN SÁCH THAM SỐ

### 1. Preset cấu hình (`V5CoreConfig`)

| Tham số | `tiny` (unit test CPU) | `mini` (A/B 5M–20M) | `pro_v2` (H100 400M) |
|---|---|---|---|
| `d_model` | 64 | 256 | **512** |
| `n_sq_layers` (backbone 72 token) | 2 | 8 | **10** *(hoặc 9 nếu cần giữ đúng FLOPs cũ)* |
| `n_heads` (`d_head = 32` [AE]) | 2 | 8 | **16** |
| `d_ff` (SwiGLU dense) | 128 | 512 | **1024** |
| `num_registers` (`[REG]`) | 7 | 7 | **7** |
| `total_tokens` (`64 + 1 + 7`) | 72 | 72 | **72** |
| `d_gab_sq` / `d_gab_basis` [V] | 8 / 8 | 16 / 16 | **32 / 32** |
| `n_atk_channels` [A] | 7 | 7 | **7** |
| `threat_layer_idx` [F] | 1 | 5 | **6** (sau lớp index 5, 0-based) |
| `d_move` / `n_move_heads` / `d_ff_move` [D] | 32 / 2 / 64 | 128 / 4 / 256 | **256 / 8 / 512** |
| `moe_n_routed` / `moe_d_ff_exp` [T] | 3 / 64 | 3 / 256 | **3 / 512** *(1 shared + 3 routed, top-1)* |
| **Tổng params (không MoE)** | ~0.2M | ~6.4M | **~30.1M** *(gốc: 27.66M, +8.7%)* |
| **Tổng params (có MoE [T])** | ~0.3M | ~10.4M | **~45.8M total / ~30.1M active** |

### 2. Nguyên tắc bất biến: Khởi tạo 0 (Exact Step-0 Identity)
Mọi cờ kiến trúc mới (`use_history`, `gab_mode="chessformer"`, `use_attack_bias`, `use_gated_attn`, `use_value_residual`, `threat_mode`, `use_move_reasoning`) phải có tùy chọn khởi tạo sao cho ở bước 0 (khi tắt nhánh mới hoặc load từ trọng số nền):
- Các nhánh cộng thêm (residual/bias/gate) có đầu ra bằng **0** (hoặc nhân tử bằng **1**), nhưng lớp chiếu bên trong khác 0 để nhận gradient ngay ở backward step 1 (kiểm bằng `tests/test_model_v5.py`).

---

## PHẦN C — ĐẶC TẢ CHI TIẾT TỪNG MODULE

### Module 1: Đầu vào 64 ô + Lịch sử 7 thế `[W]`
- **Vị trí code:** `chess_wm/features.py`, `chess_wm/model_v5.py`.
- **Input tensors (góc nhìn bên đi — Side-To-Move canonical):**
  - `sq_cur`: `(B, 64, 19)` float32 — giữ nguyên 100% công thức `build_features()` hiện tại (12 quân + 1 trống + 4 castling + 1 ep + 1 check).
  - `rule_feats`: `(B, 18)` float32 — 16 kênh gốc của `features.py` + **2 kênh mới**:
    - `rule[:, 16] = nhist.float() / 7.0` (độ dài lịch sử thực có trong `[0, 1]`)
    - `rule[:, 17] = (nhist > 0).float()` (cờ nhị phân `has_hist`)
  - `hist_boards`: `(B, 7, 64)` uint8 (giá trị `0..12`, giải nén từ `REC_CTX["hist"]`, cùng góc nhìn bên đi hiện tại; các bước vượt `nhist` điền `0`).
  - `rep_bits`: `(B, 8)` float32 (giải nén từ `REC_CTX["rep"]`: bit `k` = thế cách `k` nửa nước là thế lặp lại; bit 0 = thế hiện tại).
- **Biến đổi thành đặc trưng lịch sử trên 64 ô (`sq_hist`):**
  - Mỗi trong 7 thế trước được one-hot 12 kênh quân (`1..12`, bỏ ô trống) -> `(B, 64, 7 * 12 = 84)`.
  - Broadcast `rep_bits` `(B, 8)` vào 64 ô -> `(B, 64, 8)`.
  - Ghép thành `sq_hist`: `(B, 64, 92)`.
- **Phép chiếu tách nhánh (đảm bảo tương thích bước 0 & không phụ thuộc cứng vào lịch sử):**
  $$z_{\text{sq}}^{(0)} = \text{Linear}_{19 \to D}(sq_{\text{cur}}) + \text{Linear}_{92 \to D}^{\text{zero}}(sq_{\text{hist}}) + E_{\text{pos}}$$
  trong đó $\text{Linear}_{92 \to D}^{\text{zero}}$ khởi tạo weight và bias bằng **0** (hoặc rất nhỏ `std=1e-3` khi train từ đầu).
- **Xử lý ngoại lệ bắt buộc:**
  1. **History Dropout (khi train):** Với mọi mẫu có `nhist > 0`, ngẫu nhiên gán `sq_hist = 0`, `nhist = 0`, `has_hist = 0` với xác suất $p_{\text{drop}} = 0.15$. Đảm bảo mạng chơi mạnh hoàn hảo trên data không có lịch sử (**G** Tablebase, **J** Minimal Pairs, Stockfish parquet, thế puzzle).
  2. **Đồng bộ lật gương `[B]`:** Khi lật cột `a <-> h` (`sq -> sq ^ 7`), bắt buộc lật **cả `sq_cur` và cả 7 mặt phẳng `hist_boards`**!

---

### Module 2: Chessformer GAB `[V]` + Attack-Graph Attention Bias `[A]`
- **Vị trí code:** `chess_wm/layers.py` (lớp `ChessformerAttackBias`), `rust/chess_wm_loader/src/lib.rs` (hàm sinh bitmask tấn công).

#### 2.1. Nhánh `[V]` — Position-Preserving Chessformer GAB
Thay vì `z[:, :64, :].mean(dim=1)` làm mất vị trí, tính trực tiếp từ embedding đầu vào `z_in` `(B, 72, D)` sau `in_norm`:
1. Nén mỗi ô từ `D` về `d_g` (`32` ở `pro_v2`, `16` ở `mini`):
   $$c = \text{Linear}_{D \to d_g}(z_{\text{in}}[:, :64, :]) \in \mathbb{R}^{B \times 64 \times d_g}$$
2. Trải phẳng giữ nguyên vị trí 64 ô + nối token `[RULE]`:
   $$u = \text{concat}\big(\text{flatten}(c),\, z_{\text{in}}[:, 64, :]\big) \in \mathbb{R}^{B \times (64 d_g + D)}$$
3. Qua MLP bottleneck (2 lớp, SiLU) ra trọng số trộn cho cả 18 mặt phẳng hình học cố định `geo_basis` `(18, 64, 64)` VÀ `d_b` (`32`) mặt phẳng học được `learned_basis` `(d_b, 64, 64)` dùng chung toàn model:
   $$w_V = W_{\text{static}} + \text{MLP}(u) \in \mathbb{R}^{B \times H \times (18 + d_b)}$$
   - Khởi tạo: `learned_basis ~ N(0, 0.02)`, trọng số chiếu cuối của `MLP` và phần `W_static[:, 18:]` khởi tạo **0** -> ở bước 0 cho kết quả y hệt GAB tĩnh gốc.
4. Tính ma trận bias 64×64:
   $$\text{bias}_V = \text{einsum}(\text{"bhr,rij->bhij"},\, w_V,\, \text{concat}(\text{geo\_basis}, \text{learned\_basis}))$$
   (Nếu A/B cần bản riêng từng lớp cho `V`, dùng đầu ra MLP theo lớp `L × H × (18 + d_b)` với cùng `learned_basis` chung -> chỉ thêm rất ít tham số).

#### 2.2. Nhánh `[A]` — Exact Attack-Graph Attention Bias (Phát minh lõi #1)
- **7 kênh quan hệ có hướng $(i \to j)$ tính chính xác 100% từ luật (Rust `shakmaty`, góc nhìn bên đi):**
  | Kênh | Tên | Định nghĩa chính xác (bitboard) |
  |---|---|---|
  | 0 | `own_attack` | Quân mình ở ô `i` kiểm soát/tấn công ô `j` (bao gồm ô trống và ô quân địch; với Tốt là 2 ô chéo ăn quân). |
  | 1 | `opp_attack` | Quân đối thủ ở ô `i` kiểm soát/tấn công ô `j`. |
  | 2 | `own_defend` | Quân mình ở ô `i` bảo vệ quân mình đang đứng ở ô `j`. |
  | 3 | `opp_defend` | Quân đối thủ ở ô `i` bảo vệ quân đối thủ đang đứng ở ô `j`. |
  | 4 | `xray_1` | Quân trượt (Xe/Tượng/Hậu của cả 2 bên) ở ô `i` nhìn xuyên qua **đúng 1 quân chắn** tới ô `j` (bắt đòn xiên, chiếu mở, pin tiềm năng). |
  | 5 | `pin_ray` | Cạnh hai chiều giữa **quân ghim**, **quân bị ghim** và **Vua/Hậu bị ghim phía sau** (cho cả 2 bên). |
  | 6 | `check_ray` | Nếu có chiếu: ô quân đang chiếu -> ô Vua, và các ô nằm trên đường chặn chiếu -> ô Vua. |
- **Đóng gói truyền Rust → GPU (siêu gọn, không nghẽn PCIe):**
  - Mỗi kênh `64×64` được Rust đóng gói thành 64 số `u64` (trả về numpy `int64` / `uint64` shape `(B, 7, 64)` -> chỉ **3.58 KB/thế**!).
  - Unpack trực tiếp trên GPU trong 1 phép bitwise vectorized:
    ```python
    # atk_bits: (B, 7, 64) int64; shifts: (64,) int64 = torch.arange(64)
    atk_adj = ((atk_bits.unsqueeze(-1) >> shifts) & 1).to(dtype)  # (B, 7, 64, 64)
    ```
  - **Đồng bộ lật gương `[B]` trên GPU:** Không cần gọi lại Rust! Chỉ permute `atk_adj[:, :, flip_idx, :][:, :, :, flip_idx]` với `flip_idx[sq] = sq ^ 7`.
- **Trọng số riêng từng lớp, từng head:**
  - Tham số học được: `W_atk = nn.Parameter(torch.zeros(L, H, 7))` (chỉ `10 × 16 × 7 = 1,120` tham số ở `pro_v2`!).
  - Tại lớp `l`:
    $$\text{bias}_A^{(l)} = \text{einsum}(\text{"hr,brij->bhij"},\, W_{\text{atk}}[l],\, \text{atk\_adj}) \in \mathbb{R}^{B \times H \times 64 \times 64}$$
- **Tổng hợp bias cho lớp `l`:**
  - Khởi tạo từ `non_board_bias` `(H, 72, 72)` cho phần `[RULE]` và `[REG]`, rồi gán vùng `[:, :, :64, :64] = bias_V + bias_A^{(l)}`.
  - **Lý do tách lớp `W_atk[l]`:** Lớp 1–4 học trọng số dương lớn cho `A` (hấp thụ ngay vật lý bàn cờ ply 0); lớp 5–10 tự giảm `A` và tăng `V` để suy luận đường đi tương lai (ply 2–4).

---

### Module 3: Khối Square Transformer (`V5CoreBlock`: `[AE]` + `[AC]` + `[AD]` + `[T]`)
- **Vị trí code:** `chess_wm/model_v5.py`.
- **Cấu trúc chuẩn mỗi lớp `l = 0 .. L-1` trên `x: (B, 72, D)`:**
  1. **Pre-RMSNorm & QKV (`[AE]` `d_head = 32`, không cần pad SDPA):**
     $$h_x = \text{RMSNorm}_1(x), \quad Q, K, V = \text{Linear}_{D \to 3D}(h_x)$$
     $$Q = \text{RMSNorm}_Q(Q), \quad K = \text{RMSNorm}_K(K)$$
  2. **Value Residual `[AD]` (nâng cấp per-head):**
     - Ở lớp `l = 0`: lưu `V_1 = V`.
     - Ở lớp `l > 0`: với tham số `v_mix_l: (1, H, 1, 1)` khởi tạo **1.0**:
       $$V \leftarrow v_{\text{mix}, l} \cdot V + (1 - v_{\text{mix}, l}) \cdot V_1$$
  3. **SDPA với bias `[V] + [A]`:**
     $$O = \text{SDPA}(Q, K, V, \text{attn\_mask} = \text{bias}^{(l)}, \text{scale} = d_{\text{head}}^{-1/2})$$
  4. **Gated Attention `[AC]`:**
     - `gate = nn.Linear(D, H, bias=False)`, khởi tạo `weight = 0`:
       $$O \leftarrow O \odot \big(2 \cdot \sigma(\text{gate}(h_x))\big)$$
  5. **Residual Attention:**
     $$x \leftarrow x + \text{scale}_{\text{depth}} \cdot W_O(O)$$
     *(với $\text{scale}_{\text{depth}}$ theo depth-µP `[AG]`, mặc định $1/\sqrt{L}$ khi bật µP)*.
  6. **FFN Dense hoặc Gated MoE `[T]`:**
     - **Chế độ mặc định (`use_moe = False`):** `SwiGLU(D, d_ff)` chuẩn.
     - **Chế độ MoE (`use_moe = True`, DeepSeek-V3 style, GATED A/B):**
       - 1 **Shared Expert** luôn chạy: `SwiGLU(D, d_ff // 2)` (`512` ở `pro_v2`).
       - `N_r = 3` **Routed Experts**, mỗi expert `SwiGLU(D, d_ff // 2)` (`512`), chọn **Top-1** cho mỗi token dựa trên router `r = W_r(h_2) + b_bal` (`h_2 = RMSNorm_2(x)`):
         - Dùng **Aux-Loss-Free Load Balancing** (kiểu DeepSeek-V3: cập nhật vector bias `b_bal` không cần gradient dựa trên độ lệch tải giữa các expert) -> **không thêm auxiliary load-balance loss làm méo mục tiêu cờ vua** và không xung đột với Muon!
         - Active FFN mỗi token = `512 (shared) + 512 (top-1) = 1024` = **đúng bằng dense FFN**.
         - **Điều kiện cắt bỏ bắt buộc:** Nếu đo thực tế trên GPU thi đấu mà MoE chậm `> 10%` ở batch 64–128 nhưng không thắng `> 3σ` trên 20M -> tắt vĩnh viễn `use_moe = False`.

---

### Module 4: Mạch Prophylaxis nội bộ `[F]` (GATED A/B: `aux` vs `feedback`)
- **Vị trí code:** `chess_wm/model_v5.py`.
- **Vị trí gắn:** Sau lớp giữa `l = threat_layer_idx` (`l = 5`, tức là sau lớp thứ 6/10 ở `pro_v2`).
- **Trích xuất Threat Spatial Map gọn (không ép qua 1858 chiều để tránh bottleneck):**
  - Từ `z_mid[:, :64, :]` (`(B, 64, D)`):
    - `threat_src_logits = Linear(D -> 1)(z_mid_sq)` -> `(B, 64)` (ô có quân đối thủ sắp ra đòn)
    - `threat_dst_logits = Linear(D -> 1)(z_mid_sq)` -> `(B, 64)` (ô đối thủ sắp đánh vào / đe dọa)
    - *(Tùy chọn cho Coach khi train)*: thêm `BilinearActionHead` nhẹ xuất full `threat_policy_logits (B, 1858)` làm nhánh phụ.
  - Chuyển sang xác suất phân bố biên trên 64 ô:
    $$m_{\text{threat}} = \text{concat}\big(\text{softmax}(\text{threat\_src}),\, \text{softmax}(\text{threat\_dst})\big) \in \mathbb{R}^{B \times 64 \times 2}$$
- **Phản hồi ngược vào backbone (`threat_mode == "feedback"`):**
  - Dùng `ZeroInitResidualGate` (từ `layers.py:241`, `alpha = 0` ở bước 0):
    $$\Delta_{\text{threat}} = \text{Linear}_{2 \to D}(m_{\text{threat}})$$
    $$z_{\text{mid}}[:, :64, :] \leftarrow z_{\text{mid}}[:, :64, :] + \tanh(\alpha) \cdot W_{\text{fb}}(\text{RMSNorm}(\Delta_{\text{threat}}))$$
  - Nhờ `alpha = 0`, ở bước 0 luồng tín hiệu vào lớp 7–10 **không đổi 100%**, tránh đầu độc backbone lúc đầu train.
- **Nhãn & Mask bắt buộc lúc train:**
  - Chỉ tính loss trên các mẫu có **`check == 0`** (khi đang bị chiếu, null-move không hợp lệ).
  - Nhãn mục tiêu: trên ~20% batch H100, lật lượt sang đối thủ (null-move), chạy `EMA_model` (no-grad) lấy policy `π_opp (1858)`, cộng dồn thành phân bố biên `p_src (64)` và `p_dst (64)` (cộng thêm ground-truth `opp_idx` có sẵn trong format V7 BT4).
- **Điều kiện giữ `feedback`:** So A/B `threat_mode="aux"` (đặt head ở `z_out`, 0ms khi search) vs `threat_mode="feedback"`. Chỉ giữ `feedback` nếu thắng `aux` `> 1.5σ` (đặc biệt ở đuôi lỗi chiến thuật AJ).

---

### Module 5: Tầng Move-Token Reasoning + SEE `[D]` & Action-Value Head `[R]` (Phát minh lõi #2)
- **Vị trí code:** `chess_wm/model_v5.py` (lớp `MoveReasoningHead`), `rust/chess_wm_loader/src/see.rs` (hoặc trong `lib.rs`).

#### 5.1. Dữ liệu nước hợp lệ & SEE tính bằng Rust (`shakmaty`)
Với mỗi thế cờ trong batch, Rust sinh danh sách nước hợp lệ (tối đa `M` nước trong batch: khi train có thể pad động theo `max_legal_in_batch`, hiếm khi vượt 64–80; khi search luôn lấy đúng `max_legal_in_batch`, **không bao giờ cắt bỏ nước hợp lệ**):
- `move_aid`: `(B, M)` int64 — chỉ số trong `[0..1857]` (pad = `0`).
- `move_src`, `move_dst`: `(B, M)` int64 — ô đi `u`, ô đến `v` trong `[0..63]`.
- `move_mask`: `(B, M)` bool — `True` cho nước hợp lệ, `False` cho padding.
- `move_feats`: `(B, M, 31)` float32 — **31 đặc trưng sự thật chiến thuật chính xác 100%:**
  - `0..5` (6): one-hot quân đang đi (`P, N, B, R, Q, K`)
  - `6..12` (7): one-hot quân bị ăn (`None, P, N, B, R, Q, K`)
  - `13..16` (4): one-hot phong cấp (`None/Q-normal, N, B, R` — hoặc tách rõ `is_queen_promo`)
  - `17..20` (4): cờ nhị phân `[is_check, is_double_check, is_castle, is_ep]`
  - `21..29` (9): **SEE thermometer / bucket** (tính bằng thuật toán Swap/SEE bitboard chuẩn trên ô `v` với thang giá trị `P=1, N=3, B=3, R=5, Q=9, K=100`): 9 ngưỡng `see >= t` với `t ∈ {-5, -3, -2, -1, 0, +1, +2, +3, +5}`
  - `30` (1): `clamp(see / 9.0, -1.0, 1.0)` (giá trị liên tục chuẩn hóa).
- **Đồng bộ lật gương `[B]`:** Khi lật cột `a <-> h`, **tất cả 31 đặc trưng `move_feats` bất biến 100%!** Chỉ cần đổi `move_src ^= 7`, `move_dst ^= 7` và map lại `move_aid` theo bảng lật có sẵn.

#### 5.2. Kiến trúc 1 lớp Move-Reasoning (`d_move = D // 2 = 256`, `H_m = 8`)
Sau `z_out = out_norm(z)` `(B, 72, D)` của Square Backbone:
1. **Nhánh nền (Base Bilinear Policy):**
   - Vẫn giữ `BilinearActionHead(z_out[:, :64])` tính `base_logits (B, 1858)` -> gather theo `move_aid` lấy `base_m (B, M)`.
2. **Khởi tạo Move Tokens (`(B, M, d_move)`):**
   - Gather `z_u = z_out[b, u]` và `z_v = z_out[b, v]` `(B, M, D)`.
   - Ghép 4 tương tác cặp + 31 sự thật chiến thuật:
     $$e_m = \text{RMSNorm}\Big(\text{Linear}_{(4D + 31) \to d_m}\big([z_u,\, z_v,\, z_u - z_v,\, z_u \odot z_v,\, \text{move\_feats}]\big)\Big)$$
3. **Cross-Attention (Move Tokens hỏi toàn bộ 72 ô bàn cờ):**
   - `Q = W_q(RMSNorm(e_m))`, `K, V = W_kv(z_out)` (chiếu về `d_move`, QK-Norm, Gated Attention `[AC]`):
     $$e_m \leftarrow e_m + W_{O,\text{cross}}\big(\text{SDPA}(Q, K, V)\big)$$
   - *Ý nghĩa:* Nước đi `m` trực tiếp kiểm tra các ô khác trên bàn cờ ("nếu tôi đi nước này, có hở Vua, hở quân treo hay mở đường cho Xe/Tượng không?").
4. **Masked Self-Attention giữa các Move Tokens (So sánh anh em trực tiếp):**
   - `Q, K, V = W_qkv(RMSNorm(e_m))`, mask các vị trí `~move_mask` bằng `-inf`:
     $$e_m \leftarrow e_m + W_{O,\text{self}}\big(\text{SDPA}(Q, K, V, \text{mask})\big)$$
   - *Ý nghĩa:* Các nước ứng viên "nhìn thấy nhau" để cạnh tranh thứ hạng ngay trong latent space.
5. **SwiGLU FFN (`d_move -> d_ff_move -> d_move`):**
   $$h_m = e_m + \text{SwiGLU}(\text{RMSNorm}(e_m)) \in \mathbb{R}^{B \times M \times d_m}$$
6. **Xuất Policy (Zero-Init Residual trên Bilinear) & Action-Value `[R]`:**
   - **Policy delta:** `delta_m = Linear(d_m -> 1)(h_m)` với trọng số khởi tạo **0** (hoặc nhân scalar `gamma = 0`):
     $$\text{logits}_m = \text{base}_m + \text{delta}_m$$
     Scatter `logits_m` vào tensor `(B, 1858)` (các nước bất hợp lệ nhận `-inf` hoặc giữ `base_logits` khi cần). **Ở bước 0: `logits_m == base_m` chính xác tuyệt đối!**
   - **Action-Value `[R]` (`Q_wdl(s, a)`):**
     $$Q_{\text{wdl}}(s, m) = \text{Linear}_{d_m \to 3}(h_m) \in \mathbb{R}^{B \times M \times 3}$$
     Từ `softmax(Q_wdl)` suy ra `Q_winprob(s, m) = P_win + 0.5 * P_draw`. Đầu ra này dùng chung cho **R** (nhãn Stockfish MultiPV), **C** (Bellman `-V_ema(s·a)`), **AL** (Sibling Ranking), **AJ** (Blunder Penalty) và FPU trong MCTS.

---

### Module 6: Value, WDL & Uncertainty Head `[P]`
- Giữ nguyên `WDLHead(z_out)` `(B, 3)` và `HLGaussValueHead(z_out)` `(B, 64)` từ `model.py`.
- **Uncertainty Head `[P]`:**
  - Dùng chung attention-pooled vector `pooled` + `rule_tok` `(B, 2D)` từ `HLGaussValueHead`, đưa qua `Linear(2D -> 1)` (bật `stop_grad` mặc định `p_detach = True` để **đảm bảo 0% nhiễu gradient ngược vào backbone**, hoặc trọng số loss cực nhỏ `0.02`), dự đoán `log(eps + |V_pred - V_target|)` bằng Huber/L1 loss.

---

## PHẦN D — HỢP ĐỒNG DỮ LIỆU RUST ↔ GPU & TỐC ĐỘ

Để toàn bộ Phần 1 chạy mượt trên H100 lúc train và không nghẽn cổ chai khi search MCTS (`PuctPool`), Rust (`chess_wm_loader`) cần cung cấp 2 hàm batch song song bằng `rayon`:

1. **`extract_attack_bitmasks(boards, flags, ep) -> ndarray (B, 7, 64) int64`**
   - Dùng `shakmaty::Bitboard` tính 7 kênh cho mỗi thế song song trên CPU cores (ước tính ~2–4 µs/thế trên 1 core -> ~0.3 ms cho batch 1024 trên 8 cores).
   - Kích thước truyền PCIe cho batch 1024: `1024 × 7 × 64 × 8 bytes = 3.67 MB` (truyền < 0.15 ms trên PCIe Gen4/Gen5).
2. **`extract_legal_move_feats(boards, flags, ep) -> (move_aid, move_src, move_dst, move_mask, move_feats)`**
   - Sinh toàn bộ nước hợp lệ bằng `shakmaty::Position::legal_moves()` + chạy hàm `see(pos, mv)` bitboard (viết ~60 dòng Rust, không cấp phát heap, ~20 ns/nước).
   - Trong search (`search.rs`), `PuctPool` **vốn đã gọi `legal_moves()` tại mỗi node lá** -> chỉ cần tính thêm `see()` và điền vào buffer ngay trong cùng vòng lặp, gần như không thêm thời gian CPU!

---

## PHẦN E — KẾ HOẠCH KIỂM ĐỊNH & TIÊU CHUẨN CHỨNG MINH (FALSIFICATION)

### 1. Unit Tests bắt buộc (`tests/test_model_v5_core.py`)
1. `test_step0_exact_identity`: Bật từng cờ (`W`, `V`, `A`, `AC`, `AD`, `F`, `D`) ở bước 0 (với `W` dùng `sq_hist=0` hoặc zero-init) -> đầu ra `policy_logits`, `wdl_logits`, `value_logits` khớp bản gốc với `atol=1e-6`.
2. `test_all_new_branches_receive_grad`: 1 bước backward -> mọi tham số mới (`sq_proj_hist`, `learned_basis`, `W_atk`, `gate`, `v_mix`, `threat_fb`, `move_reasoning`, `q_wdl_head`, `uncertainty_head`) đều có `grad.abs().sum() > 0`.
3. `test_mirror_equivariance_inputs`: Lật cột `a <-> h` cho `(board, hist, ep, atk_bits, move_src, move_dst, move_feats)` -> đối chiếu `extract_attack_bitmasks` & `extract_legal_move_feats` chạy trên bàn cờ đã lật khớp **100% bit-for-bit** với phép lật trên GPU!
4. `test_see_golden_cases`: Kiểm tra hàm SEE Rust trên >= 20 thế kinh điển (ăn lỗ quân, chuỗi đổi có quân ghim/x-ray phía sau, phong cấp ăn quân, bắt tốt qua đường).
5. `test_history_dropout_safety`: Chạy inference với `nhist=0` vs `nhist=7` không NaN, không crash.

### 2. Luật A/B chứng minh thực nghiệm (theo `QUY_TRINH_KIEN_TRUC.md`)
Mọi ý chưa có chứng minh độc lập mạnh (`A`, `D`, `F`, `T`) **bắt buộc** vượt qua kiểm định trên `mini` (5M -> 20M thế, 2 seed, so với độ lệch chuẩn `σ` của bản gốc):
- **Luật chung:** Cải thiện `> 2σ` ở ít nhất 1 thước chính (`val CE policy`, `val CE WDL`, `regret tập nóng`, `đuôi lỗi >= 5%/10%`) và không thước nào tệ đi `> 2σ`.
- **Luật phạt tốc độ:** Đo `ms / 1024 thế` ở `fp16/bf16` trên GPU thi đấu. Ý nào làm chậm `> 10%` bắt buộc phải thắng `> 3σ` mới được giữ vào bản chốt H100.
- **Điều kiện cắt thẳng tay:**
  - `T` (MoE): nếu chậm `> 10%` ở batch 64–128 mà không thắng `> 3σ` -> **LOẠI**.
  - `F` (`feedback` vs `aux`): nếu `feedback` không thắng `aux` `> 1.5σ` -> **CHỈ GIỮ `aux`** (0ms overhead).
  - `A` (`V + A` vs `V`): nếu `A` không thắng `V` `> 2σ` trên thước chiến thuật/regret -> **CHỈ GIỮ `V`**.
