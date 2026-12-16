# CHỐT KIẾN TRÚC TỔNG THỂ — Chess Mind V5 (Phase Train H100)

- **Ngày cập nhật:** 16/12/2026 (đã review, đặc tả & chốt trọn bộ 24 ý Phase Train)
- **Mục tiêu tối thượng:** Tạo ra kiến trúc cờ vua đột phá giúp model **học và biểu diễn cờ gấp N lần Leela / các model khác với ít data hơn nhiều** (không chạy đua tỷ thế).
- **Nền tảng mục tiêu:** `pro_v2` (**~30.1M params**, sạch, không MoE ở lõi ban đầu), train trên **H100** với 400M thế (100M BT4 + 300M test91) + data đặc biệt (G, I, J).
- **Tổng kết 40 ý (A–AN):** **24 ý CHỐT cho Phase Train** | **9 ý hoãn sang pha Sau Train / Search / Scale** | **7 ý LOẠI**.
- **Tài liệu đặc tả:**
  - Phần 1: [DAC_TA_PHAN_1_KIEN_TRUC_LOI.md](file:///home/locnq/Documents/game%20n%E1%BB%99p/chess-mind/DAC_TA_PHAN_1_KIEN_TRUC_LOI.md) *(đã chốt)*
  - Phần 2: [DAC_TA_PHAN_2_TIN_HIEU_VA_LOSS.md](file:///home/locnq/Documents/game%20n%E1%BB%99p/chess-mind/DAC_TA_PHAN_2_TIN_HIEU_VA_LOSS.md) *(đã chốt)*
  - Phần 3: [DAC_TA_PHAN_3_DU_LIEU_VA_TRAIN_H100.md](file:///home/locnq/Documents/game%20n%E1%BB%99p/chess-mind/DAC_TA_PHAN_3_DU_LIEU_VA_TRAIN_H100.md) *(đã chốt)*

---

## Sơ đồ luồng kiến trúc V5 (Tổng thể)

```mermaid
flowchart TD
    IN["Input 72 tokens: 64 ô (hiện tại + lịch sử 7 thế [W]) + 1 [RULE] + 7 [REG]"] --> L1["Lớp 1–6: Transformer Backbone<br/>[AE] 16h×32 | [AC] Gated Attn | [AD] Value Residual<br/>Bias = [V] Chessformer GAB + [A] Attack/Defend/X-ray/Pin (riêng lớp & head)"]
    L1 --> PROPH["[F] Mạch Prophylaxis (Lớp 6→7 — Phát minh lõi)<br/>Dự đoán Threat Map 2 kênh -> Zero-Init Gate cộng ngược vào 64 ô"]
    PROPH --> L2["Lớp 7–10: Transformer Backbone (nhìn thấy đe dọa đối thủ)"]
    L2 --> MOVE["[D] Tầng Move-Reasoning (1 lớp d_move=256)<br/>Move Tokens = [z_u, z_v, z_u-z_v, z_u⊙z_v, 31-dim SEE/tactical]<br/>Cross-Attn vào 72 ô + Masked Self-Attn so sánh các nước ứng viên"]
    MOVE --> H_INF["Đầu ra SUY LUẬN (Inference/Search)<br/>Policy (residual trên Bilinear) | [R] Q_wdl(s,a) | WDL | HL-Gauss Value"]
    L2 --> H_AUX["Đầu ra CHỈ LÚC TRAIN (0ms overhead khi search)<br/>[E] Future Board 8/16/32 | [Q] Multi-Move 3 ply | [Z] Khái niệm cờ"]
```

---

## Phần 1 — Kiến trúc lõi & Đầu vào (9 ý — ĐÃ CHỐT & ĐẶC TẢ)

1. **[W] Lịch sử 7 thế (đầu vào `sq_proj`):**
   - Đọc thẳng `hist (7, 32)` + `rep` đã có sẵn trong `REC_CTX` (`chess_wm/t80.py`), ghép vào mặt phẳng đặc trưng của 64 ô trước `sq_proj` (kèm History Dropout 15% + cờ `nhist_norm, has_hist`).
   - **Giữ nguyên 72 tokens**, gần như 0ms overhead, lấy trọn +1.4% độ chính xác.
2. **[V] GAB kiểu Chessformer:**
   - Thay trung bình 64 ô bằng **ghép 64 ô** (giữ vị trí từng quân) + ma trận cơ sở học được `4096 × d3` khởi tạo 0, cộng với 18 mặt phẳng hình học sẵn có.
3. **[A] Attention theo đồ thị tấn công thật (Attack-Graph Bias — Phát minh lõi #1):**
   - Tính bằng luật (bitboard Rust `shakmaty`): `own_attack`, `opp_attack`, `own_defend`, `opp_defend`, `xray_through_1`, `pin_ray`, `check_ray`.
   - Truyền dạng bitmask `int64` `(B, 7, 64)`, unpack trên GPU. Bias riêng cho **từng lớp, từng head**, khởi tạo 0, **chồng lên [V]**.
4. **[AE] Nhiều head nhỏ (16 head × 32 chiều):**
   - Đã có sẵn trong preset `pro_v2`. Phối hợp chặt với **A**, tối ưu kernel SDPA không cần pad.
5. **[AC] Gated Attention:**
   - Nhân đầu ra SDPA với `2 * sigmoid(W h)` riêng từng head/token (`W = 0` lúc khởi tạo). Ổn định train, chịu LR lớn hơn, <2% chậm.
6. **[AD] Value Residual (ResFormer):**
   - Trộn `v_l` với `v_1` của lớp đầu (per-head, khởi tạo = 1). Giảm 15–20% nhu cầu data ở cùng mức loss.
7. **[F] Mạch Prophylaxis nội bộ (Threat Feedback Circuit — Phát minh lõi #2):**
   - Đặt Threat Head ở **lớp giữa (lớp 6→7)** dự đoán 2-ch spatial threat map `(64, 2)` của đối thủ, phản hồi ngược qua `ZeroInitResidualGate` vào 64 token ô cho các lớp sau (A/B kiểm chứng `feedback` vs `aux`).
   - Nhãn tự sinh: policy của EMA model trên thế null-move (**bắt buộc mask `check == 0`**) + `opp_idx` trong data V7 BT4.
8. **[D] Tầng Move-Token Reasoning + SEE (Phát minh lõi #3):**
   - 1 lớp `d_move = 256` sau backbone 72 tokens. Move token mang `[z_u, z_v, z_u - z_v, z_u ⊙ z_v, 31-dim SEE/capture/check/promo]`.
   - Cross-Attn vào 72 ô + Masked Self-Attn so sánh các nước anh em -> Policy dạng **zero-init residual trên `BilinearActionHead`**.
9. **[R] Head giá trị từng nước `Q_wdl(s, a)`:**
   - Gắn thẳng lên Move Token của **D**: mỗi nước hợp lệ xuất thêm `Q_wdl(s, a)` (3 logits). Học từ Stockfish MultiPV (**R**) và Bellman lookahead trên Leela (**C**).

---

## Phần 2 — Siêu tín hiệu giám sát & Mục tiêu Loss (8 ý — ĐÃ CHỐT & ĐẶC TẢ, 0ms inference)

12. **[E] Đoán tương lai bàn cờ (Multi-Horizon Future Board):**
    - Dùng `fut (3, 32)` ở mốc `8 / 16 / 32` nửa nước đã có trong `REC_CTX` (mask theo `fmask`).
    - Dự đoán bàn cờ 13 lớp/ô (`w_8 > w_16 > w_32`) + đích phụ ổn định ở mốc xa: **vị trí Vua 2 bên, cấu trúc Tốt, quân còn sống**. Cắt bỏ hoàn toàn khi suy luận.
13. **[Q] Đoán nhiều nước liên tiếp (Multi-Move Prediction 3–4 ply):**
    - Dùng `nxt (4,)` có sẵn trong `REC_CTX`: từ 1 lượt forward, dự đoán nước mình -> đối thủ đáp -> nước tiếp theo. Bổ trợ chiến thuật gần cho **E**. Cắt bỏ khi suy luận.
14. **[Z] Head "khái niệm cờ" (Chess Concepts Aux Head):**
    - Nhãn tính nhanh bằng Rust: vật chất, độ cơ động 2 bên, an toàn Vua, tốt thông/cô lập/chồng, kiểm soát trung tâm, cặp Tượng, quân treo.
    - Ép mạng hình thành khái niệm cờ ngay từ đầu (không phải chờ hàng trăm triệu thế như AlphaZero) + tạo từ vựng cho Coach. Cắt bỏ khi suy luận.
15. **[C] Nhất quán Bellman trên Move Token (`Q(s, a) ≈ -V_ema(s·a)`):**
    - Trên ~10–15% batch H100, mở **Top-K (K = 3–4)** nước prior cao nhất, dùng EMA model (stop-grad) chấm `-V_ema(s·a)` làm đích cho `Q(s, a)` của **D+R**.
    - Đổi H100 compute lấy 1-ply lookahead không cần thêm data; tránh lỗi horizon chiếu/bắt quân và tránh overestimation bias của hard `max`.
16. **[AL] Loss xếp hạng anh em (Sibling Ranking Loss):**
    - Pairwise / ListNet ranking loss giữa các nước hợp lệ cùng cha trên đầu `Q(s, a)` (nhãn từ MultiPV Stockfish và top-K Leela). Dạy đúng thứ tự tương đối mà MCTS cần.
17. **[AJ] Phạt đuôi lỗi (Tail / Blunder-Weighted Policy Loss):**
    - Phạt nặng xác suất policy dồn vào các nước bị lỗ WinProb ≥ 5% / ≥ 10% (theo MultiPV / `Q(s, a)`). Trị trực tiếp nguyên nhân mất Elo ở nước tệ nhất.
18. **[AK] Không chôn nước tốt (Recall@Top-3 / MCTS-aware):**
    - Theo dõi trực tiếp `% nước tốt nhất nằm ngoài top-3 prior` và tinh chỉnh nhiệt độ / trọng số đuôi cùng **AJ, AL, AM**.
19. **[AM] Khử nhiễu nhãn Leela (Policy Target Pruning / Sharpening):**
    - Cắt/giảm nhẹ các nước có lượt thăm quá nhỏ (nhiễu khám phá Dirichlet ở gốc của Leela) để mạng tập trung dung lượng vào nước thật sự mạnh.

---

## Phần 3 — Dữ liệu & Động cơ Train H100 (7 ý — ĐÃ CHỐT & ĐẶC TẢ)

20. **[B] Đối xứng gương (Mirror Equivariance):**
    - Khi `castling == 0` (~40–60% data): lật ngẫu nhiên `a <-> h` trên GPU khi train (Bước 1) + consistency loss giữa thế gốc và thế lật trên ~10% batch H100 (Bước 2).
21. **[G] Tablebase Syzygy (Exact Endgame Oracle):**
    - Syzygy 3–4–5 quân (6 quân nếu tải được) qua `shakmaty-syzygy`. Lấy thế tàn cuộc thật + cấu hình kỹ thuật hiếm, dạy **WDL chuẩn** + **DTZ-optimal policy**. Trộn ~3–5% vào batch train.
22. **[I] Dùng lại ván Chess960 / DFRC:**
    - Tận dụng ~25% file BT4 đang bị skip, chỉ lấy các thế đã mất quyền nhập thành (`castling == 0`) -> chống học vẹt khai cuộc, khớp 100% luật cờ chuẩn & **B**.
23. **[J] Cặp thế "gần giống nhau" (Minimal Pairs / Counterfactuals):**
    - Sinh cặp chỉ khác 1 quân/ô (dịch quân sang ô kề, thêm/bỏ 1 Tốt, đổi Tượng ↔ Mã), lọc bởi thầy chỉ giữ cặp `|ΔV_teacher| >= 0.20`. Train kèm **Delta Loss** để ép mạng học quan hệ nhân quả.
24. **[Y] Optimizer Muon:**
    - Dùng **Muon** cho các ma trận trọng số 2D ẩn trong Transformer (giữ AdamW cho embedding, norm, heads) -> tiết kiệm ~35–50% compute/data trên H100 ở cỡ 28M–60M.
25. **[X] Policy Surprise Weighting:**
    - Ưu tiên lấy mẫu / tăng trọng số vào các thế làm model bất ngờ (giữ ~50% lấy mẫu đều để chống quên và chống nhiễu).
26. **[AG] µP / depth-µP:**
    - Đưa vào khung A/B ngay từ đầu để siêu tham số tối ưu ở `mini` (5M–20M) chuyển chính xác sang `pro_v2` trên H100.

---

## Phần 4 — Hoãn sang Pha Sau Train / Search / Scale (9 ý)

- **[T] Mixture of Experts (MoE ở FFN):** Kỹ thuật scale dung lượng (không phải phát minh lõi cờ vua), có rủi ro chậm ở batch nhỏ MCTS và xung đột Muon/µP -> đẩy sang nhóm scale sau khi chốt xong cụm phát minh lõi.
- **[P] Head độ bất định (Uncertainty Head):** Không giúp học ít data hơn (model đã có `WDL` + `HLGaussValueHead`); nếu MCTS cần thì fit 1 lớp Linear nhỏ trên frozen backbone ở pha Search.
- **[K] Săn lỗi đối kháng (Adversarial Blind-Spot Hunting):** Chốt cho vòng Iterative Fine-tune *sau* khi có checkpoint V5 đầu tiên.
- **[AI + AB] Train thầy to (~80–120M) + Tự chưng cất (Born-Again) xuống trò nhanh (`pro_v2` 28M):** Chiến lược scale cực mạnh trên H100 *sau* khi chốt xong kiến trúc lõi này.
- **[AH] Kiểm cỡ rộng hơn (`d=640`):** So Elo cùng thời gian ở bước chốt cỡ sau khi có bản gộp.
- **[U] Nghĩ trong latent ở gốc (Coconut / Rethink G4):** Thuộc pha Search / Test-time compute.
- **[AN] Chia thời gian bằng VoC:** Thuộc pha đấu giải có đồng hồ.
- **[H] Transformer cập nhật dần trong search:** Tối ưu tốc độ nodes/s (không giúp ít data), làm riêng ở v6 nếu cần.

---

## Phần 5 — Loại khỏi kiến trúc V5 (7 ý)

- **[L] Bộ nhớ truy hồi (Retrieval):** Sai bản chất cờ vua (2 thế giống 98% có thể đổi trắng thay đen).
- **[M] Token theo quân:** Xung đột trực diện với hệ tọa độ 64 ô của **A, D, E, F** và làm mất thông tin ô trống.
- **[N] Bộ đệm cấu trúc tốt:** Tối ưu tốc độ giống H, tách nhánh làm yếu tương tác giữa Tốt và quân nặng/nhẹ.
- **[O] Độ sâu thích nghi theo token (MoD):** Rủi ro bỏ sót đòn chiến thuật ẩn ở ô "yên tĩnh", phá cấu trúc `64×64` của **A**.
- **[S] Mang `[REG]` thế trước:** Trùng mục tiêu với **W** nhưng phá vỡ i.i.d. shuffling lúc train H100 và lệch phân phối khi search.
- **[AF] nGPT mặt cầu:** Xung đột nặng với **Y (Muon)**, **AC**, **AD** và khởi tạo 0 của **A/F**.
- **[AA] Tiền huấn luyện tự giám sát kiểu BERT:** Thừa so với mật độ tín hiệu đã có từ **E + Q + Z + C + J**.
