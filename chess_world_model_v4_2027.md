# Đặc tả Kiến trúc Chess World Model v4 (2027) — Counterfactual-Deliberative Architecture

> **Trạng thái:** Bản chốt v4.1 (2026-12-10). Đi kèm đặc tả dữ liệu `dataset_master_v4_20m_m_u.md` (schema `v4-golden-1`).
> Mọi con số về dữ liệu trong tài liệu này được đo trên **750,956 thế cờ thật** của `lichess_db_eval` (xem §8 của đặc tả dataset).

Tài liệu này là bản thiết kế kiến trúc cho **Chess World Model v4**, nhằm khắc phục 3 điểm nghẽn của v3/v3.1 và bài học thực nghiệm từ Phase 2 RL:
1. **Triệt tiêu nút thắt "thiếu não" ở Phase 2:** v3.2 Phase 2 đóng băng Encoder + Dynamics + Aux heads (`freeze_encoder/freeze_dynamics/freeze_aux_heads = True`), RL chỉ còn chỉnh **~0.42M tham số** ở đầu ra.
2. **Tổng quát hóa (0 dòng hardcode chiến thuật):** Không lập trình tay `if check`, `if hanging`, `blocker-trigger`; đòn chiến thuật được học từ **độ sụt giá trị phản thực ($\Delta V$)** và **độ bất định tự đo (Value-of-Computation)**.
3. **Dọn đường cho Phase 2 RL + MCTS:** Tách *Thị giác & Vật lý* (giữ nguyên độ sắc từ Phase 1) khỏi *Vỏ não Suy luận* (đủ dày để RL học chiến lược mới mà KL không trôi).

---

## 1. Bước nhảy Kiến trúc: Từ v3.1 (code hiện tại) lên v4

| Hạng mục | v3.1 (đúng như code `chess_world_model_v3.1/`) | v4 (2027) |
| :--- | :--- | :--- |
| **Đầu vào** | 64 ô × **18** đặc trưng (12 quân + 4 nhập thành + 1 EP + 1 bị chiếu) + `[RULE]` **16** đặc trưng (có `halfmove_norm` nhưng **luôn = 0** vì nguồn Lichess không có đồng hồ) | 64 ô × **22** kênh (§2.1) + `[RULE]` 16 đặc trưng giữ nguyên; thêm 3 kênh lịch sử luật cờ **zero-init** |
| **Phân bổ não** | Encoder $12\text{L}$ / Dynamics $4\text{L}$ / Heads đọc thẳng $Z_t$ | Perception $6\text{L}$ + Dynamics $6\text{L}$ + **Reasoning Brain $4\text{L}$** + Heads |
| **Nhánh Off-PV** | 1 nước **ngẫu nhiên**, chỉ học vật lý, **tắt** Policy & Value | Biến phụ Multi-PV **thật** của Stockfish (nước có $\Delta V$ lớn nhất) + chuỗi trừng phạt ≤ 6 nước; học Value, Policy, Refutation |
| **Phân bổ suy nghĩ** | Cố định | **Learned VoC** $\hat{u}(H_t)$ |
| **Phase 2 RL** | Đóng băng ~98%, RL qua ~0.42M | Mở **Reasoning Brain + Policy/Value** (~11M ở bản Pro) |

---

## 2. Đầu vào & Không gian 72 Token

Mọi bàn cờ $s_0$ quy về **Canonical Perspective** (góc nhìn bên chuẩn bị đi; lượt Đen: lật dọc $i \mapsto i \oplus 56$ và tráo màu quân).

### 2.1. Tensor ô cờ ($X_{sq} \in \mathbb{R}^{64 \times 22}$)
| Kênh | Nội dung | Nguồn trong Phase 1 |
| :--- | :--- | :--- |
| $0 \dots 11$ | 6 quân ta + 6 quân địch (one-hot) | FEN |
| $12$ | Ô trống | FEN |
| $13$ | Ô bắt tốt qua đường (EP, chế độ `Legal`) | FEN |
| $14 \dots 17$ | 4 quyền nhập thành (broadcast) | FEN (đã chuẩn hóa quyền sai, xem dataset §2) |
| $18$ | Bên đi đang bị chiếu (broadcast) | Tính bằng `shakmaty` |
| $19 \dots 20$ | `Repetition == 1`, `Repetition >= 2` (broadcast) | **= 0** tại $s_0$; cập nhật đúng luật trong các bước unroll (đếm lặp **tính từ gốc**) |
| $21$ | `halfmove_clock / 100` (broadcast, cắt trần 1.0) | **= 0** tại $s_0$; tăng đúng luật trong các bước unroll (đếm **từ gốc**) |

*So với bản nháp trước:* bỏ kênh "Piece Ratio" (dư thừa, mạng tự suy ra từ kênh 0–11) để thay bằng kênh "bị chiếu" mà code v3.1 đã dùng.

**Ràng buộc dữ liệu quan trọng (đã kiểm chứng):** FEN của `lichess_db_eval` **chỉ có 4 trường** (quân, lượt, nhập thành, EP) — **không có** `halfmove_clock`, `fullmove_number`, và không có lịch sử nước đi. Vì vậy:
* Kênh $19 \dots 21$ **không thể** được nuôi bằng nhãn thật ở Phase 1. Trọng số chiếu đầu vào của 3 kênh này được **khởi tạo bằng 0** (zero-init) để chúng không gây nhiễu, và chỉ thực sự được học ở **Phase 2 self-play** (có lịch sử ván đầy đủ).
* Không được tự bịa `halfmove_clock` ngẫu nhiên cho $s_0$: nhãn Value không đổi theo đồng hồ giả sẽ dạy mạng *phớt lờ* kênh 21 — ngược với mục tiêu.

### 2.2. Token `[RULE]` ($x_{rule} \in \mathbb{R}^{16}$)
Giữ nguyên v3.1: 4 nhập thành + 9 one-hot cột EP (8 cột + "không có") + `halfmove_norm` + bị chiếu + `phase_norm`.

### 2.3. Chuỗi 72 Token (bội số của 8)
* Token $0 \dots 63$: 64 Square Tokens.
* Token $64$: `[RULE]` Token (Markov toàn cục: nhập thành, EP, chiếu, kết thúc ván).
* Token $65 \dots 71$: 7 `[REG]` Tactical Register Tokens (bộ nhớ nháp).

---

## 3. Kiến trúc 3 Tầng: Mắt — Vật Lý — Vỏ Não Suy Luận

Mọi khối Transformer dùng **Pre-RMSNorm + QK-Norm + Dynamic GAB + SwiGLU FFN** (như `chess_wm/layers.py`).

### 3.1. Tầng 1: Perception Stem ($h_\theta^{\text{eye}}$)
* **Vai trò:** $(X_{sq}, x_{rule}) \mapsto Z_0 \in \mathbb{R}^{72 \times d}$.
* **Thiết kế:** $6$ lớp (bản Pro) / $8$ lớp (bản Frontier).
* **Tính chất:** Chỉ chạy 1 lần ở root. Đóng băng (hoặc LoRA rank 8 rất nhẹ) ở Phase 2.

### 3.2. Tầng 2: Thick World Dynamics ($g_\theta^{\text{phys}}$) — $K = 6$
* **Vai trò:** $(Z_t, a_t) \mapsto \hat{Z}_{t+1}$ qua $K = 6$ nửa nước.
* **Nâng cấp:** **6 lớp** (v3.1: 4 lớp). Giữ nguyên 4 kỹ thuật của v3.1:
  1. **Pure Action-Localized Injection** từ $(u, v, \text{promo})$ + lối tắt sao chép quân $u \to v$.
  2. **Asymmetric GLU Fusion + RMSNorm**.
  3. **Latent Jitter Noise** ($\sigma = 0.02$, đều trên $[-\sigma, \sigma]$).
  4. **Canonical Perspective Involution ($S \circ \Pi_{\text{flip}}$, 0 tham số):** lật dọc tọa độ + tráo 2 nửa kênh $[Z^{(A)}, Z^{(B)}] \mapsto [Z^{(B)}, Z^{(A)}]$.

### 3.3. Tầng 3: Deliberative Reasoning Brain ($b_\psi^{\text{brain}}$)
* **Cấu trúc:** $4$ khối Transformer đầy đủ trên 72 token (Dynamic GAB riêng), đặt giữa $Z_t$ và các đầu ra chiến lược: $H_t = b_\psi(Z_t)$.
* **Phân luồng gradient:** Policy / Value / VoC / Refutation đọc từ $H_t$; các đầu phụ vật lý đọc thẳng từ $Z_t$ (§4.3). Như vậy $Z_t$ được giữ "sạch vật lý", còn $H_t$ là không gian chiến lược.
* **Residual có cổng cho Phase 2 (Zero-Init RL Adapter):** Thêm nhánh $H_t \leftarrow H_t + \gamma \odot A_\phi(H_t)$ với $\gamma = 0$ lúc khởi tạo, nên ở Step 0 của Phase 2 đầu ra **trùng khít** Phase 1 (`kl = 0`). Có thể mở trực tiếp cả 4 khối $b_\psi$ với `lr` nhỏ + neo KL.
* **Chi phí tính toán (cần lưu ý):** Brain chạy ở **mọi** trạng thái có loss Policy/Value. Ở Phase 1 mỗi mẫu có $1$ trạng thái gốc + $6$ bước PV + $K_{\text{off}}$ bước Off-PV ⇒ tối đa $13$ lần chạy Brain $4\text{L}$ (≈ $52$ lớp-lượt, so với $6+36+36$ lớp-lượt cho Eye + Dynamics). Bản Pro vẫn vừa 1×A100 / 2×T4 với `bf16` + gradient checkpointing trên Dynamics.

---

## 4. Ba Đột Phá Tổng Quát Hóa

### 4.1. Counterfactual Regret & Refutation Head ($\pi_{\text{refute}}$)
Dữ liệu (dataset §3) cung cấp sẵn cho **100%** mẫu: nước lệch tuyến $a_{\text{off}} = $ `offpv_moves[0]` (biến Multi-PV có $\Delta V$ lớn nhất), điểm thật $p_{\text{off}}$, và chuỗi đáp trả tối ưu của Stockfish `offpv_moves[1..]` (trung bình **5.94** nước). Không cần chạy thêm Stockfish.

Unroll: $(Z_0, a_{\text{off}}) \xrightarrow{g_\theta} \hat{Z}'_1 \xrightarrow{g_\theta, \,\texttt{offpv\_moves}[1]} \hat{Z}'_2 \cdots$, mỗi $\hat{Z}'_t \xrightarrow{b_\psi} H'_t$.

**Quy ước góc nhìn (bắt buộc — nguồn lỗi đảo dấu kinh điển):** $p_{\text{off}}$ trong dữ liệu là xác suất thắng của **bên đi tại $s_0$**. Sau $a_{\text{off}}$, $\hat{Z}'_1$ đã lật sang góc nhìn **đối thủ**, nên:
$$v^{\text{target}}(\hat{Z}'_t) = \begin{cases} 1 - p_{\text{off}} & t \text{ lẻ (đối thủ đi)} \\ p_{\text{off}} & t \text{ chẵn} \end{cases}$$
(Áp dụng y hệt cho nhánh PV: $v^{\text{target}}(\hat{Z}_t) = p_0$ nếu $t$ chẵn, $1-p_0$ nếu $t$ lẻ — đúng như `losses.py` v3.1.)

1. **Value/Regret:** `HL-Gauss Value Loss` trên $H'_t$ với nhãn ở trên, $t = 1 \dots K_{\text{off}}$. Mạng học trực tiếp biên sụp đổ $\Delta V = p_0 - p_{\text{off}}$ (cột `delta_v` có sẵn để đo).
2. **Policy trên chuỗi trừng phạt:** tại $H'_t$ ($t \ge 1$), `Policy Loss` với nhãn `offpv_moves[t]`. **Tắt** Policy Loss cho chính $a_{\text{off}}$ tại $H_0$ (không học theo nước kém).
3. **Refutation Head $\pi_{\text{refute}}$:** đầu Policy phụ đọc $H'_1$, nhãn `offpv_moves[1]`, **có trọng số theo độ đau** $w = \min(1, \Delta V / 0.10)$. Khác với Policy thường (học mọi thế cờ), $\pi_{\text{refute}}$ chuyên hóa vào phân phối "ngay sau một nước sai" — dùng ở MCTS để ưu tiên mở nhánh phản đòn tại các nút con có nghi vấn.

**Tính tổng quát:** không phân biệt chiếu, ăn quân, nước lặng nhốt quân hay đua tốt cờ tàn — mọi nước làm sụt $\Delta V$ đều được học như nhau. Dữ liệu được làm giàu để **~32%** mẫu là "bẫy" ($\Delta V \ge 0.10$, tự nhiên chỉ ~22%).

**Bổ sung chống OOD vật lý (giữ cơ chế v3.1):** ngoài nhánh Off-PV thật, loader có thể sinh thêm 1 nước hợp lệ ngẫu nhiên $a_{\text{rand}}$ và chỉ bật loss vật lý (Board/Rule/Legal) cho nó — Value/Policy **tắt** vì không có nhãn thật.

### 4.2. Learned Value-of-Computation (VoC)
* Đầu **HL-Gauss (64 bins)** có sẵn phương sai $\sigma^2(H_t)$; thêm **Uncertainty Head** siêu nhẹ $\hat{u}(H_t) \in [0, 1]$:
  $$\mathcal{L}_{\text{VoC}} = \text{MSE}\Big(\hat{u}(H_t),\; \text{stop\_grad}\big(|V(H_t) - p_{\text{true}}|\big)\Big)$$
* **Lưu ý thống kê:** trên tập train, $|V - p_{\text{true}}|$ co dần khi mạng thuộc dữ liệu ⇒ $\hat{u}$ bị lạc quan. Giảm thiểu: (i) chỉ cập nhật $\hat{u}$ từ các bước unroll $t \ge 1$ (sai số thật lớn hơn, khó thuộc lòng), (ii) hiệu chuẩn lại (temperature/isotonic) trên tập Val trước khi dùng ở MCTS.
* **Ứng dụng:** $\hat{u}$ thấp ⇒ MCTS dùng ít `sims`; $\hat{u}$ cao ⇒ dồn `sims` / unroll Dynamics sâu vào nhánh đó.

### 4.3. Hệ thống Đầu ra
* **Dùng ở Inference & Phase 2 (đọc từ $H_t$):**
  * Spatial Bilinear-to-1858 Policy Head $\hat{\pi}_t$.
  * Adversarial Refutation Head $\hat{\pi}_{\text{refute}}$.
  * HL-Gauss Value Head (64 bins, $\sigma_{\text{HL}} = 0.025$) + VoC Head $\hat{u}_t$.
  * Termination Head (từ token `[RULE]` của $H_t$).
* **Đầu vật lý (đọc từ $Z_t$, giữ sạch tầng vật lý):**
  * Legal-Move Mask Head $\hat{l}_t$ (1858 bit) — giữ lại ở inference để lọc nước trong MCTS tưởng tượng.
  * `Square-State Head` ($64 \times 13$), `Rule Head` (Castling/EP/Check), `Tactical-Graph Head` (Attack/Defense/Pin/Hanging) — **chỉ Phase 1**, cắt bỏ khi inference.

---

## 5. Ngân sách Tham số

Mỗi lớp Transformer ≈ $4d^2$ (attention) $+ 3 d \cdot d_{ff}$ (SwiGLU). Bản Pro: $4 \cdot 384^2 + 3 \cdot 384 \cdot 1024 \approx 1.77\text{M}$/lớp.

| Cấu hình | Tổng | `d` / `H` / `d_ff` | `Eye` / `Dyn` / **`Brain`** / `Heads+Emb` | Mở ở Phase 2 | Phần cứng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pro** | **~36M** | `384` / `6` / `1024` | $6\text{L}$ (10.6M) / $6\text{L}$ (10.6M + 0.9M action emb) / **$4\text{L}$ (7.1M)** / ~6M | **~11M (~30%)** | Train 1×A100 / 2×T4; MCTS mượt trên T4 |
| **Frontier** | **~78M** | `512` / `8` / `1536` | $8\text{L}$ (25M) / $6\text{L}$ (19M + 1M) / **$4\text{L}$ (13M)** / ~18M | **~22M (~28%)** | TPU v3-8 / A100; FP16 ~2ms/nút trên T4 |

**Tỷ lệ dữ liệu:** 20M mẫu × (1 gốc + 6 PV + ~5.9 Off-PV) ≈ **258M trạng thái giám sát** ⇒ ~7 trạng thái/tham số cho bản Pro, ~3.3 cho Frontier. Bản **Pro là lựa chọn mặc định** cho dataset 20M.

---

## 6. Hàm Mất Mát Phase 1 & Lộ trình Phase 2

### 6.1. Hàm Mất Mát Phase 1
Ký hiệu: $t$ = bước trên nhánh PV ($\hat{Z}_0 = Z_0$), $t'$ = bước trên nhánh Off-PV. Mặt nạ `pv_mask` / `offpv_step_mask` lấy từ `pv_len` / `offpv_len` (chuỗi kết thúc sớm do chiếu hết/hòa).
$$\mathcal{L}_{\text{P1}} = \frac{1}{6} \sum_{t=0}^{5} \Big[ \mathcal{L}_{\text{Policy}}^{(t)} + \lambda_v^{(t)} \mathcal{L}_{\text{HL}}^{(t)} + \lambda_{\text{voc}} \mathcal{L}_{\text{VoC}}^{(t)} \Big] + \frac{1}{7} \sum_{t=0}^{6} \Big[ \lambda_{\text{leg}} \mathcal{L}_{\text{Legal}}^{(t)} + \lambda_{\text{tac}} \mathcal{L}_{\text{Tac}}^{(t)} + \lambda_b w_t \mathcal{L}_{\text{Board}}^{(t)} + \lambda_r \mathcal{L}_{\text{Rule}}^{(t)} \Big] + \lambda_z \mathcal{L}_{\text{EMA}}^{(t^*)} + \lambda_{\text{cf}} \mathcal{L}_{\text{CF}}$$
với $w_0 = 0.25$, $w_{t \ge 1} = 1$ (như v3.1), và
$$\mathcal{L}_{\text{CF}} = \frac{1}{K_{\text{off}}} \sum_{t'=1}^{K_{\text{off}}} \Big[ \mathcal{L}_{\text{HL}}'^{(t')} + 1.5\,\mathcal{L}_{\text{Board}}'^{(t')} + 0.5\,\mathcal{L}_{\text{Legal}}'^{(t')} + 0.5\,\mathcal{L}_{\text{Rule}}'^{(t')} + \mathbb{1}[t' < K_{\text{off}}]\,\mathcal{L}_{\text{Policy}}'^{(t')} \Big] + w\,\mathcal{L}_{\text{Refute}}$$

**Trọng số:** $\lambda_v^{(0)} = 1.0$, $\lambda_v^{(t \ge 1)} = 0.5$; $\lambda_{\text{voc}} = 0.25$; $\lambda_{\text{leg}} = 2.0$; $\lambda_b = 1.5$; $\lambda_r = 0.5$; $\lambda_{\text{tac}} = 0.5$; $\lambda_z = 0.5$; $\lambda_{\text{cf}} = 0.8$. $K_{\text{off}} = 4$ (tiết kiệm) hoặc $6$ (đầy đủ).

### 6.2. Lộ trình sang Phase 2 RL
1. **Đóng băng thông minh:** Cố định Perception + Dynamics + Legal/Board heads (hoặc LoRA rank 8, `lr = 3e-6`, kèm loss tái tạo Board nhẹ để không vỡ luật).
2. **Mở Vỏ não:** 4 lớp Brain + Policy/Value/Refute/VoC heads (+ Zero-Init Adapter).
3. **Khóa trần KL:** `lr = 1.0e-5 → 1.5e-5`, phạt KL thích nghi giữ `kl` trong **0.02 – 0.08** (v3.2 từng trôi lên 0.56 với `lr = 5e-5`).
4. **Kênh 19–21 bắt đầu học:** self-play có lịch sử thật ⇒ bật repetition/halfmove thật cho mọi thế cờ Phase 2.
5. **MCTS + VoC:** Policy làm prior, Refutation Head ưu tiên nhánh phản đòn tại nút con, VoC cấp thêm `sims` cho thế cờ bất định.

---

## 7. Tiêu chuẩn Nghiệm thu (Gate trước Phase 2)

Đánh giá trên **tập Val tách sẵn** của dataset (`val_*.parquet`, ~1M mẫu, tách theo băm Zobrist — không trùng thế cờ với Train):
1. **Exact Board Accuracy @ $t = 6$ (PV):** $\ge 99.6\%$ từng ô, $\ge 94\%$ đúng trọn $64/64$ ô.
2. **Policy Top-1 @ $t = 0$:** $\ge 54\%$ khớp nhãn `pv_moves[0]` (Stockfish, depth ≥ 20; trung vị depth ≈ 27 — **không phải** depth 32).
3. **Counterfactual Value MAE (Off-PV, $\hat{Z}'_1$):** $\le 0.065$ trên xác suất thắng.
4. **Refutation Top-3:** $\ge 70\%$ bắt đúng `offpv_moves[1]` trên tập con bẫy (`delta_v >= 0.10`).
5. **VoC Calibration:** Pearson $r(\hat{u}, |V - p_{\text{true}}|) \ge 0.55$ trên Val (sau hiệu chuẩn).
6. **Regret Ranking (mới):** trên tập con có `delta_v >= 0.10`, mạng xếp $V(\hat{Z}_1^{PV})$ cao hơn $V(\hat{Z}'_1)$ (đã quy cùng góc nhìn) ở $\ge 85\%$ mẫu.
