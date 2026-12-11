# Đặc tả Kiến trúc Phase 2 — Teacher-Grounded Adversarial Deliberative World Model (AD-CWM v4.3)

> **Trạng thái:** Bản thiết kế Phase 2, đã CHỐT phương án **Stockfish làm thầy chấm bài**. Kế thừa model Phase 1 `chess_world_model_v4.1_final` (preset `pro`, 38.51M tham số).
> **Thay đổi so với v4.2:** mọi nhãn huấn luyện trước đây tính từ cây tranh biện của chính model ($Q_{\text{debate}}$) nay lấy từ **Stockfish MultiPV** trên chính các thế cờ model tự đi vào (online DAgger / Expert Iteration với thầy ngoài). Kiến trúc suy luận (Debate, `[REG]`, Episodic Bypass) giữ nguyên.
> **Mục tiêu kép:** (1) Đẩy sức cờ từ ~2600 lên $2900\text{--}3100$ UCI\_Elo; (2) Chuẩn hóa gói tư duy phản thực làm đầu vào cho **Chess Coach + Qwen**.

---

## 0. Điểm xuất phát (số đo thật, tháng 12/2026)

| Hạng mục | Kết quả |
| :--- | :--- |
| Model | Encoder 5L (13.76M) · Dynamics 4L (12.59M) · Brain 4L (11.24M, 29%) · Heads (0.93M) · $d=480$, 8 head, FFN 1216 |
| Dữ liệu Phase 1 | Golden-3: 19.0M train / 1.0M val từ `lichess_db_eval` |
| Phase 1 epoch 1 (VAL) | policy top-1 52.4% · `exact_t6` 99.6% · regret MAE 0.062 · VoC MAE 0.052 |
| Sức cờ (VoC, ep1) | **≈ 2600 UCI\_Elo** — Stockfish 2600: 45% điểm (W7 D31 L12); Stockfish 2900: 20% (W2 D16 L32); Stockfish nghĩ 1 s/nước |
| Search | VoC trung bình 2 ply; MCTS 64 sims chỉ hơn VoC trong sai số (vs v3.1: +392 vs +363 Elo, ±95) |
| Ablation Brain | Tắt Brain: policy top-1 51.4% → 18.1%, regret MAE 0.056 → 0.185; Dynamics không đổi (đúng thiết kế) |

**Hai kết luận định hướng Phase 2:**
1. Search của model hiện **không khôn hơn trực giác của nó bao nhiêu** → chưng cất search của chính model vào trực giác (thiết kế v4.2) lời rất ít. Cần **thầy ngoài**.
2. Brain gánh phần lớn năng lực chiến lược → Brain là nơi đặt các module suy luận mới.

---

## 1. Tóm tắt các Trụ cột

| Điểm nghẽn | Giải pháp v4.3 |
| :--- | :--- |
| Tự học từ $Q_{\text{debate}}$ của chính model tự củng cố cái sai của value | **Teacher-Grounded Labels:** Stockfish MultiPV gán nhãn mọi thế cờ model đi vào |
| Dữ liệu Lichess không phải thế cờ model gặp khi chơi | **Vòng Dữ liệu Nóng** Actor → Labeler → Learner chạy song song |
| Dữ liệu Lichess không có `halfmove_clock` / lịch sử lặp → kênh lịch sử chết | Thế cờ tự chơi có **lịch sử thật** → huấn luyện được **Episodic Bypass** |
| VoC tĩnh ($|V - p_{\text{true}}|$) | **Decision-Theoretic VoC** với nhãn chính xác từ Stockfish |
| MCTS đối xứng tốn và không giữ lại kết quả tưởng tượng | **Latent Debate + Register Deliberation** (giữ từ v4.2) |
| Quên kiến thức cũ khi học dữ liệu mới | **Trộn dữ liệu Phase 1** + **KL thích nghi theo VoC** |

---

## 2. Vòng Dữ liệu Nóng (Actor / Labeler / Learner)

```
[GPU] Actor   : checkpoint mới nhất chơi ván ───────────────► FEN + lịch sử (hmc, rep)
                  70% tự chơi (ngẫu nhiên nhẹ 10-20 nước đầu)
                  30% đấu Stockfish 2600-2900 (khai thác lỗi của model)
[CPU] Labeler : lọc nhanh → Stockfish MultiPV sâu ──► JSONL định dạng Lichess ──► chess_wm_builder ──► parquet nhỏ
[GPU] Learner : train liên tục; batch = dữ liệu Phase 1 + dữ liệu nóng
                  cứ N bước lưu checkpoint ──► Actor nạp model mới
```

### 2.1. Actor
* Dùng `eval_arena` chạy song song (đã đo: 100 ván VoC ≈ 2 phút trên A100).
* Lưu **mọi** thế cờ của cả hai bên kèm `halfmove_clock`, số lần lặp, nước phản xạ $a_0$ của model và chỉ số VoC $\hat{u}$.
* Tự chơi không trừng phạt được lỗi của chính mình → 30% ván đấu Stockfish gần sức để lộ ra các thế model hay đi sai.

### 2.2. Labeler (CPU, chạy song song với train)
1. **Lọc nhanh** (Stockfish depth ≈ 8, vài ms): nếu nước của Stockfish trùng $a_0$ và $|V_{\text{model}} - p_{\text{SF}}| < 0.03$ → **bỏ qua** (thế cờ model đã làm đúng, ít giá trị học). Kỳ vọng loại 50–80% (cần đo).
2. **Gán nhãn sâu:** Stockfish MultiPV 4, depth 16–18 (chốt sau khi đo tốc độ). Nếu $a_0$ không nằm trong MultiPV thì chấm thêm $a_0$ bằng `go searchmoves a0`.
3. Xuất đúng định dạng `lichess_db_eval` (`fen` + `evals[{depth, knodes, pvs[{cp|mate, line}]}]`) → chạy `chess_wm_builder` (pacing=0, diversity=0) → parquet cùng schema golden-3 (PV, Off-PV, soft-Q, cliff). Builder cần nhận được một bản eval MultiPV duy nhất (kiểm tra/sửa trước khi chạy).
4. Ghi thêm cột Phase 2: `hmc`, `rep1`, `rep2`, `a0_reflex`, `q_sf_a0`.

### 2.3. Learner
* Batch trộn: **70–90% dữ liệu Phase 1 + 10–30% dữ liệu nóng**; mỗi mẫu nóng được dùng lại vài lần (Labeler chậm hơn Learner hàng chục lần: ~10–50 so với ~900 thế/giây — ước lượng, cần đo).
* Loader Rust chỉ cần 1–2 worker cho 900 pos/s → nhường phần lớn nhân CPU cho Stockfish.
* Mỗi 2.000 bước: lưu checkpoint, Actor nạp model mới; mỗi 10.000 bước: đo thang Stockfish (mục 8), chỉ giữ checkpoint tốt nhất.

---

## 3. Nhãn Huấn luyện từ Stockfish

Ký hiệu: $p_{\text{SF}}(s, a) = \sigma(0.00368208 \cdot cp)$ là xác suất thắng (mate: 0.995/0.005), $a^* = \arg\max_a p_{\text{SF}}(s, a)$.

| Mục tiêu | v4.2 (tự tính) | v4.3 (Stockfish) |
| :--- | :--- | :--- |
| Policy cải tiến | $\pi^* \propto \pi_{\text{P1}} \exp\big((Q_{\text{debate}} - V_{\text{debate}})/\beta\big)$ | **Soft-Q MultiPV** (giống Phase 1, $\tau = 0.04$) |
| Value | $V_{\text{debate}}$ | HL-Gauss 64 bin trên $p_{\text{SF}}(s, a^*)$ |
| VoC thật | $Q_{\text{debate}}(a_{\text{debate}}) - Q_{\text{debate}}(a_0)$ | $u^*(s) = \text{clip}\big(p_{\text{SF}}(s, a^*) - p_{\text{SF}}(s, a_0),\ 0,\ 1\big)$ |
| Khai thác nước sai | Cây tranh biện chỉ ra | Mọi nước trong top-3 của $\pi^{(0)}$ có $p_{\text{SF}}(s, a^*) - p_{\text{SF}}(s, a) \ge 0.08$ → bộ `(s, a_trap, PV phản đòn thật của Stockfish)` |
| Off-PV / Regret | — | Giữ nguyên Phase 1 (biến phụ ΔV lớn nhất) |

**Ý nghĩa của $u^*(s)$:** đo đúng "nếu không suy nghĩ, đi nước phản xạ thì mất bao nhiêu xác suất thắng". $u^* = 0$ → cắt search; $u^*$ lớn → mở tối đa độ sâu và số vòng Brain.

---

## 4. Episodic Bypass (Kênh lịch sử)

* **Đã có một phần:** `ReasoningBrain.history_proj` (zero-init) cộng $[\text{hmc}/100, \text{rep1}, \text{rep2}]$ vào token `[RULE]`; arena/web\_play đã truyền dữ liệu lịch sử.
* **Mở rộng v4.3:**
$$Z_0^{\text{hist}} = Z_0 + \alpha_{\text{hist}} \odot \text{MLP}_{\text{zero}}\big(e_{\text{rep1}},\, e_{\text{rep2}},\, e_{\text{hmc}},\, e_{\text{phase}}\big)$$
  chỉ cộng vào `[RULE]` (vị trí 64) và 7 token `[REG]` (65…71); 64 token ô cờ giữ sạch. $\alpha_{\text{hist}} = 0$ tại bước 0 → đầu ra trùng khít Phase 1.
* **Lần đầu có dữ liệu thật để học:** thế cờ tự chơi mang lịch sử lặp và đồng hồ 50 nước thật; nhãn Stockfish chấm đúng thế lặp (hòa) → model học tránh lặp khi đang hơn (lỗi đã thấy trong arena: `LẶP_KHI_ĐANG_HƠN`).

---

## 5. Latent Debate & Register Deliberation

Giữ thiết kế v4.2: biến 4 lớp Brain và 7 token `[REG]` thành vòng suy luận khả vi **Người đề xuất (Proposer) vs. Kẻ phản bác (Prosecutor)** trên GPU.

1. **Vòng phản xạ ($m = 0$):** $H_0^{(0)} = b_\psi(Z_0^{\text{hist}})$; lấy top-$B$ ($B = 4$) ứng viên từ $\pi(H_0^{(0)})$ và $\hat{u}_0$. **Early-exit** nếu $\hat{u}_0 < \tau_{\text{skip}}$.
2. **Mở nhánh:** batch $B$ ứng viên qua Dynamics → $\{\hat{Z}_1^{(i)}\}$.
3. **Kẻ phản bác:** tại mỗi $\hat{Z}_1^{(i)}$ lấy top-$R$ ($R = 2$) phản đòn. Giai đoạn đầu dùng **chính head policy trên nhánh Off-PV** (đã được Phase 1 dạy chuỗi phản đòn); chỉ tách **Refutation Head** riêng nếu đo thấy lời. Unroll 2–4 ply → $H_{\text{leaf}}^{(i,r)}$, $V_{\text{leaf}}^{(i,r)}$.
4. **Ghi ngược vào `[REG]`** qua Zero-Init Cross-Attention Adapter ($\gamma_{\text{delib}} = 0$):
$$R_0^{(m+1)} = R_0^{(m)} + \gamma_{\text{delib}} \odot \text{CrossAttn}_\phi\Big(Q = R_0^{(m)},\; K, V = \text{Pack}\big(\{H_{\text{leaf}}^{(i,r)},\, V_{\text{leaf}}^{(i,r)},\, a^{(i)}\}\big)\Big)$$
5. **Tái suy luận:** chạy lại Brain trên $[H_{\text{sq+rule}}^{(m)},\, R_0^{(m+1)}]$ → $\pi^{(m+1)}, V^{(m+1)}$. Số vòng $m$ tối đa do $\hat{u}$ quyết định.

**Huấn luyện:** đầu ra sau tranh biện $\pi^{(M)}, V^{(M)}$ học theo nhãn Stockfish (mục 3) — model được thưởng khi tranh biện **thật sự** tìm ra nước Stockfish chấm tốt hơn nước phản xạ. Phản đòn ở bước 3 được giám sát thêm bằng PV phản đòn thật của Stockfish trong bộ khai thác nước sai.

**Chi phí suy luận:** $4 \times 2$ nhánh × 4 ply là một lần batch Dynamics + Brain trên GPU (ước lượng vài ms; phải đo).

---

## 6. Hàm Loss Phase 2

$$\mathcal{L} = \mathcal{L}_{\pi}^{\text{SF}} + \lambda_V \mathcal{L}_V^{\text{SF}} + \lambda_u \mathcal{L}_{u^*} + \lambda_{\text{ref}} \mathcal{L}_{\text{refute}} + \beta(s)\, \text{KL}\big(\pi_\theta \,\|\, \pi_{\text{P1}}\big) + \lambda_{\text{P1}} \mathcal{L}_{\text{Phase1}}^{\text{replay}}$$

* $\mathcal{L}_{\pi}^{\text{SF}}$: cross-entropy với soft-Q MultiPV, áp lên cả $\pi^{(0)}$ (trực giác) và $\pi^{(M)}$ (sau tranh biện).
* $\mathcal{L}_V^{\text{SF}}$: HL-Gauss trên $p_{\text{SF}}$.
* $\mathcal{L}_{u^*}$: hồi quy VoC theo $u^*(s)$.
* $\mathcal{L}_{\text{refute}}$: cross-entropy phản đòn trên bộ khai thác nước sai.
* **KL thích nghi theo VoC** (giữ từ v4.2): $\beta(s) = \beta_{\max}(1 - \hat{u}_{\text{cal}}(s)) + \beta_{\min}\,\hat{u}_{\text{cal}}(s)$ — thế êm khóa chặt vào Phase 1, thế vách đá nới cho học mới. Với nhãn Stockfish, KL chỉ còn vai trò chống trôi nên $\beta$ nhỏ hơn v4.2.
* $\mathcal{L}_{\text{Phase1}}^{\text{replay}}$: toàn bộ loss Phase 1 trên phần dữ liệu cũ trong batch (chống quên, giữ Dynamics/Grounding).

---

## 7. Dynamics: Tự kiểm & Tự vá

* **Kiểm tra vật lý trực tuyến:** Actor có bàn cờ thật → so 10% quỹ đạo tưởng tượng $\hat{Z}_1 \dots \hat{Z}_6$ với `python-chess`/`shakmaty` qua Square-State Head và Legal-Move Head; nhãn vật lý là **chính xác tuyệt đối và miễn phí** (không cần Stockfish).
* **Vá OOD:** ca có `exact_t6 < 100%` hoặc xác suất nước không hợp lệ > 0.05 vào buffer; mỗi 500 bước chạy 10 bước cập nhật **LoRA rank 4** trên Dynamics ($\text{lr} = 3 \times 10^{-6}$), trộn 50% OOD + 50% Phase 1.

---

## 8. Phân vùng Tham số

| Thành phần | Giai đoạn A (vòng dữ liệu nóng) | Giai đoạn B–C (Debate) | Learning Rate |
| :--- | :--- | :--- | :--- |
| **Encoder 5L (13.76M)** | Mở, lr thấp | Đóng băng | A: $1\text{--}3 \times 10^{-5}$ |
| **Dynamics 4L (12.59M) + Physical Heads** | Mở, lr thấp | Đóng băng + LoRA $r=4$ (~0.25M) | B–C: $3 \times 10^{-6}$ (LoRA) |
| **Episodic Bypass** | Mở mới, zero-init | Mở | $5 \times 10^{-5}$ |
| **Register Cross-Attn Deliberation** | — | Mở mới, zero-init (~1.2M) | $3 \times 10^{-5}$, warmup 500 |
| **Brain 4L (11.24M) + Adapter** | Mở | Mở | $1.0\text{--}1.5 \times 10^{-5}$ |
| **Policy / Value / VoC Heads (0.84M)** | Mở | Mở (+ Refutation Head nếu cần) | $1.5 \times 10^{-5}$ |

Giai đoạn A chính là `train_phase1.py` trên dữ liệu trộn (mọi tham số, lr thấp) — không cần code train mới.

---

## 9. Lộ trình Triển khai & Tiêu chí Đo

**Thước đo chuẩn:** `eval_arena.py --stockfish-elo 2600,2900 --games 50 --sf-movetime 1`. Mốc ep1: ≈ 2600. Mỗi giai đoạn chỉ được giữ nếu cộng Elo vượt sai số.

| Giai đoạn | Nội dung | Tiêu chí qua |
| :--- | :--- | :--- |
| **0** | Phase 1 epoch 2 (đang chạy) | ≥ mốc ep1 |
| **A** | Vòng dữ liệu nóng thủ công: Actor → Labeler → train trộn bằng `train_phase1.py` | +50 Elo |
| **A′** | Tự động hóa A chạy song song liên tục | Elo tăng đều qua các vòng |
| **B** | Episodic Bypass mở rộng + Decision-Theoretic VoC ($u^*$ từ Stockfish) | Giảm `LẶP_KHI_ĐANG_HƠN`; VoC tốn ít compute hơn ở cùng Elo |
| **C** | Latent Debate + `[REG]` Deliberation | Debate > VoC hiện tại ở cùng thời gian/nước |
| **D** | Gói tư duy cho Qwen (mục 11) | — |

---

## 10. Chi phí & Ràng buộc Phần cứng (1× A100 Colab)

| Hạng mục | Ước lượng (cần đo) |
| :--- | :--- |
| Actor | 2.000 ván ≈ 40 phút GPU, chạy xen với train |
| Labeler | MultiPV 4, depth 16–18: ~0.3–1.5 s/thế/nhân; ~12 nhân → 100–300 nghìn thế/ngày (sau lọc nhanh) |
| Learner | ~900 pos/s như Phase 1; dữ liệu nóng chỉ là 10–30% mỗi batch |
| Nút thắt | Gán nhãn (CPU). Giảm bằng: lọc nhanh, depth vừa phải, thêm máy CPU rẻ, tận dụng thêm `lichess_db_eval` (nhãn miễn phí, chưa dùng hết) |

---

## 11. Giao diện Tích hợp Chess Coach + Qwen (Structured Thought Packet)

1. **7 Soft-Prompt Tokens từ `[REG]` sau tranh biện:** chiếu qua 1 lớp Linear Projector vào không gian embedding của Qwen.
2. **Cặp Đối chứng Phản thực:** nước của người chơi $a_{\text{user}}$ + chuỗi phản đòn sắc nhất của Prosecutor + biên sụt $\Delta V$ so với nước tối ưu của Proposer.
3. **Bộ lọc Sư phạm:** chỉ chọn 3–5 bước ngoặt có $\hat{u}$ (được huấn luyện theo $u^*$) cao nhất trong ván để Qwen giảng giải.

---

## 12. Định vị so với Nghiên cứu Hiện có

Từng thành phần đã có tiền lệ: Dynamics trong latent (MuZero), học từ nhãn Stockfish quy mô lớn (DeepMind, cờ vua không search), DAgger/Expert Iteration, học khi nào nên suy nghĩ (VoC/metareasoning, PonderNet), suy luận lặp trong latent (recurrent-depth, Coconut). **Đóng góp riêng của AD-CWM** là cách ghép: một world model vừa tranh biện đối kháng trong latent, vừa tự định giá việc suy nghĩ bằng nhãn lợi ích thật từ Stockfish, vừa xuất gói tư duy phản thực cho LLM giải thích. Giá trị của kiến trúc phải được chứng minh bằng Elo trên thước đo mục 9 và một đối chứng cùng cỡ (transformer chỉ có policy/value, cùng dữ liệu).

---

## 13. Rủi ro & Cách Kiểm soát

| Rủi ro | Kiểm soát |
| :--- | :--- |
| Quên kiến thức Phase 1 | Trộn 70–90% dữ liệu Phase 1; KL thích nghi; đo Elo định kỳ, giữ checkpoint tốt nhất |
| Dữ liệu nóng lệch phân phối (ván tự chơi lặp lại) | Ngẫu nhiên nhẹ ở khai cuộc; 30% ván đấu Stockfish; khử trùng Zobrist |
| Nhãn nông làm thầy yếu | Depth ≥ 16; kiểm tra trên một mẫu: nhãn depth 16 vs depth 22 |
| Labeler quá chậm | Lọc nhanh; dùng thêm nhãn Lichess; tách máy CPU |
| Debate không cộng Elo | Zero-init → bắt đầu y hệt model cũ; chỉ giữ nếu thắng VoC ở cùng thời gian |
| Builder từ chối eval Stockfish tự sinh | Kiểm tra/sửa builder trước Giai đoạn A |
