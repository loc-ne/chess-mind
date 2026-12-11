# Đặc tả Kiến trúc Phase 2 — Oracle-Grounded Deliberative World Model (OG-DWM v6.0)

> **Trạng thái:** BẢN MASTER v6.5, chốt 12/2026 (v6.5: ngưỡng an toàn chưng cất dùng $V^{(M)}$ sau search, không dùng trực giác. v6.4: chuẩn hóa prior trên nhánh đã mở trong soft backup; $u^*$ tính lại lúc train theo trực giác hiện tại; MCTS batch + eval cache theo Zobrist có khóa lịch sử; tách ký hiệu vòng Brain $r$ và vòng tranh biện $d$; bỏ hiệu chỉnh importance đầy đủ. v6.3: sửa dấu negamax trong soft backup; chưng cất theo cặp có ngưỡng an toàn; tách thước đo 1 s/nước và đồng hồ cả ván; đồng bộ văn bản mục 2, 8, 11, 12. v6.2: nhãn cắt tỉa cục bộ theo đường đi; backup soft-minimax có ràng buộc KL + LCB so với MCTS-PUCT; tùy chọn dừng ở thế yên tĩnh; head W/D/L + Moves-Left; token chất lượng Oracle; phạt vòng Brain không tiến bộ. v6.1 vá 4 điểm: chi phí Dynamics vs Encoder khi search, phân tầng tính toán Brain theo nút, chưng cất chỉ trên thế chưa có nhãn sâu, nhãn policy cho nút giữa cây + lịch sử đường đi khi chấm lá). Hợp nhất `phase_2_ad_cwm_v4_2.md` (v4.3, Stockfish làm thầy) và `phase_2_sc_tbwm_v5_0.md` (v5.0, tensor backup, wave search, oracle mâu thuẫn), thêm các đột phá riêng của v6. Kế thừa checkpoint Phase 1 `chess_world_model_v4.1_final` (preset `pro`, 38.51M tham số).
> **Mục tiêu:** $\ge 3000$ UCI\_Elo trên thước đo **thời gian công bằng** (model và Stockfish cùng 1 s/nước), xuất phát từ $\approx 2600$.
> **Nguyên lý một dòng:** *Tưởng tượng trong latent — Kiểm chứng trên bàn cờ thật — Học từ Oracle ở đúng nơi mình nhìn.*

---

## 0. Điểm xuất phát và Bốn Chẩn đoán

| Hạng mục | Số đo thật |
| :--- | :--- |
| Backbone | Encoder 5L (13.76M) · Dynamics 4L (12.59M) · Brain 4L (11.24M, 29%) · Heads (0.93M) · $d = 480$, 8 head, FFN 1216, 72 token |
| Phase 1 ep1 (VAL) | policy top-1 52.4% · `exact_t6` 99.6–99.9% · regret MAE 0.062 · VoC MAE 0.052 |
| Sức cờ (VoC, ep1) | $\approx 2600$: Stockfish 2600 → 45% (W7 D31 L12); Stockfish 2900 → 20% (W2 D16 L32). Model gần như không tốn thời gian, Stockfish 1 s/nước |
| Search hiện tại | VoC trung bình 2 ply; MCTS 64 sims ≈ VoC (vs v3.1: +392 vs +363, ±95) |
| Ablation Brain | Tắt Brain: top-1 51.4% → 18.1%, regret MAE 0.056 → 0.185; Dynamics không đổi |
| Lỗi arena (Stockfish phân tích) | Sai lầm chiến thuật sâu; lặp khi đang hơn; pat khi đang thắng (đã vá bằng luật); 30/50 ván lặp ở mức 2600 |

**Chẩn đoán 1 — Search không khôn hơn trực giác.** MCTS ≈ VoC. Nguyên nhân cơ chế: value head học trên thế cờ Lichess (ván người thật, đa phần hợp lý), nhưng search lại hỏi value ở **các lá ngoài phân phối** (sau nước tệ, giữa chuỗi đổi quân, thế bất thường). Value sai ở lá thì search sâu đến đâu cũng sai. *Đây là nút thắt Elo lớn nhất.*

**Chẩn đoán 2 — Model gần như không dùng thời gian.** Stockfish nghĩ 1 s, model nghĩ vài ms. Thời gian là tài nguyên chưa khai thác.

**Chẩn đoán 3 — Brain là nơi tạo sức mạnh nhưng chỉ có 4 lớp, chạy một lượt.**

**Chẩn đoán 4 — Dữ liệu không phải thế cờ model gặp,** thiếu lịch sử (lặp, 50 nước) và mỏng ở cờ tàn.

---

## 1. Kiến trúc Tổng thể: Ba Vòng Lặp

| Vòng | Nhịp | Nội dung | Giải quyết |
| :--- | :--- | :--- | :--- |
| **Trong** (mỗi nước) | ms → 1 s | **Grounded Deliberation**: tranh biện trong latent, kiểm chứng trên bàn cờ thật, Brain lặp theo ngân sách VoC | Chẩn đoán 2, 3 |
| **Giữa** (giờ) | liên tục | **Vòng Dữ liệu Nóng + Leaf-DAgger**: Oracle chấm thế cờ ván đấu **và lá của chính cây search** | Chẩn đoán 1, 4 |
| **Ngoài** (ngày) | theo giai đoạn | **Verified Expert Iteration** + tăng sức chứa Brain | Đưa sức mạnh của search vào trực giác |

### 1.0. Ký hiệu
* $r = 0 \dots N_r - 1$: vòng lặp **nội bộ** của Recurrent Brain (mục 6.2); $\pi^{(r)}, V^{(r)}$ là đầu ra sau vòng $r$. $\pi^{(0)}$ là **trực giác**, nước phản xạ $a_0 = \arg\max \pi^{(0)}$.
* $d = 0 \dots D$: vòng **tranh biện** — kết quả cây search ghi ngược vào `[REG]` (mục 3.4); $\pi^{\langle d \rangle}, V^{\langle d \rangle}$.
* $\pi^{(M)}$, $a_M$: đầu ra và nước **sau toàn bộ deliberation** (cây search + các vòng tranh biện) — dùng ở mục 8, 9.

### 1.1. Hợp nhất v4.3 và v5.0

| Thành phần | Nguồn | Trong v6 |
| :--- | :--- | :--- |
| Stockfish làm thầy, vòng dữ liệu nóng | v4.3 | **Giữ, mở rộng** thành Oracle phân tầng (mục 2) |
| Decision-Theoretic VoC $u^*$ từ Stockfish | v4.3 | **Giữ**, thành bộ điều khiển ngân sách thời gian (mục 7) |
| Episodic Bypass | v4.2/v4.3/v5.0 | **Giữ** (mục 6.3) |
| Latent Debate + `[REG]` | v4.2/v4.3 | **Giữ** trong Deliberation (mục 3, 8) |
| Wave Inter-Branch Attention + cắt tỉa học được | v5.0 | **Giữ**, cổng cắt tỉa được **giám sát bằng Stockfish** |
| Spatial-Tensor Backward Backup | v5.0 | **Giữ dạng thí nghiệm A/B** với cross-attention thường lên quỹ đạo |
| $\mathcal{C}_{\text{time}}$, $\mathcal{C}_{\text{cycle}}$ | v5.0 | **Giữ làm tín hiệu ưu tiên**, luôn trộn mẫu ngẫu nhiên, đo độ bắt lỗi |
| Red-Team | v5.0 | **Giữ ở 15%** (v5.0: 50%) |
| Bản đồ 64 ô cho Qwen | v5.0 | **Giữ làm gợi ý**, mọi khẳng định phải qua bộ kiểm chứng ký hiệu (mục 14) |
| Đóng băng Encoder từ đầu | v4.2/v5.0 | **Bỏ**: giai đoạn đầu train toàn bộ, lr thấp |
| LoRA vá Dynamics trên OOD buffer | v4.2/v5.0 | **Bỏ**: nhãn vật lý miễn phí từ bàn cờ thật, Dynamics học thẳng trên dữ liệu nóng |
| Stockfish depth 22–24 | v5.0 | **Hoãn** tới khi model > 2900; lúc này số lượng nhãn quan trọng hơn độ sâu |
| Tự chưng cất $Q_{\text{debate}}$ không kiểm chứng | v4.2 | **Thay** bằng Verified Expert Iteration (mục 9) |

---

## 2. Oracle Phân tầng (nguồn sự thật)

| Tầng | Oracle | Chi phí | Cấp nhãn |
| :--- | :--- | :--- | :--- |
| **O0 Luật** | `python-chess` / `shakmaty` | ~0 | Nước hợp lệ, chiếu, chiếu hết, pat, lặp, 50 nước, bàn cờ sau $k$ nước (nhãn vật lý cho Dynamics và mọi head grounding) |
| **O1 Tablebase** | Syzygy ≤ 5 quân (~1 GB) | ~0 | Kết quả **tuyệt đối** thắng/hòa/thua + DTZ cho cờ tàn; thay Stockfish ở mọi thế ≤ 5 quân |
| **O2 Stockfish sâu** | MultiPV 4, depth 16–18, kèm lịch sử nước đi | Cao | Soft-Q policy, value, PV, Off-PV, regret, cliff, $u^*$ — cho thế cờ trong ván |
| **O3 Stockfish nhanh** | MultiPV 1, depth 12–14 (hoặc `searchmoves` 2 nước) | Thấp | Value + `bestmove` — cho lá và nút giữa cây ply 1–3 (Leaf-DAgger, nhãn cắt tỉa cục bộ), và kiểm chứng chưng cất (mục 9) |
| **O4 Lichess eval** | `lichess_db_eval` chưa dùng hết | 0 CPU | Nhãn golden-3 khối lượng lớn (chống quên + tăng dữ liệu) |

**Token chất lượng Oracle:** một embedding 4 mức (`O4_Lichess`, `O3_d13`, `O2_d17`, `O1_TB`) cộng vào token `[RULE]` khi train, để các tầng nhãn khác đời Stockfish/độ sâu không kéo value head về các hướng khác nhau; khi chơi cố định ở mức tốt nhất (`O2_d17`, hoặc `O1_TB` khi ≤ 5 quân). Gần như 0 tham số; ưu tiên thấp, đo bằng ablation.

Quy tắc: luôn dùng tầng **chính xác nhất còn rẻ** (O0 > O1 > O2/O3). Gửi Stockfish **chuỗi nước từ đầu ván**, không chỉ FEN, để eval tính đúng lặp nước.

---

## 3. Đột phá 1 — Grounded Deliberation (search lúc chơi)

**Ý tưởng:** cây search đi trên **bàn cờ thật**; latent chỉ dùng để *đánh giá* và *tưởng tượng ngắn*. Vật lý của cây đúng tuyệt đối; dynamics chỉ được dùng trong đoạn ngắn nơi nó gần hoàn hảo.

### 3.1. Nút cây
* Mỗi nút giữ bàn cờ thật $b$ (O0) và latent $Z = \text{Encoder}(b)$ (**tái neo**: không tích lũy sai số dynamics qua nhiều tầng).
* Kiểm tra O0 tại mọi nút: chỉ mở nước hợp lệ; chiếu hết, pat, lặp, 50 nước được chấm **chính xác** (không còn hòa lặp do model không thấy lịch sử trong cây).
* Lá ≤ 5 quân: dùng O1 (tablebase) thay value.
* **Lookahead tưởng tượng — phải đo mới dùng:** một lượt Dynamics (4L) tốn ≈ 80% một lượt Encoder (5L) trên cùng 72 token, nên Dynamics **không rẻ hơn về FLOPs**. Lợi thế duy nhất: không phải dựng bàn cờ, mã hóa đặc trưng trên CPU và chép CPU → GPU (code hiện dùng `python-chess` thuần Python nên phần này không rẻ). G1 bắt buộc benchmark **nodes/giây** giữa (a) 100% tái neo bằng Encoder batch lớn và (b) Encoder + Dynamics $k \le 2$ cho nhánh phản đòn; chọn theo Elo ở cùng thời gian. Nếu (a) thắng, Dynamics chỉ còn vai trò huấn luyện và giải thích (Qwen). Nếu phần CPU là nút thắt, chuyển sinh nước + mã hóa đặc trưng sang Rust (`shakmaty`, đã có trong builder).

### 3.2. Proposer / Prosecutor
* **Proposer:** top-$B$ nước theo policy sau Brain.
* **Prosecutor:** phản đòn theo policy trên nhánh Off-PV (đã học chuỗi phản đòn của Stockfish ở Phase 1), lấy top-$R$.

### 3.3. Wave Search (từ v5.0, có giám sát)
* Các nhánh còn sống mở rộng **đồng bộ theo tầng**, gom thành một batch GPU.
* Sau mỗi tầng, token `[REG]` của các nhánh trao đổi qua một lớp attention theo chiều nhánh, cổng $\gamma_{\text{wave}} = 0$ lúc khởi tạo.
* **Cổng cắt tỉa** $g_t^{(i)} = \sigma(\text{MLP}(R_t^{(i)}, \max_j V_t^{(j)}))$, giám sát bằng **nhãn cục bộ dọc đường đi**: nút ở ply $t$ có nhãn 1 khi **mọi** nước trên đường từ gốc tới nó đều kém nước tốt nhất tại nút cha **từ góc nhìn của bên đi nước đó** không quá 0.05 xác suất thắng. Ply 1 dùng O2 tại gốc (MultiPV); ply ≥ 2 dùng value/bestmove của O3 tại các nút trung gian (mục 4, bước 5). Nhánh có nước tệ của **mình** hoặc nước đáp yếu của **đối thủ** ở bất kỳ ply nào đều bị gán 0 — đối thủ hợp lý sẽ không đi nước đó, mình cũng không. Nút chưa có nhãn ở ply ≥ 2 thì không tính loss.
* Ngân sách giải phóng từ nhánh bị cắt dồn cho nhánh sống → đi sâu 6–10 ply ở biến ép buộc.

### 3.4. Backup hai kênh
* **Kênh vô hướng — không dùng minimax cứng.** Value 38–50M tham số có sai số MAE ~0.04–0.06; phép $\max$ cứng tự săn đúng những lá bị đánh giá vống (optimizer's curse). Hai ứng viên, chọn bằng arena ở cùng thời gian:
  * **Đối chứng:** MCTS-PUCT trên cây bàn cờ thật (kiểu Lc0) — trung bình nhiều lượt thăm, dựa vào prior policy.
  * **Soft backup có ràng buộc KL + LCB** (dạng negamax, mỗi nút xét từ góc nhìn bên đi):
  $$Q_{\text{LCB}}(s, a) = \big(1 - \mathbb{E}[V(s')]\big) - c\,\sigma_{\text{HL}}(s'), \qquad V^*(s) = \tau \log \sum_a \pi(a \mid s) \exp\!\big(Q_{\text{LCB}}(s, a)/\tau\big), \quad a \in \mathcal{A}_{\text{exp}}$$
  Tổng chỉ lấy trên **tập nhánh đã mở** $\mathcal{A}_{\text{exp}}$ (top-$B$/top-$R$), nên phải dùng prior **chuẩn hóa lại** $\tilde{\pi}(a \mid s) = \pi(a \mid s) / \sum_{a' \in \mathcal{A}_{\text{exp}}} \pi(a' \mid s)$ thay cho $\pi$. Nếu không, khi mọi $Q = c$ thì $V^* = c + \tau \ln Z_{\text{exp}} < c$ (ví dụ $Z_{\text{exp}} = 0.5$, $\tau = 0.1$ → tụt ~0.07), và qua negamax engine sẽ ưa đưa đối thủ vào thế có nhiều nước khả dĩ. Với $\tilde{\pi}$, mọi $Q = c$ cho đúng $V^* = c$.
  $V(s')$ là xác suất thắng **theo bên đi tại $s'$ (đối thủ)** nên phải lật $1 - V$ khi kéo về $s$; phần phạt bất định giữ nguyên dấu trừ (độ rộng phân phối không đổi khi lật). $V^*$ là nghiệm đóng của $\max_q \mathbb{E}_q[Q] - \tau\,\text{KL}(q \,\|\, \pi)$: một nước có $\pi(a \mid s)$ nhỏ cần $Q$ hơn khoảng $\tau \log(1/\pi)$ mới được tính, nên lá ảo giác ở nước rác bị chặn. $\sigma_{\text{HL}}$ lấy từ phân phối 64 bin (0 tham số mới). **Lưu ý:** $\sigma_{\text{HL}}$ gồm cả độ khó đoán thật của thế cờ chứ không chỉ sai số model; $c$ quá lớn làm model né thế sắc và hòa nhiều — chỉnh $c, \tau$ bằng arena, cho phép $c = 0$.
* **Kênh không gian:** `BackwardTrajectoryEncoder` đọc các latent dọc quỹ đạo từ lá về gốc, ghi vào 7 token `[REG]` qua cross-attention zero-init ($\gamma_{\text{back}} = 0$), rồi Brain chạy lại → $\pi^{\langle d+1 \rangle}, V^{\langle d+1 \rangle}$.
  * Biến thể A: truyền ngược theo ô với định tuyến nước đi ngược (Spatial-Tensor Backup của v5.0).
  * Biến thể B: cross-attention thường từ `[REG]` lên mọi latent của quỹ đạo.
  * **Chỉ giữ A nếu thắng B** trên thước đo mục 13.

### 3.4b. Dừng ở thế yên tĩnh (tùy chọn, phải đo)
Search đồng bộ theo ply cố định có thể dừng giữa chuỗi đổi quân (hiệu ứng đường chân trời). Value head học nhãn Stockfish **đã search** nên phần nào đã biết nước ăn lại, nhưng lá không yên tĩnh vẫn có thể kém chính xác hơn. Tùy chọn: lá đang bị chiếu hoặc có nước ăn quân có lợi (SEE > 0, tính bằng O0) được kéo dài thêm 1–2 ply chỉ với nước chiếu/ăn lại trước khi chấm value. **Chỉ bật nếu G1 đo được MAE value ở lá không yên tĩnh cao hơn rõ ở lá yên tĩnh.**

### 3.4c. Hiệu năng: batch và eval cache
* **Không chạy search batch = 1:** trên A100, một lượt batch 64 tốn gần như batch 4. MCTS-PUCT dùng **virtual loss** để chọn 32–64 lá mỗi lượt GPU; Wave Search vốn đã batch theo tầng. (Arena đo được: chạy từng thế một lãng phí GPU rất lớn.)
* **Eval cache theo Zobrist:** cây 1 s/nước có nhiều nút hoán vị (tỉ lệ phải đo ở G1). Khóa cache = `(zobrist, rep_count, hmc_bucket)`; **không cache** nút có `rep_count > 0` hoặc `hmc ≥ 80` — tránh lỗi Graph History Interaction (điểm hòa lặp của một nhánh bị dùng cho nhánh khác có lịch sử khác).

### 3.5. Anytime
Search dừng khi hết ngân sách thời gian do VoC cấp (mục 7) hoặc khi giá trị gốc ổn định; luôn có nước tốt nhất hiện tại để trả về.

---

## 4. Đột phá 2 — Leaf-DAgger (dạy value đúng nơi search nhìn)

**Đây là đột phá trung tâm của v6.** Giải quyết Chẩn đoán 1.

1. Khi Actor chơi, lưu **cây search** của một phần nước đi (chỉ bàn cờ + nước, không lưu latent).
2. Chọn lá để chấm:
   * lá trên đường chính của search;
   * lá ở các nhánh phản đòn của Prosecutor;
   * lá ở nút mà quyết định của search **đổi chiều** (nước tốt nhất thay đổi khi đi sâu);
   * một phần lá chọn ngẫu nhiên.
3. Chấm bằng O3 (depth 12–14) hoặc O1 nếu ≤ 5 quân. **Luôn gửi đủ lịch sử:** `position startpos moves <nước từ đầu ván> <đường đi trong cây tới lá>` — nếu chỉ gửi FEN, một nhánh vừa lặp nước lần 3 sẽ bị chấm như thế thường (ví dụ +2.0 thay vì hòa), làm nhiễu ngược value head.
4. Train value head (HL-Gauss) và value sau Brain trên các lá này, trộn với dữ liệu thường.
5. **Không bỏ phí `bestmove`:** O3 trả nước tốt nhất miễn phí. Chấm thêm các **nút giữa cây** (ply 1–3) trên đường dẫn tới lá được chọn, và dùng `bestmove` của O3 làm nhãn policy one-hot (trọng số thấp hơn soft-Q của O2) cho Proposer và Prosecutor. Lý do: nếu chỉ sửa value ở lá mà policy ở ply 2 vẫn sai ngoài phân phối, cây sẽ không mở đúng nhánh để chạm tới lá đó.

**Vì sao trúng đích:** search chỉ hơn trực giác khi value **ở các lá** đúng. Dữ liệu Lichess không bao giờ chứa phần lớn các lá đó. Leaf-DAgger lấp đúng khoảng trống mà search sử dụng, theo phân phối mà chính search tạo ra, và tự cập nhật khi search thay đổi.

**Kiểm chứng sớm (rẻ):** đo MAE value trên lá so với trên thế cờ trong ván, trước và sau Leaf-DAgger. Kỳ vọng MAE ở lá hiện cao hơn rõ (xác nhận Chẩn đoán 1).

---

## 5. Đột phá 3 — Vòng Dữ liệu Nóng

### 5.1. Actor (GPU)
| Loại ván | Tỉ lệ | Mục đích |
| :--- | :--- | :--- |
| Tự chơi (ngẫu nhiên nhẹ 10–20 nước đầu) | 55% | Thế cờ đúng phong cách model, nhanh |
| Đấu Stockfish 2700–3000 | 30% | Đối thủ mạnh hơn khai thác điểm mù thật |
| Red-Team (một bên chọn nước theo $Q + \alpha\,\hat{u}_{\text{surprise}}$) | 15% | Chủ động đi vào vùng model bất định |

Lưu mỗi thế: FEN, chuỗi nước từ đầu ván, `hmc`, số lần lặp, nước phản xạ $a_0$, nước sau deliberation $a_M$, $\hat{u}$, $\mathcal{C}_{\text{time}}$, $\mathcal{C}_{\text{cycle}}$.

### 5.2. Chọn thế cờ gửi Oracle
* **40% chọn ngẫu nhiên** (bắt được điểm mù mà model không tự biết — bất đồng nội tại không phát hiện được lỗi khi cả trực giác lẫn search cùng sai).
* **60% theo điểm ưu tiên:** $\text{prio} = w_1 \mathcal{C}_{\text{time}} + w_2 \mathcal{C}_{\text{cycle}} + w_3 \hat{u} + w_4 \mathbb{1}[a_0 \ne a_M]$.
* **Hiệu chỉnh định kỳ:** trên phần ngẫu nhiên đã chấm, đo **độ bắt lỗi** của điểm ưu tiên (bao nhiêu % nước sai theo Stockfish nằm trong top ưu tiên) và chỉnh $w$. Nếu độ bắt lỗi thấp thì tăng phần ngẫu nhiên.
* Bỏ trùng theo Zobrist với toàn bộ dữ liệu đã có.

### 5.3. Labeler (CPU)
O0/O1 trước (miễn phí), rồi O2 cho thế trong ván, O3 cho lá. Xuất định dạng `lichess_db_eval` → `chess_wm_builder` → parquet golden-3 + cột Phase 2 (`hmc`, `rep1`, `rep2`, `a0`, `q_sf_a0`, `is_leaf`, `tb_wdl`).

### 5.4. Learner (GPU)
* Batch: **70–85% dữ liệu cũ** (golden-3 + O4) **+ 15–30% dữ liệu nóng** (gồm lá).
* Mẫu nóng được lấy theo ưu tiên $p_i \propto u^*_{\text{live},i} + \epsilon$ (học kỹ nơi đi sai). **Không** nhân bù đầy đủ $w_i \propto 1/p_i$: với loss supervised, việc đó triệt tiêu đúng sự ưu tiên về kỳ vọng và làm nổ gradient ở mẫu dễ khi $\epsilon$ nhỏ. Dùng bù nhẹ kiểu PER $w_i \propto (u^*_{\text{live},i} + \epsilon)^{-\alpha}$, $\alpha \approx 0.4$, hoặc bỏ hẳn.
* Loader Rust 1–2 worker; nhường CPU cho Labeler.
* Mỗi 2.000 bước: checkpoint → Actor nạp. Mỗi 10.000 bước: đo thước mục 13, giữ checkpoint tốt nhất.

---

## 6. Đột phá 4 — Brain Sâu và Lặp

### 6.1. Tăng sức chứa giữ nguyên hàm
Thêm lớp Brain 4 → 6 (rồi 8 nếu còn lời), lối ra mỗi lớp mới khởi tạo 0 → bước 0 trùng khít model cũ. Chỉ làm khi epoch 2 cho thấy chạm trần sức chứa (train và VAL cùng đứng).

### 6.2. Adaptive Recurrent Brain
* Brain chạy lặp $N_r$ vòng **chung trọng số**, mỗi vòng cộng embedding vòng lặp và cổng zero-init:
  $$H^{(r+1)} = H^{(r)} + \gamma_r \odot \text{Brain}\big(H^{(r)} + e_r\big)$$
* **Giám sát sâu:** policy/value của **mọi vòng** học theo nhãn Oracle; vòng sau phải tốt hơn vòng trước (loss vòng $r$ trọng số tăng dần).
* Train: $N_r$ ngẫu nhiên trong $\{1, 2, 3\}$. Lúc chơi: VoC quyết định $N_r$ (thế êm $N_r = 1$, thế vách đá $N_r$ lớn).
* Thêm năng lực suy nghĩ **không thêm tham số**, đúng nơi ablation chỉ ra là quan trọng nhất.

**Chống vòng lặp suy biến thành phép đồng nhất:** mọi vòng đều học **nhãn tốt nhất có** (không gán nhãn nông cho vòng 0 — vòng 0 là trực giác và là thứ chạy ở mọi lá, làm nó học nhãn depth 10–12 sẽ làm yếu cả trực giác lẫn value ở lá). Thêm phạt khi vòng sau không tiến bộ, chỉ trên thế có $u^* > 0.08$ (nơi suy nghĩ thêm có ích):
$$\mathcal{L}_{\text{mono}} = \textstyle\sum_r \max\big(0,\ \mathcal{L}^{(r+1)} - \text{sg}\big(\mathcal{L}^{(r)}\big) + \delta_{\text{margin}}\big)$$
($\text{sg}$: dừng gradient, để vòng sau phải tự tiến bộ thay vì kéo vòng trước xấu đi.)

### 6.2b. Phân tầng tính toán trong cây (chống nghịch lý độ trễ)
Ở thước đo thời gian công bằng, sức cờ ≈ chất lượng mỗi nút × số nút duyệt được. Chi phí một nút (Encoder 5L + Brain): Brain 8L ≈ 1.4×, Brain 4L lặp 3 vòng ≈ 1.9×, Brain 8L lặp 3 vòng ≈ 3.2× so với hiện tại. Quy tắc:
* **Lá và nút thường:** Brain $N_r = 1$ — giữ tốc độ duyệt.
* **Gốc và nút có $\hat{u}$ rất cao:** cho phép $N_r = 2\text{--}3$.
* **Thứ tự thử:** Recurrent Brain 4L trước; chỉ thêm lớp (6–8L) nếu sau đó Elo **ở 1 s/nước** vẫn tăng, không chỉ Elo 0-search.

### 6.3. Episodic Bypass
$$Z_0^{\text{hist}} = Z_0 + \alpha_{\text{hist}} \odot \text{MLP}_{\text{zero}}\big(e_{\text{rep1}}, e_{\text{rep2}}, e_{\text{hmc}}, e_{\text{phase}}\big)$$
chỉ vào `[RULE]` và `[REG]`; $\alpha_{\text{hist}} = 0$ lúc đầu. Lần đầu có dữ liệu lịch sử thật (ván tự chơi) và nhãn Stockfish tính lặp → học tránh lặp khi đang hơn.

### 6.4. Biểu diễn Giá trị: W/D/L + Moves-Left (bổ sung cho HL-Gauss)
* **Head W/D/L** (~0.05M): một con số $p$ không phân biệt hòa chết (0/100/0) với hỗn chiến (48/4/48). Nhãn: tablebase (O1) cho W/D/L chính xác; các tầng còn lại tính từ **mô hình WDL của Stockfish** (hàm của cp và lượng quân) — áp **cùng một công thức** cho O2/O3/O4 để nhất quán. Dùng cho contempt: khi mạnh hơn đối thủ, ưu tiên nhánh có xác suất hòa thấp ở cùng kỳ vọng.
* **Head Moves-Left** (~0.05M): dự đoán số ply còn lại. Nhãn: DTZ (O1), khoảng cách mate (O2/O3), độ dài còn lại của ván (Actor). Cộng một thưởng nhỏ trong backup để ưu tiên đường thắng ngắn và đường thua dài — chữa bệnh đi lòng vòng khi đã thắng chắc.
* HL-Gauss vẫn giữ làm value chính (đã huấn luyện tốt ở Phase 1).

---

## 7. Decision-Theoretic VoC → Bộ điều khiển Ngân sách

* Nhãn: $u^*(s) = \text{clip}\big(p_{\text{SF}}(s, a^*) - p_{\text{SF}}(s, a_0),\ 0,\ 1\big)$ — xác suất thắng mất đi nếu đi nước phản xạ.
* **Tính lại lúc train ($u^*_{\text{live}}$), không lưu cứng:** $a_0$ trong parquet là nước phản xạ của checkpoint Actor cũ; khi trực giác đã học được $a^*$, nhãn lưu cứng vẫn ép VoC báo nguy (VoC "hoang tưởng", đốt thời gian vô ích). Learner tính từ trực giác **hiện tại** (dừng gradient) và điểm MultiPV trong parquet:
  $$u^*_{\text{live}}(s) = \textstyle\sum_{a} \text{sg}\big(\pi^{(0)}(a \mid s)\big)\,\big[p_{\text{SF}}(s, a^*) - p_{\text{SF}}(s, a)\big]$$
  Nước ngoài MultiPV lấy $p_{\text{SF}}$ bằng nước kém nhất trong MultiPV (cận trên lạc quan của nước đó). Bản cứng $\text{clip}(p_{\text{SF}}(a^*) - p_{\text{SF}}(\arg\max \pi^{(0)}))$ cũng dùng được.
* Head VoC dự đoán $\hat{u}(s)$ → phân bổ thời gian:
  $$T(s) = T_{\min} + (T_{\max} - T_{\min}) \cdot \text{clip}\big(\hat{u}(s) / u_{\text{ref}},\ 0,\ 1\big)$$
  cộng quản lý tổng thời gian ván. Thế êm: vài ms. Thế vách đá: dồn tới $T_{\max}$, Brain lặp nhiều vòng, Wave Search đi sâu.
* Hiệu chỉnh $u_{\text{ref}}$ bằng arena (Elo theo tổng thời gian).

---

## 8. Huấn luyện Deliberation Module

* **Dữ liệu:** vết search (trace) do Actor ghi: bàn cờ gốc, các nhánh, nước, độ sâu. Learner tái dựng latent bằng Encoder (tái neo) và Dynamics (đoạn tưởng tượng ngắn).
* **Mục tiêu:** $\pi^{(M)}, V^{(M)}$ theo nhãn O2; cổng cắt tỉa theo nhãn cục bộ dọc đường đi (mục 3.3); phản đòn của Prosecutor theo PV phản đòn thật; value lá theo O3/O1.
* **Chi phí thật:** mỗi mẫu deliberation tốn hàng chục lượt Dynamics/Encoder → tốc độ train phần này chỉ khoảng vài chục đến ~100 mẫu/s (ước lượng). Vì vậy tách hai luồng: luồng thường (~900 pos/s, mọi tham số) và luồng deliberation (ít mẫu, chỉ module mới + Brain), xen kẽ theo tỉ lệ bước.

---

## 9. Verified Expert Iteration (đưa search vào trực giác)

Tự chưng cất search vào trực giác (v4.2) có nguy cơ tự củng cố cái sai. Và ở thế cờ **đã có nhãn O2** (MultiPV 4), policy trực giác học thẳng soft-Q của Stockfish — tốt hơn học theo $\pi^{(M)}$ — nên chưng cất ở đó là thừa. v6.1 chỉ chưng cất trên **thế cờ chưa có nhãn sâu**, với kiểm chứng siêu rẻ:

1. Actor ghi mọi thế mà deliberation đổi ý: $a_M \ne a_0$.
2. Labeler chấm **chỉ hai nước**: `position ... moves <lịch sử>` + `go depth 12-14 searchmoves a_M a_0`, MultiPV 2 → $p_{\text{SF}}(s, a_M)$, $p_{\text{SF}}(s, a_0)$. Rẻ hơn MultiPV 4 trên toàn bộ nước (mức nhanh cần đo).
3. Chưng cất **theo cặp**, chỉ khi Oracle xác nhận $a_M$ tốt hơn $a_0$ **và** $a_M$ không phải nước sập trận:
$$\mathcal{L}_{\text{distill}} = \mathbb{1}\Big[p_{\text{SF}}(s, a_M) \ge p_{\text{SF}}(s, a_0) + \delta \ \wedge\ p_{\text{SF}}(s, a_M) \ge V^{(M)}(s) - 0.05\Big] \cdot \Big(-\log \sigma\big(\ell_{a_M} - \ell_{a_0}\big)\Big)$$
   với $\ell$ là logit của $\pi^{(0)}$; $V^{(M)}(s)$ là giá trị gốc **sau deliberation** (chính là đánh giá của search cho $a_M$). Ý nghĩa của ngưỡng: Stockfish phải **xác nhận lời khẳng định của search** về $a_M$ (search không đánh giá vống). **Không dùng $V^{(0)}$:** khi trực giác tưởng thắng 0.80 nhưng search thấy đòn phản công và tìm ra nước cứu hòa duy nhất $a_M$ (0.50, so với $a_0$ = 0.10), điều kiện $0.50 \ge 0.80 - 0.05$ sẽ loại oan đúng nước cứu ván đáng học nhất. Chỉ dời xác suất từ $a_0$ sang $a_M$, không kéo cả phân phối về $\pi^{(M)}$ — tránh trường hợp "blunder nhỏ thắng blunder lớn" ($a_0$ mất Hậu, $a_M$ mất Xe) đè tụt xác suất của nước tốt thật mà cả hai không phải.
4. Nếu Oracle bác bỏ ($a_0$ tốt hơn hoặc bằng): không chưng cất; thế đó được đẩy lên ưu tiên Leaf-DAgger và O2 (search đang sai ở đây).

Kết quả: lượng thế được chưng cất lớn hơn nhiều so với số thế có nhãn O2, trực giác mạnh dần, vòng tự tăng cường **có neo sự thật**.

---

## 10. Hàm Loss Tổng

$$
\begin{aligned}
\mathcal{L}_{\text{v6}} =\ & \textstyle\sum_{r=0}^{N_r - 1} w_r \big[\mathcal{L}_\pi^{\text{O}}(\pi^{(r)}) + \lambda_V \mathcal{L}_V^{\text{O}}(V^{(r)})\big] + \mathcal{L}_\pi^{\text{O}}(\pi^{(M)}) && \text{(giám sát sâu theo Oracle)}\\
&+ \lambda_{\text{leaf}} \mathcal{L}_V^{\text{leaf}} && \text{(Leaf-DAgger)}\\
&+ \lambda_u \mathcal{L}_{u^*} + \lambda_{\text{prune}} \mathcal{L}_{\text{gate}} + \lambda_{\text{ref}} \mathcal{L}_{\text{refute}} && \text{(VoC, cắt tỉa, phản đòn)}\\
&+ \lambda_{\text{distill}} \mathcal{L}_{\text{distill}} && \text{(Verified Expert Iteration)}\\
&+ \lambda_{\text{phys}} \mathcal{L}_{\text{O0}} + \lambda_{\text{cyc}} \mathcal{L}_{\text{cycle}} && \text{(vật lý miễn phí, nhất quán hoán vị)}\\
&+ \lambda_{\text{wdl}} \mathcal{L}_{\text{WDL}} + \lambda_{\text{mlh}} \mathcal{L}_{\text{MLH}} + \lambda_{\text{mono}} \mathcal{L}_{\text{mono}} && \text{(W/D/L, moves-left, vòng Brain phải tiến bộ)}\\
&+ \beta(s)\, \text{KL}(\pi_\theta \,\|\, \pi_{\text{P1}}) + \lambda_{\text{P1}} \mathcal{L}_{\text{Phase1}}^{\text{replay}} && \text{(chống quên)}
\end{aligned}
$$

* $\mathcal{L}^{\text{O}}$: nhãn từ tầng Oracle chính xác nhất có cho mẫu đó (O1 > O2 > O4).
* $\mathcal{L}_{\text{cycle}}$ áp lên **đầu ra** (value, head ô cờ) của hai thứ tự nước hoán vị, không áp lên latent thô (tránh co latent về 0).
* $\beta(s) = \beta_{\max}(1 - \hat{u}_{\text{cal}}) + \beta_{\min}\hat{u}_{\text{cal}}$; vì đã có Oracle, $\beta$ nhỏ, chỉ chống trôi.

---

## 11. Phân vùng Tham số

| Thành phần | G2 (dữ liệu nóng) | G3 (Brain) | G4–G5 (Deliberation) | Tham số mới |
| :--- | :--- | :--- | :--- | :---: |
| Encoder 5L (13.76M) | Mở, lr $1\text{--}3 \times 10^{-5}$ | Mở, lr thấp | Đóng băng | 0 |
| Dynamics 4L (12.59M) + head vật lý | Mở (nhãn O0) | Mở | Đóng băng | 0 |
| Brain 4L (11.24M) | Mở | +2–4 lớp zero-init, lặp $N_r$ | Mở | ~5.6–11.2M |
| Episodic Bypass | — | Mở mới, zero-init | Mở | ~0.15M |
| Head W/D/L + Moves-Left | — | Mở mới | Mở | ~0.1M |
| Token chất lượng Oracle | — | Mở mới | Mở | ~0.002M |
| Wave Attention + cổng cắt tỉa | — | — | Mở mới, zero-init | ~1.5M |
| Backward Trajectory Encoder (A hoặc B) | — | — | Mở mới, zero-init | ~2.5M |
| Head policy/value/VoC (0.84M) | Mở | Mở | Mở | 0 |

Tổng sau G5: khoảng 48–54M tham số.

---

## 12. Lộ trình và Ngân sách Elo

Các con số Elo dưới đây là **giả thuyết** để lập kế hoạch, không phải cam kết; mỗi giai đoạn chỉ được giữ nếu vượt sai số trên thước mục 13.

| GĐ | Nội dung | Cần train? | Giả thuyết Elo | Tiêu chí qua / dừng |
| :--- | :--- | :---: | :---: | :--- |
| **G0** | Phase 1 epoch 2 (đang chạy) | Có | +30–80 | ≥ mốc ep1 |
| **G1** | Thước đo thời gian công bằng + Grounded search (tái neo, O0, O1 tablebase) | **Không** | +50–200 | Grounded search > latent MCTS ở cùng thời gian |
| **G2** | Vòng dữ liệu nóng + Leaf-DAgger + O4 | Có | +100–200 | MAE value ở lá giảm; Elo tăng qua mỗi vòng |
| **G3** | Recurrent Brain 4L (rồi mới thêm lớp) + phân tầng tính toán + Episodic Bypass + VoC $u^*$ + head W/D/L, Moves-Left + token chất lượng Oracle | Có | +50–120 | Elo **ở 1 s/nước** tăng (không chỉ 0-search); vòng $r+1$ tốt hơn vòng $r$; ít ván lặp khi đang hơn |
| **G4** | Deliberation: Wave + cắt tỉa giám sát + Backward A/B | Có | +50–150 | Deliberation > grounded search thường ở cùng thời gian |
| **G5** | Verified Expert Iteration, lặp G2–G4 | Có | +50–100 / vòng | Elo trực giác (0 search) tăng |
| **G6** | Qwen Coach | — | — | Tỉ lệ khẳng định sai trên tập kiểm thử |

Tổng giả thuyết G0–G5: $\approx +330$ đến $+850$ → vùng 2930–3450. Mức 3000 nằm trong khoảng đạt được **nếu G1 và G2 xác nhận được Chẩn đoán 1** — đó là hai giai đoạn phải làm và đo trước.

---

## 13. Thước đo

* **Thang chính (a) — cố định 1 s/nước:** `eval_arena.py --stockfish-elo 2600,2900,3100 --games 50 --sf-movetime 1`, model cũng 1 s/nước. Đo thuần sức mạnh search/Brain.
* **Thang chính (b) — đồng hồ cả ván:** cả hai bên cùng ví dụ 40 s + 0.5 s/nước. Đo riêng phần Elo do VoC phân bổ thời gian (mục 7) mang lại; ở thang (a) bộ phân bổ không có chỗ tiết kiệm.
* Cả hai chế độ cần bổ sung vào arena.
* **Thang trực giác:** model 0-search với Stockfish 2600/2900, để đo riêng phần chưng cất.
* **Ablation bắt buộc** cho mỗi module mới: bật/tắt ở cùng thời gian.
* **Đối chứng kiến trúc:** transformer chỉ policy/value, cùng tham số, cùng dữ liệu — để chứng minh giá trị của world model.
* **Backup:** MCTS-PUCT vs soft backup KL + LCB (lưới $c, \tau$) ở cùng thời gian; MAE value ở lá yên tĩnh vs không yên tĩnh (quyết định mục 3.4b).
* **Hiệu năng search:** nodes/giây và độ sâu trung bình ở 1 s/nước cho mỗi cấu hình (tái neo vs Dynamics; Brain $N_r$; số lớp Brain; batch virtual loss; tỉ lệ trúng eval cache).
* **Chẩn đoán phụ:** MAE value trên lá vs trên thế trong ván; độ bắt lỗi của điểm ưu tiên; `diag_brain` theo từng giai đoạn; `analyze_arena` phân loại lỗi.

---

## 14. Chess Coach + Qwen: Verified Causal Packet

Chống bịa không thể dựa vào vector; phải dựa vào **sự thật kiểm chứng được**.

1. **Dữ kiện từ Oracle** (đúng tuyệt đối): nước của học viên, nước tốt nhất, chuỗi phản đòn thật (O2), biên sụt $\Delta V$, kết quả tablebase, quân bị tấn công/không được bảo vệ, ô chiếu (O0).
2. **Gợi ý từ model:** bản đồ chú ý 64 ô (từ Backward Trajectory Encoder) và bước đứt gãy $t^* = \arg\max_t |V_t - V_{t-1}|$ trên chuỗi phản đòn — gắn nhãn *gợi ý*, không phải *chứng minh*.
3. **Bộ lọc sư phạm:** 3–5 bước ngoặt có $u^*$ cao nhất trong ván.
4. **Bộ kiểm chứng ký hiệu sau sinh:** tách mọi nước đi, ô, quân, đánh giá trong câu trả lời của Qwen → kiểm bằng O0/O2; sai thì sinh lại hoặc bỏ câu đó. Đo tỉ lệ khẳng định sai trên tập kiểm thử có đáp án.

---

## 15. Định vị so với Nghiên cứu

Nền móng: MuZero (dynamics trong latent), I2A (mã hóa quỹ đạo tưởng tượng theo chiều ngược), TreeQN (backup cây khả vi), DAgger / Expert Iteration, nghiên cứu cờ vua học từ nhãn Stockfish quy mô lớn (DeepMind), PonderNet / recurrent-depth (tính toán thích nghi).

**Đóng góp của OG-DWM v6:**
1. **Leaf-DAgger:** Oracle chấm đúng các lá mà search của chính model truy vấn — đóng khoảng trống phân phối giữa dữ liệu huấn luyện và nơi search dùng value.
2. **Grounded Deliberation:** tranh biện trong latent nhưng tái neo trên bàn cờ thật và tablebase ở mỗi nút — giữ lợi thế tưởng tượng của world model mà không chịu sai số tích lũy.
3. **Verified Expert Iteration:** chỉ chưng cất search vào trực giác khi Oracle xác nhận — vòng tự tăng cường có neo sự thật.
4. **VoC theo lợi ích thật** điều khiển cả thời gian, số vòng Brain lặp và độ sâu Wave Search trong một bộ điều khiển duy nhất.
5. **Gói nhân quả kiểm chứng ký hiệu** cho LLM.

Giá trị của các đóng góp này được khẳng định bằng Elo trên thước mục 13 và ablation, không bằng tuyên bố.

---

## 16. Rủi ro và Tiêu chí Dừng

| Rủi ro | Dấu hiệu | Xử lý |
| :--- | :--- | :--- |
| Chẩn đoán 1 sai (value ở lá không kém hơn) | MAE lá ≈ MAE trong ván | Dồn lực sang G3 (Brain) và dữ liệu O4 |
| Quên kiến thức Phase 1 | Elo trực giác giảm, VAL golden-3 xấu đi | Tăng tỉ lệ dữ liệu cũ, tăng $\beta$ |
| Labeler quá chậm | Dữ liệu nóng < 5% batch | Hạ depth, tăng lọc ưu tiên, thêm máy CPU, dùng O4 |
| Dữ liệu nóng lệch (ván lặp lại) | Trùng Zobrist cao | Tăng ngẫu nhiên khai cuộc, tăng tỉ lệ đấu Stockfish |
| Module mới không cộng Elo | Ablation trong sai số | **Bỏ module** (khởi tạo zero nên gỡ không ảnh hưởng) |
| Train deliberation quá chậm | < 30 mẫu/s | Giảm $N$, $K$; train trên tập con ưu tiên |
| Điểm ưu tiên bỏ sót lỗi | Độ bắt lỗi thấp | Tăng phần chọn ngẫu nhiên |
