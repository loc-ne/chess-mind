# Kiến trúc Dataset Master — Chess World Model v4 (Golden Dataset, 20M Mẫu)

> **Trạng thái:** Bản chốt `v4-golden-1` (2026-12-10). Code: `chess_wm_builder/src/main.rs` (builder) + `chess_wm_builder/check_quality_v4.py` (QA gate).
> Mọi con số trong tài liệu được **đo trên dữ liệu thật**: 1.73M thế cờ lấy ở đầu, giữa và cuối nguồn `lichess_db_eval` (qua bản mirror `Lichess/chess-position-evaluations`, cùng nội dung, xem §8).

Hệ thống trích xuất **20,000,000 quỹ đạo vàng** từ `lichess_db_eval.jsonl.zst`, phục vụ kiến trúc 3 tầng v4 (`Perception — Dynamics — Reasoning Brain`). Mỗi mẫu cung cấp đồng thời **biến chính `PV1`** và **biến phụ Multi-PV thật `Off-PV`** kèm chuỗi trừng phạt, không tốn thêm chi phí chạy Stockfish.

---

## 1. Quy mô & Cấu trúc

Mỗi mẫu: $1$ trạng thái gốc $s_0$ + tối đa $6$ nửa nước `PV1` + tối đa $6$ nửa nước `Off-PV`. Trung bình đo được: `pv_len` = 5.92, `offpv_len` = 5.94 ⇒ **~258M trạng thái giám sát**.

| Hạng mục | Thông số | Ghi chú |
| :--- | :--- | :--- |
| **Nguồn** | `lichess_db_eval.jsonl.zst` | ~274M thế cờ. **Stream trực tiếp** (không cần đoán trước số GiB) |
| **Tổng số mẫu** | **20,000,000** | Builder tự dừng khi đủ |
| **Lượng nguồn cần quét** | ~135M – 185M dòng (~50–65% nguồn) | Tỷ lệ giữ lại 11–21% tùy đoạn file (§8) |
| **Tách Train/Val** | Băm Zobrist, **5%** Val (`val_permille=50`) | Train ~19M, Val ~1M; **không trùng thế cờ** giữa hai tập |
| **Shard** | `train_000.parquet … train_018.parquet` (+1 shard lẻ), `val_000.parquet` (+lẻ) | 1,000,000 dòng/shard, row group 50,000 dòng |
| **Nén** | Parquet `ZSTD` level 3 | ~5–7 GB tổng |
| **Kèm theo** | `manifest.json` | Cấu hình, phân phối, chỉ số QA, thống kê lý do loại, `complete` |

---

## 2. Bộ lọc Chất lượng "Golden" (Rust `chess_wm_builder`)

### 2.0. Định dạng nguồn (đã kiểm chứng)
```json
{"fen": "2bq1rk1/pr3ppn/1p2p3/7P/2pP1B1P/2P5/PPQ2PB1/R3R1K1 w - -",
 "evals": [{"pvs": [{"cp": 311, "line": "g2e4 f7f5 ..."}], "knodes": 206765, "depth": 36},
           {"pvs": [{"cp": 292, "line": "g2e4 ..."}, {"cp": 277, "line": "f4g3 ..."}], "knodes": 92958, "depth": 34}, ...]}
```
* **FEN chỉ có 4 trường** (quân, lượt, nhập thành, EP): **không có** `halfmove_clock`/`fullmove`. Cột `fen` lưu đúng dạng 4 trường (EPD), không bịa đồng hồ.
* `cp`/`mate` theo góc nhìn **Trắng**; `line` ở định dạng UCI_Chess960 (nhập thành dạng `e1h1`, builder tự quy về `e1g1`).
* Mỗi thế cờ có nhiều bản eval với số PV khác nhau. **Bản sâu nhất thường chỉ có 1 PV** (chỉ 30.8% bản sâu nhất có Multi-PV).

### 2.1. Chọn bản eval (2 nguồn trong cùng thế cờ)
* **`deep`** = bản có `depth` lớn nhất (rồi tới nhiều PV hơn, nhiều `knodes` hơn) trong các bản đạt `depth ≥ 20` và `knodes ≥ 500`. **PV1 và điểm PV1 lấy từ đây.**
* **`multi`** = bản **Multi-PV** (`len(pvs) ≥ 2`) sâu nhất đạt cùng ngưỡng. **Off-PV và ΔV lấy từ đây** (cùng một cây tìm kiếm ⇒ ΔV nhất quán).
* **Đồng thuận:** nước đầu của `multi.pvs[0]` phải trùng nước đầu của `deep.pvs[0]`, nếu không thì loại (3.7% thế cờ: các bản eval nông hơn đổi ý ⇒ nhãn không ổn định).
* **Bắt buộc có Multi-PV:** 100% mẫu có `Off-PV` thật (không còn nhánh Single-PV). Chỉ ~50% thế cờ nguồn có bản Multi-PV đạt ngưỡng; nguồn đủ lớn nên bỏ phần còn lại.

### 2.2. Xác thực luật & nhất quán (shakmaty)
1. **Thế cờ hợp lệ:** quyền nhập thành sai (0.7% nguồn, ví dụ ghi `Q` khi vua đã rời e1) được **bỏ quyền sai rồi giữ thế cờ**; thế cờ bất hợp lệ khác bị loại. Loại thế đã kết thúc, < 4 quân, hoặc chỉ có 1 nước hợp lệ.
2. **PV1:** đi đủ $6$ nửa nước hợp lệ, hoặc dừng sớm đúng tại chiếu hết/hết nước/không đủ quân (`pv_terminal` = 1/2). Line ngắn mà chưa kết thúc ⇒ loại.
3. **Mate khớp luật:** điểm `mate N` cho bên đi ⇒ chiếu hết đúng ở nửa nước $2N-1$; bị chiếu hết trong $N$ ⇒ đúng ở nửa nước $2N$ (khi ≤ 6). Line chiếu hết nhưng điểm là `cp` ⇒ loại.
4. **Miền điểm PV1:** `|cp| ≤ 900` (nới lên 1500 nếu PV1 có phong cấp); mate giữ lại.
5. **Multi-PV nhất quán:** các nước đầu đôi một khác nhau; không biến phụ nào tốt hơn `pvs[0]` quá $0.02$ xác suất thắng.
6. **Off-PV:** đi tối đa $6$ nửa nước hợp lệ (cắt tại nước lỗi hoặc thế kết thúc), tối thiểu 1 nước, nước đầu khác nước đầu PV1.

### 2.3. Chống khai cuộc thuộc lòng
FEN không có `fullmove_number` nên thay bằng tiêu chí vị trí: **đủ 32 quân và ≥ 28 quân còn nguyên ô xuất phát** ⇒ loại (≈ 4 nước đầu ván).

### 2.4. Khử trùng
`Zobrist64` (quân + lượt + nhập thành + EP hợp lệ) qua `HashSet<u64>` chỉ chứa mẫu **đã nhận** (~370 MB RAM cho 20M). Tỷ lệ trùng đầu ra = **0%**.

---

## 3. Trích xuất Nhánh Phản thực Multi-PV

### 3.1. Quy đổi điểm ($p \in [0, 1]$, góc nhìn bên đi ở $s_0$)
Lượt Đen: `cp = -cp`, `mate = -mate`. Sau đó:
$$p = \begin{cases} 1.0 & \texttt{mate} > 0 \\ 0.0 & \texttt{mate} < 0 \\ \dfrac{1}{1 + \exp(-0.00368208 \cdot \texttt{cp})} & \text{ngược lại} \end{cases}$$

### 3.2. Smart Off-PV
Trong bản `multi`: với mỗi biến phụ $i \ge 1$, $\Delta V_i = p(\texttt{multi.pvs}[0]) - p(\texttt{multi.pvs}[i])$; chọn $i^* = \arg\max_i \Delta V_i$ (biến **đau nhất** mà Stockfish thấy). Lưu `offpv_rank` $= i^*$, `offpv_moves` (≤ 6 nước: `[0]` là nước lệch tuyến, `[1..]` là chuỗi đáp trả tối ưu), `offpv_eval_cp`, `offpv_is_mate`, `offpv_depth`, và `delta_v` $= \max(0, \Delta V_{i^*})$.

### 3.3. Phân phối ΔV thật (vì sao cần làm giàu)
Trên ứng viên tự nhiên: trung vị ΔV = **0.021**, chỉ **15.7–24.7%** có ΔV ≥ 0.10 (`pvs` của Lichess là top-k nước *tốt nhất*, không phải nước sai ngẫu nhiên). Mục tiêu "35–45% bẫy" của bản nháp cũ là không có thật trong nguồn ⇒ dùng hạn mức (§3.4) để nâng lên **~31–32%**.

### 3.4. Hạn mức nhịp đều (Lockstep Pacing) trên 3 trục
| Trục | Nhóm (hạn mức) | Tự nhiên (đầu / giữa / cuối nguồn) |
| :--- | :--- | :--- |
| **Phase** (số quân) | Opening 25–32 (**36%**) · Middlegame 15–24 (**37%**) · Endgame 4–14 (**27%**) | O 54/36/30% · M 27/42/39% · E 19/22/30% |
| **Eval** (PV1, STM) | Balanced ≤100 (**46%**) · Advantage 101–350 (**25%**) · Decisive >350 (**17%**) · Mate (**12%**) | Bal 61/51/65% · Adv 16/22/13% · Dec 11/19/8% · Mate 13/8/14% |
| **Regret** (ΔV) | Flat <0.03 (**42%**) · Subtle 0.03–0.10 (**26%**) · Trap ≥0.10 (**32%**) | Flat 54/50/67% · Subtle 24/25/17% · Trap 22/25/16% |

**Luật nhận mẫu:** mẫu thuộc nhóm $b$ chỉ được nhận khi $\text{count}_b < q_b \cdot (\text{total} + \text{slack})$ trên **cả 3 trục** (`slack = 20,000`). Nhờ vậy mọi nhóm đầy **cùng nhịp**: shard đầu và shard cuối có cùng phân phối. Đây là điều kiện bắt buộc, vì loader v3.1 chỉ xáo trộn row group trong một file. (Hạn mức cứng kiểu v3 dồn toàn bộ nhóm hiếm vào các shard cuối.)
**Ngoại lệ:** thế cờ có phong cấp/EP trong PV1 hoặc EP tại gốc được vượt hạn mức (đầu ra ~7.5%, gấp ~3× tự nhiên) để nuôi các luật hiếm.

---

## 4. Master Schema (`train_XXX.parquet` / `val_XXX.parquet`)

| Cột | Kiểu | Ý nghĩa |
| :--- | :--- | :--- |
| `fen` | `utf8` | FEN 4 trường (EPD), không có đồng hồ |
| `zobrist` | `uint64` | Zobrist64 của $s_0$ (khử trùng, chống rò rỉ, khóa join) |
| `depth` / `knodes` | `uint8` / `uint32` | Độ sâu / kilo-node của bản `deep` |
| `multipv` | `uint8` | Số PV của bản `multi` (2–5, hiếm khi tới 10) |
| `piece_count` / `phase` | `uint8` / `uint8` | Số quân / 0 = Opening, 1 = Middlegame, 2 = Endgame |
| `pv_eval_cp` | `int32` | Điểm PV1 (STM): centipawn, hoặc **số nước mate có dấu** nếu `pv_is_mate` |
| `pv_is_mate` | `bool` | PV1 là chiếu hết cưỡng bức |
| `pv_moves` | `utf8` | ≤ 6 nước **UCI chuẩn** cách nhau bởi dấu cách (nhập thành `e1g1`) |
| `pv_len` | `uint8` | Số nước thật (1–6) |
| `pv_terminal` | `uint8` | 0 = chưa kết thúc, 1 = chiếu hết, 2 = hòa (hết nước/không đủ quân) sau nước cuối |
| `has_offpv_eval` | `bool` | Luôn `true` trong golden (giữ cột để ghép nguồn khác sau này) |
| `offpv_rank` | `uint8` | $i^*$ trong `multi.pvs` |
| `offpv_depth` | `uint8` | Độ sâu bản `multi` (≤ `depth`) |
| `offpv_eval_cp` / `offpv_is_mate` | `int32` / `bool` | Điểm biến phụ (STM), quy ước như PV1 |
| `offpv_moves` / `offpv_len` | `utf8` / `uint8` | ≤ 6 nước UCI / số nước thật (1–6) |
| `delta_v` | `float32` | $\Delta V_{i^*}$ trong cùng cây `multi` (≥ 0) |

**Vì sao lưu UCI thay cho Action ID LC0 (`uint16`):** Action ID phụ thuộc phiên bản `action_space` và góc nhìn từng nửa nước. Lưu UCI giữ dataset độc lập với model, và loader Rust đổi sang ID khi nạp (đúng cách v3.1 đang làm, chi phí không đáng kể).

---

## 5. Luồng Xuất Tensor On-the-Fly (Rust DataLoader v4 — sẽ viết)

> Schema v4 **đổi tên cột** so với v3.1 (`moves_uci`→`pv_moves`, `eval_cp`→`pv_eval_cp`, …) nên `chess_world_model_v3.1/rust_loader` **không đọc được trực tiếp**. Loader v4 cần làm các bước dưới đây.

### 5.1. Đầu vào $22$ kênh (`board_s0: [B, 64, 22]`) + `rule_s0: [B, 16]`
Theo kiến trúc §2.1: kênh 0–18 tính từ `fen`; **kênh 19–21 = 0 tại $s_0$** (nguồn không có lịch sử/đồng hồ) và được cập nhật đúng luật trong các bước unroll (đếm từ gốc).

### 5.2. Tensors giám sát
* **Nhánh `PV1` ($K = 6$):** `actions_pv [B,6]` + `pv_mask [B,6]` (từ `pv_len`); `targets_board_pv [B,6,64]`; `targets_legal_pv [B,7,233]` (bitpacked 1858 bit); `targets_tactical_pv [B,7,64,4]`; `targets_rule_pv [B,6,·]` (termination từ `pv_terminal`); `value_prob_pv [B]` = $p_0$.
* **Nhánh `Off-PV` ($K_{\text{off}} = 4$ hoặc $6$):** `actions_offpv [B,K_off]` + `offpv_step_mask`; `value_prob_offpv [B]` = $p_{\text{off}}$; `delta_v [B]`; `targets_board_offpv`, `targets_legal_offpv`.
* **Quy tắc loss trên Off-PV:**
  * Nước lệch tuyến `offpv_moves[0]` tại $s_0$: **TẮT** Policy Loss.
  * $\hat{Z}'_{t'}$ với $t' \ge 1$: Value Loss với nhãn **$1 - p_{\text{off}}$ khi $t'$ lẻ, $p_{\text{off}}$ khi $t'$ chẵn** (sau `offpv_moves[0]` là lượt đối thủ). Board/Legal/Rule Loss đầy đủ. Policy Loss với nhãn `offpv_moves[t']` khi $t' <$ `offpv_len`.
  * Refutation Loss tại $\hat{Z}'_1$ với nhãn `offpv_moves[1]`, trọng số $\min(1, \texttt{delta\_v}/0.10)$.
* **Tùy chọn chống OOD:** thêm 1 nước hợp lệ ngẫu nhiên $\ne$ `pv_moves[0]` từ $s_0$, chỉ bật loss vật lý.
* **Single-Step Sampled EMA:** `ema_step_idx [B]` $\sim \text{Uniform}\{1..\texttt{pv\_len}\}$.

---

## 6. Data QA Gate (`check_quality_v4.py`)

Chạy ngay sau builder: `python chess_wm_builder/check_quality_v4.py <shard_dir> --replay 20000`. Script trả mã thoát `1` nếu FAIL.

| # | Tiêu chí | Ngưỡng | Đo thử trên mẫu thật |
| :--- | :--- | :--- | :--- |
| 1 | Số lượng & `manifest.complete` | Đủ `target`, `complete = true` | ✔ |
| 2 | Trùng Zobrist (Train ∪ Val) và Train ∩ Val | **0** | 0 / 0 |
| 3 | Độ phủ Multi-PV thật | ≥ 75% (golden: 100%) | 100% |
| 4 | Tỷ lệ bẫy `delta_v ≥ 0.10` | ≥ 28% | 30.8–31.4% |
| 5 | `offpv_len` trung bình | ≥ 4.5 | 5.94 |
| 6 | Cân bằng Phase | Không nhóm nào > 65% hay < 10% | 36.6 / 37.6 / 25.8% |
| 7 | Phát lại bằng **python-chess** (bộ luật độc lập với shakmaty) | 0 lỗi: nước hợp lệ, `*_len` khớp, `pv_terminal` khớp, mate khớp, Off-PV ≠ PV1 | 0 lỗi / 5,000 mẫu |
| 8 | Độ ổn định theo thời gian (trap shard đầu vs cuối) | Lệch ≤ 3 điểm % (cảnh báo) | ✔ |

---

## 7. Vận hành (Colab/Kaggle)

```bash
# Tự dừng khi đủ 20M; zstd/curl tự ngắt khi builder đóng ống.
curl -sL https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc | \
  chess_wm_builder -raw /content/shards_gold_v4 target=20000000
```
Cell Colab chính thức dùng trình tải **theo khúc Range có thử lại** (rớt mạng không phải làm lại từ đầu), lưu kèm file `.zst` để chạy lại mà không cần tải lại.

**Tham số builder:** `target=20000000 sample=100 min_depth=20 min_knodes=500 val_permille=50 shard_size=1000000 row_group=50000 slack=20000 pacing=1`. (`pacing=0` để đo phân phối tự nhiên.) Exit code: `0` = đủ mục tiêu, `2` = hết đầu vào khi chưa đủ.

---

## 8. Phụ lục: Số liệu đo trên dữ liệu thật

Mẫu: 3 đoạn của nguồn (mirror HF `data_0000` row group 0/20/40, `data_0010` rg 10, `data_0019` rg 30) = **1,731,911 thế cờ**.

| Chỉ số | Đầu | Giữa | Cuối |
| :--- | :--- | :--- | :--- |
| Ứng viên hợp lệ / dòng (trước hạn mức) | 43.3% | 43.7% | 35.8% |
| **Tỷ lệ giữ lại sau Lockstep Pacing** | **14.5%** | **20.7%** | **10.9%** |
| Bẫy ΔV ≥ 0.10 (tự nhiên → đầu ra) | 22.0% → 31.4% | 24.7% → 31.3% | 15.7% → 30.8% |
| `offpv_len` trung bình | 5.94 | 5.96 | 5.94 |

Lý do loại trên đoạn đầu (750,956 dòng): không có bản Multi-PV đạt ngưỡng 33.8% · không đạt depth/knodes 16.1% · hạn mức nhịp 28.9% · bản eval bất đồng 3.7% · < 4 quân 1.3% · ngoài miền điểm 0.8% · Multi-PV mâu thuẫn 0.6% · khai cuộc thuộc lòng 0.3% · còn lại < 0.1%.

Hệ quả: toàn nguồn (~274M thế cờ) chứa khoảng **~40M mẫu golden**. Mục tiêu 20M chỉ cần khoảng một nửa nguồn, còn dư gấp ~2 lần.
