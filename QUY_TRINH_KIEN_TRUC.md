# QUY TRÌNH KIẾN TRÚC — từ 40 ý đến kiến trúc final (chốt 15/12/2026)

Danh sách ý và bằng chứng: `KE_HOACH_KIEN_TRUC.md`. File này chỉ nói LÀM GÌ, THEO THỨ TỰ NÀO, QUYẾT ĐỊNH BẰNG GÌ.

**Đầu ra cuối cùng:** `KIEN_TRUC_FINAL.md` (danh sách ý giữ, cấu hình, số đo chứng minh) + preset `final` trong code + một checkpoint pro-v2 50M thế đã vượt bản gốc.
Train 400M và các ý "sau khi có model" nằm NGOÀI quy trình này (làm sau).

Mọi con số thời gian dưới đây là ƯỚC LƯỢNG, chưa đo. Bước 0 đo thật rồi sửa lại bảng thời gian.

---

## Quyết định về định dạng data — ĐÃ CHỌN CÁCH 2 (15/12/2026)
Đã làm: `t80.REC_CTX` (474 byte), `t80_build.py --ctx`, cell `colab_t80_data.py` mặc định `CTX = True` -> Drive `t91c/data`, `bt4c/data`. Test `tests/test_t80_ctx.py` đạt trên test91 + BT4 thật.
Data cũ 140 byte (`t91/data`, `bt4/data`) vẫn dùng được cho mọi ý không cần ngữ cảnh ván.

### Bối cảnh lúc chọn
Shard hiện tại (`chess_wm/t80.py`, bản ghi 140 byte) chỉ lưu TỪNG THẾ riêng lẻ: không có nước đi tiếp theo, không có bàn cờ tương lai, không có thế trước.
4 ý cần ngữ cảnh ván: **E** (bàn cờ sau 8/16/32 nửa nước), **Q** (các nước tiếp theo), **S** và **W** (thế trước).
- Cách 1: cào tiếp như cũ. Làm A/B các ý này trên một tập nhỏ riêng (~20M, định dạng mới). Nếu chúng thắng thì phải cào lại 400M theo định dạng mới.
- Cách 2: dừng cào, sửa định dạng (thêm ngữ cảnh ván), cào lại từ đầu. Tốn thêm vài ngày bây giờ, nhưng 400M dùng được cho mọi ý.
- Gợi ý: cách 1 nếu muốn có data dùng ngay; cách 2 nếu chắc chắn sẽ train lại 400M bằng kiến trúc mới (E và Q đang được đặt cược lớn).

---

## Bước 0 — Hạ tầng (làm một lần)

**0a. Model mới có công tắc cho từng ý** (`chess_wm/model_v5.py`, ĐÃ CÓ 16/12/2026: cờ AC, AD, V; mini 5.68M, pro_v2 27.66M; µP CHƯA; test `tests/test_model_v5.py`)
- Khối: RMSNorm, SwiGLU, QK-Norm, [REG], GAB; bỏ Dynamics / VoC / Brain vòng 2.
- Mỗi ý là một cờ cấu hình (`use_gated_attn`, `use_value_residual`, `gab_mode`, `attack_bias`, `aux_future`, ...). Tắt hết = bản gốc.
- µP + depth-µP (ý AG): thông số tốt ở model nhỏ chuyển sang pro-v2.
- Hai cỡ: **mini** (d=256, 8 lớp, 8 head x 32, FFN 512, ~4M tham số, giống cỡ ablation của Chessformer để so được với số của họ) và **pro-v2** (d=512, 10 lớp, 16 head x 32, FFN 1024, ~28M).
- Test: tắt hết cờ thì chạy đúng; mỗi cờ khởi tạo 0 ra đúng kết quả bản gốc ở bước 0 (khi ý cho phép).

**0b. Script train A/B** (`train_ab.py`, ĐÃ CÓ 16/12/2026: chỉ shard Leela, policy + WDL, bf16/fp16 tự chọn, chạy tiếp được; CHƯA đọc parquet golden / data đặc biệt; đường fp16 CHƯA chạy trên GPU; test `tests/test_train_ab.py` trên data giả)
- Train từ đầu (không cần `--init-from`), đọc shard t80 + parquet golden (cho R, AL) + data đặc biệt (G, J, ngữ cảnh ván).
- **fp16 + GradScaler**: `train_t80.py` đòi bf16, mà Kaggle T4 không có bf16. Kaggle T4 là nơi chạy chính (miễn phí).
- Cùng seed, cùng thứ tự data giữa các bản => so theo cặp.
- Ghi `ab/<tên_lượt>/metrics.json` + một dòng vào `ab/KET_QUA.md`.

**0c. Thước đo** (`scripts/ab_eval.py`, ĐÃ CÓ 16/12/2026: regret, đuôi, ngoài top-3, trùng PV1, ms/1024 trên tập nóng; val Leela do `train_ab.py` đo. Sai số value CHƯA vì head value chưa học. Cell chạy: `colab_ab.py`, mặc định = bước 0e)
**Phần cứng (16/12/2026): CHỈ có Colab T4/L4** (không Kaggle, không A100). L4 = bf16, nên dùng. Bước 6 (pro-v2 50M) cũng phải chạy L4: thời gian cần đo lại.
| Thước | Tập | Ý nghĩa |
|---|---|---|
| CE policy, trùng nước | val test91 (50k thế) | Học policy; ít nhiễu nhất, dùng để sàng lọc |
| CE WDL | val test91 | Học value |
| Regret policy | tập nóng (val G2, nhãn SF) | Gần với chơi thật |
| Đuôi lỗi: % thế regret >= 0.05 / >= 0.10 | tập nóng | Ý AJ: Elo mất ở nước tệ nhất |
| % nước tốt nhất nằm ngoài top-3 prior | tập nóng | Ý AK: search có tìm thấy nước đúng không |
| Sai số value (thang SF) | tập nóng | Value |
| Thời gian một lượt suy luận (ms / 1024 thế) | GPU thi đấu | Ý nào làm chậm search phải bù được bằng chất lượng |

**0d. Data cho A/B**
- Tập A/B: 20M thế đầu của test91 (lấy cố định) + val 50k. Bản 5M = 5M thế đầu của chính tập này.
- Tập nóng: parquet val của G2 vòng 1 (Drive `ckpt_v4_1_pro/g2/round1/`).
- Data đặc biệt (chỉ tạo khi tới lượt ý đó): ngữ cảnh ván (E, Q, S, W), tablebase <= 5 quân (G), cặp thế gần giống (J), ván Chess960 (I).

**0e. Mức nhiễu**
- Chạy bản gốc mini 3 lần với 3 seed khác nhau (5M thế). Độ lệch chuẩn giữa 3 lần = σ của từng thước.
- Mọi quyết định "thắng / thua" so với σ này, không so bằng mắt.

**Xong bước 0 khi:** bản gốc mini chạy được trên Kaggle T4, có σ của mọi thước, đo được thời gian một lượt train 5M => sửa bảng thời gian cuối file.

---

## Bước 1 — Đo trước trên mix2 (không train)
- AK: % nước tốt nhất của SF nằm ngoài top-1 / top-3 / top-5 prior; trong số đó, search 400 / 1400 nodes cứu được bao nhiêu.
- AJ: phân phối regret của prior và của search trên tập nóng: trung bình so với đuôi (>= 5%, >= 10%).
- **Dùng kết quả để xếp lại thứ tự bước 2:** AK lớn => đưa AK, AL, R, AM lên đầu (sửa mục tiêu train). Đuôi lớn => dồn sức vào A, D, Z, F (chiến thuật).

---

## Bước 2 — Sàng lọc: 23 ý, mini, 5M thế, 1 seed
Thứ tự (rẻ và chắc trước; bước 1 có thể đổi):
1. Tối ưu & khối: Y (Muon), AC (gated attention), AD (value residual), V (GAB kiểu Chessformer).
2. Nhãn & loss trên data có sẵn: AM (khử nhiễu nhãn), X (dồn vào thế khó), R (giá trị từng nước), AL (xếp hạng anh em), C (Bellman), P (độ bất định).
3. Cờ vua, data có sẵn: B (gương), A (đồ thị tấn công), D (token nước + SEE), Z (khái niệm), F (đe dọa).
4. Cần data mới: E (tương lai), Q (nhiều nước), S ([REG] thế trước), G (tablebase), J (cặp gần giống), I (Chess960).
5. Tốn compute nên để cuối: T (MoE), O (độ sâu thích nghi).

**Luật qua vòng:** cải thiện > 2σ ở ÍT NHẤT một thước chính (CE policy, CE WDL, regret, đuôi) và KHÔNG thước nào kém đi > 2σ.
Ý làm chậm suy luận > 10% phải cải thiện > 3σ. Ý "hòa" (trong 2σ) ghi lại nhưng không đi tiếp.

**Ghi kết quả:** mỗi lượt một dòng trong `ab/KET_QUA.md`: ý, thay đổi của từng thước (tính bằng σ), thời gian, qua / loại, ghi chú.

---

## Bước 3 — Xác nhận: các ý qua vòng, mini, 20M thế, 2 seed
- Loại ý thắng nhờ may hoặc chỉ thắng khi data ít. Tính thêm ĐƯỜNG HỌC (so ở 5M, 10M, 20M): ý giúp "bù data" phải giữ lợi thế hoặc tăng khi data nhiều; ý chỉ lợi ở 5M rồi mất thì loại.
- Luật: cả 2 seed đều thắng > 2σ ở 20M.

---

## Bước 4 — Gộp dần (mini, 20M thế)
- Xếp các ý đã xác nhận theo mức lợi giảm dần. Bắt đầu từ bản gốc, thêm từng ý một; mỗi lần thêm chạy 1 lượt.
- Giữ ý nếu bản gộp tốt hơn bản gộp trước > 1σ; không thì bỏ (ý tốt riêng lẻ có thể trùng lợi ích với ý đã có, ví dụ V với A, R với AL).
- Kết quả: **bản gộp mini**.

---

## Bước 5 — Hình dạng (AE, W, AF, M, AH)
- AE (head 32) đã nằm sẵn trong mini/pro-v2; chạy 1 lượt bản head 60 để xác nhận lựa chọn.
- W (lịch sử 7 thế) so với S ([REG] thế trước) nếu S đã qua bước 4.
- AF (nGPT): bản gộp viết lại theo nGPT, 20M thế. Rủi ro cao: chỉ giữ nếu thắng rõ > 3σ.
- M (token theo quân): 1 lượt; mặc định không giữ (Chessformer phản đối).
- AH (cỡ): làm ở bước 6.

---

## Bước 6 — Kiểm ở cỡ thật (pro-v2, 50M thế)
- Hai bản pro-v2: bản gốc và bản gộp (với µP: dùng nguyên thông số tìm ở mini). Cùng 50M thế, cùng số bước. Chạy trên Colab A100 (~1.7 giờ/bản, ~35 đơn vị cho cả hai) hoặc Modal.
- Đạt khi: bản gộp vẫn thắng ở các thước chính, không chỉ ở mini.
- Tốc độ: đo nodes/s của cả hai trong search thật (`scripts/bench_search.py`). Bản gộp chậm hơn thì phải thắng đủ để bù (bước 7).
- AH: thêm bản gộp d=640, so ở cùng thời gian search.
- Đấu nhanh (Kaggle, `kaggle_solo.py` chế độ `NODES`): bản gộp với bản gốc pro-v2, 200 ván, cùng thời gian/nước. Đây là con số Elo đầu tiên.

---

## Bước 7 — Chốt kiến trúc final
- Điều kiện: bản gộp pro-v2 thắng bản gốc pro-v2 ở thước chính VÀ ở trận đấu cùng thời gian (Elo trừ sai số > 0).
- Viết `KIEN_TRUC_FINAL.md`: ý giữ (kèm số đo bước 3-6), ý loại (kèm lý do), cấu hình đầy đủ, thông số µP, tốc độ train và suy luận đo được, định dạng data cần cho 400M.
- Thêm preset `final` vào code, test, commit.
- Nếu bản gộp không thắng ở bước 6: quay lại bước 4 với ngưỡng gộp chặt hơn, hoặc giữ pro-v2 gốc + các ý đã thắng ở trận đấu.

---

## Sau quy trình (ghi để nối tiếp)
1. Train 400M bằng kiến trúc final (Modal H100 hoặc Colab A100; nếu E/Q/S/W được giữ mà data chưa có ngữ cảnh ván thì phải cào lại).
2. Nhóm "sau khi có model": AN (chia giờ bằng VoC), U (nghĩ ở gốc), K (săn lỗ hổng), H/N (tăng tốc), AI/AB (chưng cất), L, AA, model soup.
3. Dò thông số search (c_puct, WDL mix) cho model mới, đấu Leela T1 cùng nodes, rồi mốc 3300-3500.

---

## Thời gian ước lượng (sửa lại sau bước 0)
| Bước | Số lượt | Ước mỗi lượt | Tổng | Ở đâu |
|---|---|---|---|---|
| 0 Hạ tầng | code + 3 lượt gốc | 15-30 phút (mini 5M, T4) | 3-5 ngày code | Laptop + Kaggle |
| 1 Đo trước | 1 | 1-2 giờ | 1-2 giờ | Kaggle |
| 2 Sàng lọc | 23 | 15-30 phút | 6-12 giờ GPU | Kaggle |
| 3 Xác nhận | ~8 ý x 2 seed | 1-2 giờ (20M) | 16-32 giờ GPU | Kaggle |
| 4 Gộp | ~8 | 1-2 giờ | 8-16 giờ GPU | Kaggle |
| 5 Hình dạng | ~5 | 1-2 giờ | 5-10 giờ GPU | Kaggle |
| 6 Cỡ thật | 3 + đấu | ~1.7 giờ A100 | ~6 giờ A100 + đấu | Colab / Modal + Kaggle |
Kaggle miễn phí ~30 giờ GPU/tuần => bước 2-5 ~2 tuần. Code các ý (bước 2-5) làm song song với các lượt chạy. Tổng ~3-4 tuần lịch.

## Rủi ro đã biết
- Kết quả ở mini không chuyển sang pro-v2 => giảm bằng µP và kiểm ở bước 6.
- Một seed gây ảo tưởng => σ từ bước 0e, xác nhận 2 seed ở bước 3.
- Data không có ngữ cảnh ván => xem "Quyết định cần chủ repo trả lời TRƯỚC".
- Ý cần data mới (E, Q, S, G, J, I) tốn thời gian chuẩn bị nhất => code bộ dựng data song song với bước 2 nhóm 1-3.
- Thước offline không phải Elo => bước 6 bắt buộc có đấu ván.
