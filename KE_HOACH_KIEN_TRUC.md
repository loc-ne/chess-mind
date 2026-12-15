# KẾ HOẠCH KIẾN TRÚC — học nhiều hơn từ mỗi thế cờ (15/12/2026)

Mục tiêu: thắng bằng kiến trúc và cách học, không bằng lượng data. Mốc: thắng Leela T1 cùng nodes -> BT4 nhỏ -> 3300-3500 (chọn thước đo trước).
Hiện tại: G3 ~3080 (thang UCI_Elo SF16); mix2 đấu Leela T1 (Leela x2.1 nodes) 25%, −191 ±57.

## ĐÃ CHỐT (15/12/2026) — quy trình thực hiện: `QUY_TRINH_KIEN_TRUC.md`
- **40 ý** (A-AN, gồm cả V, W). Ngừng nghiên cứu trên giấy; từ đây chỉ đo.
- Thêm: **model soup** (trung bình trọng số các bản train từ cùng điểm xuất phát) = bước miễn phí sau train, không phải ý A/B. Bỏ: học theo giáo trình (bằng chứng yếu, X đã gần).
- **Data:** 100M BT4 (xong) + 300M test91 (đang cào) = 400M thế.
- **Kích thước mạng chơi: pro-v2** — d=512, 16 head x 32 chiều, 10 lớp (Encoder 6 + Brain 4), FFN SwiGLU 1024, bỏ Dynamics / VoC trong search / Brain vòng 2; ~28M tham số
  (ước tính tay). Compute mỗi node ~ model hiện tại => search không chậm đi; 400M thế ~14 giờ A100 / ~7-8 giờ H100 (ước, chưa đo).
  Kiểm một lần với bản rộng hơn (d=640) ở cùng thời gian (ý AH). Model to (100M+) chỉ làm thầy để chưng cất (AI), khi có compute.
  Khác nguyên tắc 3 bên dưới: pro-v2 đổi hình dạng nên train từ đầu (hoặc chưng cất từ mix2), không gắn vào model cũ.
- **Phân loại 40 ý theo cách kiểm:**
  | Loại | Ý | Cách kiểm |
  |---|---|---|
  | Hạ tầng (1) | AG (µP) | Nằm trong khung A/B, không A/B riêng |
  | Đo trước, không train (2) | AK, AJ | Script đo trên mix2 |
  | A/B train nhỏ (23) | Y, AC, AD, V, B, E, Q, Z, A, X, AM, C, R, AL, D, F, G, I, J, P, S, T, O | Model nhỏ, cùng số bước |
  | Đổi hình dạng (5) | AE, W, AF, M, AH | A/B train từ đầu, chung một đợt |
  | Sau khi có model (9) | AN, H, N, U, K, AI, AB, L, AA (+ model soup, ngoài 40 ý) | Search, đấu ván, chưng cất |

## Nguyên tắc
1. **Mỗi thế cờ chứa nhiều thông tin hơn nhãn đang dạy** (1 phân phối nước + 1 kết quả). Khai thác: tương lai của ván, luật cờ, cây search, đối xứng.
2. **Luật cờ biết chắc thì đưa thẳng vào mạng**, đừng bắt mạng tốn data học lại (Leela cố tình không làm, nên cần hàng tỷ thế).
3. **Gắn được vào model hiện tại**: nhánh mới khởi tạo 0 (bước 0 = model cũ), đổi cách lấy data, hoặc thêm loss. Không vứt G3/mix2 trừ khi bắt buộc.
4. **Đo rẻ trước, train lớn sau.** Mỗi ý: model `compact` train từ đầu trên 5M và 20M thế test91, cùng số bước, so với bản gốc theo cặp:
   val CE + trùng nước (val Leela), regret + sai số value (tập nóng). Đường học dịch sang trái = ý đó ăn tiền. Kaggle T4 miễn phí.
   Thắng thì gộp, gộp xong mới đấu ván và train lớn.
5. Các ước lượng Elo / tốc độ dưới đây CHƯA đo.

## Vòng 1 (A-H)

### A. Attention theo đồ thị tấn công thật — đặt cược lớn
- GAB (`chess_wm/layers.py:153`) chỉ biết "cùng đường chéo", không biết đường có bị chặn; phần động lấy TRUNG BÌNH 64 ô nên mất vị trí; dùng chung 5 lớp.
- Mỗi thế, tính bằng luật (bitboard Rust): i tấn công j, i bảo vệ j, x-ray xuyên 1 quân, ghim, ô chiếu Vua. Thành bias attention riêng từng head, từng lớp (trọng số học được, khởi tạo 0), chồng lên GAB.
- Có thể thêm nhánh kiểu smolgen (Leela BT3/BT4) để so: luật chính xác vs tự học.
- Mới: GNN cờ từng dùng đồ thị tấn công; trong attention của engine mạnh thì ít thấy.

### B. Đối xứng gương — rẻ, gần như chắc lợi
- Không bên nào còn quyền nhập thành => lật cột a<->h là thế tương đương (nhãn policy/value lật theo). Phần lớn trung cuộc muộn và tàn cuộc.
- Bước 1: lật ngẫu nhiên khi train. Bước 2: loss nhất quán giữa thế và thế lật (gần equivariant).

### C. Nhất quán Bellman — đổi compute lấy data
- value(s) ≈ max_a −value(s·a) trên mọi nước hợp lệ, không cần nhãn. Loss phạt mô hình tự mâu thuẫn cha/con (mỗi thế ~30 thế con).
- Cẩn thận: thế con có chiếu/bắt quân thì 1 nước chưa đủ (chỉ áp cho thế yên tĩnh, hoặc trọng số nhỏ).

### D. Token nước đi + đổi quân tĩnh (SEE)
- Mỗi nước hợp lệ = 1 token mang sự thật: bắt quân gì, SEE trên ô đến, chiếu, phong cấp. Head policy đọc từ token nước.
- Nhắm vào lỗi "sai lầm chiến thuật sâu" (phân tích arena ep1).

### E. Đoán tương lai bàn cờ — đặt cược lớn
- KataGo: head đoán "ô nào cuối ván thuộc ai" giúp học hiệu quả hơn nhiều với cùng data.
- Cờ vua: từ thế s đoán bàn cờ sau 8/16/32 nửa nước (quân còn sống, chỗ Vua, cấu trúc tốt, tốt phong). Mỗi thế ~64 ô x nhiều mốc nhãn thay vì 1.
- Data Leela có trọn ván => chỉ sửa `t80_build.py` (ghi thêm bàn cờ tương lai), không cào thêm. Đúng tinh thần world model, nhưng đoán tương lai THẬT.

### F. Head nước đe dọa ("đối thủ đang muốn gì")
- Nhãn tự sinh: policy của chính model trên thế đổi lượt (null move). Head mới đoán nước đe dọa, đưa vào policy/value.
- Dùng lại cho Coach ("đối thủ đang dọa gì").

### G. Tablebase: nhãn hoàn hảo, vô hạn
- Sinh thế ≤5 quân (đã có Syzygy 3-4-5; 6 quân nếu tải được) với WDL/DTZ chính xác. Dạy tàn cuộc và value đúng thang.
- Nhắm vào "không chuyển hóa ưu thế" và "thua từ từ" (analyze_arena).

### H. Transformer cập nhật dần trong search — khó nhất
- Mỗi nước đổi 2-4 ô mà mỗi node tính lại cả 72 token. Ý: node con chỉ tính lại token ô đổi, dùng lại KV của node cha; train cho mạng chịu được tính gần đúng.
- Mục tiêu nhanh 2-3x/node (Leela đang được 2.1x nodes). Rủi ro cao: attention lan thay đổi sang mọi token qua các lớp.

## Vòng 2 (I-P)

### I. Dùng lại ván Chess960 đang vứt bỏ
- test91 ~5% ván 960, BT4 ~1/4 file là 960/DFRC: đã tải rồi vứt. Cùng luật trừ nhập thành và thế đầu.
- Data đa dạng hơn, ép mạng hiểu quân cờ thay vì thuộc khai cuộc. Cần mã hóa nhập thành 960 (vị trí Xe), hoặc chỉ lấy thế đã mất quyền nhập thành.

### J. Cặp thế "gần giống nhau" (minimal pairs)
- Hai thế khác nhau đúng 1 quân / 1 ô mà kết quả khác hẳn = bài học đắt nhất (học điều gì THẬT SỰ quyết định thế cờ).
- Sinh bằng nhiễu (dịch 1 quân, bỏ 1 tốt), thầy (search của model ở nhiều nodes, hoặc BT4) chấm; loss so sánh cặp.
- Mượn từ ngôn ngữ học/thị giác (counterfactual pairs); trong cờ hiếm thấy.

### K. Săn thế làm model sai (adversarial)
- KataGo (siêu nhân) từng bị bot "đối kháng" đánh bại bằng chiêu đơn giản (2023): model mạnh vẫn có lỗ hổng mù.
- Tìm lỗ hổng chủ động: tìm thế mà policy/value lệch nhất so với search sâu/thầy (đột biến thế cờ, giữ thế đã lệch nhiều), đưa vào train.
- Khác vòng data nóng (chỉ nhặt từ ván đã đánh): ở đây đi TÌM lỗi.

### L. Bộ nhớ truy hồi (retrieval)
- Model "tra" các thế giống (cùng cấu trúc tốt + quân) trong kho có kết quả đã biết, attention lên chúng (kiểu RETRO trong LLM).
- Kiến thức hiếm (tàn cuộc lạ, khai cuộc ít gặp) nằm trong kho, không cần nhồi vào tham số. Rủi ro: chậm trong search (chỉ dùng ở gốc).

### M. Token theo quân thay vì theo ô
- Tối đa 32 quân (+ token luật) thay vì 64 ô => attention nhanh hơn ~3-4x phần attention; quan hệ giữa quân là tự nhiên.
- Ô trống vẫn quan trọng (ô yếu, cột mở): giữ token ô ở vài lớp đầu, các lớp sau chỉ còn token quân. Kết hợp với A.

### N. Bộ đệm cấu trúc tốt cho mạng
- Engine cổ điển có "pawn hash": cấu trúc tốt đổi rất ít trong search. Tính embedding cấu trúc tốt + Vua một lần, lưu cache, dùng lại cho mọi node cùng cấu trúc.
- Một phần của mạng thành gần như miễn phí trong search. Bước dễ của H.

### O. Độ sâu thích nghi theo token (mixture of depths)
- Ô yên tĩnh đi ít lớp, ô có va chạm chiến thuật đi đủ lớp (router học được, LLM 2024).
- Thế yên tĩnh tính rẻ => nhiều nodes hơn. Lưu ý G3: Brain 2 vòng ở mọi nút thua −92 Elo; ở đây là BỚT tính, không thêm.

### P. Head độ bất định
- Head đoán |value − sự thật| (học từ search sâu / thầy). Search dồn nodes vào nhánh không chắc, chọn nước theo cận dưới (LCB).
- Nhắm vào 23/23 ván thua "từ từ" (tự tin sai ở thế xấu dần).

## Kiểm tra độ mới (tìm web 15/12/2026)
- **GAB đã có người làm:** Chessformer (đội Lc0, arXiv 2605.19091) có "Geometric Attention Bias" động theo thế cờ, đã vào Lc0, báo +100 Elo.
  => Ý tưởng GAB đúng hướng (được chứng minh), nhưng không còn là điểm khác biệt. Cần đọc kỹ bản của họ để so với `layers.py`.
- **Smolgen:** blog Lc0 (2/2024): chơi như model to hơn ~50%, chỉ chậm ~10%. BT4: 15 lớp, d=1024, 32 head.
- **Đồ thị tấn công (A):** không tìm thấy ai đưa đồ thị tấn công chính xác vào attention. Gần nhất là bias hình học (Chessformer) và mã hóa vị trí tương đối (arXiv 2409.12272).
- **Đoán tương lai (E):** không tìm thấy bài cờ vua nào làm head kiểu "ownership" của KataGo. DeepMind (arXiv 2402.04494): học giá trị TỪNG NƯỚC (action-value) hơn học bắt chước policy (83.3% so với 65.7% bài đố).
- **Mạng Leela tự "nhìn trước" bên trong** (arXiv 2406.00877): mạng biểu diễn nước đi tương lai trong attention dù không được dạy => có cơ sở để DẠY THẲNG việc này (ý Q).
- Chưa kiểm: B (gương), C, D, F, I-P. Tìm 3 lượt, chưa đọc toàn văn bài nào.

## Đọc Chessformer (arXiv 2605.19091, 5/2026; đọc phần lớn bài, Appendix C-F chưa trọn)
- **GAB của họ khác GAB mình ở 2 chỗ quan trọng:**
  1. Đầu vào: GHÉP cả 64 ô (64 x 32 số -> MLP), giữ vị trí từng quân. Mình lấy TRUNG BÌNH 64 ô (mất vị trí). Họ: thay ghép bằng trung bình mất ~0.2% độ chính xác.
  2. Cơ sở: một ma trận HỌC ĐƯỢC 4096 x d3 (mọi cặp ô tự do), chung cả model. Mình: 18 mặt phẳng hình học cố định.
  Ablation (model 4M, 1.4M bước, 1 A100): GAB +83 ±18 Elo so với vị trí tuyệt đối, bias tương đối 2D +40. Trong Lc0 (191M): +112 ±7 Elo so với CNN cũ.
- **Lịch sử ván rất đáng giá:** 0 -> 7 thế trước: 54.0% -> 55.4% trùng nước (data người); 31 thế không hơn 7. Model mình KHÔNG có lịch sử.
- **Thầy quan trọng hơn người sinh data:** data self-play của CNN hay của Chessformer cho ra model mạnh như nhau => chất lượng nhãn (search của thầy) mới là chính. Ủng hộ chưng cất BT4.
- **Chọn nước bằng value của từng thế con mạnh hơn policy** (không search: 2466 so với 2374 Elo) => ủng hộ R và C.
- **Họ KHÔNG dùng:** đối xứng (ghi là việc tương lai: "xác định đúng đối xứng của bài toán"), đoán tương lai, đoán nhiều nước, đặc trưng tấn công/đe dọa, head giá trị từng nước, head phụ nào khác ngoài WDL. => B, E, Q, A, F, R còn bỏ ngỏ ở model mạnh nhất hiện nay.
- KataGo (arXiv 1902.10565): head phụ "nước tiếp theo của đối thủ" + ownership + score; hiệu quả hơn Leela Zero >= 10 lần (so cả hệ thống, không tách riêng từng head). => Q đã có trong cờ vây, CHƯA có trong cờ vua.
- Gương trong cờ vua: chỉ thấy NNUE Leorik lật để đánh chỉ số đặc trưng (~+10 Elo), không phải nhân data.

## Kiểm tra độ mới đợt 2 (15/12/2026; mỗi ý 1 lượt tìm, chưa đọc toàn văn)
| Ý | Đã có ai làm? | Bằng chứng | Kết luận |
|---|---|---|---|
| C. Bellman | Cờ vua: chưa thấy (chỉ dùng để ĐO, arXiv 2508.21380). Ngoài cờ: "Self-Consistent Models and Values" (NeurIPS 2021) | Học hiệu quả hơn ở Atari, Sokoban, cờ vây | Mở, có cơ sở |
| D. Token nước + SEE | Đặc trưng viết tay cũ (Giraffe, NeuroChess); token nước + SEE: chưa thấy | Không có số | Mở |
| F. Nước đe dọa | Chưa thấy | | Mở |
| G. Tablebase | Có (dev talkchess, Endgame Net của Lc0) | Chỉ kể lại: "rất mạnh ở tàn cuộc"; nhãn dạng LỚP tốt hơn hồi quy | Đã biết, rẻ, nên làm |
| H. Cập nhật dần | Cờ: chưa thấy. LLM: tái dùng KV trên cây search (arXiv 2502.13575, ArborKV 2605.22106) | 1.4x thông lượng (LLM) | Mở, khó |
| I. Chess960 | Đề xuất trên diễn đàn Lc0 từ 2018, chưa ai đo nghiêm túc; có người phản đối "gây nhiễu"; engine Weiss có lợi | Chỉ giai thoại | Chưa rõ, A/B mới biết |
| J. Cặp gần giống | Embedding tương phản theo điểm (SOLIS, arXiv 2506.04892); cặp chỉ khác 1 quân để TRAIN: chưa thấy | | Mở một phần |
| K. Săn lỗ hổng | Cờ vây: có (FAR AI 2023, KataGo, Leela Zero đều có điểm mù). Cờ vua: chưa thấy | | Mở trong cờ vua |
| L. Truy hồi | Chưa thấy | | Mở, khó |
| M. Token theo quân | Chưa thấy. Chessformer lập luận token theo Ô tốt hơn (mỗi token chuyên một ô) | | Rủi ro, hạ ưu tiên |
| N. Cache cấu trúc tốt | Chưa thấy | | Mở |
| O. Độ sâu thích nghi | Cờ: chưa thấy | | Mở |
| P. Độ bất định | Có: KataGo; nhánh Lc0 của Ergodice "giống KataGo", ~+20 Elo (thử nghiệm, không chính thức) | +20 Elo | Đã biết, lợi nhỏ |
| S. Mang [REG] | Chưa thấy | | Mở |
| T. MoE | M2CTS (arXiv 2401.16852): mạng riêng cho khai/trung/tàn cuộc + MCTS, đến +122 Elo | +122 Elo | Có bằng chứng, NÂNG ưu tiên |
| U. Nghĩ latent ở gốc | Chưa thấy | | Mở |

## Vòng 4 (V-W): rút từ Chessformer

### V. Nâng GAB lên kiểu Chessformer, giữ phần hình học của mình — ưu tiên 1
- Đầu vào ghép 64 ô (thay trung bình); cơ sở = 18 mặt phẳng cố định CỘNG ma trận học được 4096 x d3 khởi tạo 0 (bước 0 = model cũ). Riêng từng lớp nếu đủ rẻ.
- Rồi chồng A (đồ thị tấn công) lên: hình học + vị trí quân + luật cờ chính xác, ba lớp thông tin họ chưa gộp.

### W. Lịch sử: thật (7 thế) so với rẻ ([REG], ý S)
- Bằng chứng mạnh cho lịch sử thật (+1.4 điểm). A/B 3 bản: không lịch sử / 7 thế trước / [REG] của thế trước. Đổi đầu vào => cần train từ đầu hoặc chưng cất từ mix2.

## Vòng 3 (Q-U)

### Q. Head đoán nhiều nước liền (biến chính) — mượn từ LLM
- LLM: dạy đoán nhiều token tiếp theo cùng lúc (multi-token prediction, Meta 2024) giúp học hiệu quả hơn với cùng data.
- Cờ: từ một lượt chạy mạng, đoán nước của mình, nước đáp của đối thủ, nước tiếp theo (3-4 nửa nước). Nhãn: các nước đã đi trong ván Leela (search 800 lượt thăm nên gần với biến chính).
- Leela tự học nhìn trước mà không ai dạy (2406.00877); dạy thẳng thì nhanh hơn. Cũng là "suy nghĩ" sẵn cho Coach.

### R. Head giá trị từng nước (action-value)
- DeepMind 2402.04494: action-value hơn policy bắt chước. Data golden Stockfish có MultiPV (điểm từng nước) => dạy head Q(s, a) cho các nước có điểm.
- Dùng trong search: prior tốt hơn, hoặc khởi tạo q của nút con (thay FPU đoán mò).

### S. Mang ký ức qua các nước: [REG] của thế trước làm đầu vào thế sau
- Model không thấy lịch sử; Leela cho 8 thế trước (đắt: đầu vào x8). Rẻ hơn: 7 token [REG] của thế cha (đã tóm tắt "đang nghĩ gì") đưa vào thế con.
- Trong search: nút con thừa hưởng [REG] của nút cha, khớp với cây. Train: chuỗi thế liên tiếp trong ván Leela. Cổng khởi tạo 0.
- Khác G3 (Brain lặp ở MỌI nút, −92 Elo): ở đây không thêm lượt tính, chỉ thêm 7 token đầu vào.

### T. Mixture of experts ở FFN
- Nhiều "chuyên gia" FFN, mỗi token chỉ đi qua 1-2 => nhiều tham số (kiến thức) mà mỗi node tốn compute gần như cũ, nên search không chậm.
- Rủi ro: cần nhiều data hơn để mỗi chuyên gia học đủ; chỉ thử khi đã có 300M+.

### U. "Nghĩ trong latent" chỉ ở gốc
- LLM nghĩ trong latent (Coconut 2024). G3 thua vì Brain 2 vòng ở mọi lá. Chỉ cho gốc (1 lần/nước) nghĩ thêm N vòng: tốn gần như 0 thời gian.
- Gần với module nghĩ lại G4 (đo offline −25% regret, chưa đo Elo); có thể gộp.

## Bảng tóm tắt
| Ý | Đổi lấy gì | Độ khó | Bằng chứng nơi khác | Ưu tiên |
|---|---|---|---|---|
| V. GAB kiểu Chessformer | Biểu diễn | Dễ-TB | Chessformer +83 Elo | 1 |
| W. Lịch sử 7 thế | Thông tin | TB | Chessformer +1.4 điểm | 1 |
| B. Đối xứng gương | x2 data | Dễ | Cờ vây | 1 |
| E. Đoán tương lai | Khai thác hết ván | Dễ-TB | KataGo (mạnh) | 1 |
| A. Đồ thị tấn công | Luật thay data | TB | GNN cờ | 1 |
| Q. Đoán nhiều nước liền | Nhãn dày hơn | Dễ | Multi-token LLM; Leela tự nhìn trước | 1 |
| R. Giá trị từng nước | Nhãn Stockfish có sẵn | Dễ-TB | DeepMind 2402.04494 | 2 |
| S. Mang [REG] qua các nước | Lịch sử giá rẻ | TB | | 2 |
| G. Tablebase | Nhãn hoàn hảo | Dễ | | 2 |
| I. Chess960 | Data đã tải | Dễ | | 2 |
| F. Nước đe dọa | Nhãn tự sinh | TB | Null-move | 2 |
| P. Độ bất định | Search khôn hơn | TB | KataGo, Lc0 thử ~+20 | 2 |
| C. Bellman | Compute thay data | TB | TD-learning | 3 |
| D. Token nước + SEE | Luật thay data | TB | Engine cổ điển | 3 |
| J. Cặp gần giống | Bài học đắt | TB | Counterfactual | 3 |
| K. Săn lỗ hổng | Tìm lỗi chủ động | TB | KataGo bị đối kháng | 3 |
| M. Token theo quân | Tốc độ | TB-khó | Chessformer phản đối | 5 |
| N. Cache cấu trúc tốt | Tốc độ | TB | Pawn hash | 4 |
| O. Độ sâu thích nghi | Tốc độ | Khó | Mixture of depths | 4 |
| U. Nghĩ latent ở gốc | Gộp G4 | TB | Coconut | 3 |
| T. MoE / chuyên gia theo giai đoạn | Tham số rẻ | TB | M2CTS +122 Elo | 3 |
| L. Truy hồi | Bộ nhớ ngoài | Khó | RETRO | 5 |
| H. Cập nhật dần | Tốc độ 2-3x | Khó | NNUE | 5 |

## Thứ tự làm
1. Khung A/B: cell Kaggle train `compact` trên 5M/20M test91, so theo cặp (CE, trùng nước, regret, sai số value), vẽ đường học.
2. V -> B -> E -> Q -> A, W khi train lại từ đầu (mỗi ý: code, test model tí hon trên laptop, A/B trên Kaggle).
3. G, I, F, P. Rồi C, D, J, K. Cuối cùng nhóm tốc độ (M, N, O, H) khi đã chốt mạng.
4. Gộp các ý thắng -> train tiếp từ mix2 (hoặc model mới chưng cất từ mix2 nếu đổi đầu vào) -> đấu Leela cùng nodes.

## Việc dời sang tháng sau
- Coach (dạy Qwen nói từ "biên bản suy nghĩ" của search, không dùng Stockfish): bộ trích biên bản -> 200 mẫu thử duyệt tay -> sinh 30k -> LoRA Qwen -> bộ kiểm chống bịa.
  Bộ chiếu cũ (`py/train_stage1_alignment.py`) là cho encoder ViT v2, phải làm lại theo model mới.

## Vòng 5 (X-AB): cách HỌC (15/12/2026). Data đã chốt: 100M BT4 + 300M test91 = 400M thế.

### X. Học nhiều hơn ở thế làm model "bất ngờ" (policy surprise weighting)
- KataGo: lấy mẫu thường hơn những thế mà nhãn search khác xa policy hiện tại. Bài self-play cờ 2026 (arXiv 2609.37447) cũng dùng, trộn thêm lấy mẫu đều vì "bất ngờ" có thể do nhiễu.
- Với data cố định: trọng số lấy mẫu theo loss của chính model (cập nhật mỗi lượt), giữ ~50% lấy đều. Phần lớn thế cờ dễ; dồn sức vào thế khó.

### Y. Optimizer Muon thay AdamW
- Model 30M-200M (đúng cỡ mình): đạt cùng loss với ~48-52% compute (arXiv 2509.24406); NanoGPT nhanh hơn ~35%. Mỗi bước chậm hơn (bài MUD 2603.17970 có bản sửa).
- Thí nghiệm rẻ nhất trong danh sách: chỉ đổi optimizer, cùng data, so đường loss. Có thể so thêm Nadam + SWA (cách Leela-CF train).

### Z. Head "khái niệm cờ": dạy model nhìn ra thứ người thấy
- AlphaZero (arXiv 2111.09259): học vật chất TRƯỚC; an toàn Vua, độ cơ động... chỉ xuất hiện MUỘN trong quá trình train. Nhiều khái niệm bật ra cùng lúc kèm thay đổi lớn trong cách chọn nước.
- Ý: dạy thẳng từ đầu bằng nhãn tính sẵn (luật cờ, hoặc các thành phần eval cổ điển của Stockfish <= 15): vật chất, cơ động, an toàn Vua, tốt thông, cấu trúc tốt, không gian, quân bị đe dọa.
  Không thấy ai dùng làm loss phụ (chỉ dùng để soi model đã train). Lợi kép: học nhanh hơn + Coach có sẵn "từ vựng" khái niệm.

### AA. Tiền huấn luyện tự giám sát
- RePAIR (arXiv 2606.11860, CoG 2026): che phần lớn chuỗi latent của ván rồi đoán lại; khái niệm cờ tự gom cụm. ChessLM: che quân kiểu BERT.
- Chưa có số Elo. Gần với E (đoán tương lai) và C. Ưu tiên thấp: đã có 400M thế có nhãn; chỉ thử nếu E thắng.

### AB. Tự chưng cất (born-again)
- Học trò CÙNG cỡ học từ thầy là thế hệ trước + nhãn gốc thường vượt thầy (Born-Again Networks, ICML 2018: ảnh và ngôn ngữ). Lý do: nhãn mềm chứa quan hệ giữa các nước; thầy khử nhiễu nhãn (kết quả ván rất nhiễu).
- Chưa thấy trong cờ. Với mình: model đột phá thế hệ 1 làm thầy cho thế hệ 2 trên cùng 400M thế (chỉ tốn suy luận). Làm sau cùng.

## Ngoài kiến trúc (ghi để không quên)
- Mẹo KataGo: playout cap randomization và policy target pruning dành cho self-play, không áp được lên data Leela có sẵn. Global pooling: attention đã có.
- Cách train: so AdamW+EMA (hiện tại) / Muon / Nadam+SWA (Leela-CF) ở ý Y.
- Tốc độ suy luận (int8, TensorRT, CUDA graphs, tái dùng cây): làm sau lượt train đột phá.
- Chưng cất từ mạng BT4 (nhãn của thầy mạnh hơn): Chessformer cho thấy chất lượng thầy là chính; để sau.

## Thứ tự cập nhật
1. Khung A/B (compact, 5M/20M thế).
2. Y (Muon, rẻ nhất) -> V -> B -> E -> Q -> Z -> A. X song song (chỉ đổi cách lấy mẫu).
3. Gộp các ý thắng -> train lớn trên 400M -> AB (tự chưng cất) nếu còn compute.

## Vòng 6 (AC-AI): sức mạnh của chính transformer (15/12/2026)
Khối hiện tại đã có: RMSNorm, SwiGLU, QK-Norm, 7 token [REG], SDPA. Còn thiếu các cải tiến LLM 2024-2026:

### AC. Gated attention — rẻ, nên làm sớm
- Cổng sigmoid riêng từng head sau SDPA (arXiv 2505.06708, NeurIPS 2025 oral; dùng trong Qwen3-Next): tốt hơn ổn định, train ổn định hơn, chịu LR lớn hơn, chậm < 2%.
- Gắn vào model cũ: cổng = 2·sigmoid(Wx), W khởi tạo 0 => bằng 1 => bước 0 = model cũ.

### AD. Value residual (ResFormer)
- Value mỗi lớp cộng với value của lớp 1 (arXiv 2410.17897): cùng loss với ít hơn ~15-20% data và ~13-16% tham số.
- Hệ số trộn khởi tạo 0 => gắn vào model cũ được.

### AE. Nhiều head nhỏ hơn
- Mình: 8 head x 60 chiều. Leela (smolgen tốt nhất tới head 8 chiều), Chessformer, BT4 đều dùng head 32 chiều (BT4: 32 head). Mỗi head = một kiểu quan hệ giữa ô; cờ cần nhiều kiểu quan hệ.
- Đổi hình dạng => train lại/chưng cất. Thử khi train lại từ đầu (cùng đợt với W).

### AF. Transformer chuẩn hóa trên mặt cầu (nGPT)
- arXiv 2410.01131 (ICLR 2025): ít bước hơn 4-20 lần để đạt cùng độ chính xác, phụ thuộc độ dài chuỗi (của mình chỉ 72 token nên có thể lợi ít hơn).
- Đổi toàn bộ khối => chỉ thử trên compact từ đầu. Rủi ro cao, lợi có thể lớn.

### AG. µP / depth-µP: để thí nghiệm nhỏ nói đúng cho model lớn
- Thông số tốt nhất ở model nhỏ chuyển được sang model rộng hơn (µP) và sâu hơn (depth-µP, nhánh dư nhân 1/sqrt(độ sâu)).
- Quan trọng vì mọi A/B chạy ở compact: không có µP thì ý thắng ở compact có thể thua ở pro. Làm cùng khung A/B.

### AH. Tận dụng 400M thế: model to hơn?
- DeepMind (arXiv 2402.04494): 9M -> 136M -> 270M luôn mạnh hơn khi đủ data (họ có ~15 tỷ điểm data); model quá to so với data thì quá khớp.
- Đánh đổi riêng của mình: model to => ít nodes/giây => search yếu đi. Phải đo Elo CÙNG THỜI GIAN, không chỉ loss.

### AI. Train model to, chưng cất xuống model nhanh để chơi
- Đúng cách Leela làm ra T1 (chưng cất từ BT4) — mạng đang thắng mình. Model to học được nhiều hơn từ 400M thế; model nhỏ học từ nhãn mềm của nó (mịn hơn nhãn gốc), giữ nodes/giây cao.
- Gộp với AB (tự chưng cất): thầy to -> trò nhanh.

### Chưa kiểm được
- Differential Transformer, hyper-connections: tìm 1 lượt không ra kết quả, chưa xác minh.

## Thứ tự cập nhật (thay các mục thứ tự trước)
1. Khung A/B (compact, 5M/20M thế) có µP (AG).
2. Nhóm rẻ, gắn vào model cũ: Y (Muon), AC (gated), AD (value residual), V (GAB kiểu Chessformer).
3. Nhóm cờ vua: B -> E -> Q -> Z -> A. X song song.
4. Đợt train lại từ đầu: AE (head 32), W (lịch sử), AF (nGPT, nếu A/B thắng), cỡ model (AH).
5. Train lớn trên 400M -> AI/AB (to -> nhỏ) -> đấu.

## Vòng 7 (AJ-AN): những điều hiển nhiên bị bỏ qua (15/12/2026)
Không thêm kỹ thuật, mà soi lại các giả định mình đang mặc nhiên chấp nhận.

### AJ. Elo do nước TỆ NHẤT quyết định, không do trung bình
- Một ván thua vì 1-2 nước hỏng, không vì độ chính xác trung bình. Loss CE và thước regret đều là TRUNG BÌNH trên mọi thế.
- 23/23 ván thua là "thua từ từ" => đuôi phân phối lỗi mới là chỗ mất Elo.
- Đo: tỉ lệ nước sai >= 5% / >= 10% (theo đuôi), không chỉ regret trung bình. Train: phạt nặng xác suất dồn vào nước thua (cần điểm từng nước: golden MultiPV, ý R).

### AK. Trong search, policy là bài toán "đừng chôn nước tốt", không phải đoán trúng
- PUCT chỉ cần nước đúng có prior ĐỦ CAO để được xét trong ngân sách nodes. Đoán trúng top-1 quan trọng ít hơn; nước đúng bị prior 0.5% thì search 1 giây không bao giờ tìm ra.
- Soemers 2019 (arXiv 1905.05809): train policy theo mục tiêu "MCTS chơi tốt sau khi dùng policy này" thay CE: luôn mạnh ít nhất bằng, có game mạnh hơn hẳn.
- Bước rẻ trước: đo trên tập nóng, nước tốt nhất của Stockfish nằm ngoài top-3 prior của mix2 bao nhiêu %, và search có cứu được không. Nhiều => đây là chỗ mất Elo lớn.

### AL. Search so sánh ANH EM, không dùng giá trị tuyệt đối
- Ở mỗi nút, search chọn giữa các nút con của cùng một cha: chỉ THỨ TỰ và CHÊNH LỆCH giữa chúng quan trọng. Head value lại được train trên từng thế riêng lẻ (sai số tuyệt đối).
- Loss xếp hạng theo cặp/nhóm giữa các thế con cùng cha (nhãn: điểm từng nước của golden MultiPV). Bổ sung cho R và C.

### AM. Nhãn Leela có nhiễu khám phá, mình học y nguyên
- Self-play Leela thêm nhiễu Dirichlet ở gốc => một phần lượt thăm là do nhiễu, không do nước tốt. KataGo cắt phần này khỏi nhãn (policy target pruning); data V6 của Leela không cắt.
- Sửa nhận định trước: "policy target pruning không áp được" là SAI một nửa — không cắt chính xác được (data không có prior gốc) nhưng cắt XẤP XỈ được: bỏ/giảm các nước ít lượt thăm, hoặc làm sắc nhãn (nhiệt độ < 1). A/B rẻ, chỉ đổi nhãn.

### AN. Ván cờ được quyết định ở vài thời điểm: chia thời gian
- Ván thật có đồng hồ. Hầu hết nước dễ; vài thế quyết định ván. Bot hiện chia giờ gần đều.
- VoC (head "nghĩ thêm có đáng không") được làm ra đúng cho việc này rồi bị bỏ không. Sửa nhận định trước: VoC thừa CHO SEARCH TỪNG NÚT, nhưng có giá trị để CHIA GIỜ. Cần train lại theo Encoder mới (rẻ).
- Elo đo ở ván có đồng hồ (Lichess, đấu Leela) sẽ hưởng trực tiếp.
