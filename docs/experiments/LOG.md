# Nhật ký dự án

Log chung của llm-router: mạch phát triển (bước trước vướng gì → giải thế nào → kết quả ra sao), bảng kết
quả tổng hợp và bảng dữ liệu. Dùng làm xương sống khi viết báo cáo; chi tiết từng bước nằm ở log riêng.

## Cách ghi

- **File này**: mỗi mốc đáng kể (router mới, nguồn dữ liệu mới, biến thể làm đổi kết luận) thêm một mục vào
  "Dòng thời gian"; mỗi lần `evaluate` có ý nghĩa thêm một dòng vào "Bảng kết quả tổng hợp"; mỗi nguồn dữ
  liệu mới thêm một dòng vào "Dữ liệu". Mới nhất ở trên.
- **Log riêng** ở `log/`: một file cho mỗi thuật toán ([`log/sw_ranking.md`](log/sw_ranking.md), [`log/logreg.md`](log/logreg.md)) và một file
  cho phần dùng chung ([`log/khung.md`](log/khung.md)); cổng toán ở [`log/math_gate.md`](log/math_gate.md). Mọi thay đổi code, cấu hình, dữ liệu hay lần chạy
  thí nghiệm đều có một mục ở đó: mục tiêu, thay đổi, lệnh chạy, sự cố, kết quả, nhận xét, hạn chế.
- **Quyết định** có phương án bị loại ghi thành ADR ở [`../decisions/`](../decisions/README.md); log chỉ
  tóm tắt và trỏ sang.
- Số liệu chép từ `experiments/<tên>/eval/<cặp>/<bộ>/summary.json` (do CLI ghi), luôn kèm router `random`
  trên cùng cặp, bộ và seed (trước 2026-12-29 kèm cả `logreg`, ADR 0010). Ghi lệnh `--set` đầy đủ nếu có.

## Dòng thời gian

Từ 2026-12-10: router 3 vai trò theo tier, dữ liệu EmbedLLM, benchmark là phần test của EmbedLLM theo từng
bộ gốc. Trước đó: cặp gpt-4-1106-preview (mạnh) / mixtral-8x7b-instruct-v0.1 (yếu), dữ liệu Arena/judge.
Random là trung bình ± CI 95% trên 20 seed, cùng benchmark đã lọc nhiễm chéo.

### 2026-12-31 — Đo chi phí và chất lượng trên câu chat: SW tiết kiệm được, nhưng chưa hơn chọn ngẫu nhiên

- **Vấn đề của bước trước.** Chưa có số đo chi phí, độ trễ khi chạy thật, và chưa biết router có ích với câu chat không.
- **Cách giải quyết.** 100 câu chat (OpenAssistant, 35 Việt, 65 Anh) qua `gemma:2b` và `llama3:8b` trên CPU; so router với gửi hết Strong và với
  chọn ngẫu nhiên cùng tỉ lệ; chấm mù 1–5 bằng LLM. Tính ngoài CLI.
- **Kết quả.** Mức 50% (thật 53% Strong): giảm 33% thời gian máy, 42% tiền API (giá minh hoạ), còn 85% điểm của Strong; ngẫu nhiên giảm 36% / 44%
  và còn 84%. Với 4 người dùng cùng lúc (30 câu, thật 47% Strong): 0,0444 request/s so với 0,0249 khi gửi hết Strong. APGR 0,491 [0,43, 0,54], random 0,50. Trên 3.964 câu trắc nghiệm tiếng Việt, cũng 53% Strong: router giữ 96% độ đúng của Strong, ngẫu nhiên 86%.
- **Vấn đề còn lại.** Dữ liệu fit chưa có câu chat; mới 100 câu và một người chấm là LLM.
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md), mục 2026-12-31.

### 2026-12-31 — Matrix Factorization theo tier: hơn random, chưa hơn SW Ranking tinh chỉnh

- **Vấn đề của bước trước.** SW dùng cosine cố định, không học được chiều nào của embedding cho biết câu khó; ADR 0010 cần MF để so sánh.
- **Cách giải quyết.** Cài MF với 5 vector tier (giữ giao diện `Router`), bge-m3, toàn bộ EmbedLLM; quét 23 điểm trên val, đo điểm
  thắng (100 epoch, không nhiễu, `weight_decay = 1e-6`) trên test, kèm 5 lần khởi tạo.
- **Kết quả.** Test 3.317 câu, APGR 0,715 / 0,666 / 0,665 / 0,636 (tier 4/1, 5/2, 5/3, Llama-3 70B/8B); SW tinh chỉnh 0,721 / 0,679 /
  0,682 / 0,623; random ≈ 0,50. MF kém SW ở tier 5/2 (−0,013) và 5/3 (−0,017); hai cặp kia CI chứa 0. Dao động do khởi tạo ≤ 0,002.
  Quét thêm `lr`, `batch_size`, `dim` (82 điểm, chọn `lr = 1e-2`, 30 epoch): val +0,0018, test không đổi (0,713 / 0,665 / 0,667 / 0,635).
- **Vấn đề còn lại.** Bản theo tier chỉ là hàm tuyến tính của embedding. Giấu bộ (gộp 3.130 câu, tính ngoài CLI): MF 0,541 / 0,520 / 0,499 / 0,554,
  SW 0,584 / 0,529 / 0,502 / 0,529; đổi thuật toán không giải được loại câu mới. Chưa thử vector theo từng model.
- **Chi tiết.** [`log/matrix_factorization.md`](log/matrix_factorization.md).

### 2026-12-30 — Đo tiếng Việt trên hai model đang host: Strong hơn Small, router bge-small bỏ qua Strong

- **Vấn đề của bước trước.** Chưa biết `llama3:8b` có hơn `gemma:2b` ở tiếng Việt không, và chưa có tập tiếng Việt có nhãn.
- **Cách giải quyết.** Cho hai model trả lời 1.047 câu VMLU có đáp án, rồi chấm router trên 966 câu không phải toán (tính ngoài CLI).
- **Kết quả.** `llama3:8b` đúng 0,532, `gemma:2b` đúng 0,347. APGR tier 4/1: bge-small 0,558, bge-m3 0,576, random 0,497. Thanh trượt 25% gửi
  0,1% câu tiếng Việt lên Strong với bge-small, 48% với bge-m3 (đúng 0,348 so với 0,454). Thêm gần 800 câu VMLU không sửa được bge-small;
  với bge-m3 APGR từ 0,577 lên 0,602 nhưng CI của mức tăng còn chứa 0.
- **Vấn đề còn lại.** App đã chuyển sang bge-m3 cùng ngày, nhưng thanh trượt vẫn lệch với câu kiểu đề thi, cả tiếng Anh lẫn tiếng Việt; VMLU là đề thi, chưa phải câu chat.
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md).

### 2026-12-30 — bge-m3: tốt hơn với loại câu đã gặp, chưa giải được loại câu mới

- **Vấn đề của bước trước.** bge-small chỉ cho tiếng Anh, câu toán tiếng Việt lọt khỏi cổng, và SW mất phần lớn lợi thế với loại câu mới.
- **Cách giải quyết.** Embed lại toàn bộ bằng bge-m3, quét lại (`gamma = 100`, `top_k = 100`), đo test, cổng toán và giấu bộ.
- **Kết quả.** Trên 3.130 câu chung, APGR tăng 0,019–0,023 ở 3 cặp tier; Llama-3 70B/8B +0,017 nhưng CI chứa 0. Cổng toán recall 0,992
  (bge-small 0,979), precision 0,948 (0,953). Giấu bộ: 0,584 / 0,529 / 0,502 / 0,529 so với 0,549 / 0,534 / 0,524 / 0,503 của bge-small.
- **Vấn đề còn lại.** Đổi embedder không đủ cho loại câu mới. Chưa có tập tiếng Việt có nhãn. App vẫn dùng bge-small.
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md), [`log/math_gate.md`](log/math_gate.md).

### 2026-12-30 — Lần đầu chạy app với 3 model thật (Ollama, CPU)

- **Vấn đề của bước trước.** App đã có đủ API và UI nhưng chưa gọi được model nào vì máy không có Ollama.
- **Cách giải quyết.** Cài Ollama trên máy cá nhân (RAM 32 GB, không GPU): Math `qwen2-math:7b`, Small `gemma:2b` (tier 1), Strong
  `llama3:8b` (tier 4), dùng router `sw_ranking_tuned_small`.
- **Kết quả.** Cả 3 model cùng nằm trong RAM (12,4 GB), 9–26 token/giây. 10/10 câu thử có câu trả lời, cả ba nhánh và dự phòng hoạt động.
- **Vấn đề còn lại.** Vài câu bị định tuyến không hợp lý, câu toán tiếng Việt lọt khỏi cổng toán. Chưa đưa tập test qua API;
  Strong mới là tier 4.
- **Chi tiết.** [`log/khung.md`](log/khung.md).

### 2026-12-29 — Giấu bộ: SW Ranking mất phần lớn lợi thế với loại câu mới, cổng toán vẫn dùng được

- **Vấn đề của bước trước.** Test cùng 10 bộ với train (vấn đề E, H, I), nên chưa biết APGR 0,60–0,70 đến từ nhận ra câu khó hay
  nhận ra bộ quen.
- **Cách giải quyết.** Giấu lần lượt từng bộ khỏi train và val (ADR 0007): 10 bộ × 2 cấu hình SW, 3 bộ toán cho cổng toán.
- **Kết quả.** Gộp trên 3.134 câu test (tính ngoài CLI), APGR khi giấu bộ 0,549 / 0,535 / 0,525 / 0,503 (tier 4/1, 5/2, 5/3, Llama-3
  70B/8B), không giấu 0,696 / 0,663 / 0,664 / 0,597, random ≈ 0,50. Ngưỡng α không chuyển được: gsm8k có lợi nhất từ Strong nhưng
  chỉ khoảng 1% câu được gửi Strong. Cổng toán đạt recall 0,967 / 0,850 / 0,945 trên gsm8k / mathqa / asdiv khi chưa gặp.
- **Vấn đề còn lại.** Kết quả của SW chỉ đúng cho loại câu có trong train. Phép gộp chốt ban đầu bị lệch thang `P` và đã phải sửa
  sau khi xem số (chi tiết trong log riêng).
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md), [`log/math_gate.md`](log/math_gate.md).

### 2026-12-29 — Tinh chỉnh SW Ranking trên val: `P` hết phẳng, APGR tăng ở các cặp tier

- **Vấn đề của bước trước.** SW dùng tham số bài báo cho `P` gần hằng số (vấn đề B) và chưa có cách chọn siêu tham số
  trên val qua CLI.
- **Cách giải quyết.** Thêm lệnh `sweep` ([ADR 0009](../decisions/0009-sweep-on-val.md)); quét 49 điểm `gamma` × `top_k`
  với bge-small trên 3.248 câu val; đo điểm thắng (`gamma = 1e4`, `top_k = 100`) một lần trên test. Mốc so sánh chỉ còn
  random, sau này là MF ([ADR 0010](../decisions/0010-drop-logreg-baseline.md)).
- **Kết quả.** Test 3.134 câu, APGR 0,696 / 0,663 / 0,664 / 0,597 (tier 4/1, 5/2, 5/3, Llama-3 70B/8B), mặc định 0,671 /
  0,637 / 0,625 / 0,579, random ≈ 0,50. Ba cặp tier tăng có ý nghĩa (+0,025 đến +0,038). Khoảng α 20–80% rộng gấp ~22 lần.
- **Vấn đề còn lại.** Cặp model thật Llama-3 chưa chắc tăng (+0,018, CI chứa 0). Xếp hạng trong từng bộ vẫn yếu
  (vấn đề I). Tham số chỉ đúng cho bge-small.
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md), [`log/khung.md`](log/khung.md).

### 2026-12-13 — Router API + giao diện Streamlit (bản tối thiểu)

- **Vấn đề của bước trước.** Router và cổng toán chỉ dùng được qua CLI (`route`), cấu hình vai trò là
  YAML. Chưa có cách chọn model cho từng vai, chat qua router, hay đo chi phí thực tế.
- **Cách giải quyết.** FastAPI tương thích OpenAI + SQLite (thư viện model, cấu hình, log từng câu, 👍/👎)
  và Streamlit 4 màn hình chỉ gọi qua API. Lõi định tuyến giữ nguyên: API nạp thí nghiệm đã `fit` /
  `calibrate` / `gate-fit` và gọi `RoleRouter.decide`. Tier tra từ `tiers.json`; chưa có Đo nhanh
  ([ADR 0008](../decisions/0008-router-api-and-ui.md)).
- **Kết quả.** 208 test xanh. Với `sw_ranking_full_small` + `gate_full_small`, cả bốn màn hình chạy nối với
  API thật, và việc định tuyến cùng dự phòng hoạt động. Chưa thử với model thật vì máy không chạy Ollama.
- **Vấn đề còn lại.** `P` phẳng thể hiện rõ trên UI: α cho 20–80% Strong chỉ chênh 0,006. Còn thiếu Đo
  nhanh, "So sánh với Strong" và xác thực người dùng.
- **Chi tiết.** [`log/khung.md`](log/khung.md).

### 2026-12-13 — Chạy đầy đủ EmbedLLM (bge-small): SW kém logreg, router chủ yếu nhận ra bộ

- **Vấn đề của bước trước.** Smoke 2.000 câu quá nhỏ (193 câu test): SW ≈ logreg và cặp Llama-3 70B / 8B
  ≈ random đều chưa chắc.
- **Cách giải quyết.** Chạy toàn bộ dữ liệu với cùng embedder bge-small, siêu tham số mặc định (13,5 phút,
  GPU); thêm bootstrap ghép cặp cho hiệu SW − logreg và chẩn đoán theo bộ (ngoài CLI).
- **Kết quả.** Trên 3.134 câu test: SW APGR 0,671 / 0,637 / 0,625 / 0,579 (tier 4/1, 5/2, 5/3, Llama-3
  70B/8B), random ≈ 0,50, logreg 0,683 / 0,648 / 0,637 / 0,592. SW hơn random ở mọi cặp, kể cả cặp tier kề
  nhau (vấn đề G của smoke là do mẫu nhỏ), nhưng **kém logreg có ý nghĩa** (−0,011 đến −0,013, CI 95% không
  chứa 0). Cổng toán precision / recall 0,953 / 0,979 (keyword 0,627 / 0,653).
- **Vấn đề còn lại.** `P` của SW vẫn phẳng. 54–67% phương sai `P` nằm giữa các bộ, và một điểm số "chỉ biết
  bộ" (oracle trên test) cho APGR cao hơn SW: router chủ yếu nhận ra bộ khó, ít xếp hạng được câu trong bộ.
  APGR theo bộ vô nghĩa khi Strong ≈ Small (asdiv, social_iqa). Nhiễm chéo loại 8,7% câu test.
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md), [`log/logreg.md`](log/logreg.md),
  [`log/math_gate.md`](log/math_gate.md).

### 2026-12-12 — Smoke đầu tiên của khung 3 vai trò trên EmbedLLM thật

- **Vấn đề của bước trước.** Khung và dữ liệu đã sẵn (5 tier, 2026-12-10) nhưng chưa có số liệu thật.
- **Cách giải quyết.** Chạy `random`, `sw_ranking`, `logreg` và cổng toán trên mẫu 2.000 câu với bge-small
  (tương đương `make smoke`), siêu tham số mặc định, khoảng 9 phút trên CPU.
- **Kết quả.** Pipeline thông. Trên 193 câu test: cặp tier xa (4/1, 5/2, 5/3) SW đạt APGR 0,61–0,67, logreg
  0,59–0,68, random 0,49–0,50, tức SW hơn random nhưng **ngang logreg**. Cặp model thật Llama-3 70B / 8B
  (tier 5/4 kề nhau): SW 0,504, logreg 0,504, random 0,507 ± 0,026. Cổng toán precision / recall 0,955 /
  0,955 so với keyword 0,591 / 0,591.
- **Vấn đề còn lại.** `P` của SW vẫn phẳng (α cho 20–80% Strong chỉ cách nhau 0,007); cặp tier kề nhau
  không tách được; mẫu quá nhỏ để chọn siêu tham số hay xem theo bộ (chỉ MMLU đủ 30 câu).
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md), [`log/logreg.md`](log/logreg.md),
  [`log/math_gate.md`](log/math_gate.md).

### 2026-12-10 — Đổi khung sang router 3 vai trò theo tier (ADR 0006)

- **Vấn đề của bước trước.** Khung gắn với một cặp model đặt tên cố định: đổi model là phải fit lại, và
  benchmark RouteLLM chỉ có điểm của đúng cặp gpt-4 / Mixtral. Thiết kế mới (`docs/thiet-ke-3-vai-tro.md`)
  cần ba vai trò Math / Small / Strong do người dùng chọn trên UI, không train lại khi đổi model. Ngoài ra
  SW trên Arena cho `P(strong)` gần phẳng và MMLU tụt khi thêm judge (vấn đề mở 1–2 cũ).
- **Cách giải quyết.** Giao diện router đổi sang `tier_scores` (5 tier, 1 = yếu), cặp tier chọn lúc chạy;
  nguồn dữ liệu đổi sang EmbedLLM (112 model × ~36k câu, nhãn đúng/sai), tier theo độ chính xác trên phần
  train, nhãn đúng/sai đổi thành trận giữa các tier; chia train/val/test theo câu; α là phân vị trên val.
  Thêm cổng toán (logreg + mốc từ khoá), mốc `logreg` cho router, logic chọn vai trò cho cấu hình 1/2/3
  model, stub cho API/SQLite/thư viện model/UI. Xoá Arena, judge, benchmark RouteLLM, dữ liệu toy.
- **Kết quả.** 120 test offline xanh (sau một vòng rà soát sửa rò rỉ val/cổng toán và chia theo nội dung câu), kể cả vòng CLI trọn vẹn trên dữ liệu giả lập định dạng EmbedLLM
  (prepare → fit → calibrate → evaluate → gate → route). Chưa có số liệu trên EmbedLLM thật.
- **Vấn đề còn lại.** Chưa tải EmbedLLM: cột thật, mẫu prompt few-shot, danh sách category toán và nhóm
  benchmark trong config là giả định cần kiểm tra bằng `info`. Báo cáo LaTeX chưa theo khung mới.
- **Chi tiết.** [ADR 0006](../decisions/0006-three-roles-tier-router.md), [`log/khung.md`](log/khung.md),
  [`log/sw_ranking.md`](log/sw_ranking.md), [`log/logreg.md`](log/logreg.md),
  [`log/math_gate.md`](log/math_gate.md).

### 2026-11-14 — SW Ranking với dữ liệu Arena + judge

- **Vấn đề của bước trước.** SW Ranking chỉ fit trên Arena cho `P(strong)` gần như hằng số (0,695–0,701)
  và ngang random trên GSM8K: Arena chỉ có 3.757 trận ở cặp tier của hai model đích và ít câu kiểu GSM8K.
- **Cách giải quyết.** Làm theo mục 4.1.2 bài báo: gộp thêm 109.101 trận gán nhãn bằng GPT-4 judge
  (`routellm/gpt4_judge_battles`), nâng số trận ở cặp tier đích lên khoảng 110 nghìn. Siêu tham số giữ
  nguyên, không tham số nào chọn theo benchmark.
- **Vướng mắc khi làm.** 68,5% nhãn judge nghiêng về model yếu nên rating toàn cục xếp Mixtral trên GPT-4,
  và kiểm tra tier của khung từ chối dữ liệu. Giải bằng ADR 0005: tier tính trên dữ liệu gộp như repo gốc,
  chỉ cấm hai model cùng tier. Hai lần chạy hỏng vì bộ nhớ (GPU khi embed, RAM khi suy luận), sửa bằng
  kích thước lô trong cấu hình.
- **Kết quả.**

  | Benchmark | Dữ liệu fit | APGR | CPT(50%) | CPT(80%) | Random APGR | Random CPT(50%) / CPT(80%) | So với Arena-only trên tập câu chung (CI 95%) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | MT Bench, 73 câu | Arena + judge | 0,792 | 13,7% | 38,4% | 0,506 ± 0,022 | 49,3% / 78,4% | +0,144 [−0,011, +0,278] |
  | MMLU, 13.766 câu | Arena + judge | 0,510 | 46,2% | 76,0% | 0,501 ± 0,004 | 49,8% / 80,2% | −0,038 [−0,061, −0,014] |
  | GSM8K, 1.301 câu | Arena + judge | 0,574 | 41,0% | 68,1% | 0,510 ± 0,005 | 48,0% / 78,7% | +0,067 [+0,014, +0,121] |

  MT Bench và GSM8K tăng và sát dòng "Arena + judge" của bài báo (0,759 và 0,568) dù embedder khác.
- **Vấn đề còn lại.** MMLU tụt về gần random và kém bản Arena-only, chưa rõ nguyên nhân. `P(strong)` vẫn
  rất hẹp (ba ngưỡng α cách nhau cỡ 0,003). Một điểm số chỉ dùng log độ dài prompt còn hơn SW Ranking trên
  MMLU và GSM8K (kiểm tra nhanh ngoài CLI).
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md) mục 2026-11-14; [`log/khung.md`](log/khung.md) mục
  2026-11-14; [ADR 0005](../decisions/0005-tier-order-with-judge-data.md).

### 2026-11-11 — SW Ranking, router tham chiếu đầu tiên, fit trên Arena

- **Vấn đề của bước trước.** Khung mới chỉ có router `random` và dữ liệu giả lập; chưa có router thật nào
  để kiểm chứng pipeline và làm mốc so sánh.
- **Cách giải quyết.** Cài SW Ranking theo mục 4.2 bài báo (phương trình 9–10): không huấn luyện, giải
  Bradley-Terry có trọng số theo độ giống lúc suy luận. Nạp Chatbot Arena 55k và ba benchmark của repo
  RouteLLM. Dùng embedder local `bge-small-en-v1.5` để không tốn tiền (bài báo dùng `text-embedding-3-small`).
- **Kết quả.**

  | Benchmark | Dữ liệu fit | APGR | CPT(50%) | CPT(80%) | Random APGR | Random CPT(50%) / CPT(80%) | Bài báo (APGR) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | toy, 300 câu | toy 1.800 trận | 0,833 | 19,0% | 33,3% | 0,495 ± 0,020 | 48,8% / 79,2% | — |
  | MT Bench, 72 câu | Arena 55k | 0,645 | 41,7% | 54,2% | 0,485 ± 0,021 | 50,5% / 80,6% | 0,610 |
  | MMLU, 13.889 câu | Arena 55k | 0,549 | 42,3% | 75,9% | 0,499 ± 0,004 | 49,8% / 80,1% | 0,473 |
  | GSM8K, 1.310 câu | Arena 55k | 0,509 | 49,9% | 79,9% | 0,510 ± 0,009 | 48,6% / 79,0% | 0,475 |

  Hơn random rõ trên MT Bench và MMLU; ngang random trên GSM8K.
- **Vấn đề còn lại.** `P(strong)` gần hằng số: ngưỡng α ở 20% / 50% / 80% chỉ cách nhau khoảng 0,002, tức
  trọng số các trận gần phẳng với `gamma = 10`. GSM8K không có tín hiệu. Embedder khác bài báo nên chưa so
  trực tiếp được. Đây là lý do của bước 2026-11-14.
- **Chi tiết.** [`log/sw_ranking.md`](log/sw_ranking.md) mục 2026-11-11; [`log/khung.md`](log/khung.md) mục
  "Pipeline dữ liệu thật"; giải thích thuật toán ở [`sw_ranking.md`](sw_ranking.md).

### 2026-11-11 — Khung cơ bản chạy end-to-end với router `random`

- **Vấn đề của bước trước.** Repo chỉ có cấu hình và tài liệu, chưa có code. Fork repo RouteLLM thì nhanh
  có số liệu nhưng giao diện router, cấu hình và đánh giá của nó khó cắm thuật toán mới và khó kiểm thử
  offline.
- **Cách giải quyết.** Viết khung `llmrouter` từ đầu (ADR 0003): một giao diện `Router`, một schema dữ
  liệu, cấu hình YAML, vòng đời `fit → calibrate → evaluate` qua CLI, dữ liệu giả lập và embedder `hashing`
  để chạy không cần mạng. APGR tính bằng tích phân hình thang, khớp repo gốc (ADR 0004: tính theo câu chữ
  phương trình 8 thì random ra 0,55 thay vì 0,50).
- **Kết quả.** `random_toy` trên benchmark toy 300 câu (fit trên 2.000 trận giả lập): APGR 0,547,
  CPT(50%) 42,3%, CPT(80%) 67,0% với seed 0; trung bình 20 seed là APGR 0,495 ± 0,020, CPT(50%) 48,8%,
  CPT(80%) 79,2%, đúng kỳ vọng ≈ 0,50 của router ngẫu nhiên.
- **Vấn đề còn lại.** Khung mới được kiểm trên dữ liệu giả lập, chưa có router thật.
- **Chi tiết.** [`log/khung.md`](log/khung.md) mục "Khung cơ bản";
  [ADR 0003](../decisions/0003-routellm-as-baseline.md), [ADR 0004](../decisions/0004-apgr-trapezoid.md).

### 2026-11-08 — Chọn điểm xuất phát: SW Ranking trước các router có tham số

- **Bối cảnh.** Cần một router chạy được trên máy 8GB RAM không GPU để dựng và kiểm chứng toàn bộ pipeline.
- **Quyết định.** Làm SW Ranking trước Matrix Factorization: MF có kết quả tốt hơn trong bài báo nhưng cần
  vòng huấn luyện và GPU để lặp nhanh. Phần dùng chung dựng cho SW Ranking được các router sau dùng lại.
- **Chi tiết.** [ADR 0001](../decisions/0001-sw-ranking-first.md).

## Bảng kết quả tổng hợp

Mỗi lần `evaluate` có ý nghĩa một dòng, mới nhất ở trên. Các dòng trước 2026-12-10 thuộc khung cũ (cặp
gpt-4 / Mixtral, Arena/judge); dữ liệu và thư mục `experiments/` của chúng đã xoá, số liệu giữ làm lịch sử.

| Ngày | Thí nghiệm | Router | Dữ liệu fit | Benchmark | APGR | CPT(50%) | CPT(80%) | Bài báo (APGR) | Nhận xét | Log riêng |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-31 | matrix_factorization_tuned_m3_v2_lobo_* (10 lần), gộp ngoài CLI | matrix_factorization, bge-m3, `lr = 1e-2`, 30 epoch | EmbedLLM train trừ bộ bị giấu | EmbedLLM test, 3.130 câu, mỗi câu chấm khi bộ của nó bị giấu; tier 5 / tier 2 | 0,520 [0,505, 0,536] (random 0,498) | 46,4% (random 50,3%) | 74,5% (random 80,2%) | — | SW 0,529, hiệu CI chứa 0. Tier 4/1: 0,541 (kém SW −0,043); tier 5/3: 0,499; Llama-3 70B/8B: 0,554 | [matrix_factorization, 2026-12-31](log/matrix_factorization.md) |
| 2026-12-31 | matrix_factorization_tuned_m3_v2 | matrix_factorization, bge-m3, `lr = 1e-2`, 30 epoch (chọn trên val) | EmbedLLM train: 28.502 câu, 5 tier | EmbedLLM test, all 3.317 câu (loại 114); tier 5 / tier 2 | 0,665 (random 0,500) | 31,2% (random 49,8%) | 52,8% (random 79,9%) | — | Ngang bản trước; kém SW tinh chỉnh −0,014 [−0,023, −0,004]. Tier 4/1: 0,713; tier 5/3: 0,667; Llama-3 70B/8B: 0,635 | [matrix_factorization, 2026-12-31](log/matrix_factorization.md) |
| 2026-12-31 | matrix_factorization_tuned_m3 | matrix_factorization, bge-m3, 100 epoch, `weight_decay = 1e-6` (chọn trên val) | EmbedLLM train: 28.502 câu, 5 tier | EmbedLLM test, all 3.317 câu (loại 114); tier 5 / tier 2 | 0,666 (random 0,500) | 30,8% (random 49,8%) | 52,8% (random 79,9%) | — | Kém SW tinh chỉnh −0,013 [−0,023, −0,004]. Tier 4/1: 0,715; tier 5/3: 0,665 | [matrix_factorization, 2026-12-31](log/matrix_factorization.md) |
| 2026-12-31 | matrix_factorization_tuned_m3 | như trên | như trên | EmbedLLM test, all 3.317 câu; Llama-3-70B-I / 8B-I | 0,636 (random 0,501) | 34,0% (random 49,2%) | 63,7% (random 79,8%) | — | So với SW tinh chỉnh chưa rõ: +0,013 [−0,015, +0,039] | [matrix_factorization, 2026-12-31](log/matrix_factorization.md) |
| 2026-12-31 | matrix_factorization_embedllm | matrix_factorization, bge-m3, tham số bài báo (10 epoch) | EmbedLLM train: 28.502 câu, 5 tier | EmbedLLM test, all 3.317 câu (loại 114); tier 5 / tier 2 | 0,659 (random 0,500) | 31,9% (random 49,8%) | 53,9% (random 79,9%) | — | Hơn SW mặc định +0,017 [+0,009, +0,025], kém SW tinh chỉnh −0,020 [−0,029, −0,011]. Tier 4/1: 0,708; tier 5/3: 0,657; Llama-3 70B/8B: 0,635 | [matrix_factorization, 2026-12-31](log/matrix_factorization.md) |
| 2026-12-30 | sw_ranking_tuned_m3_lobo_* (10 lần), gộp ngoài CLI | sw_ranking, bge-m3, `gamma = 100`, `top_k = 100` | EmbedLLM train trừ bộ bị giấu | EmbedLLM test, 3.130 câu chung với bge-small, mỗi câu chấm khi bộ của nó bị giấu; tier 5 / tier 2 | 0,529 [0,514, 0,545] (random 0,502) | 44,4% (random 49,8%) | 74,8% (random 79,9%) | — | bge-small 0,534. Tier 4/1: 0,584; tier 5/3: 0,502; Llama-3 70B/8B: 0,529 | [sw_ranking, 2026-12-30](log/sw_ranking.md) |
| 2026-12-30 | sw_ranking_tuned_m3 | sw_ranking, bge-m3, `gamma = 100`, `top_k = 100` (chọn trên val) | EmbedLLM train: 28.502 câu, 5 tier | EmbedLLM test, all 3.317 câu (loại 114); tier 5 / tier 2 | 0,679 (random 0,500) | 29,6% (random 49,8%) | 52,4% (random 79,9%) | — | Trên 3.130 câu chung hơn bge-small +0,021 [+0,012, +0,028]. Tier 4/1: 0,721; tier 5/3: 0,682 | [sw_ranking, 2026-12-30](log/sw_ranking.md) |
| 2026-12-30 | sw_ranking_tuned_m3 | như trên | như trên | EmbedLLM test, all 3.317 câu; Llama-3-70B-I / 8B-I | 0,623 (random 0,501) | 37,2% (random 49,2%) | 60,9% (random 79,8%) | — | Hơn bge-small chưa chắc: +0,017 [−0,009, +0,040] | [sw_ranking, 2026-12-30](log/sw_ranking.md) |
| 2026-12-29 | sw_ranking_tuned_small_lobo_* (10 lần, `--set data.holdout_groups=[<bộ>]`), gộp ngoài CLI | sw_ranking, bge-small, `gamma = 1e4`, `top_k = 100` | EmbedLLM train trừ bộ bị giấu | EmbedLLM test, all 3.134 câu, mỗi câu chấm khi bộ của nó bị giấu; tier 5 / tier 2 | 0,535 [0,518, 0,550] (random 0,499) | 44,7% (random 50,2%) | 74,4% (random 80,1%) | — | Không giấu: 0,663. Tier 4/1: 0,549; tier 5/3: 0,525; Llama-3 70B/8B: 0,503 (≈ random) | [sw_ranking, 2026-12-29](log/sw_ranking.md) |
| 2026-12-29 | sw_ranking_tuned_small | sw_ranking, bge-small, `gamma = 1e4`, `top_k = 100` (chọn trên val) | EmbedLLM train: 28.502 câu, 710.176 dòng trận, 5 tier | EmbedLLM test, all 3.134 câu (loại 297); tier 5 / tier 2 | 0,663 (random 0,499 ± 0,004) | 30,5% (random 50,2%) | 55,5% (random 80,1%) | — | Hơn mặc định +0,026 [+0,017, +0,035]. Tier 4/1: 0,696 (mặc định 0,671); tier 5/3: 0,664 (0,625) | [sw_ranking, 2026-12-29](log/sw_ranking.md) |
| 2026-12-29 | sw_ranking_tuned_small | như trên | như trên | EmbedLLM test, all 3.134 câu; Llama-3-70B-I / 8B-I | 0,597 (random 0,499 ± 0,010) | 40,4% (random 49,7%) | 65,2% (random 79,7%) | — | So với mặc định (0,579) chưa chắc: +0,018 [−0,008, +0,046]; CPT(50%) xấu đi | [sw_ranking, 2026-12-29](log/sw_ranking.md) |
| 2026-12-29 | sw_ranking_sweep_small (lệnh `sweep`, 49 điểm `gamma` × `top_k`) | sw_ranking, bge-small, `gamma = 1e4`, `top_k = 100` | EmbedLLM train, 5 tier | EmbedLLM **val** (không phải test), all 3.248 câu (loại 280); tier 5 / tier 2 | 0,680 (random 0,500; mặc định 0,651) | 29,6% (random 49,9%; mặc định 31,7%) | 52,7% (random 79,7%; mặc định 55,6%) | — | Chọn siêu tham số, chưa chấm trên test. Tier 4/1: 0,705 (mặc định 0,666); tier 5/3: 0,673 (0,643); Llama-3 70B/8B giảm: 0,615 (0,626) | [sw_ranking, 2026-12-29](log/sw_ranking.md) |
| 2026-12-22 | sw_ranking_full_small, chạy lại trên máy mới (`--set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384`) | sw_ranking, bge-small (CPU fp32), mặc định | EmbedLLM train: 28.502 câu, 710.176 dòng trận, 5 tier | EmbedLLM test, all 3.134 câu (loại 297); tier 5 / tier 2 | 0,637 (random 0,499; logreg 0,648) | 32,9% (random 50,2%; logreg 32,7%) | 59,9% (random 80,1%; logreg 58,6%) | — | Tái hiện được 2026-12-13, không đổi kết luận. Tier 4/1: 0,671 (logreg 0,683); tier 5/3: 0,625 (0,637); Llama-3 70B/8B: 0,579 (0,592) | [sw_ranking, 2026-12-22](log/sw_ranking.md) |
| 2026-12-13 | sw_ranking_full_small (`--set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384`) | sw_ranking, bge-small, mặc định | EmbedLLM train: 28.502 câu, 710.176 dòng trận, 5 tier | EmbedLLM test, all 3.134 câu (loại 297); tier 5 / tier 2 | 0,637 (random 0,499 ± 0,004; logreg 0,648) | 32,9% (random 50,2%; logreg 32,6%) | 59,9% (random 80,1%; logreg 58,6%) | — | Hơn random; kém logreg có ý nghĩa: −0,011 [−0,016, −0,006]. Tier 4/1: 0,671 (logreg 0,683); tier 5/3: 0,625 (0,637) | [sw_ranking, 2026-12-13](log/sw_ranking.md) |
| 2026-12-13 | sw_ranking_full_small (như trên) | sw_ranking, bge-small, mặc định | như trên | EmbedLLM test, all 3.134 câu; Llama-3-70B-I / 8B-I | 0,579 (random 0,499 ± 0,010; logreg 0,592) | 38,3% (random 49,7%; logreg 36,2%) | 68,8% (random 79,7%; logreg 67,0%) | — | Cặp tier kề nhau hơn random rõ (smoke chưa thấy); kém logreg −0,013 [−0,026, −0,001] | [sw_ranking, 2026-12-13](log/sw_ranking.md) |
| 2026-12-13 | sw_ranking_full_small (như trên) | sw_ranking, bge-small, mặc định | như trên | EmbedLLM test, mmlu 1.240 câu; Llama-3-70B-I / 8B-I | 0,499 (random 0,505 ± 0,012; logreg 0,533) | 48,8% (random 48,7%; logreg 41,7%) | 77,0% (random 79,4%; logreg 78,0%) | — | Trong MMLU SW không hơn random; logreg hơn | [sw_ranking, 2026-12-13](log/sw_ranking.md) |
| 2026-12-12 | sw_ranking_smoke (`--set data.sample_questions=2000 --set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384`) | sw_ranking, bge-small, mặc định | EmbedLLM mẫu: 1.604 câu train, 40.148 dòng trận | EmbedLLM test, all 193 câu; tier 5 / tier 2 | 0,625 (random 0,504 ± 0,013; logreg 0,615) | 38,3% (random 49,6%; logreg 35,8%) | 59,1% (random 78,2%; logreg 57,5%) | — | Hơn random, ngang logreg. Tier 4/1: 0,666 (logreg 0,678); tier 5/3: 0,605 (0,593) | [sw_ranking, 2026-12-12](log/sw_ranking.md) |
| 2026-12-12 | sw_ranking_smoke (như trên) | sw_ranking, bge-small, mặc định | như trên | EmbedLLM test, all 193 câu; Llama-3-70B-I / 8B-I | 0,504 (random 0,507 ± 0,026; logreg 0,504) | 47,7% (random 48,8%; logreg 47,2%) | 71,0% (random 76,2%; logreg 68,9%) | — | Cặp tier kề nhau: cả hai router ≈ random | [sw_ranking, 2026-12-12](log/sw_ranking.md) |
| 2026-11-14 | sw_ranking_arena_judge (`--set eval.benchmark_name=gsm8k --set eval.benchmark_path=data/processed/bench_gsm8k.parquet`) | sw_ranking, bge-small-en-v1.5 | Arena 55k + judge 109k (fit 156.258 trận) | GSM8K, 1.301 câu (loại 18) | 0.574 (random 0.510 ± 0.005) | 41.0% (random 48.0%) | 68.1% (random 78.7%) | 0.568 | Hơn random và hơn Arena-only (0.509) rõ; sát bài báo. Trên 1.300 câu chung: 0.574 so với 0.507, CI 95% của hiệu [+0.014, +0.121] | [sw_ranking, 2026-11-14](log/sw_ranking.md) |
| 2026-11-14 | sw_ranking_arena_judge (`--set eval.benchmark_name=mmlu --set eval.benchmark_path=data/processed/bench_mmlu.parquet`) | sw_ranking, bge-small-en-v1.5 | Arena 55k + judge 109k | MMLU, 13.766 câu (loại 276) | 0.510 (random 0.501 ± 0.004) | 46.2% (random 49.8%) | 76.0% (random 80.2%) | — (bài báo chỉ có Arena + gold: 0.603) | Gần random và **kém Arena-only** (0.549). Trên 13.765 câu chung: 0.510 so với 0.548, CI 95% của hiệu [−0.061, −0.014] | [sw_ranking, 2026-11-14](log/sw_ranking.md) |
| 2026-11-14 | sw_ranking_arena_judge | sw_ranking, bge-small-en-v1.5 | Arena 55k + judge 109k | MT Bench, 73 câu (loại 7) | 0.792 (random 0.506 ± 0.022) | 13.7% (random 49.3%) | 38.4% (random 78.4%) | 0.759 | Hơn random rất rõ, sát bài báo. So với Arena-only (0.645) trên 72 câu chung: 0.789, CI 95% của hiệu [−0.011, +0.278], chỉ 72 câu nên chưa chắc chắn. Chi tiết ở log riêng | [sw_ranking, 2026-11-14](log/sw_ranking.md) |
| 2026-11-11 | sw_ranking_arena (`--set eval.benchmark_name=mmlu --set eval.benchmark_path=data/processed/bench_mmlu.parquet`) | sw_ranking, bge-small-en-v1.5 | Arena 55k (fit 52.571 trận) | MMLU, 13.889 câu (loại 153) | 0.549 (random 0.499 ± 0.004) | 42.3% (random 49.8%) | 75.9% (random 80.1%) | 0.473 | Hơn random rõ; bài báo dùng embedder OpenAI nên không so trực tiếp | [sw_ranking, 2026-11-11](log/sw_ranking.md) |
| 2026-11-11 | sw_ranking_arena (`--set eval.benchmark_name=gsm8k --set eval.benchmark_path=data/processed/bench_gsm8k.parquet`) | sw_ranking, bge-small-en-v1.5 | Arena 55k | GSM8K, 1.310 câu (loại 9) | 0.509 (random 0.510 ± 0.009) | 49.9% (random 48.6%) | 79.9% (random 79.0%) | 0.475 | Ngang random, giống nhận định của bài báo (Arena ít câu kiểu GSM8K) | [sw_ranking, 2026-11-11](log/sw_ranking.md) |
| 2026-11-11 | sw_ranking_arena | sw_ranking, bge-small-en-v1.5 | Arena 55k | MT Bench, 72 câu (loại 8) | 0.645 (random 0.485 ± 0.021) | 41.7% (random 50.5%) | 54.2% (random 80.6%) | 0.610 | Hơn random rõ; chỉ 72 câu nên nhiễu lớn | [sw_ranking, 2026-11-11](log/sw_ranking.md) |
| 2026-11-11 | sw_ranking_toy | sw_ranking, hashing | toy 1.800 trận | toy, 300 câu | 0.833 (random 0.495 ± 0.020) | 19.0% | 33.3% | — | Kiểm tra pipeline offline | [sw_ranking, 2026-11-11](log/sw_ranking.md) |

## Dữ liệu

| Ngày | Nguồn | Số trận | Mạnh thắng / hoà / yếu thắng | Chi phí | Ghi chú |
| --- | --- | --- | --- | --- | --- |
| 2026-12-10 | EmbedLLM (HF `RZ412/EmbedLLM`) | 4.586.288 dòng thô → 3.995.376 cặp (35.673 câu × 112 model; nhãn trùng lấy trung bình); sau lọc 35.461 câu, train/val/test 28.502 / 3.528 / 3.431; 102 model sau khi loại 10 model toán | sinh trận giữa 5 tier: đúng thắng sai, cùng đúng/sai là hoà | 0 (tải ~3,3 GB) | Nguồn chính từ khung 3 vai trò. Gộp train/val/test gốc rồi chia lại theo câu. Model chuyên toán bị loại trước khi chia tier |
| 2026-11-14 | `routellm/gpt4_judge_battles` (revision `2a1afe8d`) | 109.101 thô, 109.101 sau lọc ≥16 ký tự | GPT-4 thắng 10.136 / hoà 24.237 / Mixtral thắng 74.728 | 0 | Chỉ một cặp model (gpt-4-1106 đấu mixtral-8x7b), nhãn do GPT-4 chấm. 2.017 prompt trùng nguyên văn với Arena. Gộp với Arena thì tier đảo chiều (ADR 0005) |
| 2026-11-11 | `lmarena-ai/arena-human-preference-55k` | 57.477 thô, 55.361 sau lọc ≥16 ký tự | model_a thắng 19.335 / hoà 17.120 / model_b thắng 18.906 | 0 | Khớp số dòng embedding của repo gốc (55.361). Benchmark MT Bench / MMLU / GSM8K lấy từ repo RouteLLM commit `0b64fdaf`. Đã xoá khỏi code ngày 2026-12-10 (cùng judge) |

## Vấn đề mở

Những điểm chưa giải, là đầu vào cho bước tiếp theo (việc cụ thể theo dõi ở [`../ROADMAP.md`](../ROADMAP.md)).

Khung 3 vai trò (từ 2026-12-10):

- **A. Định dạng EmbedLLM**: đã tải đủ và chạy `info` ngày 2026-12-10 (5 tier, bảng ở
  [`log/khung.md`](log/khung.md)); đã sửa nhãn trùng và bộ nhớ. Còn đo RAM lúc embed bge-m3 trên ~35k câu.
- **E. Test cùng phân phối với train.** Thêm hai kiểm tra phụ (ADR 0007): giấu cả một bộ (xong
  2026-12-29: APGR gộp 0,50–0,55 so với 0,60–0,70), giấu model khỏi bước chia tier (chưa chạy). Benchmark ngoài (LLMRouterBench, tập tự gán nhãn) vẫn chưa có.
- **B. ~~`P` phẳng (vấn đề 1 cũ)~~**: giải ngày 2026-12-29 với bge-small bằng `gamma = 1e4`, `top_k = 100` (α cho
  20/50/80% Strong từ 0,6005 / 0,5978 / 0,5950 thành 0,6472 / 0,5953 / 0,5246). Phải quét lại khi đổi embedder.
- **C. Ngưỡng nhiễm chéo 0,95 (vấn đề 5 cũ)**: toàn bộ dữ liệu với bge-small loại 297 / 3.431 câu test (8,7%)
  và 280 câu val (smoke: 2,5%). Chưa xem câu bị loại thuộc bộ nào, có phải bản sao gần thật hay không.
- **D. ~~Số tier~~**: giữ 5 (2026-12-30, ADR 0011, [`log/khung.md`](log/khung.md)); xem lại khi có Matrix Factorization.
- **F. SW kém logreg có ý nghĩa** (2026-12-13): −0,011 đến −0,013 APGR ở cả 4 cặp, CI 95% không chứa 0. Đây là
  số của SW mặc định. Từ 2026-12-29 `logreg` không còn là mốc (ADR 0010); chưa so lại với SW đã tinh chỉnh.
- **G. ~~Cặp tier kề nhau ≈ random~~** (smoke): trên toàn bộ dữ liệu SW 0,579 so với random 0,499 ± 0,010 ở
  Llama-3 70B / 8B; đã giải, do mẫu nhỏ.
- **H. Nhãn cổng toán theo bộ gốc** (gsm8k/mathqa/asdiv): giấu bộ (2026-12-29) cho recall 0,967 / 0,850 / 0,945, nên
  cổng không chỉ nhận dạng định dạng bộ. Còn thiếu câu toán ngoài EmbedLLM và câu tiếng Việt.
- **I. Router chủ yếu nhận ra bộ** (2026-12-13, ngoài CLI): 54–67% phương sai `P` của SW nằm giữa các bộ; một
  điểm số chỉ bằng mức lợi trung bình của bộ cho APGR cao hơn SW ở cả 4 cặp. Cần mốc "trung bình theo bộ"
  học trên train, và báo APGR trong từng bộ như số chính. **Giấu bộ (2026-12-29) xác nhận**: gặp bộ mới, SW mất khoảng
  75–85% phần APGR vượt random ở các cặp tier, còn cặp Llama-3 ≈ random; α cũng không chuyển sang bộ mới.
- **J. APGR theo bộ vô nghĩa khi Strong ≈ Small** (asdiv, social_iqa, gpqa của Llama: |gap| ≤ 0,03; APGR
  0,05–0,80, CI bootstrap ±1–3). Cần quy ước bỏ hoặc gắn cờ theo ngưỡng gap (sửa `evaluation/` → ADR).

Khung cũ (cặp gpt-4 / Mixtral; dữ liệu Arena/judge đã xoá, giữ làm tư liệu cho báo cáo):

1. **`P(strong)` gần phẳng.** Với `gamma = 10` và embedder local, các ngưỡng α chỉ cách nhau 0,002–0,003.
   Đã chẩn đoán ngày 2026-11-15 ([`log/sw_ranking.md`](log/sw_ranking.md), tính ngoài CLI): số mẫu hiệu
   dụng bằng 96% dữ liệu, do cosine của bge-small lệch tâm (hai prompt bất kỳ đã ≈ 0,46). Leave-one-out
   trên dữ liệu fit cho `gamma` cỡ 1e8 là tốt nhất (AUC 0,740 → 0,770). Chưa sửa: cần thử `gamma` lớn hơn,
   top-k, trừ vector trung bình, co về ước lượng toàn cục, và đo lại trên benchmark.
2. **MMLU tụt khi thêm dữ liệu judge** (0,549 → 0,510). Chẩn đoán 2026-11-15 loại trừ nguyên nhân kernel:
   trong phân phối dữ liệu fit router xếp hạng khá (AUC 0,74), nên đây là lệch phân phối giữa prompt judge
   và câu trắc nghiệm. Giả thuyết về độ dài prompt vẫn chưa kiểm tra; chưa có dữ liệu gold trong miền như
   bài báo dùng cho MMLU.
3. **Đối chứng tier.** Chưa chạy phương án "tier chỉ tính từ Arena" (bị loại trong ADR 0005).
4. **Embedder.** Chưa chạy `text-embedding-3-small` (cần khóa OpenAI, khoảng 0,05 USD) nên chưa tái hiện
   trực tiếp Bảng 1–3 bài báo.
5. **Ngưỡng nhiễm chéo.** 0,95 với bge-small loại 153–276 câu MMLU, repo gốc loại 5; cần hiệu chỉnh theo
   embedder.
6. **Baseline độ dài prompt.** Điểm số `log(độ dài)` cho APGR 0,552 / 0,581 / 0,598 trên MT Bench / MMLU /
   GSM8K (kiểm tra nhanh ngoài CLI), hơn SW Ranking Arena + judge ở MMLU và GSM8K. Cần làm thành baseline
   chính thức trước khi phát triển thuật toán mới.
7. **Tập calibrate.** Với dữ liệu gộp, khoảng hai phần ba tập calibrate là prompt judge; repo gốc calibrate
   trên Arena.
