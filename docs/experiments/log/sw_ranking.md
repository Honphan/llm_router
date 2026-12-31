# Nhật ký SW Ranking

Nhật ký riêng của router `sw_ranking`: mỗi biến thể hoặc thay đổi (dữ liệu fit, embedder, siêu tham số,
công thức) là một mục có ngày, mới nhất ở trên. Giải thích thuật toán: [`../sw_ranking.md`](../sw_ranking.md).
Mạch chung của dự án và bảng kết quả tổng hợp: [`../LOG.md`](../LOG.md). Thay đổi phần dùng chung (dữ
liệu, tier, đánh giá): [`khung.md`](khung.md).

Số liệu chép từ `experiments/<tên>/` (do CLI ghi); phần tính thêm ngoài CLI được nói rõ trong từng mục.

## Mục lục

| Ngày | Biến thể | Thí nghiệm | APGR MT Bench / MMLU / GSM8K | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-31 | chi phí, độ trễ và chất lượng trên 100 câu chat, 2 model đang host, bge-m3 (tính ngoài CLI) | không có | chat, tier4/1: 0,491 [0,43, 0,54] (random 0,50) | ở 53% Strong: giảm 33% thời gian máy, 42% tiền API, còn 85% điểm của Strong, nhưng **ngang chọn ngẫu nhiên**; trên đề thi tiếng Việt cùng tỉ lệ thì hơn ngẫu nhiên rõ |
| 2026-12-31 | chạy lại test và đo thêm chỉ số: mốc trung bình theo bộ, APGR trong từng bộ, hiệu chỉnh của `P`, cả hệ thống 3 vai trò (phần thêm tính ngoài CLI) | `sw_ranking_tuned_m3` | all, tier5/2 0,679; tier5/3 0,682; tier4/1 0,721; Llama-3 70B/8B 0,623 (random ≈ 0,50) | số cũ lặp lại đúng; **3 / 4 cặp chỉ ngang mốc trung bình theo bộ**, nhưng trong từng bộ vẫn hơn random; vai trò Math chưa có lợi |
| 2026-12-31 | thêm 4.063 câu tiếng Việt có câu trả lời của 2 model đang host rồi tinh chỉnh lại, bge-m3 (tính ngoài CLI) | không có | câu Việt mới, tier4/1: 0,686 → 0,717 (random 0,500) | +0,031 [0,007, 0,061] nhưng chưa vượt mốc nhãn ngẫu nhiên +0,048: **chưa chứng minh được cải thiện**; val tiếng Anh không đổi |
| 2026-12-31 | fit bằng EmbedLLM, bằng VMLU tự host, hoặc gộp; chấm trên VMLU, bge-m3 (tính ngoài CLI) | không có | VMLU, tier4/1: 0,577 / 0,542 / 0,593 (random 0,497) | gộp cho số cao nhất nhưng mức tăng +0,017 có CI chứa 0; **chỉ dữ liệu tự host thì chưa chắc hơn random** |
| 2026-12-30 | cùng câu MMLU bằng tiếng Anh và tiếng Việt, bge-m3 (**val**, tính ngoài CLI) | không có | — | `P` gần như nhau (tương quan hạng 0,927); **thanh trượt lệch do loại câu, không phải do ngôn ngữ** |
| 2026-12-30 | thử nhanh: độ giống nhau có học từ dữ liệu train, bge-m3 (**val** và VMLU, tính ngoài CLI) | không có | val, trung bình 3 cặp tier: 0,697 (SW hiện tại 0,686); VMLU 0,628–0,635 (0,577) | hướng cải thiện tốt nhất tới nay cho câu đã gặp và tiếng Việt; giấu bộ không đổi; chưa cài vào router |
| 2026-12-30 | đo 2 model đang host trên 1.047 câu tiếng Việt (VMLU) và thử thêm chúng vào router (tính ngoài CLI) | không có | VMLU, tier4/1: bge-small 0,558, bge-m3 0,576 (random 0,497) | Strong hơn Small rõ (0,532 so với 0,347); với bge-small thanh trượt 25% không gửi câu Việt nào lên Strong; **đổi sang bge-m3 thì sửa được**; thêm 772 câu: bge-small gần như không đổi, bge-m3 0,577 → 0,602 (chưa chắc) |
| 2026-12-30 | giấu bộ (LOBO) với bge-m3 tinh chỉnh | `sw_ranking_tuned_m3_lobo_<bộ>` | gộp, giấu bộ: tier5/2 0,529; Llama-3 70B/8B 0,529 | hơn bge-small ở tier 4/1, kém ở tier 5/3, hai cặp kia chưa rõ; **đổi embedder không giải được câu lạ** |
| 2026-12-30 | bge-m3: quét `gamma` × `top_k` trên val, đo **test** với `gamma = 100`, `top_k = 100` | `sw_ranking_sweep_m3`, `sw_ranking_tuned_m3`, `sw_ranking_embedllm` | all: tier5/2 0,679; Llama-3 70B/8B 0,623 | trên câu chung hơn bge-small +0,019 đến +0,023 ở 3 cặp tier; Llama-3 +0,017 nhưng CI chứa 0 |
| 2026-12-30 | mô phỏng thêm câu tự gán nhãn bằng 2 model đang host (**val**, tính ngoài CLI, bge-small) | không có | tier4/1: +0,004 với 300 câu loại mới, +0,009 với 1.000 câu; tối đa +0,018 | câu cùng loại gần như vô ích; câu loại mới có ích ít; chưa thêm dữ liệu |
| 2026-12-29 | giấu bộ (LOBO), tinh chỉnh và mặc định, bge-small | `sw_ranking_{tuned,full}_small_lobo_<bộ>` | gộp, giấu bộ: tier5/2 0,535; Llama-3 70B/8B 0,503 | mất khoảng 75–85% lợi thế ở các cặp tier; Llama-3 ≈ random; α không chuyển sang bộ mới |
| 2026-12-29 | `gamma = 1e4`, `top_k = 100`, bge-small, đo trên **test** | `sw_ranking_tuned_small` | all: tier5/2 0,663; Llama-3 70B/8B 0,597 | hơn mặc định có ý nghĩa ở 3 cặp tier (+0,025 đến +0,038); Llama-3 +0,018 nhưng CI chứa 0 |
| 2026-12-29 | quét `gamma` × `top_k` trên **val**, bge-small | `sw_ranking_sweep_small` | val, trung bình 4 cặp: 0,668 (mặc định 0,646) | chọn `gamma = 1e4`, `top_k = 100`; `P` bớt phẳng; cặp Llama-3 70B/8B lại giảm; chưa chấm trên test |
| 2026-12-22 | chạy lại trên máy mới (CPU fp32), không đổi gì | `sw_ranking_full_small` | all: tier5/2 0,637; Llama-3 70B/8B 0,579 | tái hiện được 2026-12-13 (lệch APGR của SW ≤ 0,0007) |
| 2026-12-13 | đầy đủ EmbedLLM, bge-small, mặc định | `sw_ranking_full_small` | all: tier5/2 0,637; Llama-3 70B/8B 0,579 | hơn random ở mọi cặp; **kém logreg có ý nghĩa** (−0,012); `P` phẳng; lợi thế chủ yếu do nhận ra bộ |
| 2026-12-12 | smoke: EmbedLLM mẫu 2.000 câu, bge-small, mặc định | `sw_ranking_smoke` | tier5/2 all 0,625; Llama-3 70B/8B all 0,504 | hơn random với cặp tier xa, ngang logreg; cặp tier kề nhau ≈ random; `P` vẫn phẳng |
| 2026-12-10 | chuyển sang khung tier (cặp tier lúc chạy), dữ liệu EmbedLLM, thêm `top_k`, state theo câu | chưa chạy dữ liệu thật | — | giao diện mới; cùng nghiệm toán học với cách cộng theo trận (có test) |
| 2026-11-16 | kiểm tra giới hạn cài đặt khi viết hướng dẫn hiệu chỉnh (không đổi code, không chạy thí nghiệm mới) | không có | không đổi | `prior` tính theo đơn vị trọng số nên mất tác dụng khi `gamma` lớn; `gamma ≥ 2e19` tràn float32; `--set ...gamma=1e8` bị đọc thành chuỗi |
| 2026-11-15 | chẩn đoán trọng số (không đổi code, không chạy thí nghiệm mới) | đọc state của `sw_ranking_arena_judge` | không đổi | trọng số gần phẳng (số mẫu hiệu dụng 96%); trên dữ liệu fit, `gamma` cỡ 1e8 dự đoán tốt nhất; MMLU tụt không phải do kernel |
| 2026-11-14 | thêm dữ liệu judge vào dữ liệu fit | `sw_ranking_arena_judge` | 0,792 / 0,510 / 0,574 | MT Bench và GSM8K tăng, sát bài báo; MMLU tụt về gần random |
| 2026-11-11 | cài đặt gốc, fit trên Arena | `sw_ranking_arena`, `sw_ranking_toy` | 0,645 / 0,549 / 0,509 | hơn random trên MT Bench và MMLU, ngang random trên GSM8K; `P(strong)` gần hằng số |

## Khuôn một mục

Mỗi mục mới dùng đủ các phần sau, phần nào không có thì ghi "không có":

- **Mục tiêu / vấn đề cần giải**: bước trước vướng gì, mục này thử điều gì.
- **Thay đổi**: code, cấu hình, dữ liệu (kèm đường dẫn file).
- **Quy trình chạy**: lệnh đầy đủ, kể cả `--set`; chi phí, thời gian, máy.
- **Sự cố**: lần chạy hỏng, nguyên nhân, cách sửa.
- **Kết quả**: benchmark, dữ liệu fit, APGR, CPT(50%), CPT(80%), kèm random cùng benchmark và seed.
- **Nhận xét**: điều rút ra, so với mục trước và với bài báo.
- **Hạn chế và việc tiếp theo**.

## Nhật ký

### 2026-12-31 — Chi phí, độ trễ và chất lượng trên 100 câu chat: rẻ hơn, nhưng chưa hơn chọn ngẫu nhiên

#### Mục tiêu / vấn đề cần giải

Chưa có số đo chi phí và độ trễ khi máy rảnh, và chưa biết router có ích với câu chat (không phải đề thi) hay không. So "có router" với "gửi hết cho Strong".

#### Thay đổi

Không đổi code, config hay router.

#### Quy trình chạy

Script tạm, **tính ngoài CLI**; dữ liệu ở `data/local_eval/chat_latency/` (không commit).

- **Câu hỏi**: 100 câu mở đầu hội thoại của OpenAssistant oasst1 (Apache-2.0, bản `fdf72ae0`): 35 tiếng Việt, 65 tiếng Anh.
- **Model**: Small `gemma:2b-instruct-q4_K_M` (tier 1), Strong `llama3:8b-instruct-q4_K_M` (tier 4), Ollama trên CPU i7-13700, RAM 32 GB, không GPU. Temperature 0, tối đa 512 token.
- **Router**: `sw_ranking_tuned_m3`, α từ val: 0,6746 (mức 25%), 0,5950 (mức 50%).
- **Độ trễ**: chạy lần lượt từng câu, cả 2 model trả lời mọi câu, thứ tự model xen kẽ (14:47–16:09, không có việc nặng khác). Số của từng cách chạy được ghép từ các lượt đo này, cộng thời gian router.
- **Chi phí**: (a) thuê máy 0,714 USD/giờ (AWS c7i.4xlarge theo yêu cầu, us-east-1), giả định nhanh như máy này và xử lý từng câu; (b) giá API minh hoạ của Groq, USD cho 1 triệu token vào / ra: Small 0,05 / 0,08 (Llama 3.1 8B), Strong 0,59 / 0,79 (Llama 3.3 70B), nhân với số token đo được. Nguồn: instances.vantage.sh, groq.com/pricing, xem 2026-12-31.
- **Chất lượng**: Claude chấm 1–5 cho 200 câu trả lời, một lượt, xáo A/B, che tên model và quyết định của router, quy tắc viết trước khi đọc (`JUDGE_PROTOCOL.txt`, điểm ở `judge_scores.json`).
- CI 95% bootstrap theo câu (2.000 lần cho chi phí, 5.000 lần cho chất lượng).

#### Sự cố

Không có lần nạp lại model nào trong lúc đo.

#### Kết quả

Từng model và router:

| | Small | Strong | Router |
| --- | --- | --- | --- |
| Độ trễ trung bình / p50 / p95 | 9,47 / 10,76 / 19,20 s | 39,55 / 46,79 / 51,75 s | 152 / 134 / 285 ms |
| Token đầu tiên (TTFT) p50 / p95 | 0,15 / 0,34 s | 0,34 / 0,83 s | — |
| Tốc độ sinh | 26,9 token/s | 10,1 token/s | — |
| Token vào / ra trung bình | 47,4 / 250,0 | 34,2 / 396,3 | — |
| Bị cắt ở 512 token | 8% | 42% | — |

Độ trễ và chi phí theo cách chạy:

| | Hết Strong | Router 50% | Ngẫu nhiên cùng tỉ lệ | Router 25% | Ngẫu nhiên cùng tỉ lệ | Hết Small |
| --- | --- | --- | --- | --- | --- | --- |
| Tỉ lệ Strong thật | 100% | 53% | 53% | 8% | 8% | 0% |
| Trễ trung bình (s) | 39,55 | 26,35 | 25,41 | 12,13 | 11,88 | 9,47 |
| Trễ p50 / p95 (s) | 46,79 / 51,75 | 19,49 / 51,58 | — | 11,73 / 41,80 | — | 10,76 / 19,20 |
| TTFT p50 / p95 (s) | 0,34 / 0,83 | 0,37 / 1,12 | — | 0,27 / 0,78 | — | 0,15 / 0,34 |
| Request/s (từng câu) | 0,0253 | 0,0380 | 0,0393 | 0,0825 | 0,0842 | 0,1055 |
| Request/giờ | 91 | 137 | 142 | 297 | 303 | 380 |
| Giờ máy / 1 triệu request | 10.986 | 7.318 | 7.059 | 3.368 | 3.300 | 2.632 |
| USD / 1 triệu, thuê máy | 7.844 | 5.225 | 5.040 | 2.405 | 2.356 | 1.879 |
| USD / 1 triệu, giá API | 333 | 193 | 187 | 50 | 47 | 22 |
| Giảm thời gian máy | — | 33,4% [25,7, 41,4] | 35,7% | 69,3% [63,7, 74,4] | 70,0% | 76,0% |
| Giảm tiền API | — | 42,1% [32,8, 52,0] | 43,8% | 85,1% [78,9, 90,2] | 85,8% | 93,3% |
| Nhanh hơn (lần) | 1 | 1,50 [1,35, 1,71] | 1,56 | 3,26 [2,76, 3,91] | 3,33 | 4,17 |

Router chiếm 0,6% độ trễ ở mức 50%.

Chất lượng:

| | Hết Strong | Router 50% | Router 25% | Hết Small |
| --- | --- | --- | --- | --- |
| Điểm trung bình | 3,48 [3,30, 3,65] | 2,96 [2,72, 3,20] | 2,38 [2,16, 2,62] | 2,31 [2,09, 2,55] |
| So với Strong | 100% | 85,1% [79,8, 90,0] | 68,4% [62,5, 74,2] | 66,4% [60,3, 72,3] |
| Điểm ≥ 4 / điểm ≤ 2 | 53% / 11% | 39% / 34% | 21% / 59% | 20% / 62% |
| Ngẫu nhiên cùng tỉ lệ | — | 2,93 | 2,40 | — |
| Router − ngẫu nhiên | — | +0,03 [−0,08, 0,14] | −0,02 [−0,09, 0,04] | — |

- Strong hơn / hoà / kém Small ở 69 / 26 / 5 câu; chênh trung bình 1,17 [0,95, 1,40].
- **APGR trên câu chat 0,491 [0,43, 0,54]**, CPT(50%) 47%, CPT(80%) 81% (random ≈ 0,50, 50%, 80%). Tương quan giữa `P` và mức Strong hơn Small: −0,054.
- Ở mức 50%: 17 / 47 câu gửi Small là câu Strong hơn từ 2 điểm; 17 / 53 câu gửi Strong là câu Small không kém.
- Tiếng Việt: Small 2,03, Strong 3,17, router 2,80, ngẫu nhiên 2,65. Tiếng Anh: 2,46, 3,65, 3,05, 3,08.

Đối chiếu trên 3.964 câu trắc nghiệm tiếng Việt (cùng 2 model, cùng router; Small 0,337, Strong 0,475, APGR 0,686), gọi Strong đúng tỉ lệ ghi ở cột đầu:

| Tỉ lệ Strong | Độ đúng router (ngẫu nhiên) | So với Strong (ngẫu nhiên) | Router − ngẫu nhiên |
| --- | --- | --- | --- |
| 25% | 0,387 (0,371) | 81,6% (78,2%) | +0,016 [0,008, 0,025] |
| 50% | 0,450 (0,406) | 94,7% (85,5%) | +0,044 [0,035, 0,053] |
| 53% | 0,457 (0,410) | 96,3% (86,3%) | +0,047 [0,037, 0,056] |
| 75% | 0,476 (0,440) | 100,2% (92,7%) | +0,035 [0,028, 0,043] |

**Tải 4 người dùng cùng lúc** (30 câu đầu, vòng kín: mỗi người gửi câu mới ngay khi có trả lời; mỗi cách chạy một lần, 16:10–16:48; `OLLAMA_NUM_PARALLEL=1` nên mỗi model xử lý từng câu, câu sau xếp hàng):

| | Hết Strong | Router 50% | Router 25% |
| --- | --- | --- | --- |
| Tỉ lệ Strong thật (30 câu này) | 100% | 47% | 7% |
| Tổng thời gian | 1.203 s | 676 s | 359 s |
| Request/s | 0,0249 | 0,0444 | 0,0835 |
| Token/s cả hệ thống | 10,1 | 14,4 | 24,0 |
| Trễ trung bình (s, gồm chờ) | 152,5 | 81,1 | 46,6 |
| Trễ p50 / p95 (s) | 163,4 / 201,2 | 53,8 / 194,5 | 42,6 / 87,4 |
| TTFT p50 / p95 (s) | 122,7 / 153,2 | 30,6 / 151,9 | 29,8 / 63,3 |
| Giờ máy / 1 triệu request | 11.138 | 6.262 | 3.328 |
| USD / 1 triệu, thuê máy | 7.953 | 4.471 | 2.376 |
| Router trung bình / p50 / p95 (ms) | — | 665 / 286 / 2.028 | 395 / 271 / 909 |

- Router 50% phục vụ nhanh gấp 1,78 lần gửi hết Strong (giảm 44% thời gian máy); router 25% gấp 3,35 lần (giảm 70%).
- Không đo tải cho cách chọn ngẫu nhiên. Theo số chạy từng câu trên cùng 30 câu: hết Strong 1.216 s, router 50% 735 s, ngẫu nhiên cùng 47% Strong 733 s; router 25% 385 s, ngẫu nhiên cùng 7% 370 s.
- Chạy tải so với chạy từng câu: router 50% ngắn hơn 8% (676 so với 735 s) vì 2 model chạy song song được, nhưng tranh CPU: Strong từ 10,2 còn 8,4 token/s.
- Vài script phân tích ngắn chạy trên cùng máy khoảng 16:24–16:32, có thể làm số hết Strong và đầu lượt router 50% chậm đi một chút.

#### Nhận xét

- Khoản tiết kiệm đến từ việc gọi Strong ít hơn, không phải từ việc chọn đúng câu: ngẫu nhiên cùng tỉ lệ tiết kiệm tương đương và giữ chất lượng tương đương.
- **Router có ích với câu đề thi, chưa có ích với câu chat.** Giải thích hợp lý nhất là dữ liệu fit chỉ có câu đề thi, khớp với kết quả giấu bộ (2026-12-29, 2026-12-30); mục này không kiểm chứng riêng nguyên nhân.
- Thanh trượt lệch trên câu chat: mức 25% chỉ gửi 8% cho Strong, mức 50% gửi 53%.

#### Hạn chế và việc tiếp theo

- Chỉ 100 câu, một người chấm là một LLM; che tên không hoàn hảo (văn phong khác nhau, vài câu gemma tự nhận là của Google, câu bị cắt có đánh dấu). Cần người chấm lại khoảng 30 câu.
- Trả lời câu hỏi tiếng Việt bằng tiếng Anh bị trừ điểm; llama3 hay mắc lỗi này.
- Đo tải chỉ có 30 câu, một lần chạy, không có CI; tỉ lệ Strong 47% khác mức 53% của đủ 100 câu, nên không ghép thẳng với điểm chất lượng ở trên.
- Giới hạn 512 token làm chi phí Strong thấp hơn thực tế. Giá API là minh hoạ: giá của Llama 70B gán cho số token của `llama3:8b`.
- Tiếp: thêm dữ liệu chat có chấm điểm vào tập fit rồi đo lại trên câu chat khác.

### 2026-12-31 — Đo thêm chỉ số trên tập test: router hơn random, nhưng phần lớn nhờ nhận ra bộ câu hỏi

#### Mục tiêu / vấn đề cần giải

APGR và CPT chưa cho biết router hơn một quy tắc đơn giản bao nhiêu, `P` có đáng tin không, và cả hệ thống 3 vai trò chạy ra sao. Làm luôn mốc "trung bình theo bộ" còn nợ
(ROADMAP, giai đoạn 1).

#### Thay đổi

Không đổi code, config hay router.

#### Quy trình chạy

`python -m llmrouter evaluate --config configs/experiments/sw_ranking_embedllm_tuned.yaml`: mọi `summary.json` giống hệt lần trước, `p_strong` lệch tối đa 4e-8 (kiểm trên cặp tier 5/2).
Phần còn lại là script tạm, **tính ngoài CLI**, đọc `per_question.parquet` của `sw_ranking_tuned_m3` và `matrix_factorization_tuned_m3`. Test EmbedLLM, 3.317 câu
(loại 114), train EmbedLLM, bge-m3. CI 95% bootstrap theo câu (1.000 lần cho APGR và hệ thống, 300 lần cho các chỉ số khác). α lấy từ val.

- **Trung bình theo bộ**: điểm của câu = mức Strong hơn Small trung bình của bộ đó trên train. Mốc này được biết tên bộ, điều không có khi chạy thật.
- **APGR trong bộ**: gọi Strong cùng một tỉ lệ trong mỗi bộ rồi cộng lại, nên không được điểm nhờ nhận ra bộ. Random = 0,50.
- **Tỉ lệ gọi để đạt 90%**: phần câu phải gửi Strong để độ đúng đạt 90% của "gửi hết cho Strong".

#### Sự cố

Không có.

#### Kết quả

| | tier 5 / 2 | tier 5 / 3 | tier 4 / 1 | Llama-3 70B / 8B |
| --- | --- | --- | --- | --- |
| APGR, SW | 0,679 [0,666, 0,692] | 0,682 [0,665, 0,699] | 0,721 [0,707, 0,734] | 0,623 [0,589, 0,657] |
| APGR, MF | 0,666 | 0,665 | 0,715 | 0,636 |
| APGR, trung bình theo bộ | 0,677 | 0,674 | 0,692 | 0,615 |
| APGR, oracle | 0,926 | 0,995 | 0,963 | 1,270 |
| SW − trung bình theo bộ | +0,002 [−0,009, 0,014] | +0,008 [−0,007, 0,023] | **+0,029 [0,016, 0,041]** | +0,007 [−0,029, 0,048] |
| SW − MF | +0,013 [0,004, 0,023] | +0,017 [0,004, 0,030] | +0,006 [−0,002, 0,013] | −0,013 [−0,039, 0,016] |
| APGR trong bộ, SW | 0,558 [0,545, 0,572] | 0,569 [0,552, 0,585] | 0,606 [0,592, 0,619] | 0,556 [0,513, 0,597] |
| APGR trong bộ, MF | 0,533 | 0,540 | 0,596 | 0,585 |
| CPT(50%) / CPT(80%), SW | 29,6% / 52,4% | 29,3% / 53,2% | 23,0% / 46,8% | 37,2% / 60,9% |
| Gọi Strong để đạt 90%, SW (random) | 46,2% (73,0%) | 37,2% (61,6%) | 44,8% (78,3%) | 37,2% (49,9%) |
| Thanh trượt 25% / 50%: Strong thật, SW | 24,1% / 49,5% | 23,4% / 50,0% | 23,0% / 50,9% | 24,9% / 50,8% |
| Độ đúng ở 50%, SW (random cùng tỉ lệ) | 0,500 (0,443) | 0,512 (0,474) | 0,425 (0,355) | 0,562 (0,540) |
| Sai số hiệu chỉnh của `P` (ECE, 10 nhóm), SW / MF | 0,007 / 0,014 | 0,003 / 0,011 | 0,010 / 0,013 | 0,016 / 0,013 |

Random: APGR ≈ 0,50, CPT(50%) ≈ 50%, CPT(80%) ≈ 80%. Oracle có thể vượt 1 vì có câu Small đúng mà Strong sai.

Llama-3 70B/8B, thanh trượt 50%: trong 587 câu chỉ Strong đúng, SW gửi nhầm 36,8% cho Small (random 49,2%); 78,0% lượt gọi Strong không giúp thêm gì (random 82,3%).

**Cả hệ thống 3 vai trò** (Strong = Llama-3-70B-Instruct, Small = Llama-3-8B-Instruct, Math = model toán đúng nhiều nhất trên câu toán của val trong 10 model toán:
`kyujinpy/Sakura-SOLRCA-Math-Instruct-DPO-v1`):

| Cách chạy | Gọi Strong | Độ đúng |
| --- | --- | --- |
| Gửi hết cho Small | 0% | 0,479 |
| Chỉ dùng cổng toán (Math + Small) | 0% | 0,477 |
| 3 vai trò, thanh trượt 25% | 18,8% | 0,513 (random cùng tỉ lệ 0,498) |
| 3 vai trò, thanh trượt 50% | 39,7% | 0,541 (random cùng tỉ lệ 0,521) |
| 2 vai trò, cùng 39,7% Strong | 39,7% | 0,544 |
| Gửi hết cho Strong | 100% | 0,599 |

3 vai trò ở 50% hơn random +0,020 [0,014, 0,027], PGR hệ thống 0,527 [0,466, 0,597], đạt 90,4% chất lượng Strong. So với 2 vai trò cùng số lượt Strong: −0,002 [−0,010, 0,006].
Cổng toán trên 3.317 câu này: precision 0,945, recall 0,992. Trên 656 câu toán: Math 0,312, Small 0,325, Strong 0,485; Math − Small −0,013 [−0,048, 0,023].

Độ trễ của router (embed + chấm một câu, CPU, máy đang chạy việc khác): trung vị 279 ms, p95 893 ms; gần như toàn bộ là embed (273 ms).

#### Nhận xét

- SW hơn random rõ ở cả 4 cặp, nhưng **ở 3 cặp chỉ ngang mốc trung bình theo bộ**. Phần lớn điểm gộp đến từ việc nhận ra loại câu.
- Trong từng bộ, SW vẫn hơn random ở cả 4 cặp (CI không chứa 0,50): router có phân biệt câu khó và dễ, nhưng yếu.
- `P` được hiệu chỉnh tốt và thanh trượt đúng với câu cùng loại: điểm mạnh nên đưa vào báo cáo.
- Mục tiêu "90% chất lượng Strong với ≤ 50% lượt gọi" đạt ở cả 4 cặp, nhưng với Llama-3 70B/8B thì random cũng đạt (49,9%), nên không đủ để chứng minh router tốt.
- **Cổng toán nhận câu toán rất đúng, nhưng vai trò Math chưa có lợi về độ đúng**: các model toán trong EmbedLLM không hơn Llama-3-8B-Instruct trên val.

#### Hạn chế và việc tiếp theo

Model trong EmbedLLM là đời cũ, và nhãn ASDiv đáng ngờ (Llama-3-70B-Instruct chỉ đúng 0,11), nên kết luận về Math cần đo lại với model toán thật sẽ dùng. Chưa có chi phí theo giá token.
Độ trễ cần đo lại khi máy rảnh.

### 2026-12-31 — Thêm 4.063 câu tiếng Việt có câu trả lời thật rồi tinh chỉnh lại: tăng nhẹ, chưa đủ để kết luận

#### Mục tiêu / vấn đề cần giải

Mục trước cho thấy thêm khoảng 772 câu VMLU tăng 0,017 APGR nhưng CI chứa 0. Thêm nhiều câu tự host hơn và chỉnh lại siêu tham số thì có chứng minh được
router tốt lên không?

#### Thay đổi

Không đổi code, config hay router. Dữ liệu mới nằm ở `data/local_eval/vi_exams/` (không commit), không đi qua `data/sources/`.

#### Quy trình chạy

Script tạm, **tính ngoài CLI**, 0 USD. Câu hỏi: phần tiếng Việt của EXAMS (2.181), M3Exam (1.508) và INCLUDE (374), bỏ môn toán, câu cần hình/Atlat và câu trùng.
`gemma:2b` (tier 1) và `llama3:8b` (tier 4) trả lời trên CPU, temperature 0, tối đa 48 token; riêng `llama3:8b` mất khoảng 2 giờ. Bỏ 99 câu gần trùng VMLU
(cosine ≥ 0,95), không câu nào gần trùng train EmbedLLM, còn 3.964 câu để chấm. 966 câu VMLU chỉ nằm trong dữ liệu fit.

Cách đo chốt trước khi hỏi model (`PROTOCOL.txt`): kiểm chéo lồng nhau 5 × 5 phần, 3 seed; lưới `gamma` {10, 100, 1e4, 1e6} × `top_k` {50, 100, 300, 1000} ×
trọng số câu tự host {1, 3, 10}. Chỉ số chính: APGR (gộp, tinh chỉnh) − APGR (chỉ EmbedLLM, tinh chỉnh). Chỉ nói "có cải thiện" khi đạt **cả hai**:

1. CI 95% bootstrap ghép cặp theo câu (1.000 lần) không chứa 0.
2. Hiệu lớn hơn phân vị 95% của chính hiệu đó khi nhãn là ngẫu nhiên (24 lần): **+0,048**. Tiêu chí này thêm lúc `llama3:8b` mới trả lời khoảng 320 câu và chưa
   tính điểm nào, vì CI bootstrap không tính độ dao động của dữ liệu fit.

#### Sự cố

161 câu của `llama3:8b` (4%, chủ yếu vật lý) không tách được đáp án: các câu xem thử đều là model giải từng bước và bị cắt ở 48 token. Tính là sai, đúng như đã chốt.

#### Kết quả

Trên 3.964 câu: `gemma:2b` đúng 0,337, `llama3:8b` đúng 0,475, hai model khác nhau ở 38,9% số câu. Cặp tier 4/1:

| Dữ liệu fit | APGR [CI 95%] | CPT(50%) | CPT(80%) | Độ đúng khi gọi Strong 50% |
| --- | --- | --- | --- | --- |
| Random | 0,500 | 50,0% | 79,9% | 0,406 |
| Chỉ EmbedLLM, `gamma = 100`, `top_k = 100` (router hiện tại) | 0,683 [0,642, 0,734] | 32,2% | 48,5% | 0,449 |
| Chỉ EmbedLLM, tinh chỉnh | 0,686 [0,644, 0,734] | 31,0% | 49,6% | 0,448 |
| Gộp, siêu tham số hiện tại | 0,705 [0,661, 0,751] | 28,5% | 48,0% | 0,452 |
| Gộp, tinh chỉnh | 0,717 [0,675, 0,768] | 27,2% | 46,3% | 0,454 |

| Hiệu APGR | Giá trị [CI 95%] | Mốc nhãn ngẫu nhiên |
| --- | --- | --- |
| **Chính: gộp tinh chỉnh − EmbedLLM tinh chỉnh** | **+0,031 [0,007, 0,061]** | +0,048 (3 / 24 lần ngẫu nhiên đạt từ +0,031 trở lên) |
| Gộp tinh chỉnh − router hiện tại | +0,034 [0,008, 0,065] | +0,047 |
| Gộp, siêu tham số hiện tại − router hiện tại | +0,022 [−0,011, 0,054] | — |
| EmbedLLM tinh chỉnh − router hiện tại | +0,003 [−0,008, 0,014] | — |

APGR theo nguồn (router hiện tại → gộp tinh chỉnh): EXAMS 0,766 → 0,791; M3Exam 0,602 → 0,653; INCLUDE 0,479 → 0,557.

Thêm dần câu mới, siêu tham số hiện tại, không có VMLU: 0 câu 0,683; 250 câu 0,690; 500 câu 0,694; 1.000 câu 0,698; 2.000 câu 0,694; khoảng 3.171 câu 0,705.

APGR trên val tiếng Anh (4/1, 5/2, 5/3): router hiện tại 0,703 / 0,658 / 0,648; gộp tinh chỉnh 0,702 / 0,659 / 0,647.

Tính thêm sau khi đã xem kết quả, chỉ để tham khảo: bỏ 161 câu không tách được đáp án thì hiệu chính là +0,037 [0,012, 0,062] (300 lần bootstrap), vẫn dưới +0,048.

Thời gian trả lời một câu trắc nghiệm (4.063 câu, tối đa 48 token, dừng sớm khi đã có đáp án, Ollama trên CPU): gemma trung bình 0,64 s, trung vị 0,60 s, p95 0,98 s; llama3 1,87 / 1,48 / 4,30 s.

#### Nhận xét

- **Đạt tiêu chí 1, không đạt tiêu chí 2, nên chưa chứng minh được cải thiện.** Dấu hiệu nghiêng về có tăng: cả 3 seed đều dương (+0,024 đến +0,035) và cả 3 nguồn đều tăng.
- Mức tăng nếu có thật cũng nhỏ: gọi Strong 50% thì đúng thêm khoảng 0,6 điểm phần trăm.
- Điều rõ hơn là router hiện tại, chỉ học từ EmbedLLM (đề tiếng Anh), đã xếp hạng câu Việt mới tốt hơn random: 0,683 so với 0,500. Riêng INCLUDE thì ngang random.
- Tinh chỉnh gần như chỉ có tác dụng khi có dữ liệu mới, và thường chọn biên của lưới (`gamma = 1e6`, `top_k = 1000`, 9 / 15 lần).

#### Hạn chế và việc tiếp theo

Mốc ngẫu nhiên chỉ có 24 lần và dùng 1 seed mỗi lần, trong khi lần chấm thật dùng 3 seed, nên có thể hơi khắt khe. Toàn bộ là đề thi trắc nghiệm, chưa có câu chat; mới một cặp model.
Giới hạn 48 token làm `llama3:8b` bị thiệt ở câu tính toán. Không đổi router của app. Bộ câu này đã được xem điểm, nên muốn kiểm lại phải dùng câu mới.

### 2026-12-31 — Fit bằng EmbedLLM, bằng câu tự host, hay gộp cả hai? (VMLU)

#### Mục tiêu / vấn đề cần giải

Nếu câu hỏi đáp thật từ hai model đang host giúp được router thì có cần EmbedLLM nữa không? Các mục trước chỉ thử "thêm vào EmbedLLM", chưa thử fit
chỉ bằng dữ liệu tự host.

#### Thay đổi

Không đổi code, config hay router.

#### Quy trình chạy

Script tạm, **tính ngoài CLI**, 68 giây trên CPU, 0 USD, không gọi lại model. Dùng 966 câu VMLU không phải toán đã có câu trả lời của `gemma:2b` (tier 1) và
`llama3:8b` (tier 4) (mục VMLU 2026-12-30). SW, bge-m3, `gamma = 100`, `top_k = 100`, không chỉnh lại. Cách đo chốt trước khi chạy: kiểm chéo 5 phần,
10 seed, câu gần trùng (cosine ≥ 0,95) nằm cùng một phần; chỉ số chính là hiệu APGR giữa gộp và chỉ EmbedLLM; CI bootstrap ghép cặp theo câu, 1.000 lần.
Không dùng test EmbedLLM.

#### Sự cố

Không có.

#### Kết quả

Chấm trên VMLU, cặp tier 4/1. Random: APGR 0,497, CPT(50%) 49,3%, CPT(80%) 79,3%.

| Dữ liệu fit | APGR [CI 95%] | CPT(50%) | CPT(80%) | Hiệu APGR so với chỉ EmbedLLM [CI 95%] |
| --- | --- | --- | --- | --- |
| Chỉ EmbedLLM (26.337 câu) | 0,577 [0,513, 0,650] | 41,8% | 66,8% | — |
| Chỉ VMLU, 100 câu | 0,510 [0,490, 0,532] | 48,5% | 78,2% | −0,067 [−0,138, −0,006] |
| Chỉ VMLU, 300 câu | 0,526 [0,490, 0,566] | 45,9% | 74,6% | −0,051 [−0,113, 0,008] |
| Chỉ VMLU, 500 câu | 0,527 [0,481, 0,579] | 45,1% | 76,1% | −0,050 [−0,117, 0,018] |
| Chỉ VMLU, khoảng 772 câu | 0,542 [0,490, 0,603] | 44,6% | 74,2% | −0,035 [−0,104, 0,037] |
| Gộp, thêm 100 câu | 0,578 [0,517, 0,653] | 41,7% | 65,4% | +0,001 [−0,004, 0,012] |
| Gộp, thêm 300 câu | 0,583 [0,524, 0,660] | 40,4% | 65,1% | +0,006 [−0,003, 0,023] |
| Gộp, thêm 500 câu | 0,590 [0,531, 0,662] | 38,9% | 65,1% | +0,013 [−0,003, 0,036] |
| Gộp, thêm khoảng 772 câu | 0,593 [0,533, 0,670] | 36,4% | 64,9% | +0,017 [−0,006, 0,051] |

Gộp so với chỉ VMLU (772 câu): +0,052 [−0,003, 0,116]. Độ chính xác khi gọi Strong 50% (α lấy từ các phần VMLU còn lại): chỉ EmbedLLM 0,458, chỉ VMLU 0,449,
gộp 0,464, random 0,440.

APGR trên val tiếng Anh không phải toán (2.478 câu), fit với toàn bộ 966 câu VMLU:

| Dữ liệu fit | tier 4/1 | tier 5/2 | tier 5/3 |
| --- | --- | --- | --- |
| Chỉ EmbedLLM | 0,703 | 0,658 | 0,648 |
| Chỉ VMLU | 0,575 | 0,498 | 0,504 |
| Gộp | 0,704 | 0,659 | 0,649 |
| Random | 0,503 | 0,500 | 0,499 |

#### Nhận xét

- Thêm càng nhiều câu thì ước lượng càng cao (+0,001 → +0,006 → +0,013 → +0,017), nhưng mọi CI đều chứa 0: là dấu hiệu cải thiện, chưa phải bằng chứng.
- Chỉ dùng dữ liệu tự host thì CI còn chứa 0,50, và không xếp hạng được cặp tier 5/2, 5/3 vì không có nhãn nào của các tier đó.
- Mức tăng nhỏ hơn số +0,025 của lần đo trước. Lần này câu gần trùng không bị chia ra hai phía, và dùng 10 seed thay vì 3.

#### Hạn chế và việc tiếp theo

Chỉ 409 / 966 câu phân biệt được hai model nên CI rộng. VMLU là đề thi trắc nghiệm, không phải câu chat; mới một cặp model. Bộ câu này đã được xem ở các mục trước,
nên đây không phải phép thử hoàn toàn độc lập.

### 2026-12-30 — Cùng một câu hỏi bằng tiếng Anh và tiếng Việt: router chấm gần như nhau

#### Mục tiêu / vấn đề cần giải

Các mục trước cho rằng thanh trượt lệch trên VMLU là do ngôn ngữ. Kiểm lại bằng câu song ngữ.

#### Thay đổi

Không đổi code hay config.

#### Quy trình chạy

Script tạm, **tính ngoài CLI**. 200 câu MMLU không phải toán trong tập val, ghép với bản tiếng Việt của `CohereLabs/Global-MMLU` theo nội dung câu; hai bản cùng
định dạng. Chấm bằng `sw_ranking_tuned_m3`, cặp tier 4/1. Khoảng 2 phút.

#### Sự cố

Không có.

#### Kết quả

| | Tiếng Anh | Tiếng Việt |
| --- | --- | --- |
| `P` trung bình | 0,666 | 0,661 |
| Lên Strong, thanh trượt 25% | 46,5% | 46,0% |
| Lên Strong, thanh trượt 50% | 73,5% | 72,5% |

Cosine giữa hai bản của cùng một câu 0,829, giữa hai câu khác nhau 0,381; 200/200 câu Việt có bản Anh của nó là câu gần nhất. Tương quan hạng của `P` 0,927; cùng
vai trò ở 88,5% câu (thanh trượt 25%) và 97,0% (50%). Trung bình 62 / 100 láng giềng trùng nhau.

#### Nhận xét

- **Sửa kết luận trước**: thanh trượt lệch trên VMLU không phải do tiếng Việt. Câu MMLU tiếng Anh cũng lệch như vậy (25% thành 46,5%). Nguyên nhân hợp lý hơn là
  loại câu: đề thi kiến thức được chấm cao hơn trung bình của tập tham chiếu.
- Router không thấy khác biệt ngôn ngữ, nên cũng không biết nếu lợi thế thật của Strong thay đổi theo ngôn ngữ.

#### Hạn chế và việc tiếp theo

Chỉ thử một loại câu (MMLU), 200 câu, chỉ với bge-m3. α nên lấy từ câu giống câu người dùng thật sự hỏi, không phải chỉ từ "câu tiếng Việt".

### 2026-12-30 — Thử nhanh: độ giống nhau có học từ dữ liệu train

#### Mục tiêu / vấn đề cần giải

`gamma`, `top_k`, số tier và `tie_policy` đã chọn xong. Embedding đo giống nhau về chủ đề, không phải về độ khó: thử thêm phần độ khó vào độ giống nhau.

#### Thay đổi

Không đổi code hay config.

#### Quy trình chạy

Script tạm, **tính ngoài CLI**, bge-m3, `gamma = 100`, `top_k = 100`, 26.337 câu train, 3.170 câu val, không dùng test. Hồi quy ridge từ embedding ra độ chính xác của
5 tier (chỉ trên train; `lambda = 1`, chọn trên 3.000 câu train giữ lại, nằm ở mép dưới của lưới). Chiếu câu hỏi theo hệ số đó rồi trừ
`c × khoảng cách²` vào cosine khi tìm láng giềng; phần Bradley-Terry giữ nguyên. Giấu bộ: cả ridge lẫn SW không thấy bộ đó. VMLU: 966 câu không
phải toán, cặp tier 4/1, không câu tiếng Việt nào trong train. Khoảng 90 giây.

#### Sự cố

Không có.

#### Kết quả

APGR và hiệu so với SW hiện tại [CI bootstrap 95%, 300 lần]; val và giấu bộ là trung bình 3 cặp tier 4/1, 5/2, 5/3. Random theo định nghĩa ≈ 0,50; chưa tính CPT:

| Cách | Val, câu đã gặp | Giấu bộ | VMLU |
| --- | --- | --- | --- |
| SW hiện tại | 0,686 | 0,521 | 0,577 |
| SW + học, `c = 0,05` | 0,697, +0,011 [0,006, 0,016] | 0,518, −0,003 [−0,011, 0,005] | 0,628, +0,051 [0,008, 0,101] |
| SW + học, `c = 0,15` | 0,697, +0,011 [0,005, 0,016] | 0,514, −0,007 [−0,017, 0,002] | 0,635, +0,059 [0,008, 0,121] |
| Chỉ mô hình tuyến tính | 0,679, −0,007 [−0,014, 0,001] | 0,508, −0,013 [−0,023, −0,001] | 0,618, +0,041 [−0,013, 0,102] |
| Trung bình SW và tuyến tính | 0,691, +0,004 [0,000, 0,008] | 0,521, 0,000 [−0,007, 0,006] | 0,610, +0,033 [0,006, 0,073] |

Kết hợp với câu tiếng Việt (VMLU 966 câu, chia 5 phần, 3 seed; `c = 0,05`; ngưỡng tiếng Việt lấy phân vị trên các phần còn lại):

| Độ giống nhau | Thêm khoảng 772 câu Việt vào fit | APGR VMLU, hiệu so với hiện tại [CI 95%] | α tiếng Việt, 25%: lên Strong / đúng | α tiếng Việt, 50%: lên Strong / đúng |
| --- | --- | --- | --- | --- |
| hiện tại | không | 0,577 | 24,9% / 0,402 | 50,1% / 0,458 |
| hiện tại | có | 0,602, +0,025 [−0,001, 0,060] | 25,4% / 0,412 | 50,0% / 0,472 |
| có học | không | 0,628, +0,051 [0,014, 0,106] | 24,9% / 0,416 | 49,6% / 0,480 |
| có học | có | 0,627, +0,050 [0,005, 0,108] | 25,2% / 0,413 | 50,0% / 0,480 |

Random cùng tỷ lệ: 0,393 ở 25%, 0,439 ở 50%. Khi đã có độ giống nhau có học, thêm câu tiếng Việt vào fit không tăng gì: −0,001 [−0,021, 0,014].

#### Nhận xét

- Vẫn là SW Ranking, chỉ đổi cách tìm láng giềng; hơn cả SW hiện tại lẫn mô hình tuyến tính đứng riêng trên val.
- Mức tăng trên VMLU lớn hơn mức tăng khi thêm 772 câu tiếng Việt (+0,025), mà không cần gán nhãn thêm.
- Không giúp loại câu bị giấu: vấn đề loại câu mới vẫn còn.
- Câu VMLU có ích rõ nhất ở bước hiệu chỉnh α cho loại câu đề thi (25% trên thanh trượt cho đúng khoảng 25%), không phải ở dữ liệu fit.

#### Hạn chế và việc tiếp theo

CI trên VMLU rộng. Thử nhanh nhiều cách trên cùng val nên số có thể lạc quan. Tiếp: cài thành tham số của `sw_ranking` kèm test, quét `c` và `lambda` trên val,
rồi mới chấm test một lần.

### 2026-12-30 — Tiếng Việt (VMLU): Strong hơn Small, nhưng router không gửi câu nào lên Strong

#### Mục tiêu / vấn đề cần giải

Mục mô phỏng bên dưới để ngỏ: `llama3:8b` có hơn `gemma:2b` ở tiếng Việt không, và thêm câu tiếng Việt vào dữ liệu fit có đáng không.

#### Thay đổi

Không đổi code, config hay router. Câu hỏi và câu trả lời thô lưu ở `data/local_eval/vmlu/` (không commit).

#### Quy trình chạy

- Dữ liệu: `tridm/VMLU` trên Hugging Face (revision `9ed8d5ca`), toàn bộ câu có đáp án: 303 train + 744 validation, 58 môn. Phần test 9.833 câu
  không công bố đáp án.
- Hỏi `gemma:2b-instruct-q4_K_M` và `llama3:8b-instruct-q4_K_M` qua Ollama, `temperature = 0`, yêu cầu chỉ trả lời một chữ cái, tối đa 48 token.
  Không tìm được đáp án thì tính sai. Khoảng 35 phút trên CPU.
- 81 câu thuộc 5 môn toán, xác suất tách riêng vì dành cho vai trò Math; số định tuyến tính trên 966 câu còn lại.
- Thử thêm dữ liệu: chia 5 phần, thêm nhãn 2 model của 4 phần vào dữ liệu fit, chấm trên phần còn lại, 2 seed. Cài lại phép tính của router
  trong script tạm nên APGR gốc lệch nhẹ (0,546 so với 0,558 của router đã lưu). Tất cả **tính ngoài CLI**; không dùng test EmbedLLM.

#### Sự cố

- Lần thử 27 câu trước đó cho hai model bằng nhau (0,48): do mẫu quá nhỏ, số đầy đủ bác bỏ.
- `llama3` có 37 câu, `gemma` 3 câu không tách được đáp án, phần lớn là câu toán: model giải dài quá 48 token. Vì vậy điểm toán của
  `llama3` bị hạ thấp, không dùng để so hai model ở toán.

#### Kết quả

| Nhóm | Số câu | `gemma:2b` | `llama3:8b` | Chênh lệch [CI 95%] |
| --- | --- | --- | --- | --- |
| Không phải toán | 966 | 0,347 | 0,532 | +0,185 [0,146, 0,224] |
| STEM (trừ toán) | 302 | 0,338 | 0,543 | +0,205 [0,132, 0,275] |
| Khoa học xã hội | 184 | 0,359 | 0,543 | +0,185 [0,098, 0,272] |
| Nhân văn | 324 | 0,343 | 0,522 | +0,179 [0,111, 0,247] |
| Khác | 156 | 0,359 | 0,519 | +0,160 [0,064, 0,250] |
| Toán | 81 | 0,284 | 0,222 | −0,062 [−0,185, 0,062] |

Đoán mò 0,25. Trên câu không phải toán: chỉ `llama3` đúng 294, chỉ `gemma` đúng 115, cùng đúng 220, cùng sai 337.

Router đang có, cặp tier 4/1, 966 câu không phải toán (dữ liệu fit EmbedLLM):

| Router | APGR [CI 95%] | CPT(50%) | CPT(80%) | Random APGR |
| --- | --- | --- | --- | --- |
| `sw_ranking_tuned_small` | 0,558 [0,489, 0,624] | 0,406 | 0,726 | 0,497 |
| `sw_ranking_tuned_m3` | 0,576 [0,512, 0,652] | 0,412 | 0,666 | 0,497 |

Tỷ lệ câu tiếng Việt thực sự lên Strong và độ chính xác, khi α lấy từ tập tham chiếu tiếng Anh:

| Thanh trượt | bge-small: lên Strong | bge-small: đúng | bge-m3: lên Strong | bge-m3: đúng |
| --- | --- | --- | --- | --- |
| 10% | 0% | 0,347 | 19,3% | 0,396 |
| 25% (đang dùng) | 0,1% | 0,348 | 48,3% | 0,454 |
| 50% | 1,9% | 0,352 | 78,0% | 0,510 |
| 75% | 24,9% | 0,402 | 93,8% | 0,530 |
| 90% | 97,6% | 0,532 | 97,4% | 0,530 |

Thêm câu VMLU vào dữ liệu fit (bge-small; thanh trượt giữ 25%):

| Số câu thêm | APGR trên VMLU | Lên Strong | APGR val tiếng Anh | APGR gộp Anh + Việt |
| --- | --- | --- | --- | --- |
| 0 | 0,546 | 0,1% | 0,686 | 0,664 |
| 100 | 0,562 / 0,568 | 0% | 0,686 | 0,676 / 0,673 |
| 300 | 0,548 / 0,559 | 0,9% / 3,1% | 0,686 | 0,668 / 0,668 |
| khoảng 772 | 0,559 / 0,570 | 1,0% / 1,3% | 0,686 | 0,668 / 0,671 |

Làm lại với bge-m3 (`gamma = 100`, `top_k = 100`), trung bình 3 seed. Cột cuối là thay đổi của mức tăng độ chính xác so với random:

| Số câu thêm | APGR trên VMLU | Lên Strong | APGR val tiếng Anh | APGR gộp Anh + Việt | Thay đổi [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| 0 | 0,577 | 49,0% | 0,694 | 0,655 | — |
| 100 | 0,576 | 48,6% | 0,695 | 0,656 | +0,0003 [−0,0007, 0,0013] |
| 300 | 0,583 | 45,8% | 0,695 | 0,660 | +0,0016 [−0,0003, 0,0036] |
| khoảng 772 | 0,602 | 37,2% | 0,695 | 0,667 | +0,0041 [−0,0006, 0,0088] |

Cổng toán trên VMLU (nhãn theo tên môn, 81 câu toán): `gate_full_small` recall 0,259, precision 0,750; `gate_embedllm` (bge-m3) recall 0,790,
precision 0,552. Chưa chạy mốc `keyword`. Môn Lý, Hóa có câu tính toán nên precision theo tên môn có thể bị đánh giá thấp.

#### Nhận xét

- Cặp model hiện tại dùng được cho tiếng Việt: `llama3:8b` hơn `gemma:2b` ở mọi nhóm môn không phải toán.
- Với bge-small, `P` của câu tiếng Việt dồn vào khoảng hẹp (tứ phân vị 0,526–0,547), dưới α = 0,660, nên thanh trượt 25% gần như tắt Strong. Thêm
  gần 800 câu vẫn chỉ đưa khoảng 1% câu lên Strong.
- Với bge-m3 thì ngược lại: 25% trên thanh trượt thành 48% câu tiếng Việt. Độ chính xác tăng 0,348 → 0,454, chủ yếu do gọi Strong nhiều hơn;
  random với cùng 48,3% được 0,436. α không giữ đúng tỷ lệ trên VMLU ở cả hai embedder (với bge-m3 là do loại câu, không phải ngôn ngữ: xem mục câu song ngữ).
- Trong nội bộ câu tiếng Việt router chỉ hơn random ít. Mức tăng độ chính xác trung bình so với random: bge-small +0,011 [−0,002, 0,021],
  bge-m3 +0,014 [0,003, 0,025].
- Thêm dữ liệu: với bge-small gần như vô ích; với bge-m3 APGR tăng dần theo số câu và chưa chững ở 772 câu, thanh trượt cũng bớt lệch
  (49% → 37%, mục tiêu 25%), nhưng CI còn chứa 0. Vậy nên đổi embedder trước, gom thêm câu, rồi mới fit lại.

#### Hạn chế và việc tiếp theo

VMLU là đề thi trắc nghiệm, chưa đại diện cho câu chat. 86 / 966 câu có câu gần trùng (cosine ≥ 0,95 theo bge-small; 29 câu theo bge-m3), không loại, nên kết quả
thêm dữ liệu nếu lệch thì lệch theo hướng lạc quan. Tiếp: app đã chuyển sang cặp bge-m3 cùng ngày;
hiệu chỉnh α với tập tham chiếu có câu tiếng Việt (giai đoạn 4; đụng phần dùng chung nên cần kế hoạch và ADR).

### 2026-12-30 — Chuyển sang bge-m3: quét lại, đo test, giấu bộ

#### Mục tiêu / vấn đề cần giải

Câu hỏi thật sẽ có tiếng Việt, còn bge-small là model tiếng Anh. Chạy lại với bge-m3 (đa ngữ, embedder đã chọn trong thiết kế),
quét lại `gamma`, `top_k`, và xem đổi embedder có giúp với loại câu chưa gặp không.

#### Thay đổi

Config mới `sw_ranking_embedllm_sweep.yaml` (cùng lưới 7 × 7 với bge-small) và `sw_ranking_embedllm_tuned.yaml`. Không đổi code router.

#### Quy trình chạy

Embed 32.842 câu khác nhau (3,03 triệu token, 253 câu chạm mức cắt 512 token) trên CPU i7-13700: khoảng 95 phút, 0 USD, máy có chạy thêm
Ollama. Embed **ngoài CLI** bằng script tạm gọi đúng lớp embedder của dự án (3 tiến trình × 5 luồng, mỗi tiến trình khoảng 1,7–2,3 GB
RAM lúc đo), rồi ghép vào `data/cache/embeddings` dưới đúng khóa cache; 24 câu lấy ngẫu nhiên khớp với embed trực tiếp (cosine 1,0).

```bash
python -m llmrouter sweep --config configs/experiments/sw_ranking_embedllm_sweep.yaml
# fit, calibrate, evaluate cho sw_ranking_embedllm.yaml (mặc định) và sw_ranking_embedllm_tuned.yaml; fit, evaluate cho random_embedllm.yaml
# giấu bộ, với mỗi g trong 10 bộ: fit, calibrate, evaluate
python -m llmrouter <bước> --config configs/experiments/sw_ranking_embedllm_tuned.yaml --set "data.holdout_groups=[$g]" --set name=sw_ranking_tuned_m3_lobo_$g
```

#### Sự cố

Bộ lọc nhiễm chéo dùng cosine của embedder: bge-m3 loại 114 câu test, bge-small loại 297. Hai tập test khác nhau, nên so sánh giữa hai
embedder chỉ tính trên 3.130 câu chung (**ngoài CLI**).

#### Kết quả

Quét trên **val** (3.419 câu, loại 109), APGR trung bình 4 cặp:

| `gamma` \ `top_k` | null | 5000 | 1000 | 300 | 100 | 50 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 (mặc định) | 0,6523 | 0,6625 | 0,6801 | 0,6901 | 0,6933 | 0,6842 | 0,6809 |
| 1e2 | 0,6586 | 0,6679 | 0,6819 | 0,6910 | **0,6934** | 0,6864 | 0,6793 |
| 1e4 | 0,6699 | 0,6748 | 0,6864 | 0,6924 | 0,6926 | 0,6831 | 0,6754 |
| 1e6 | 0,6791 | 0,6805 | 0,6862 | 0,6882 | 0,6843 | 0,6771 | 0,6667 |
| 1e8 | 0,6770 | 0,6775 | 0,6789 | 0,6773 | 0,6740 | 0,6673 | 0,6583 |
| 1e12 | 0,6550 | 0,6549 | 0,6545 | 0,6540 | 0,6519 | 0,6483 | 0,6447 |
| 1e16 | 0,6382 | 0,6380 | 0,6380 | 0,6375 | 0,6373 | 0,6357 | 0,6317 |

**Test** của bge-m3, all 3.317 câu, fit trên EmbedLLM train, seed 0; APGR / CPT(50%) / CPT(80%), CI bootstrap ghép cặp 1.000 lần (ngoài CLI):

| Cặp | Tinh chỉnh | Mặc định | Random | Hiệu APGR [CI 95%] |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,721 / 23,0% / 46,8% | 0,676 / 25,2% / 54,0% | 0,501 / 49,8% / 79,6% | [+0,034, +0,054] |
| tier 5 / tier 2 | 0,679 / 29,6% / 52,4% | 0,642 / 33,2% / 56,6% | 0,500 / 49,8% / 79,9% | [+0,027, +0,047] |
| tier 5 / tier 3 | 0,682 / 29,3% / 53,2% | 0,640 / 33,4% / 58,5% | 0,501 / 49,6% / 79,8% | [+0,030, +0,056] |
| Llama-3 70B / 8B | 0,623 / 37,2% / 60,9% | 0,596 / 35,0% / 67,7% | 0,501 / 49,2% / 79,8% | [−0,001, +0,052] |

So hai embedder, đều tinh chỉnh, trên 3.130 câu test chung:

| Cặp | bge-m3 | bge-small | Random | Hiệu APGR [CI 95%] |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,719 / 23,4% / 47,7% | 0,696 / 25,2% / 51,1% | 0,503 / 49,3% / 79,5% | +0,023 [+0,015, +0,029] |
| tier 5 / tier 2 | 0,684 / 29,2% / 52,2% | 0,663 / 30,5% / 55,5% | 0,498 / 50,3% / 80,2% | +0,021 [+0,012, +0,028] |
| tier 5 / tier 3 | 0,683 / 29,2% / 53,2% | 0,664 / 31,3% / 56,9% | 0,496 / 50,5% / 80,4% | +0,019 [+0,007, +0,029] |
| Llama-3 70B / 8B | 0,613 / 38,1% / 60,6% | 0,596 / 40,6% / 65,2% | 0,497 / 50,2% / 79,8% | +0,017 [−0,009, +0,040] |

**Giấu bộ**, gộp trên cùng 3.130 câu, `P` đổi sang phân vị như mục 2026-12-29 (**ngoài CLI**; cách tính này cho lại số bge-small cũ, lệch
không quá 0,001):

| Cặp | bge-m3 | bge-small | Random | Hiệu APGR [CI 95%] |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,584 / 37,3% / 69,6% | 0,549 / 41,6% / 72,6% | 0,503 / 49,5% / 79,7% | +0,035 [+0,023, +0,048] |
| tier 5 / tier 2 | 0,529 / 44,4% / 74,8% | 0,534 / 44,7% / 74,4% | 0,502 / 49,8% / 79,9% | −0,005 [−0,016, +0,008] |
| tier 5 / tier 3 | 0,502 / 48,1% / 77,8% | 0,524 / 45,7% / 75,8% | 0,502 / 49,9% / 79,7% | −0,023 [−0,038, −0,007] |
| Llama-3 70B / 8B | 0,529 / 46,6% / 76,4% | 0,503 / 47,4% / 74,4% | 0,505 / 49,6% / 79,7% | +0,026 [−0,005, +0,061] |

α cho 50% Strong vẫn không chuyển được: khi giấu gsm8k, 1% câu của bộ này được gửi Strong (tier 5 / 2), như bge-small.

#### Nhận xét

1. Với loại câu đã gặp, bge-m3 tốt hơn bge-small một chút, có ý nghĩa ở 3 cặp tier.
2. Với loại câu chưa gặp, đổi embedder **không giải quyết được**: chỉ tier 4 / 1 khá hơn, tier 5 / 3 về mức random.
3. `gamma` từ 10 đến 1e4 với `top_k` 100–300 gần như ngang nhau (0,690–0,693); phần tăng chủ yếu đến từ `top_k`.

#### Hạn chế và việc tiếp theo

- EmbedLLM toàn tiếng Anh: chưa đo được phần Small / Strong với tiếng Việt.
- `gamma`, `top_k` chọn trên val có đủ 10 bộ, nên số giấu bộ hơi lạc quan. Một seed.
- Chưa chạy giấu bộ cho `logreg` và chưa thử router học độ khó của câu (họ IRT).

### 2026-12-30 — Thêm câu tự gán nhãn có giúp router không? (mô phỏng trên val)

#### Mục tiêu / vấn đề cần giải

Trước khi tự chạy câu hỏi bằng 2 model đang host để thêm dữ liệu fit, kiểm xem việc đó có đáng làm không.

#### Thay đổi

Không đổi code, config hay dữ liệu.

#### Quy trình chạy

Script tạm, **tính ngoài CLI**, bge-small, `gamma = 1e4`, `top_k = 100`, 2.335 câu val không phải toán (đã lọc nhiễm chéo, không dùng test). Tier giữ
nguyên. Giấu lần lượt 7 bộ khỏi dữ liệu fit rồi thêm lại N câu của bộ đó, nhãn chỉ từ `gemma-2b-it` (tier 1) và `Llama-3-8B-Instruct`
(tier 4) lấy sẵn trong EmbedLLM. Mỗi N chọn câu ngẫu nhiên một lần. CI bootstrap 200 lần theo câu val, không gồm sai số do chọn câu.

Thử thật: câu VMLU validation (tiếng Việt, trắc nghiệm) qua Ollama, chỉ trả lời một chữ cái.

#### Sự cố

Thử thật chạy cùng lúc với việc embed bge-m3 nên thời gian mỗi câu cao hơn lúc máy rảnh, và chỉ kịp 27 câu chung.

#### Kết quả

APGR val, dữ liệu cùng loại: 1.000 / 10.000 / 26.337 câu fit cho 0,669 / 0,680 / 0,685 (tier 4/1). Random theo định nghĩa ≈ 0,50 (không tính lại trên val).

| Thêm câu của bộ đã giấu | tier 4/1 (0,668 khi chưa thêm) | Llama-3 8B / gemma-2b (0,668 khi chưa thêm) |
| --- | --- | --- |
| 100 câu, nhãn 2 model | +0,002 [0,001, 0,003] | +0,003 [0,002, 0,004] |
| 300 câu, nhãn 2 model | +0,004 [0,003, 0,006] | +0,006 [0,004, 0,008] |
| 1.000 câu, nhãn 2 model | +0,009 [0,008, 0,011] | +0,012 [0,009, 0,015] |
| 300 câu, nhãn 102 model | +0,008 [0,006, 0,009] | +0,008 [0,006, 0,011] |
| toàn bộ bộ đó, nhãn 102 model | +0,018 [0,015, 0,020] | +0,018 [0,012, 0,022] |

Giấu mmlu (nửa số câu val): 0,603 → 0,611 (300 câu) → 0,634 (1.000 câu), tối đa 0,685; trong nội bộ mmlu 0,51 → 0,51 → 0,53, tối đa 0,58.

VMLU: 27 câu chung, cả hai model đúng 0,48 (đoán mò 0,25); chỉ Llama đúng 0,22, chỉ gemma đúng 0,22.

#### Nhận xét

- Lợi ích chủ yếu đến từ việc biết loại câu mới lợi bao nhiêu khi gọi Strong, không phải từ xếp hạng câu trong cùng loại.
- Với tiếng Việt chưa thấy `llama3:8b` hơn `gemma:2b`, nhưng 27 câu quá ít để kết luận. Nếu đúng là không hơn thì thêm dữ liệu cũng không giúp cặp này.

#### Hạn chế và việc tiếp theo

Mô phỏng dùng câu tiếng Anh. Đo hai model trên toàn bộ 1.047 câu VMLU có đáp án trước, rồi mới quyết định viết nguồn dữ liệu mới.

### 2026-12-29 — Giấu bộ (LOBO): router gần như chỉ hiệu quả với loại câu đã gặp

#### Mục tiêu / vấn đề cần giải

Vấn đề E và I: test cùng 10 bộ với train, nên APGR 0,60–0,70 có thể chủ yếu do nhận ra bộ quen. Giấu hẳn từng bộ khỏi
train và val rồi đo trên bộ đó ([ADR 0007](../../decisions/0007-embedllm-eval-protocols.md)).

#### Thay đổi

Không đổi code, config hay siêu tham số.

#### Quy trình chạy

Với mỗi `g` trong 10 bộ, bản tinh chỉnh (`fit`, `calibrate`, `evaluate`) và bản mặc định (`fit`, `evaluate`):

```bash
H="--set data.holdout_groups=[$g]"; S="--set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384"
python -m llmrouter <bước> --config configs/experiments/sw_ranking_embedllm_small_tuned.yaml $H --set name=sw_ranking_tuned_small_lobo_$g
python -m llmrouter <bước> --config configs/experiments/sw_ranking_embedllm.yaml $S $H --set name=sw_ranking_full_small_lobo_$g
```

Cùng 3 thí nghiệm của cổng toán ([`math_gate.md`](math_gate.md)): 56 lệnh, 2 luồng, khoảng 13 phút, CPU, 0 USD.

#### Sự cố

**Phép đo gộp chốt trong kế hoạch bị lệch.** Kế hoạch lấy `P` thô của mỗi câu từ lần chạy đã giấu bộ của câu đó rồi trộn
lại. Kết quả là 0,462 / 0,455 / 0,471 / 0,458 (bản mặc định 0,336 / 0,341 / 0,354 / 0,402), thấp hơn cả random. Nguyên
nhân: giấu một bộ mà Strong có lợi nhiều thì mức `P` chung của lần fit đó tụt xuống, nên thang `P` giữa 10 lần chạy lệch
ngược chiều với lợi ích thật; bản mặc định có `P` gần hằng số nên lệch nặng nhất. Đã thay bằng **phân vị của `P` so với các
câu test thuộc 9 bộ còn lại trong cùng lần chạy** (gần với cách α hoạt động). Cách sửa này chọn **sau khi** đã xem số thô.

#### Kết quả

APGR trên bộ bị giấu (bản tinh chỉnh, chép từ `summary.json`; CI 95% bootstrap 2.000 lần, tính ngoài CLI). Random 0,48–0,50
ở các ô có CI. Số trong ngoặc tròn là ô có khoảng cách Strong − Small dưới 0,1, không diễn giải (vấn đề J). Tier tính lại ở mỗi
lần chạy; giấu mmlu làm 19/102 model đổi tier, các bộ khác 0–4.

| Bộ bị giấu (số câu) | tier 4 / 1 | tier 5 / 2 | tier 5 / 3 | Llama-3 70B / 8B |
| --- | --- | --- | --- | --- |
| mmlu (14.015) | 0,530 [0,525, 0,535] | 0,505 [0,499, 0,510] | 0,503 [0,496, 0,509] | 0,483 [0,468, 0,498] |
| gpqa (5.666) | (0,672) | (0,498) | (0,500) | (0,423) |
| medmcqa (4.183) | 0,547 [0,531, 0,563] | 0,531 [0,520, 0,543] | 0,528 [0,515, 0,541] | 0,516 [0,483, 0,550] |
| mathqa (2.972) | 0,518 [0,490, 0,545] | 0,520 [0,500, 0,538] | 0,525 [0,503, 0,547] | 0,544 [0,505, 0,580] |
| asdiv (2.303) | (0,496) | (0,478) | (0,591) | (0,465) |
| social_iqa (1.930) | (0,785) | (0,135) | (−0,610) | không tính được |
| piqa (1.606) | 0,507 [0,486, 0,528] | (0,538) | (0,520) | (0,542) |
| gsm8k (1.319) | 0,483 [0,476, 0,491] | 0,498 [0,490, 0,505] | 0,501 [0,493, 0,510] | 0,536 [0,491, 0,582] |
| truthfulqa (814) | 0,475 [0,449, 0,498] | 0,510 [0,480, 0,542] | 0,527 [0,495, 0,562] | (0,597) |
| logiqa (651) | (0,582) | 0,535 [0,493, 0,579] | 0,542 [0,504, 0,591] | 0,591 [0,511, 0,684] |

Gộp trên 3.134 câu test gốc, cùng nhãn (**tính ngoài CLI**, `P` đổi sang phân vị). Mỗi ô APGR [CI 95%] / CPT(50%) / CPT(80%):

| Cặp | Tinh chỉnh, giấu bộ | Tinh chỉnh, không giấu | Mặc định, giấu bộ (APGR) | Random |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,549 [0,532, 0,565] / 41,6% / 72,6% | 0,696 / 25,2% / 51,2% | 0,521 [0,505, 0,540] | 0,503 / 49,4% / 79,5% |
| tier 5 / tier 2 | 0,535 [0,518, 0,550] / 44,7% / 74,4% | 0,663 / 30,5% / 55,5% | 0,515 [0,499, 0,532] | 0,499 / 50,2% / 80,1% |
| tier 5 / tier 3 | 0,525 [0,506, 0,544] / 45,6% / 75,8% | 0,664 / 31,1% / 56,9% | 0,531 [0,512, 0,550] | 0,497 / 50,4% / 80,3% |
| Llama-3 70B / 8B | 0,503 [0,465, 0,542] / 47,5% / 74,3% | 0,597 / 40,4% / 65,2% | 0,522 [0,484, 0,559] | 0,499 / 49,7% / 79,7% |

Bỏ mmlu khỏi phép gộp thì bản tinh chỉnh còn 0,499 / 0,503 / 0,489 / 0,491.

Ngưỡng α không chuyển sang bộ mới. α tính cho 50% Strong trên val của 9 bộ còn lại, tier 5 / 2, bản tinh chỉnh:

| Bộ bị giấu | Strong − Small | Tỉ lệ gửi Strong (đích 50%) |
| --- | --- | --- |
| gsm8k | 0,492 | 1% |
| mmlu | 0,291 | 85% |
| medmcqa | 0,252 | 80% |
| mathqa | 0,159 | 47% |
| truthfulqa | 0,150 | 69% |
| logiqa | 0,144 | 22% |
| piqa | 0,048 | 20% |
| gpqa | 0,027 | 77% |
| asdiv | 0,014 | 73% |
| social_iqa | 0,003 | 22% |

#### Nhận xét

1. **Phần lớn lợi thế mất khi gặp bộ mới.** Ở ba cặp tier, phần APGR vượt 0,5 giảm khoảng 75–85%. CI vẫn trên 0,5 nhưng phần
   còn lại rất nhỏ và phụ thuộc vào mmlu. Cặp Llama-3: không có bằng chứng hơn random.
2. **Trong bộ mới, router gần như không xếp hạng được câu**: các ô có CI đều trong khoảng 0,47–0,60, phần lớn 0,50–0,55.
3. **Đoán sai độ khó của bộ mới, đáng lo nhất là gsm8k**: Strong có lợi nhiều nhất nhưng chỉ khoảng 1% câu được gửi Strong. Khả
   năng là do các câu gần nhất thuộc mathqa và asdiv, nơi Strong ít lợi hơn; chưa kiểm trực tiếp.
4. Bản tinh chỉnh không thể hiện lợi thế nhất quán so với mặc định khi giấu bộ: APGR cao hơn ở 2 cặp, thấp hơn ở 2 cặp, chưa tính CI
   của hiệu. Mức tăng +0,025 đến +0,038 trên test thường là cho câu cùng loại với train.
5. Khi báo cáo phải nêu cả hai số: APGR trên test thường là cho **loại câu đã có trong train**.

#### Hạn chế và việc tiếp theo

- Phép gộp bằng phân vị là phân tích hậu kiểm; bảng theo từng bộ và bảng α không bị ảnh hưởng bởi lỗi thang `P`.
- `gamma`, `top_k` chọn trên val có đủ 10 bộ, nên số giấu bộ vẫn hơi lạc quan.
- Mới giấu bộ cho bge-small, một seed. Chưa giấu model (lomo).
- Tiếp: thêm dữ liệu đa dạng hơn hoặc câu gần với người dùng thật; dùng giấu bộ làm phép đo bắt buộc khi so với Matrix
  Factorization; cân nhắc báo "câu lạ" khi độ giống cao nhất với train thấp.

### 2026-12-29 — Đo cấu hình tinh chỉnh (`gamma = 1e4`, `top_k = 100`) trên test

#### Mục tiêu / vấn đề cần giải

Điểm thắng của lần quét val (mục ngay dưới) có hơn mặc định trên test không, nhất là với cặp Llama-3 70B / 8B vốn giảm
trên val.

#### Thay đổi

Config mới `configs/experiments/sw_ranking_embedllm_small_tuned.yaml`. Không đổi code router; mặc định trong
`SWRankingRouter` vẫn theo bài báo.

#### Quy trình chạy

```bash
C="--config configs/experiments/sw_ranking_embedllm_small_tuned.yaml"
python -m llmrouter fit $C && python -m llmrouter calibrate $C && python -m llmrouter evaluate $C
```

48 giây trên CPU, 0 USD, embedding lấy từ cache. Test chỉ chạy cho cấu hình này; tiêu chí chọn (APGR trung bình 4 cặp
trên val) chốt trước khi quét.

#### Sự cố

Không có. CLI bỏ cặp Llama-3 trên social_iqa như lần trước (hai bên cùng điểm trung bình).

#### Kết quả

Test, all 3.134 câu (loại 297), fit trên EmbedLLM train (28.502 câu, 710.176 dòng trận, 5 tier), seed 0. Mỗi ô là APGR /
CPT(50%) / CPT(80%); random là trung bình 20 seed; CI bootstrap ghép cặp 2.000 lần, **tính ngoài CLI**:

| Cặp | Tinh chỉnh | Mặc định (`sw_ranking_full_small`) | Random | Hiệu APGR [CI 95%] |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,696 / 25,2% / 51,2% | 0,671 / 26,6% / 57,3% | 0,503 / 49,4% / 79,5% | +0,025 [+0,017, +0,035] |
| tier 5 / tier 2 | 0,663 / 30,5% / 55,5% | 0,637 / 32,9% / 59,9% | 0,499 / 50,2% / 80,1% | +0,026 [+0,017, +0,035] |
| tier 5 / tier 3 | 0,664 / 31,1% / 56,9% | 0,625 / 34,4% / 61,2% | 0,497 / 50,4% / 80,3% | +0,038 [+0,026, +0,051] |
| Llama-3 70B / 8B | 0,597 / 40,4% / 65,2% | 0,579 / 38,3% / 68,8% | 0,499 / 49,7% / 79,7% | +0,018 [−0,008, +0,046] |

APGR trong từng bộ (tinh chỉnh / mặc định), ba bộ trên 200 câu có khoảng cách Strong − Small ≥ 0,1 ở mọi cặp:

| Cặp | mmlu (1.240) | medmcqa (431) | mathqa (223) |
| --- | --- | --- | --- |
| tier 4 / tier 1 | 0,588 / 0,585 | 0,622 / 0,591 | 0,529 / 0,476 |
| tier 5 / tier 2 | 0,535 / 0,517 (CI > 0) | 0,580 / 0,539 | 0,575 / 0,474 (CI > 0) |
| tier 5 / tier 3 | 0,556 / 0,509 (CI > 0) | 0,567 / 0,524 | 0,565 / 0,446 (CI > 0) |
| Llama-3 70B / 8B | 0,548 / 0,498 | 0,469 / 0,539 | 0,495 / 0,516 |

Hai chỗ kém đi có CI không chứa 0: gsm8k của cặp Llama-3 (117 câu; 0,590 so với 0,701, hiệu −0,111 [−0,304, −0,005]) và
asdiv của tier 5 / 3 (hiệu −0,132, nhưng khoảng cách Strong − Small là −0,022 nên APGR ở đây không có nghĩa).

α cho 20 / 50 / 80% Strong của tier 5 / 2 (`thresholds.json`): 0,6472 / 0,5953 / 0,5246, so với 0,6005 / 0,5978 / 0,5950
của mặc định.

#### Nhận xét

1. Ba cặp tier tăng có ý nghĩa thống kê. Cặp model thật Llama-3 70B / 8B thì chưa: CI chứa 0, CPT(50%) xấu đi, CPT(80%)
   tốt lên.
2. Một phần mức tăng nằm **trong** từng bộ (mmlu, mathqa ở tier 5 / 2 và 5 / 3), không chỉ do nhận ra bộ. Mức trong bộ
   vẫn thấp (phần lớn 0,53–0,62).

#### Hạn chế và việc tiếp theo

- Xem nhiều bộ cùng lúc mà không hiệu chỉnh so sánh bội; kết quả theo bộ chỉ để gợi ý.
- Chưa tính lại phần phương sai `P` giữa các bộ và mốc "trung bình theo bộ" (vấn đề I).
- Chỉ đúng cho bge-small; bge-m3 phải quét lại. Chưa kiểm giấu bộ, giấu model với tham số mới.
- App vẫn trỏ tới `sw_ranking_full_small` (`configs/serving/app.yaml`).

### 2026-12-29 — Quét `gamma` × `top_k` trên val (bge-small)

#### Mục tiêu / vấn đề cần giải

Với tham số mặc định, `P` gần như phẳng (α cho 20% và 80% Strong chỉ cách nhau khoảng 0,006 ở cặp tier 5 / 2). Quét
`gamma` và `top_k` để trọng số tập trung hơn vào các câu gần.

#### Thay đổi

Không đổi code router. Dùng lệnh `sweep` mới ([`khung.md`](khung.md), 2026-12-29;
[ADR 0009](../../decisions/0009-sweep-on-val.md)) với config `sw_ranking_embedllm_small_sweep.yaml`: 7 × 7 = 49 điểm.

#### Quy trình chạy

```bash
python -m llmrouter sweep --config configs/experiments/sw_ranking_embedllm_small_sweep.yaml
```

Khoảng 2 phút 45 giây trên CPU, 0 USD.

#### Sự cố

Không có.

#### Kết quả

Fit trên EmbedLLM train; chấm trên **val**, 3.248 câu (loại 280 câu nhiễm chéo). Đây không phải số test, không so trực
tiếp với các bảng 2026-12-13 và 2026-12-22. APGR trung bình 4 cặp:

| `gamma` \ `top_k` | null | 5000 | 1000 | 300 | 100 | 50 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 (mặc định) | 0,6463 | 0,6437 | 0,6578 | 0,6636 | 0,6650 | 0,6648 | 0,6603 |
| 1e2 | 0,6489 | 0,6477 | 0,6589 | 0,6646 | 0,6656 | 0,6658 | 0,6590 |
| 1e4 | 0,6528 | 0,6528 | 0,6611 | 0,6664 | **0,6681** | 0,6650 | 0,6585 |
| 1e6 | 0,6589 | 0,6584 | 0,6619 | 0,6672 | 0,6663 | 0,6607 | 0,6538 |
| 1e8 | 0,6611 | 0,6613 | 0,6626 | 0,6640 | 0,6595 | 0,6550 | 0,6492 |
| 1e12 | 0,6531 | 0,6525 | 0,6523 | 0,6509 | 0,6464 | 0,6425 | 0,6375 |
| 1e16 | 0,6351 | 0,6351 | 0,6347 | 0,6347 | 0,6326 | 0,6295 | 0,6265 |

Điểm được chọn (`gamma = 1e4`, `top_k = 100`) so với mặc định; "khoảng α" là `alpha_range_20_80`:

| Cặp (val) | được chọn: APGR / CPT50 / CPT80 | mặc định: APGR / CPT50 / CPT80 | random APGR | khoảng α: chọn / mặc định |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,7049 / 25,0% / 49,8% | 0,6656 / 27,5% / 55,7% | 0,5040 | 0,1390 / 0,0076 |
| tier 5 / tier 2 | 0,6799 / 29,6% / 52,7% | 0,6507 / 31,7% / 55,6% | 0,4999 | 0,1263 / 0,0056 |
| tier 5 / tier 3 | 0,6726 / 30,5% / 53,5% | 0,6431 / 33,7% / 56,6% | 0,4972 | 0,0853 / 0,0039 |
| Llama-3 70B / 8B | 0,6152 / 36,8% / 63,2% | 0,6257 / 34,7% / 59,0% | 0,5050 | 0,0587 / 0,0027 |

`sweep` không chạy `logreg`, nên không có mốc `logreg` trên val (ADR 0010: mốc bắt buộc chỉ còn `random`).

#### Nhận xét

- APGR trung bình tăng 0,022 so với mặc định. Ba cặp tier tăng 0,029–0,039; riêng Llama-3 70B / 8B **giảm** 0,011.
- Khoảng α rộng ra 18–22 lần, nên `P` không còn phẳng như trước.
- `top_k` nhỏ (50–300) đã đem lại phần lớn mức tăng ngay ở `gamma = 10`. Vùng quanh điểm thắng khá bằng: (1e6, 300)
  đạt 0,6672, kém 0,0009, nên không nên coi đúng cặp tham số này là tối ưu.
- `gamma` từ 1e12 trở lên kém hẳn.

#### Hạn chế và việc tiếp theo

- Số val của điểm thắng là lạc quan (chọn tốt nhất trong 49 điểm); chưa có khoảng tin cậy cho mức tăng.
- Tiếp: ghi `gamma = 1e4`, `top_k = 100` vào config riêng, `fit` → `calibrate` → `evaluate` một lần trên test, chú ý
  cặp Llama-3 70B / 8B.

### 2026-12-22 — Chạy lại bản đầy đủ trên máy mới (tái hiện 2026-12-13)

#### Mục tiêu / vấn đề cần giải

Repo clone sang máy mới, không có `data/` và `experiments/`. Chạy lại đúng dữ liệu và cấu hình 2026-12-13 để
xem kết quả có tái hiện được không. Không tuning.

#### Thay đổi

Không đổi code, config hay siêu tham số. Khác về môi trường: embed bằng CPU fp32 (máy cũ: GPU RTX 3050, fp16);
Windows, Python 3.11.18, torch 2.16.0, sentence-transformers 6.3.0, numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1.

#### Quy trình chạy

`prepare-data` tải lại EmbedLLM, `info`, smoke 2.000 câu, rồi đúng chuỗi lệnh của mục 2026-12-13 bên dưới (cùng
`--set`, cùng tên `*_full_small`), với `PYTHONUTF8=1`. `sw_ranking fit` chạy trước để tạo cache embedding, các
chuỗi còn lại chạy song song. i7-13700, 32 GB RAM, 0 USD; `sw_ranking fit` gồm embed 9 phút 7 giây (smoke chạy cùng
lúc), phần còn lại 91 giây.

#### Sự cố

2 / 208 test đỏ (`tests/test_report_export.py`): `report/` trống nên thiếu `report/tools/export_results.py`. Không
liên quan tới router.

#### Kết quả

Dữ liệu khớp hoàn toàn: 3.995.376 dòng, 35.673 câu × 112 model; train / val / test 28.502 / 3.528 / 3.431; 102 model
trong 5 tier; 710.176 dòng trận; nhiễm chéo loại 297 câu test, 280 câu val; còn 3.134 câu test.

| Cặp (all, 3.134 câu) | sw_ranking APGR / CPT50 / CPT80 | logreg APGR / CPT50 / CPT80 | random APGR | SW, logreg máy cũ (APGR) |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | 0,6714 / 26,6% / 57,3% | 0,6833 / 25,5% / 54,2% | 0,5033 | 0,671; 0,683 |
| tier 5 / tier 2 | 0,6368 / 32,9% / 59,9% | 0,6480 / 32,7% / 58,6% | 0,4991 | 0,637; 0,648 |
| tier 5 / tier 3 | 0,6255 / 34,4% / 61,2% | 0,6370 / 33,6% / 58,6% | 0,4970 | 0,625; 0,637 |
| Llama-3 70B / 8B | 0,5792 / 38,3% / 68,8% | 0,5920 / 36,1% / 67,0% | 0,4985 | 0,579; 0,592 |

So cả 10 dòng của bảng 2026-12-13 (90 số, gồm mmlu, medmcqa, gpqa, gsm8k): 79 số trùng ở độ chính xác đã ghi, lệch
APGR lớn nhất 0,0026 (logreg, gpqa tier 5 / 2: 0,7134 so với 0,716). Với riêng SW, lệch APGR lớn nhất 0,0007. α của
SW (tier 5 / 2) cho 20 / 50 / 80% Strong là 0,6005 / 0,5978 / 0,5950, trùng máy cũ. Smoke cũng trùng. So sánh bằng
script tạm ngoài CLI, đọc `summary.json`.

#### Nhận xét

Kết quả 2026-12-13 tái hiện được. Thứ tự logreg > SW > random trên `all` giữ nguyên ở cả 4 cặp, `P` vẫn phẳng, nên
kết luận cũ không đổi: cổng G1 chưa qua. Nguyên nhân lệch nhỏ chưa kiểm riêng; nhiều khả năng do fp32 / fp16 và
phiên bản thư viện.

#### Hạn chế và việc tiếp theo

Chưa tính lại CI bootstrap của hiệu SW − logreg. Việc tiếp theo giữ như mục 2026-12-13.

### 2026-12-13 — Chạy đầy đủ EmbedLLM với bge-small

#### Mục tiêu / vấn đề cần giải

Smoke (2026-12-12) quá nhỏ để kết luận (193 câu test). Chạy toàn bộ dữ liệu với cùng embedder, siêu tham số
mặc định (`gamma = 10`, `top_k = null`, `tie_policy = half`) để xác nhận vấn đề B, F, G.

#### Thay đổi

Không đổi code hay config; ghi đè embedder bằng `--set`.

#### Quy trình chạy

```
S='--set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384'
for r in random sw_ranking logreg; do for step in fit calibrate evaluate; do
  python -m llmrouter $step --config configs/experiments/${r}_embedllm.yaml $S --set name=${r}_full_small
done; done
python -m llmrouter gate-fit --config configs/experiments/gate_embedllm.yaml $S --set name=gate_full_small
python -m llmrouter gate-evaluate --config configs/experiments/gate_embedllm.yaml $S --set name=gate_full_small
```
Laptop, GPU RTX 3050 4 GB (embed), RAM 7,6 GB; 0 USD; cả chuỗi 01:10 → 01:23 (13,5 phút; mỗi bước phần lớn là đọc
bảng correctness 4 triệu dòng).

#### Sự cố

Không có. CLI cảnh báo bỏ cặp Llama-3 trên social_iqa (Strong và Small cùng điểm trung bình).

#### Kết quả

Toàn bộ EmbedLLM (`sample_questions = null`, seed 0): 35.461 câu → 30.262 nhóm, train / val / test = 24.210 / 3.026 / 3.026 nhóm (28.502 / 3.528 / 3.431 câu); 710.176 dòng trận giữa 5 tier, 26.337 câu train có trận. Nhiễm chéo (cosine ≥ 0,95 với train): loại 297 / 3.431 câu test (8,7%), 280 câu val. Test còn 3.134 câu.

| Cặp | Bộ (n) | sw_ranking APGR / CPT50 / CPT80 | logreg APGR / CPT50 / CPT80 | random APGR (20 seed) / CPT50 / CPT80 | SW − logreg, CI 95% (bootstrap, ngoài CLI) |
| --- | --- | --- | --- | --- | --- |
| tier 4 / tier 1 | all (3.134) | 0,671 / 26,6% / 57,3% | 0,683 / 25,5% / 54,3% | 0,503 ± 0,004 / 49,4% / 79,5% | −0,012 [−0,016, −0,007] |
| tier 5 / tier 2 | all (3.134) | 0,637 / 32,9% / 59,9% | 0,648 / 32,6% / 58,6% | 0,499 ± 0,004 / 50,2% / 80,1% | −0,011 [−0,016, −0,006] |
| tier 5 / tier 3 | all (3.134) | 0,625 / 34,3% / 61,1% | 0,637 / 33,6% / 58,6% | 0,497 ± 0,006 / 50,4% / 80,3% | −0,012 [−0,018, −0,006] |
| Llama-3 70B / 8B | all (3.134) | 0,579 / 38,3% / 68,8% | 0,592 / 36,2% / 67,0% | 0,499 ± 0,010 / 49,7% / 79,7% | −0,013 [−0,026, −0,001] |
| tier 5 / tier 2 | mmlu (1.240) | 0,517 / 47,7% / 79,0% | 0,527 / 45,6% / 78,1% | 0,501 ± 0,004 / 50,0% / 79,8% | −0,011 [−0,018, −0,002] |
| Llama-3 70B / 8B | mmlu (1.240) | 0,499 / 48,8% / 77,0% | 0,533 / 41,7% / 78,0% | 0,505 ± 0,012 / 48,7% / 79,4% | −0,034 [−0,058, −0,007] |
| tier 5 / tier 2 | medmcqa (431) | 0,539 / 45,7% / 76,3% | 0,530 / 49,2% / 75,4% | 0,493 ± 0,011 / 51,8% / 79,4% | +0,009 [−0,012, +0,029] |
| tier 5 / tier 2 | gpqa (422) | 0,720 / 21,3% / 33,2% | 0,716 / 27,7% / 31,5% | 0,488 ± 0,035 / 48,3% / 76,8% | +0,005 [−0,044, +0,150] |
| tier 5 / tier 2 | gsm8k (117) | 0,501 / 48,7% / 80,3% | 0,506 / 49,6% / 80,3% | 0,500 ± 0,007 / 50,5% / 80,1% | −0,005 [−0,016, +0,004] |
| Llama-3 70B / 8B | gsm8k (117) | 0,701 / 22,2% / 51,3% | 0,690 / 23,1% / 51,3% | 0,495 ± 0,037 / 51,4% / 77,6% | +0,011 [−0,033, +0,045] |

Bảng đủ 4 cặp × 11 bộ: `experiments/*_full_small/eval/` (đọc bằng `python -m llmrouter report --markdown`).

Kiểm tra ngoài CLI:
- **`P` phẳng**: α cho 20 / 50 / 80% Strong (val, 2.999 câu) của cặp tier 5 / 2 là 0,6005 / 0,5978 / 0,5950
  (khoảng 0,0055; logreg 0,064); độ lệch chuẩn điểm tier 0,002–0,012 (logreg 0,027–0,142).
- **Router chủ yếu nhận ra bộ**: 54–67% phương sai `P` của SW nằm giữa các bộ. Một điểm số chỉ bằng mức lợi
  trung bình của bộ (tính trên chính test, nên là oracle, chỉ để chẩn đoán) cho APGR 0,687 / 0,681 / 0,680 /
  0,640 (tier 4/1, 5/2, 5/3, Llama), **cao hơn SW** (0,671 / 0,637 / 0,625 / 0,579). Trong từng bộ, SW chỉ hơn
  random rõ ở gpqa, medmcqa, mmlu (tier 4/1) và gsm8k (Llama).
- **Bộ có khoảng cách Strong − Small ≈ 0** (asdiv, social_iqa; gpqa của cặp Llama, gap 0,023): PGR chia cho số
  gần 0 nên APGR vô nghĩa (0,05; 0,12; 0,80; CI bootstrap rộng ±1–3). Cặp Llama trên social_iqa bị CLI bỏ qua
  (gap = 0). Trên asdiv, tier 4 còn kém tier 1 (gap −0,014).

#### Nhận xét

So với smoke: (1) SW nay hơn random rõ ở **cả** cặp kề nhau Llama-3 70B / 8B (0,579 so với 0,499 ± 0,010):
vấn đề G trên smoke là do mẫu nhỏ. (2) SW **kém logreg có ý nghĩa** ở cả 4 cặp (−0,011 đến −0,013, CI không
chứa 0): cổng G1 chưa qua. (3) `P` vẫn phẳng như smoke. (4) Phần lớn lợi thế đến từ việc nhận ra bộ nào khó,
không phải câu nào khó trong bộ; oracle "chỉ biết bộ" còn hơn SW.

#### Hạn chế và việc tiếp theo

Chưa quét siêu tham số. Tiếp: quét `gamma` (1e2 → 1e8), `top_k` trên val (dùng lại cache embedding); thêm mốc
"trung bình theo bộ học trên train" để tách phần nhận bộ khỏi phần xếp hạng trong bộ; quy ước bỏ hoặc gắn cờ
các bộ có |gap| nhỏ khi báo APGR theo bộ (sửa `evaluation/` cần ADR trước).

### 2026-12-12 — Smoke đầu tiên trên EmbedLLM (mẫu 2.000 câu, bge-small)

#### Mục tiêu / vấn đề cần giải

Lần đầu chạy SW Ranking theo tier trên dữ liệu thật: kiểm cả chuỗi fit → calibrate → evaluate và xem vấn đề
B (`P` phẳng) còn không. Siêu tham số mặc định (`gamma = 10`, `top_k = null`, `tie_policy = half`).

#### Thay đổi

Không đổi code. Embedder ghi đè sang `BAAI/bge-small-en-v1.5` (384 chiều).

#### Quy trình chạy

```
S='--set data.sample_questions=2000 --set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384'
for r in random sw_ranking logreg; do for step in fit calibrate evaluate; do
  python -m llmrouter $step --config configs/experiments/${r}_embedllm.yaml $S --set name=${r}_smoke
done; done
python -m llmrouter gate-fit --config configs/experiments/gate_embedllm.yaml $S --set name=gate_smoke
python -m llmrouter gate-evaluate --config configs/experiments/gate_embedllm.yaml $S --set name=gate_smoke
```
Tương đương `make smoke` (máy không có `make`, chạy tay các lệnh trong Makefile) cộng thêm cổng toán.
Laptop CPU, 0 USD; cả chuỗi 21:58 → 22:07 (khoảng 9 phút, gồm tải bge-small lần đầu).

#### Sự cố

Không có.

#### Kết quả

Mẫu 2.002 câu phân tầng theo category (`data.sample_questions=2000`) → 1.930 nhóm chia: train / val / test = 1.544 / 193 / 193 nhóm (1.604 câu train; 198 câu test, loại 5 câu nhiễm chéo ≥ 0,95 còn 193). Tier tính lại trên mẫu: 40.148 dòng trận; Llama-3-70B-I vẫn tier 5, 8B-I tier 4.

| Cặp | Bộ (n) | sw_ranking APGR / CPT50 / CPT80 | logreg APGR / CPT50 / CPT80 | random APGR (20 seed) / CPT50 / CPT80 |
| --- | --- | --- | --- | --- |
| tier 4 / tier 1 | all (193) | 0,666 / 29,0% / 53,9% | 0,678 / 29,0% / 55,4% | 0,489 ± 0,011 / 52,0% / 80,9% |
| tier 5 / tier 2 | all (193) | 0,625 / 38,3% / 59,1% | 0,615 / 35,8% / 57,5% | 0,504 ± 0,013 / 49,6% / 78,2% |
| tier 5 / tier 3 | all (193) | 0,605 / 38,9% / 61,1% | 0,593 / 38,3% / 58,5% | 0,500 ± 0,018 / 49,5% / 78,6% |
| Llama-3 70B / 8B | all (193) | 0,504 / 47,7% / 71,0% | 0,504 / 47,2% / 68,9% | 0,507 ± 0,026 / 48,8% / 76,2% |
| tier 4 / tier 1 | mmlu (69) | 0,557 / 44,9% / 79,7% | 0,564 / 40,6% / 76,8% | 0,513 ± 0,016 / 48,4% / 78,5% |
| tier 5 / tier 2 | mmlu (69) | 0,419 / 66,7% / 84,1% | 0,405 / 65,2% / 85,5% | 0,515 ± 0,021 / 48,6% / 77,5% |
| tier 5 / tier 3 | mmlu (69) | 0,408 / 60,9% / 85,5% | 0,432 / 60,9% / 85,5% | 0,515 ± 0,023 / 47,8% / 76,9% |
| Llama-3 70B / 8B | mmlu (69) | 0,390 / 50,7% / 85,5% | 0,410 / 43,5% / 87,0% | 0,502 ± 0,056 / 44,7% / 69,6% |

Các bộ khác dưới `eval.min_group_questions = 30` câu nên không có số riêng.

`P` rất phẳng: trên tập tham chiếu (val, 190 câu), α cho tỷ lệ gọi Strong 20% / 50% / 80% của cặp tier 5 /
tier 2 là 0,6029 / 0,5992 / 0,5961 (logreg: 0,636 / 0,597 / 0,564). Độ lệch chuẩn điểm tier qua các câu
0,002–0,014, so với 0,03–0,15 của logreg (đọc `reference_scores.npz` ngoài CLI).

#### Nhận xét

Pipeline chạy thông trên dữ liệu thật. Với cặp tier cách xa nhau, SW hơn random rõ (APGR 0,61–0,67 so với
0,49–0,50) nhưng **ngang logreg** (chênh ±0,01, nhỏ hơn nhiều so với nhiễu trên 193 câu). Với cặp model
thật Llama-3 70B / 8B (tier 5 / tier 4 kề nhau) cả hai router **không hơn random**. Trên MMLU (69 câu) cả hai
router dưới random ở 3/4 cặp; với 69 câu chưa kết luận được (CI random ±0,02–0,06). `P` phẳng (vấn đề B)
vẫn còn với kernel `gamma = 10` trên bge-small.

#### Hạn chế và việc tiếp theo

Mẫu nhỏ, chỉ có số tổng và MMLU; không đủ để chọn siêu tham số. Tiếp: quét `gamma` (kèm `top_k`) trên val
để làm `P` bớt phẳng; xem vì sao cặp tier kề nhau không tách được (khoảng cách tier 5 – tier 4 nhỏ so với
nhiễu theo câu?); chạy đầy đủ với bge-m3.

### 2026-12-10 — Chuyển SW Ranking sang khung tier 3 vai trò

#### Mục tiêu / vấn đề cần giải

ADR 0006: router không được biết tên model, cặp tier chọn lúc chạy; dữ liệu là trận giữa 5 tier sinh từ
nhãn đúng/sai EmbedLLM (mỗi câu có tới 30 dòng trận), nên lưu embedding theo trận sẽ lặp rất nhiều.

#### Thay đổi

- `routers/sw_ranking/router.py`: bỏ `strong_model`/`weak_model`; `tier_scores` = log strength
  Bradley-Terry cho mọi tier; state = embedding + ma trận thắng K×K **theo câu train khác nhau**
  (`data/tiers.battles_to_tensor`), bỏ câu không có trận khác tier; thêm `top_k`; `explain` nhận cặp tier.
- `bradley_terry.py`: `aggregate_prompt_wins` (nhân ma trận trọng số × ma trận thắng theo câu) thay
  `group_battles` + `aggregate_tier_wins`; thêm `top_k_weights`; bỏ `win_probability` (lớp cơ sở tính `σ(θs − θw)`).
- Cấu hình: `configs/experiments/sw_ranking_embedllm.yaml` (bge-m3, 5 tier). Xoá các config Arena/judge/toy.

#### Quy trình chạy

Chỉ test offline: `python -m pytest -q tests/test_sw_ranking.py tests/test_e2e.py`.

#### Sự cố

Không có.

#### Kết quả

Test toán học giữ nguyên (BT so với sklearn, dung sai 1e-4); test mới: cộng theo câu khớp cộng từng trận
(dung sai 1e-5), `top_k`, đủ mọi cặp tier, thắng random trên dữ liệu giả lập (APGR > 0,6). Chưa có số trên
EmbedLLM.

#### Nhận xét

Cùng nghiệm với cách cũ; dung lượng state giảm từ số trận xuống số câu (~29k câu train thay vì ~870k trận).

#### Hạn chế và việc tiếp theo

`make smoke`, rồi quét `gamma`, `top_k`, `tie_policy`, số tier trên val; so với `logreg`.

### 2026-11-16 — Giới hạn của cài đặt phát hiện khi viết hướng dẫn hiệu chỉnh

Không đổi code router, không chạy thí nghiệm, không ghi gì vào `experiments/`. Mục này ghi ba giới hạn tìm
thấy khi viết chương "SW Ranking: thuật toán chi tiết, hiệu chỉnh tham số và hướng tối ưu" của báo cáo tiến
độ (`../progress-report/chapters/05b_sw_ranking_chuyen_sau.tex`). Số liệu **tính ngoài CLI** bằng script
chỉ-đọc `../progress-report/scripts/sw_vidu_tinh_tay.py`, chỉ gọi các hàm trong
`llmrouter.routers.sw_ranking.bradley_terry` trên một ví dụ 6 trận, 3 tier tự đặt (không dùng dữ liệu thật).

#### Mục tiêu / vấn đề cần giải

Bước tiếp theo đã định là quét `gamma` lên tới cỡ 1e8–1e16 (mục 2026-11-15). Trước khi quét cần biết cài
đặt hiện tại chịu được vùng giá trị đó không, và `prior` có dùng được để chặn nghiệm chạy ra biên không.

#### Thay đổi

Không có thay đổi trong `src/`, `configs/`, `tests/`. Bổ sung mục "Lưu ý khi hiệu chỉnh" trong
`docs/experiments/sw_ranking.md`.

#### Quy trình chạy

```
python ../progress-report/scripts/sw_vidu_tinh_tay.py
```

Chạy trong `.venv` của repo, CPU, dưới 5 giây, chi phí 0.

#### Sự cố

Không có.

#### Kết quả

Ví dụ 6 trận (tier mạnh 0, tier yếu 2; cosine 0,80 / 0,72 / 0,60 / 0,48 / 0,40 / 0,40), `prior = 0`:

| `gamma` | 1 | 10 | 1e2 | 1e4 | 1e8 |
| --- | --- | --- | --- | --- | --- |
| `P(strong)` | 0,500 | 0,571 | 0,626 | 0,719 | 0,863 |
| số mẫu hiệu dụng (trên 6) | 6,00 | 4,98 | 3,44 | 2,04 | 1,33 |

1. **Nhân mọi trọng số với một hằng số không đổi nghiệm** khi `prior = 0`: `P(strong)` = 0,5711 với hệ số
   0,01, 1 và 1000. Vì `gamma^(1+S) = gamma · gamma^S`, số 1 trong số mũ của phương trình 9 không có tác
   dụng; kernel thực chất là `exp(-(1 - S) / tau)` với `tau = 1 / ln(gamma)`.
2. **`prior` tính theo đơn vị trọng số tuyệt đối.** Trọng số nằm trong `[gamma, gamma^2]`. Trên ví dụ:
   `gamma = 10`, `prior = 100` đưa `P(strong)` từ 0,5711 về 0,5490; `gamma = 1e8`, `prior = 100` giữ nguyên
   0,8634. Muốn `prior` có nghĩa ổn định khi đổi `gamma` phải đặt theo bội của `gamma^2`.
3. **Tràn số.** `similarity_weights` tính `gamma^(1+S)` bằng float32: `gamma = 1,8e19` còn hữu hạn (trọng số
   lớn nhất 3,24e38), `gamma = 2e19` cho `inf`.
4. **`--set router.params.gamma=1e8` không ra số.** `apply_override` đọc giá trị bằng `yaml.safe_load`, và
   PyYAML trả `'1e8'` cũng như `'1.0e8'` dưới dạng chuỗi; `1.0e+8` và `100000000` mới ra số.

Random không áp dụng cho mục này (không có APGR mới).

#### Nhận xét

- Vùng `gamma` cần quét (1e6–1e12) nằm trong giới hạn float32, nhưng 1e16 đã cách ngưỡng tràn chỉ ba bậc.
- `prior` ở dạng hiện tại không dùng được làm cơ chế co khi kernel sắc: vừa sai đơn vị, vừa kéo về 0,5
  trong khi mức toàn cục của dữ liệu Arena + judge là khoảng 0,22 (mục 2026-11-15, nhận xét 4).
- Điểm 4 là hành vi của phần dùng chung (`config.py`), ghi ở đây vì nó chặn đúng lệnh quét `gamma`.

#### Hạn chế và việc tiếp theo

- Chưa sửa gì. Ba hướng sửa, mỗi hướng là một thay đổi hành vi cần test và mục log riêng: tính trọng số ở
  dạng `exp(-(1 - S) / tau)` (lớn nhất bằng 1, hết tràn, `prior` tự có đơn vị "số trận giống nhất"); báo lỗi
  rõ ràng khi `gamma` không phải số; co về tỉ lệ toàn cục thay cho `prior`.
- Điểm 4 nếu sửa trong `config.py` là sửa phần dùng chung, cần ADR trước.

### 2026-11-15 — Chẩn đoán: vì sao `P(strong)` gần như hằng số

Không đổi code router, không chạy thí nghiệm mới qua CLI, không ghi gì vào `experiments/`. Toàn bộ số liệu
của mục này **tính ngoài CLI** bằng script chỉ-đọc `../progress-report/scripts/diag_sw_weights.py` (nằm
ngoài repo, cạnh báo cáo tiến độ), dùng các hàm trong `llmrouter.routers.sw_ranking.bradley_terry`.

#### Mục tiêu / vấn đề cần giải

Hai thí nghiệm trước đều cho `P(strong)` rất hẹp (độ lệch chuẩn 0,001–0,003). Cần biết: (1) trọng số theo
độ giống phẳng tới mức nào; (2) làm sắc kernel có giúp không, đo bằng gì khi bất biến 6 cấm chọn siêu tham
số theo benchmark; (3) MMLU tụt khi thêm dữ liệu judge có phải do kernel không.

#### Thay đổi

Không có thay đổi trong `src/`, `configs/`, `tests/`. Script chẩn đoán đọc
`experiments/sw_ranking_arena_judge/router/{state.npz,tiers.json}` và embedding benchmark đã cache trong
`data/cache/embeddings/`.

#### Quy trình chạy

```
python ../progress-report/scripts/diag_sw_weights.py D:/Thesis/llm-router
```

Chạy trong `.venv` của repo, CPU, khoảng 2 phút, chi phí 0. Ba phần:

- **A. Độ phẳng của trọng số** trên prompt benchmark (không dùng nhãn): 80 câu MT Bench, 300 câu lấy ngẫu
  nhiên của GSM8K và của MMLU (seed 0), so với 144.232 trận khác tier của state.
- **B. Leave-one-out trên dữ liệu fit** (không đụng benchmark): lấy ngẫu nhiên 2.000 trong 104.661 trận của
  cặp tier mạnh/yếu làm câu hỏi, bỏ chính nó và mọi trận có cosine ≥ 0,999 (48 láng giềng trùng), dự đoán
  kết quả từ các trận còn lại với `gamma` ∈ {10, 1e2, 1e4, 1e8, 1e16}. So hai cách ước lượng: Bradley-Terry
  10 tier như router (`prior = 0`), và ước lượng trực tiếp (trung bình có trọng số tỉ lệ thắng của riêng
  cặp tier đó, co về tỉ lệ toàn cục bằng một trận ảo).
- **C. Độ lệch tâm của không gian embedding**: cosine trung bình giữa các cặp prompt ngẫu nhiên, trước và
  sau khi trừ vector trung bình của dữ liệu fit.

#### Sự cố

Không có.

#### Kết quả

A. Độ phẳng (trung vị trên các câu hỏi; `n` = 144.232 trận):

| Benchmark | `gamma` | cosine lớn nhất | cosine trung vị | trọng số lớn nhất / trung vị | số mẫu hiệu dụng | tỉ lệ so với `n` | phần trọng số của 100 trận giống nhất |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MT Bench | 10 | 0,793 | 0,465 | 2,6 | 138.662 | 96,1% | 0,14% |
| GSM8K | 10 | 0,760 | 0,444 | 2,6 | 138.975 | 96,4% | 0,14% |
| MMLU | 10 | 0,753 | 0,450 | 2,5 | 138.508 | 96,0% | 0,14% |
| MMLU | 1e2 | | | 6,5 | 122.940 | 85,2% | 0,26% |
| MMLU | 1e4 | | | 42,3 | 75.953 | 52,7% | 0,85% |
| MMLU | 1e8 | | | 1.785 | 9.248 | 6,4% | 6,0% |
| MMLU | 1e16 | | | 3,2 triệu | 50 | 0,03% | 58,0% |

Số mẫu hiệu dụng là `(Σω)² / Σω²`. Hai benchmark còn lại cho số gần như trùng MMLU ở mọi `gamma`.

B. Leave-one-out trên 2.000 trận của cặp tier mạnh/yếu (model mạnh thắng 9,6%, hoà 22,3%, model yếu thắng
68,1%):

| Cách ước lượng | `gamma` | độ lệch chuẩn của `P(strong)` | AUC thắng/thua (bỏ trận hoà) | AUC "mạnh thắng hẳn" so với phần còn lại | log-loss (hoà = 0,5) |
| --- | --- | --- | --- | --- | --- |
| hằng số (tỉ lệ toàn cục) | — | 0 | 0,500 | 0,500 | 0,5163 |
| BT 10 tier | 10 | 0,0035 | 0,740 | 0,732 | 0,5149 |
| BT 10 tier | 1e2 | 0,0070 | 0,748 | 0,740 | 0,5136 |
| BT 10 tier | 1e4 | 0,0151 | 0,757 | 0,747 | 0,5104 |
| BT 10 tier | 1e8 | 0,0488 | 0,770 | 0,754 | 0,4980 |
| BT 10 tier | 1e16 | 0,1522 | 0,752 | 0,730 | 0,5057 |
| trực tiếp | 10 | 0,0036 | 0,740 | 0,733 | 0,5147 |
| trực tiếp | 1e2 | 0,0072 | 0,748 | 0,740 | 0,5131 |
| trực tiếp | 1e4 | 0,0155 | 0,759 | 0,749 | 0,5096 |
| trực tiếp | 1e8 | 0,0486 | 0,772 | 0,756 | 0,4970 |
| trực tiếp | 1e16 | 0,1130 | 0,758 | 0,736 | 0,4813 |

Chưa tính khoảng tin cậy cho các AUC này.

C. Độ lệch tâm: vector trung bình của embedding fit có độ dài 0,681. Cosine trung bình giữa hai prompt
ngẫu nhiên:

| | fit – fit | trong MT Bench | trong GSM8K | trong MMLU | benchmark – fit |
| --- | --- | --- | --- | --- | --- |
| Gốc | 0,463 | 0,478 | 0,547 | 0,486 | 0,445–0,462 |
| Sau khi trừ trung bình | 0,000 | 0,033 | 0,210 | 0,098 | 0,000–0,001 |

Random không áp dụng cho mục này (không có APGR mới); mốc so sánh của phần B là dòng "hằng số".

#### Nhận xét

1. Với `gamma = 10`, router gần như là một Bradley-Terry toàn cục: trận giống nhất chỉ nặng gấp 2,6 lần
   trận trung vị, số mẫu hiệu dụng bằng 96% toàn bộ dữ liệu, 100 láng giềng gần nhất chỉ giữ 0,14% trọng
   số. Đây là nguyên nhân trực tiếp của `P(strong)` hẹp.
2. Nguyên nhân sâu hơn là bge-small lệch tâm: hai prompt bất kỳ đã có cosine ≈ 0,46, nên sau khi chia cho
   cosine lớn nhất, độ giống chỉ chạy trong khoảng 0,58–1 và `gamma^(1+s)` thay đổi chưa tới 3 lần.
3. Làm sắc kernel có ích nhưng khiêm tốn về thứ hạng: AUC 0,740 → 0,770 ở `gamma = 1e8`, rồi giảm ở 1e16.
   Độ trải của xác suất thì tăng 14 lần (0,0035 → 0,0488). Leave-one-out trên dữ liệu fit là một tiêu chí
   chọn `gamma` không vi phạm bất biến 6.
4. Khi có dữ liệu judge, phần tier không còn đóng góp: BT 10 tier và ước lượng trực tiếp cho AUC lệch
   nhau nhiều nhất 0,006. Ở `gamma = 1e16` ước lượng trực tiếp có co về tỉ lệ toàn cục cho log-loss tốt
   hơn hẳn (0,481 so với 0,506): kernel càng sắc càng cần co.
5. MMLU tụt không phải do kernel: ngay với `gamma = 10`, router xếp hạng khá trong phân phối của dữ liệu
   fit (AUC 0,74) nhưng trên MMLU thì ngang random. Đây là lệch phân phối giữa prompt judge và câu trắc
   nghiệm; bài báo cũng chỉ đạt 0,603 trên MMLU nhờ thêm nhãn gold trong miền.

#### Hạn chế và việc tiếp theo

- Phần B đo trong phân phối của dữ liệu fit (chủ yếu là prompt judge), chưa chắc chuyển sang benchmark.
  Chỉ loại láng giềng có cosine ≥ 0,999, nên các prompt gần trùng (cùng khuôn) vẫn có thể làm AUC đẹp hơn.
- Một mẫu 2.000 trận, một seed, chưa có khoảng tin cậy.
- Script đọc embedding benchmark qua tên file cache (mã băm) ghi cứng; cache đổi thì phải sửa script.
- Việc tiếp theo: đưa leave-one-out thành một bước đo chính thức, rồi thử lần lượt `gamma` lớn hơn (hoặc
  tham số nhiệt độ), `top_k`, trừ vector trung bình, co về ước lượng toàn cục, cân trọng số hai nguồn. Mỗi
  thay đổi là một mục mới ở file này, kèm APGR / CPT trên ba benchmark và random.

### 2026-11-14 — SW Ranking với dữ liệu Arena + judge

Thí nghiệm `sw_ranking_arena_judge`, so với `sw_ranking_arena`. Phần "tập câu chung" tính lại từ hai file
`per_question.parquet` bằng `llmrouter.evaluation.metrics`, không ghi vào `experiments/`.

#### Mục tiêu

Router `sw_ranking` chỉ fit trên Chatbot Arena cho `P(strong)` gần như hằng số (0,695–0,701) và ngang
random trên GSM8K. Bài báo RouteLLM (mục 4.1.2, Bảng 1 và 3) bổ sung dữ liệu gán nhãn bằng LLM judge và
báo cáo cải thiện lớn cho SW Ranking. Thí nghiệm này tái hiện bước đó với embedder local.

#### Dữ liệu

| Nguồn | Số trận | Cặp model | Nhãn |
| --- | --- | --- | --- |
| Arena 55k (`lmarena-ai/arena-human-preference-55k`) | 55.361 sau lọc | 64 model, mọi cặp | người dùng bình chọn |
| Judge (`routellm/gpt4_judge_battles`, revision `2a1afe8d`, Apache-2.0) | 109.101 (không dòng nào bị lọc) | chỉ gpt-4-1106-preview đấu mixtral-8x7b-instruct-v0.1 | GPT-4 chấm |

- Nhãn judge: GPT-4 thắng 10.136 (9,3%), hoà 24.237 (22,2%), Mixtral thắng 74.728 (68,5%).
  "Mixtral thắng" nghĩa là câu trả lời của model yếu được chấm đủ tốt, không phải thắng trong so kè
  trực tiếp như phiếu bầu Arena.
- Prompt judge dài hơn Arena: trung vị 139 ký tự (Arena 79), phân vị 90 là 1.132 ký tự (Arena 662).
- 2.017 prompt judge trùng nguyên văn với prompt Arena.
- Sau khi gộp và lọc ≥ 16 ký tự: 164.462 trận. Tách 5% prompt để calibrate: 156.258 trận fit, 8.204 trận
  (7.828 prompt) calibrate. Router dùng 144.232 trận khác tier; 12.026 trận cùng tier bị bỏ.

#### Vấn đề gặp phải: tier đảo chiều

Rating toàn cục (Bradley-Terry) tính trên dữ liệu gộp, đúng như repo gốc RouteLLM:

| | Chỉ Arena | Arena + judge |
| --- | --- | --- |
| gpt-4-1106-preview | 1165, tier 0 | 922, tier 2 |
| mixtral-8x7b-instruct-v0.1 | 1026, tier 2 | 1148, tier 0 (một mình) |
| Số trận ở cặp tier của hai model | 3.757 | 110.169 |

Vì 68,5% nhãn judge nghiêng về Mixtral, model yếu được xếp trên model mạnh. Pipeline cũ từ chối trường
hợp này (`check_pair` đòi tier model mạnh tốt hơn). Quyết định (ADR 0005): làm theo repo gốc, tier tính
trên dữ liệu gộp, chỉ cấm hai model cùng tier. Công thức `P(strong) = p_s / (p_s + p_w)` không phụ
thuộc thứ tự tier; hệ quả là `P(strong)` nằm quanh 0,22 thay vì 0,70, còn thứ hạng câu hỏi và ngưỡng α
(từ `calibrate`) vẫn dùng như cũ.

#### Thay đổi trong code

- `src/llmrouter/data/sources/gpt4_judge.py`: chuyển đổi nguồn judge về schema chuẩn, dùng lại
  `convert_arena` vì cột thô giống hệt Arena 55k; `source = gpt4_judge`.
- `src/llmrouter/data/prepare.py`: kind `gpt4_judge` đọc parquet, không nạp hai cột câu trả lời.
- `src/llmrouter/data/tiers.py::check_pair`: chỉ báo lỗi khi cùng tier; tier đảo thì cảnh báo trong log.
- `configs/data/routellm_public.yaml`: thêm mục tải và chuyển đổi.
- `configs/experiments/sw_ranking_arena_judge.yaml`: hai nguồn, trọng số 1.0 mỗi nguồn (như repo gốc).
- Test: chuyển đổi judge (5 dòng tự viết), kind parquet, `check_pair` với tier đảo, và router cho cùng
  xác suất khi đổi nhãn tier. 93 test offline xanh.

#### Quy trình chạy

```
python -m llmrouter prepare-data --config configs/experiments/sw_ranking_arena_judge.yaml
python -m llmrouter info        --config configs/experiments/sw_ranking_arena_judge.yaml
python -m llmrouter fit         --config configs/experiments/sw_ranking_arena_judge.yaml
python -m llmrouter calibrate   --config configs/experiments/sw_ranking_arena_judge.yaml --pct 0.2 --pct 0.5 --pct 0.8
python -m llmrouter evaluate    --config configs/experiments/sw_ranking_arena_judge.yaml
python -m llmrouter evaluate    --config ... --set eval.benchmark_name=mmlu  --set eval.benchmark_path=data/processed/bench_mmlu.parquet
python -m llmrouter evaluate    --config ... --set eval.benchmark_name=gsm8k --set eval.benchmark_path=data/processed/bench_gsm8k.parquet
```

- Chi phí: 0 USD, không gọi API. Tải 167 MB. Máy: RTX 3050 Laptop 4 GB.
- Thời gian: embed 148.728 prompt khoảng 7 phút; calibrate 1 phút; evaluate 0,5 phút (MT Bench),
  2,5 phút (MMLU), 1 phút (GSM8K).
- Hai lần chạy hỏng trước khi thành công, đều do bộ nhớ, không ghi ra kết quả nào:
  1. GPU hết bộ nhớ khi embed với lô 64 (prompt judge dài) → `embedder.params.batch_size: 16`.
  2. RAM không đủ khi suy luận với lô 256 câu × 144 nghìn trận → `router.params.batch_size: 64`, fit lại.
  Cả hai giá trị nằm trong file cấu hình thí nghiệm. Kích thước lô không đổi tên embedder hay khoá cache.
- Siêu tham số giữ nguyên như thí nghiệm Arena-only (`gamma = 10`, `normalize_by_max = true`,
  `prior = 0`); không tham số nào được chọn theo benchmark.

#### Kết quả

Cặp model: gpt-4-1106-preview / mixtral-8x7b-instruct-v0.1. Embedder: `BAAI/bge-small-en-v1.5`.
Random: trung bình ± CI 95% trên 20 seed, cùng benchmark đã lọc. Ngưỡng nhiễm chéo cosine ≥ 0,95.

Số liệu chính (từ CLI):

| Benchmark | Dữ liệu fit | Số câu (loại) | APGR | CPT(50%) | CPT(80%) | Random APGR | Random CPT(50%) / CPT(80%) | Bài báo: APGR, CPT(50%), CPT(80%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MT Bench | Arena | 72 (8) | 0,645 | 41,7% | 54,2% | 0,485 ± 0,021 | 50,5% / 80,6% | 0,610, 37,85%, 58,99% |
| MT Bench | Arena + judge | 73 (7) | **0,792** | 13,7% | 38,4% | 0,506 ± 0,022 | 49,3% / 78,4% | 0,759, 23,21%, 36,04% |
| MMLU | Arena | 13.889 (153) | 0,549 | 42,3% | 75,9% | 0,499 ± 0,004 | 49,8% / 80,1% | 0,473, 55,82%, 80,25% |
| MMLU | Arena + judge | 13.766 (276) | 0,510 | 46,2% | 76,0% | 0,501 ± 0,004 | 49,8% / 80,2% | không có dòng tương ứng |
| GSM8K | Arena | 1.310 (9) | 0,509 | 49,9% | 79,9% | 0,510 ± 0,009 | 48,6% / 79,0% | 0,475, 54,43%, 82,11% |
| GSM8K | Arena + judge | 1.301 (18) | **0,574** | 41,0% | 68,1% | 0,510 ± 0,005 | 48,0% / 78,7% | 0,568, 41,21%, 72,20% |

Bảng 2 bài báo dùng "Arena + gold" cho MMLU (APGR 0,603), không phải Arena + judge, nên không so được.

Quy đổi chi phí theo giá trong `configs/models/gpt4_mixtral.yaml`, so với gửi hết cho model mạnh:
MT Bench tiết kiệm 6,9 lần tại CPT(50%) và 2,6 lần tại CPT(80%) (Arena-only: 2,4 và 1,8 lần);
GSM8K 2,4 và 1,5 lần (Arena-only: 2,0 và 1,2 lần); MMLU 2,1 và 1,3 lần (Arena-only: 2,3 và 1,3 lần).

So sánh trên tập câu chung (hai thí nghiệm loại số câu nhiễm chéo khác nhau; CI 95% bằng bootstrap
2.000 lần trên câu hỏi):

| Benchmark | Số câu chung | APGR Arena | APGR Arena + judge | Hiệu (CI 95%) | Kết luận |
| --- | --- | --- | --- | --- | --- |
| MT Bench | 72 | 0,645 | 0,789 | +0,144 [−0,011, +0,278] | tăng, nhưng CI còn chạm 0 vì chỉ 72 câu |
| MMLU | 13.765 | 0,548 | 0,510 | −0,038 [−0,061, −0,014] | giảm có ý nghĩa |
| GSM8K | 1.300 | 0,507 | 0,574 | +0,067 [+0,014, +0,121] | tăng có ý nghĩa |

Phân bố điểm của router:

| | Arena | Arena + judge |
| --- | --- | --- |
| `P(strong)` trên benchmark | 0,695–0,701 | 0,213–0,229 |
| Độ lệch chuẩn | ≈ 0,0009 | 0,002–0,003 |
| Ngưỡng α tại 20% / 50% / 80% | 0,6986 / 0,6977 / 0,6969 | 0,2222 / 0,2193 / 0,2162 |

Tương quan hạng (Spearman) giữa điểm của hai router chỉ 0,12–0,21: dữ liệu judge đổi gần như toàn bộ
thứ hạng câu hỏi, không chỉ tinh chỉnh.

#### Nhận xét

1. Dữ liệu judge cải thiện rõ trên MT Bench và GSM8K, và hai kết quả này sát với dòng "Arena + judge"
   của bài báo (0,792 so với 0,759; 0,574 so với 0,568) dù dùng embedder khác.
2. Trên MMLU kết quả đi ngược lại: Arena + judge gần random và kém Arena-only. Chưa xác định được nguyên
   nhân. Giả thuyết cần kiểm tra: tín hiệu của bản Arena-only trên MMLU có thể một phần đến từ độ dài
   prompt (tương quan giữa điểm và log độ dài là +0,18), và tín hiệu đó mất đi khi dữ liệu judge chi phối.
3. `P(strong)` vẫn rất hẹp. Khoảng cách giữa các ngưỡng α tăng khoảng 3,6 lần nhưng vẫn chỉ cỡ 0,003,
   nên vấn đề trọng số gần phẳng với `gamma = 10` còn nguyên.
4. Một điểm số chỉ dùng `log(độ dài prompt)` cho APGR 0,552 (MT Bench), 0,581 (MMLU), 0,598 (GSM8K) trên
   tập câu chung. SW Ranking với Arena + judge vượt mốc này trên MT Bench nhưng vẫn thấp hơn trên MMLU và
   GSM8K. Đây là kiểm tra nhanh ngoài CLI, chưa phải baseline chính thức.

#### Hạn chế

- Embedder là `bge-small-en-v1.5`, bài báo dùng `text-embedding-3-small`; chưa phải tái hiện trực tiếp.
- MT Bench chỉ còn 72–73 câu, khoảng tin cậy rộng (APGR Arena + judge: [0,65; 0,96]).
- Tập calibrate lấy 5% từ dữ liệu gộp nên khoảng hai phần ba là prompt judge (theo tỉ lệ hai nguồn);
  repo gốc calibrate trên Arena.
- Ngưỡng nhiễm chéo 0,95 với bge-small loại nhiều câu MMLU hơn repo gốc (276 so với 5), chưa hiệu chỉnh
  theo embedder.
- Phương án đối chứng "tier chỉ tính từ Arena" chưa chạy.

### 2026-11-11 — Cài đặt SW Ranking và chạy với dữ liệu Arena

Thí nghiệm `sw_ranking_toy` (kiểm tra pipeline) và `sw_ranking_arena`. Mục này viết bù ngày 2026-11-15 từ
ADR 0001 và 0003, `docs/experiments/sw_ranking.md`, các dòng ngày 2026-11-11 của bảng kết quả,
`experiments/sw_ranking_arena/`, `experiments/sw_ranking_toy/` và commit `b483452`.

#### Mục tiêu

Có router thật đầu tiên trên khung vừa dựng. Chọn SW Ranking vì không có tham số huấn luyện, chạy được
trên máy không có GPU lớn, và dùng để kiểm chứng toàn bộ pipeline dữ liệu, embedding, tier, hiệu chỉnh
ngưỡng, đánh giá (ADR 0001). Mốc đối chiếu: Bảng 1–3 bài báo RouteLLM, dòng SW Ranking với dữ liệu Arena.

#### Thay đổi trong code

- `src/llmrouter/routers/sw_ranking/bradley_terry.py`: trọng số theo độ giống (phương trình 9), cộng dồn
  trận thành ma trận thắng theo tier, giải Bradley-Terry cho cả lô câu hỏi bằng thuật toán MM.
- `src/llmrouter/routers/sw_ranking/router.py`: class router, đăng ký `sw_ranking`, lưu state
  (`state.npz`, `tiers.json`).
- `configs/experiments/sw_ranking_toy.yaml`, `configs/experiments/sw_ranking_arena.yaml`,
  `configs/embeddings/bge_small.yaml`.
- `tests/test_sw_ranking.py`: so nghiệm Bradley-Terry với `sklearn.LogisticRegression` (bộ giải mà repo
  gốc dùng), dung sai 1e-4.
- Phần dùng chung thêm trong cùng đợt (tải và chuyển đổi Arena, ba benchmark, embedder
  sentence-transformers): xem [`khung.md`](khung.md), mục 2026-11-11.

Năm chỗ khác bài báo / repo gốc (chi tiết ở `../sw_ranking.md`): embedder `bge-small-en-v1.5` thay cho
`text-embedding-3-small`; giải bằng ma trận thắng 10×10 + MM thay cho một hồi quy logistic mỗi câu hỏi;
bỏ trận cùng tier (khoảng 11 nghìn trong 55 nghìn trận Arena); giữ 5% prompt để calibrate; rating toàn
cục bằng Bradley-Terry MM có prior nhỏ.

#### Dữ liệu

- Arena 55k (`lmarena-ai/arena-human-preference-55k`): 57.477 trận thô, 55.361 sau lọc ≥ 16 ký tự.
- Tách 5% prompt để calibrate (2.474 prompt); router fit trên 52.571 trận.
- Tier (10 tier): `gpt-4-1106-preview` rating 1165, tier 0; `mixtral-8x7b-instruct-v0.1` rating 1026,
  tier 2. Cặp tier của hai model đích có 3.757 trận.
- Toy: 2.000 trận giả lập, 1.800 trận fit sau khi tách 10% để calibrate; benchmark toy 300 câu.

#### Quy trình chạy

Lệnh dưới đây dựng lại từ `config.resolved.json`, `thresholds.json` và cột "Thí nghiệm" của bảng kết quả;
thứ tự là vòng đời chuẩn của CLI.

```
python -m llmrouter prepare-data --config configs/experiments/sw_ranking_arena.yaml
python -m llmrouter fit         --config configs/experiments/sw_ranking_arena.yaml
python -m llmrouter calibrate   --config configs/experiments/sw_ranking_arena.yaml --pct 0.2 --pct 0.5 --pct 0.8
python -m llmrouter evaluate    --config configs/experiments/sw_ranking_arena.yaml
python -m llmrouter evaluate    --config ... --set eval.benchmark_name=mmlu  --set eval.benchmark_path=data/processed/bench_mmlu.parquet
python -m llmrouter evaluate    --config ... --set eval.benchmark_name=gsm8k --set eval.benchmark_path=data/processed/bench_gsm8k.parquet
```

- Siêu tham số: `gamma = 10`, `normalize_by_max = true`, `prior = 0`, `batch_size = 256`, seed 0.
  Embedder: `BAAI/bge-small-en-v1.5`, 384 chiều, `max_seq_length = 512`, lô 64, fp16.
- Chi phí: 0 USD, không gọi API.
- Thời gian chạy của đợt này: không có ghi chép.

#### Sự cố

Không có ghi chép về lần chạy hỏng nào của đợt này.

#### Kết quả

Cặp model: gpt-4-1106-preview / mixtral-8x7b-instruct-v0.1. Random: trung bình ± CI 95% trên 20 seed,
cùng benchmark đã lọc nhiễm chéo (cosine ≥ 0,95).

| Benchmark | Dữ liệu fit | Số câu (loại) | APGR | CPT(50%) | CPT(80%) | Random APGR | Random CPT(50%) / CPT(80%) | Bài báo: APGR, CPT(50%), CPT(80%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | toy 1.800 trận, embedder `hashing` | 300 (0) | 0,833 | 19,0% | 33,3% | 0,495 ± 0,020 | 48,8% / 79,2% | — |
| MT Bench | Arena | 72 (8) | 0,645 | 41,7% | 54,2% | 0,485 ± 0,021 | 50,5% / 80,6% | 0,610, 37,85%, 58,99% |
| MMLU | Arena | 13.889 (153) | 0,549 | 42,3% | 75,9% | 0,499 ± 0,004 | 49,8% / 80,1% | 0,473, 55,82%, 80,25% |
| GSM8K | Arena | 1.310 (9) | 0,509 | 49,9% | 79,9% | 0,510 ± 0,009 | 48,6% / 79,0% | 0,475, 54,43%, 82,11% |

Quy đổi chi phí theo giá trong `configs/models/gpt4_mixtral.yaml`, so với gửi hết cho model mạnh: MT Bench
tiết kiệm 2,37 lần tại CPT(50%) và 1,83 lần tại CPT(80%); MMLU 2,33 và 1,31 lần; GSM8K 1,98 và 1,25 lần.

Phân bố điểm của router trên benchmark: `P(strong)` nằm trong 0,695–0,701, độ lệch chuẩn ≈ 0,0009. Ngưỡng
α tại 20% / 50% / 80% là 0,6986 / 0,6977 / 0,6969.

#### Nhận xét

1. Pipeline chạy trọn vòng: trên toy, SW Ranking hơn random rất rõ (0,833 so với 0,495).
2. Trên dữ liệu thật, router hơn random rõ ở MT Bench và MMLU nhưng ngang random ở GSM8K. Bài báo cũng
   nhận định Arena có ít câu kiểu GSM8K.
3. `P(strong)` gần như hằng số: ba ngưỡng α chỉ cách nhau khoảng 0,002. Với `gamma = 10` và cosine của
   bge-small dồn vào khoảng hẹp, trọng số các trận gần phẳng, nên mọi câu hỏi nhận gần cùng một ước lượng.
4. Số liệu cao hơn dòng tương ứng của bài báo ở cả ba benchmark, nhưng embedder khác nên không phải so
   sánh trực tiếp.

#### Hạn chế và việc tiếp theo

- Chưa chạy với `text-embedding-3-small` nên chưa tái hiện trực tiếp Bảng 1–3.
- MT Bench chỉ còn 72 câu sau khi lọc nhiễm chéo, nhiễu lớn.
- Ngưỡng nhiễm chéo 0,95 với bge-small loại 153 câu MMLU (repo gốc loại 5).
- Chưa quét `gamma`.
- Bước tiếp theo đã làm: bổ sung dữ liệu judge theo mục 4.1.2 bài báo (mục 2026-11-14 ở trên).
