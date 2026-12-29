# Nhật ký SW Ranking

Nhật ký riêng của router `sw_ranking`: mỗi biến thể hoặc thay đổi (dữ liệu fit, embedder, siêu tham số,
công thức) là một mục có ngày, mới nhất ở trên. Giải thích thuật toán: [`../sw_ranking.md`](../sw_ranking.md).
Mạch chung của dự án và bảng kết quả tổng hợp: [`../LOG.md`](../LOG.md). Thay đổi phần dùng chung (dữ
liệu, tier, đánh giá): [`khung.md`](khung.md).

Số liệu chép từ `experiments/<tên>/` (do CLI ghi); phần tính thêm ngoài CLI được nói rõ trong từng mục.

## Mục lục

| Ngày | Biến thể | Thí nghiệm | APGR MT Bench / MMLU / GSM8K | Kết luận ngắn |
| --- | --- | --- | --- | --- |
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
