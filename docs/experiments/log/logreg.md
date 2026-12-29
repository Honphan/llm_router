# Nhật ký logreg

Nhật ký riêng của router `logreg` (mốc hồi quy logistic theo tier). Giải thích thuật toán:
[`../logreg.md`](../logreg.md). Khuôn một mục: [`sw_ranking.md`](sw_ranking.md#khuôn-một-mục).

## Mục lục

| Ngày | Biến thể | Thí nghiệm | APGR (cặp, bộ) | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-22 | chạy lại trên máy mới (CPU fp32), không đổi gì | `logreg_full_small` | all: tier5/2 0,648; Llama-3 70B/8B 0,592 | tái hiện được 2026-12-13 (lệch APGR ≤ 0,0026) |
| 2026-12-13 | đầy đủ EmbedLLM, bge-small | `logreg_full_small` | all: tier5/2 0,648; Llama-3 70B/8B 0,592 | hơn random ở mọi cặp, hơn SW có ý nghĩa (+0,011 đến +0,013) |
| 2026-12-12 | smoke: EmbedLLM mẫu 2.000 câu, bge-small | `logreg_smoke` | tier5/2 all 0,615; Llama-3 70B/8B all 0,504 | hơn random với cặp tier xa, ngang SW; cặp tier kề nhau ≈ random |
| 2026-12-10 | cài đặt đầu tiên | chưa chạy dữ liệu thật | — | khớp sklearn với 2 tier; thắng random trên dữ liệu giả lập |

## Nhật ký

### 2026-12-22 — Chạy lại bản đầy đủ trên máy mới (tái hiện 2026-12-13)

#### Mục tiêu / vấn đề cần giải

Kiểm tra mốc logreg có tái hiện được trên máy mới không. Không tuning.

#### Thay đổi

Không đổi code, config hay siêu tham số; embed bằng CPU fp32 thay vì GPU fp16.

#### Quy trình chạy

Chung với [sw_ranking, 2026-12-22](sw_ranking.md).

#### Sự cố

Không có.

#### Kết quả

All (3.134 câu), APGR / CPT50 / CPT80: tier 4/1 0,6833 / 25,5% / 54,2%; tier 5/2 0,6480 / 32,7% / 58,6%; tier 5/3
0,6370 / 33,6% / 58,6%; Llama-3 70B/8B 0,5920 / 36,1% / 67,0%; random 0,497–0,503. Trên `all` lệch máy cũ không quá
0,0003 APGR; lệch lớn nhất ở bộ gpqa, tier 5/2: 0,7134 so với 0,716.

#### Nhận xét

Khớp máy cũ; logreg vẫn hơn SW ở cả 4 cặp.

#### Hạn chế và việc tiếp theo

Giữ như mục 2026-12-13.

### 2026-12-13 — Chạy đầy đủ EmbedLLM với bge-small

#### Mục tiêu / vấn đề cần giải

Mốc logreg trên toàn bộ dữ liệu, cùng split và seed với `sw_ranking_full_small`.

#### Thay đổi

Không đổi code; `c` mặc định. Embedder bge-small qua `--set`.

#### Quy trình chạy

Chung lệnh với [sw_ranking, 2026-12-13](sw_ranking.md) (`--set name=logreg_full_small`).

#### Sự cố

Không có.

#### Kết quả

Toàn bộ EmbedLLM (`sample_questions = null`, seed 0): 35.461 câu → 30.262 nhóm, train / val / test = 24.210 / 3.026 / 3.026 nhóm (28.502 / 3.528 / 3.431 câu); 710.176 dòng trận giữa 5 tier, 26.337 câu train có trận. Nhiễm chéo (cosine ≥ 0,95 với train): loại 297 / 3.431 câu test (8,7%), 280 câu val. Test còn 3.134 câu. All (3.134 câu): tier 4/1 APGR 0,683 (CPT50 25,5%, CPT80 54,3%); tier 5/2 0,648 (32,6% / 58,6%);
tier 5/3 0,637 (33,6% / 58,6%); Llama-3 70B/8B 0,592 (36,2% / 67,0%); random 0,497–0,503. Bảng đủ và CI của
hiệu với SW ở [sw_ranking, 2026-12-13](sw_ranking.md).

#### Nhận xét

Logreg hơn SW có ý nghĩa ở cả 4 cặp; điểm tier trải rộng hơn SW khoảng 10 lần. Là mốc khó vượt.

#### Hạn chế và việc tiếp theo

Chọn `c` trên val.

### 2026-12-12 — Smoke đầu tiên trên EmbedLLM (mẫu 2.000 câu, bge-small)

#### Mục tiêu / vấn đề cần giải

Chạy mốc logreg trên dữ liệu thật, cùng mẫu và seed với `sw_ranking_smoke`, `random_smoke`.

#### Thay đổi

Không đổi code. Embedder ghi đè sang `BAAI/bge-small-en-v1.5`.

#### Quy trình chạy

Chung lệnh với [sw_ranking, 2026-12-12](sw_ranking.md) (`--set name=logreg_smoke`).

#### Sự cố

Không có.

#### Kết quả

Mẫu 2.002 câu phân tầng theo category (`data.sample_questions=2000`) → 1.930 nhóm chia: train / val / test = 1.544 / 193 / 193 nhóm (1.604 câu train; 198 câu test, loại 5 câu nhiễm chéo ≥ 0,95 còn 193). Tier tính lại trên mẫu: 40.148 dòng trận; Llama-3-70B-I vẫn tier 5, 8B-I tier 4. Bảng đủ ba router ở [sw_ranking, 2026-12-12](sw_ranking.md). Tóm tắt (all, 193 câu): tier 4 / 1 APGR
0,678 (random 0,489 ± 0,011); tier 5 / 2 0,615 (0,504 ± 0,013); tier 5 / 3 0,593 (0,500 ± 0,018); Llama-3
70B / 8B 0,504 (0,507 ± 0,026).

#### Nhận xét

Mốc logreg mạnh ngang SW trên mẫu nhỏ; điểm tier của logreg trải rộng hơn hẳn (độ lệch chuẩn 0,03–0,15
so với 0,002–0,014 của SW).

#### Hạn chế và việc tiếp theo

Chọn `c` trên val khi chạy đầy đủ.

### 2026-12-10 — Cài đặt mốc logistic regression

#### Mục tiêu / vấn đề cần giải

Thiết kế yêu cầu SW và MF thắng mốc "logistic regression trên embedding" (cổng giai đoạn 1). Mốc phải dùng
cùng giao diện tier để chọn cặp lúc chạy.

#### Thay đổi

`routers/logreg/linear_bt.py` (loss, gradient, L-BFGS), `routers/logreg/router.py` (đăng ký `logreg`),
`configs/experiments/logreg_embedllm.yaml` (`l2: 0.001`, `max_iter: 500`).

#### Quy trình chạy

`python -m pytest -q tests/test_logreg.py tests/test_e2e.py`

#### Sự cố

Không có.

#### Kết quả

Gradient khớp sai phân hữu hạn; với 2 tier khớp `sklearn.LogisticRegression` (C = 2 / (l2 · tổng trọng số))
dung sai 1e-4; APGR > 0,6 trên dữ liệu giả lập (random ≈ 0,5).

#### Nhận xét

Không có.

#### Hạn chế và việc tiếp theo

Chạy trên EmbedLLM cùng cặp, cùng test với `sw_ranking` và `random`; chọn `l2` trên val.
