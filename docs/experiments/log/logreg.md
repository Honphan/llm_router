# Nhật ký logreg

Nhật ký riêng của router `logreg` (mốc hồi quy logistic theo tier). Giải thích thuật toán:
[`../logreg.md`](../logreg.md). Khuôn một mục: [`sw_ranking.md`](sw_ranking.md#khuôn-một-mục).

## Mục lục

| Ngày | Biến thể | Thí nghiệm | APGR (cặp, bộ) | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-10 | cài đặt đầu tiên | chưa chạy dữ liệu thật | — | khớp sklearn với 2 tier; thắng random trên dữ liệu giả lập |

## Nhật ký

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
