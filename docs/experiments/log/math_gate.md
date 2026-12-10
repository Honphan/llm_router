# Nhật ký cổng toán

Nhật ký riêng của cổng toán (`gate/`). Giải thích: [`../math_gate.md`](../math_gate.md). Khuôn một mục:
[`sw_ranking.md`](sw_ranking.md#khuôn-một-mục).

## Mục lục

| Ngày | Biến thể | Thí nghiệm | Precision / recall (test) | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-10 | cài đặt đầu tiên: `logreg` + mốc `keyword` | chưa chạy dữ liệu thật | — | τ theo precision trên val; có test |

## Nhật ký

### 2026-12-10 — Cài đặt cổng toán

#### Mục tiêu / vấn đề cần giải

Thiết kế 3 vai trò: câu toán đi thẳng sang Math khi vai này có model; τ chọn để precision cao.

#### Thay đổi

`gate/base.py` (`MathGate`, `threshold_for_precision`), `gate/logreg.py`, `gate/keywords.py`,
`evaluation/gate_metrics.py`; lệnh `gate-fit`, `gate-evaluate`; `configs/experiments/gate_embedllm.yaml`
(`target_precision: 0.95`, regex mốc có cả từ tiếng Việt); nhãn theo `gate.math_categories` trong
`configs/data/embedllm.yaml`.

#### Quy trình chạy

`python -m pytest -q tests/test_gate.py tests/test_e2e.py`

#### Sự cố

Không có.

#### Kết quả

τ và precision/recall khớp ví dụ tính tay; trên dữ liệu giả lập precision ≥ 0,95, recall > 0,8.

#### Nhận xét

Không có.

#### Hạn chế và việc tiếp theo

Kiểm tra danh sách category toán thật; thêm câu tiếng Việt tự gán nhãn (giai đoạn 4).
