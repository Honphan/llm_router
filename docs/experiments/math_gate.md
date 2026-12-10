# Cổng toán (math gate)

Bộ phân loại "câu hỏi này có phải toán không", chạy trước router dễ/khó khi vai Math có model. Câu có
`p_math ≥ τ` đi thẳng sang Math. Code: `src/llmrouter/gate/`.

## Thành phần

| Gate | Cách làm | Vai trò |
| --- | --- | --- |
| `logreg` | `sklearn.LogisticRegression` trên embedding (cùng embedder với router), `class_weight="balanced"` tuỳ chọn | gate chính |
| `keyword` | `p_math = min(1, số regex khớp / saturation)`; regex lấy từ config | mốc so sánh |

## Nhãn và dữ liệu

- Nhãn theo nguồn: câu thuộc `category` khớp một regex trong `gate.math_categories` (vd `gsm8k`, `mathqa`,
  `mmlu_*_mathematics`) là toán, còn lại không. Cần kiểm tra danh sách category thật bằng `info`.
- Cùng cách chia train/val/test theo câu với router (cùng seed), nên không câu test nào được dùng để fit hay
  chọn τ.
- Câu tiếng Việt tự gán nhãn: để giai đoạn 4 (chưa có nguồn bổ sung trong code).

## Chọn τ

`gate.base.threshold_for_precision`: τ nhỏ nhất trên val có precision ≥ `gate.target_precision` (mặc định
0,95). Lý do (thiết kế): gửi nhầm câu chat sang Math thường hỏng nặng hơn gửi nhầm câu toán sang model chung,
nên ưu tiên precision, rồi giữ recall cao nhất có thể. Không đạt mục tiêu thì lấy τ có precision cao nhất.
τ lưu ở `experiments/<tên>/gate_threshold.json`.

## Đánh giá

`gate-evaluate`: precision, recall, F1, tỉ lệ gửi Math trên test, cho gate và mốc `keyword` (τ của mốc cũng
chọn trên val cùng mục tiêu). Ghi `experiments/<tên>/eval/gate/summary.json`.

## Núm vặn

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `gate.params.c` | 1.0 | nghịch đảo độ phạt L2 của sklearn |
| `gate.params.balanced` | true | cân bằng lớp (câu toán thường ít hơn) |
| `gate.target_precision` | 0.95 | precision mục tiêu khi chọn τ |
| `gate.baseline.params.patterns`, `saturation` | xem config | mốc từ khoá |
