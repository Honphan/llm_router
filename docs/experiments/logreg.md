# Logistic regression theo tier (`logreg`)

Router tuyến tính trên embedding. Từng là mốc bắt buộc của cổng giai đoạn 1; từ 2026-12-29 là router tuỳ chọn,
không phải chạy kèm ([ADR 0010](../decisions/0010-drop-logreg-baseline.md)). Code: `src/llmrouter/routers/logreg/`.

## Trực giác

Mỗi tier có một vector trọng số: `θ_t(q) = e(q) · w_t + b_t`, với `e(q)` là embedding câu hỏi. Xác suất
tier Strong thắng tier Small là `σ(θ_s − θ_w) = σ(e(q) · (w_s − w_w) + b_s − b_w)`: một hồi quy logistic
trên embedding cho mỗi cặp tier, nhưng chỉ fit **một lần** cho mọi cặp, nên cặp tier vẫn chọn được lúc chạy
như các router khác.

## Công thức ↔ code

| Công thức | Code |
| --- | --- |
| `θ = X W + b`, `X` là embedding câu train | `linear_bt.tier_logits` |
| loss `Σ_{p,i,j} wins[p,i,j] · softplus(−(θ_i − θ_j)) / tổng trọng số + l2/2 · ‖W‖²` | `linear_bt.loss_and_grad` |
| tối ưu L-BFGS (scipy), bắt đầu từ 0, `b` trừ trung bình | `linear_bt.fit_linear_bt` |
| `wins[p,i,j]` = trọng số tier i thắng tier j trên câu p (hoà = nửa) | `data/tiers.battles_to_tensor` (dùng chung) |

Với 2 tier, bài toán đúng bằng hồi quy logistic L2 trên nhãn "tier cao thắng" với `C = 2 / (l2 · tổng
trọng số)` (test so với sklearn, dung sai 1e-4).

## Khác mô tả trong thiết kế

Thiết kế nói "dự đoán nhãn khó" cho một cặp model. Ở đây nhãn là kết quả mọi cặp tier, học chung một mô hình
tuyến tính, để không phải fit lại khi đổi cặp. Với một cặp cố định, đây vẫn là hồi quy logistic trên
embedding.

## Núm vặn (`router.params`)

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `l2` | 1e-3 | phạt L2 trên `W` (không phạt `b`) |
| `max_iter` | 500 | số vòng L-BFGS tối đa |

State: `router/state.npz` (`weights` d×K, `bias` K).
