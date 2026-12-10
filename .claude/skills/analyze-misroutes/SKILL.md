---
name: analyze-misroutes
description: Tìm và giải thích các câu hỏi bị định tuyến sai trong một thí nghiệm (gửi Small khi Strong tốt hơn hẳn, gửi Strong khi Small đã đúng, hoặc cổng toán nhận/bỏ nhầm). Dùng khi người dùng hỏi vì sao router sai, router yếu ở loại câu nào.
argument-hint: <tên thí nghiệm> [cặp] [bộ] [--pct 0.5]
context: fork
agent: experiment-analyst
---

Phân tích câu bị định tuyến sai cho: $ARGUMENTS

1. Đọc `experiments/<tên>/eval/<cặp>/<bộ>/per_question.parquet` (cột `prompt_id`, `category`,
   `strong_score`, `weak_score`, `p_strong`) và `experiments/<tên>/thresholds.json`. Mặc định tỉ lệ gọi
   Strong 50% và bộ `all` nếu không nêu.
2. Định nghĩa sai:
   - **Bỏ lỡ**: gửi Small nhưng Strong đúng còn Small sai (`strong_score − weak_score` lớn).
   - **Lãng phí**: gửi Strong nhưng `weak_score ≥ strong_score`.
3. Lấy 10 câu mỗi loại. Với từng câu, dùng `router.explain` (qua một đoạn Python ngắn đọc
   `experiments/<tên>/router/`) để ghi `P`, các câu train giống nhất (SW: `max_similarity`), θ của từng tier.
4. Tìm mẫu chung: bộ gốc/category, độ dài, câu trắc nghiệm vs tự luận, tiền tố few-shot còn sót, trọng số
   tương đồng có quá phẳng không.
5. Cổng toán (nếu có `eval/gate/`): liệt kê câu toán bị bỏ sót và câu thường bị gửi nhầm sang Math.
6. Trả về: bảng 20 câu (rút gọn câu hỏi ≤ 80 ký tự), 3–5 giả thuyết có bằng chứng, và 1–3 thí nghiệm
   cụ thể nên chạy tiếp (ví dụ `--set router.params.top_k=200`). Không sửa code, không sửa file kết quả.
