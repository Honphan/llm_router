---
paths:
  - "src/llmrouter/llm/**"
  - "src/llmrouter/embeddings/**"
---

# Gọi API (LLM và embedding)

- Mọi lời gọi đi qua client tương thích OpenAI với `base_url` và tên model lấy từ cấu hình.
- Khóa API đọc từ biến môi trường tại thời điểm gọi; không log, không đưa vào exception message,
  không lưu vào state của router hay cache.
- Gọi theo lô, có retry với backoff mũ cho lỗi 429/5xx, có timeout, và ghi số token vào/ra để tính chi phí.
- Embedding phải được cache theo khoá (nội dung dữ liệu, tên embedder, chiều); đổi một trong hai thì
  tính lại. Lưu float16 khi bộ nhớ chật, ghi kiểu dữ liệu vào metadata cache.
- Embedder mới: class con của `Embedder` trong `embeddings/providers.py`, đăng ký bằng
  `@EMBEDDERS.register("<tên>")`, có test offline dùng mock thay cho mạng.
- Hàm gây tốn tiền phải có tham số `dry_run` hoặc tương đương in ra ước lượng số lời gọi × token × giá.
