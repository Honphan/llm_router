---
paths:
  - "tests/**"
  - "src/**/*.py"
---

# Python và test

- Mỗi module trong `src/llmrouter/` có file test tương ứng `tests/test_<module>.py`.
- Test mặc định phải chạy offline, dưới vài giây, không cần khóa API. Đánh dấu ngoại lệ:
  `@pytest.mark.network` (gọi mạng/API) và `@pytest.mark.slow` (> 10 giây hoặc dữ liệu thật).
  Hook cuối lượt chỉ chạy `-m "not slow and not network"`.
- Toán học (Bradley-Terry, metric, tier) kiểm bằng ví dụ nhỏ tính tay hoặc so với lời giải tham chiếu
  (ví dụ sklearn LogisticRegression), với dung sai ghi rõ.
- Dùng fixture dữ liệu giả lập từ `llmrouter.data` thay vì tạo battle thủ công rải rác.
- Không để test phụ thuộc thứ tự chạy hay trạng thái trong `data/`, `experiments/`; dùng `tmp_path`.
- Type hints đầy đủ cho hàm public; dùng `numpy.typing.NDArray` cho mảng.
- Không dùng `print` trong `src/`; dùng `logging` (CLI cấu hình mức log).
