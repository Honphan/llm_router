---
paths:
  - "src/llmrouter/data/**"
  - "data/**"
---

# Quy ước dữ liệu

- Nguồn gốc đổi về **bảng correctness** `prompt_id, prompt, category, model, correct` (`correct` ∈ [0, 1]).
  Mỗi nguồn mới có một converter trong `data/sources/`, đăng ký ở `prepare.CONVERTERS`, có test với 3–5
  dòng mẫu tự viết (không dùng nội dung dữ liệu thật).
- Router fit trên **battle** `prompt, model_a, model_b, winner, source, weight` + `tier_a, tier_b`,
  `winner ∈ {model_a, model_b, tie}`, sinh từ correctness bằng `tiers.tier_battles` (trận giữa các tier).
- `data/raw/` là bất biến: chỉ tải về, không sửa. Biến đổi ghi sang `data/processed/`.
- Lọc: bỏ prompt ngắn hơn 16 ký tự; prompt few-shot chỉ giữ câu hỏi cuối (regex trong config). Ghi số dòng
  trước/sau mỗi bước lọc ra log.
- Chia train/val/test **theo câu hỏi** (`split.split_prompt_ids`, seed từ config). Tier chỉ tính trên train.
- Tier: độ chính xác trên train, chia đoạn tối thiểu phương sai, **1 = yếu nhất**; model chuyên toán loại
  trước theo `data.exclude_models` (regex trong config, không hard-code).
- Kiểm tra nhiễm chéo trước mỗi lần đánh giá: câu test có cosine ≥ 0.95 với câu train thì loại khỏi
  benchmark và báo số câu bị loại.
- Dữ liệu chạy thật là EmbedLLM; mẫu nhỏ bằng `data.sample_questions`. Dữ liệu giả lập chỉ ở
  `tests/synthetic.py`, chỉ cho test.
- Không đưa nội dung dữ liệu người dùng thật vào test, tài liệu hay commit.
- Thay đổi trong `data/` (nguồn mới, bước lọc, tier, nhiễm chéo) thêm một mục có ngày vào
  `docs/experiments/log/khung.md`; nguồn mới thêm một dòng vào bảng "Dữ liệu" của `docs/experiments/LOG.md`.
