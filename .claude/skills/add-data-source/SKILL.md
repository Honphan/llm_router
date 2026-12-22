---
name: add-data-source
description: Thêm một nguồn dữ liệu đúng/sai mới (bảng correctness kiểu EmbedLLM, LLMRouterBench, câu tiếng Việt tự gán nhãn) hoặc một nhóm benchmark mới vào pipeline dữ liệu. Dùng khi người dùng muốn nạp dữ liệu hoặc benchmark mới.
argument-hint: <tên nguồn hoặc đường dẫn>
---

# Thêm nguồn dữ liệu: $ARGUMENTS

Tuân thủ `.claude/rules/data.md`.

## Nguồn correctness (dùng để tính tier, fit router, fit cổng toán)
1. Xem 20 dòng đầu của nguồn. Ghi lại: trường câu hỏi, id câu, model, nhãn đúng/sai (hay điểm 0–1),
   category/bộ gốc, ngôn ngữ, số câu × số model, có tiền tố few-shot không.
2. Viết converter trong `src/llmrouter/data/sources/<tên>.py` trả về bảng correctness
   `prompt_id, prompt, category, model, correct`; đăng ký trong `prepare.CONVERTERS`. Tên cột, regex, URL
   đi qua khối `data.prepare.tables` trong config, không hard-code.
3. Test với 3–5 dòng mẫu tự viết (không chép dữ liệu thật), gồm một dòng bị lọc và một câu few-shot nếu có.
4. Model chuyên toán của nguồn mới: thêm regex vào `data.exclude_models` nếu cần.
5. Category toán (cho cổng toán) vào `gate.math_categories`; nhóm bộ gốc vào `eval.benchmark_groups`.
6. Chạy `python -m llmrouter info --config <cấu hình>` và báo số câu theo split, model theo tier, số trận
   theo cặp tier, model bị loại.

## Cặp đánh giá
Thêm vào `eval.pairs` (`strong`/`weak` là tên model trong dữ liệu hoặc `tier:K`). Kiểm tra router `random`
cho APGR ≈ 0.50 trên cặp mới; số câu test bị loại do nhiễm chéo được `evaluate` báo.

## Ghi log
Thêm một dòng vào bảng "Dữ liệu" của `docs/experiments/LOG.md` (nguồn, số câu × model trước/sau lọc, tỉ lệ
đúng, chi phí) và một mục có ngày vào `docs/experiments/log/khung.md` (vì sao thêm nguồn, file đã đổi).

Nếu việc chuẩn bị cần gọi API trả phí (sinh câu trả lời, chấm), dừng lại, ước lượng chi phí và hỏi người
dùng trước (giai đoạn 4 của ROADMAP).
