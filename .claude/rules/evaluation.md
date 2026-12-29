---
paths:
  - "src/llmrouter/evaluation/**"
  - "src/llmrouter/routers/base.py"
---

# Quy ước đánh giá

Phần này dùng chung cho mọi router; sửa ở đây đổi số liệu của tất cả thí nghiệm cũ.
Trước khi sửa, ghi ADR trong `docs/decisions/` và nói rõ số liệu nào cần chạy lại.

- Benchmark = một cặp (Strong, Small) trên phần **test** (`evaluation/benchmarks.pair_benchmark`): mỗi bên là
  một model trong dữ liệu hoặc `tier:K`; báo số chung và theo từng bộ gốc (`eval.benchmark_groups`).
- PGR = (r_router − r_weak) / (r_strong − r_weak).
- APGR = tích phân hình thang của PGR theo tỉ lệ gọi model mạnh trên 11 điểm 0%, 10%, …, 100%
  (như `np.trapz` trong repo gốc; ADR 0004), để router ngẫu nhiên ra 0,50.
  Mỗi mức tìm ngưỡng α thoả ràng buộc chi phí; khi nhiều câu cùng điểm, tách hoà theo thứ tự ổn định.
- CPT(x%) = tỉ lệ gọi model mạnh nhỏ nhất để PGR ≥ x%.
- Random router: báo trung bình và khoảng tin cậy 95% trên ít nhất 20 seed.
- Mốc bắt buộc của router: `random` (cùng test, cùng seed); so SW với `matrix_factorization` khi có (ADR 0010).
- α = phân vị trên tập tham chiếu (val) qua `calibrate`; siêu tham số chọn trên val bằng `sweep`
  (ADR 0009), không chọn trên test.
- Cổng toán: precision, recall, F1, tỉ lệ gửi Math trên test (`evaluation/gate_metrics.py`), τ chọn trên val
  theo precision mục tiêu; mốc `keyword`.
- Chi phí quy đổi theo giá token người dùng nhập cho từng model (`llm/cost.mixed_cost_usd`), không hard-code.
- Mọi thay đổi metric phải có test so với một ví dụ tính tay (ví dụ 4–6 câu) và test tái hiện
  random ≈ 0.5.
