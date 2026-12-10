---
paths:
  - "src/llmrouter/routers/**"
  - "src/llmrouter/gate/**"
---

# Quy ước cho router (và cổng toán)

- Mỗi thuật toán một thư mục `routers/<tên>/` gồm `router.py` (class + đăng ký) và các module toán
  học riêng (ví dụ `bradley_terry.py`, `linear_bt.py`). Phần toán là hàm thuần, không đọc file, không gọi
  API, để test được.
- Class kế thừa `Router`, gắn `@ROUTERS.register("<tên>")`, và được import trong `routers/__init__.py`.
- Router làm việc trên **tier** (1 = yếu nhất .. `n_tiers`), không biết tên model. Chỉ cài
  `tier_scores(prompts) -> np.ndarray` shape `(n, n_tiers)`, không NaN, đầu vào rỗng trả `(0, n_tiers)`.
  `strong_win_rate(prompts, strong_tier, weak_tier) = σ(θ_s − θ_w)` do lớp cơ sở tính; cặp tier chỉ đến
  lúc chạy, nên một lần fit phải dùng được cho mọi cặp.
- `fit(battles, embeddings, embedder)`: `battles` có `tier_a`/`tier_b`; `embeddings` có **một dòng cho mỗi
  prompt khác nhau** theo thứ tự `unique_prompts(battles)`. Gọi `super().fit(...)` trước (ghi `n_tiers`,
  embedder). Ma trận thắng theo câu: `data.tiers.battles_to_tensor`.
- Router nào dùng embedding thì lưu tên embedder trong state; `load()` từ chối embedder khác lúc fit.
- `_save_state` / `_load_state` chỉ lưu những gì cần để suy luận lại y hệt. Không lưu prompt thô.
- Siêu tham số đọc từ `router.params` trong YAML, có giá trị mặc định khớp bài báo, và được liệt kê
  trong `docs/experiments/<tên>.md` (bảng "núm vặn").
- Router học tham số phải cố định seed (`numpy`, `torch`) từ cấu hình và ghi seed vào state.
- Router không tự chọn ngưỡng α, không đọc test, không gọi LLM. Cổng toán cũng vậy với τ
  (τ chỉ đến từ `gate-fit` trên val).
- Khi công thức trong code khác bài báo, ghi rõ lý do trong docstring và trong `docs/experiments/<tên>.md`.
- Mỗi thay đổi hành vi của router (công thức, siêu tham số mặc định, state) thêm một mục có ngày vào
  `docs/experiments/log/<tên>.md` (cổng toán: `log/math_gate.md`): vì sao đổi, đổi gì, kết quả trước và sau.
