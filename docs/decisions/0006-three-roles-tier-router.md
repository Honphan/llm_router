# 0006. Router 3 vai trò theo tier, dữ liệu EmbedLLM, cổng toán

- Ngày: 2026-12-10
- Trạng thái: chấp nhận

## Bối cảnh
Thiết kế mới (`docs/thiet-ke-3-vai-tro.md`) đổi bài toán: mỗi câu hỏi đi tới một trong ba vai trò Math,
Small, Strong; người dùng tự chọn model cho từng vai trò trên UI và router không được train lại khi đổi
model. Khung cũ gắn chặt với một cặp model đặt tên cố định (gpt-4 / Mixtral): `Router(strong_model,
weak_model)`, tier tính bằng Bradley-Terry trên trận Arena/judge, benchmark MT Bench/MMLU/GSM8K chỉ có điểm
của đúng cặp đó. Nếu giữ thì mỗi lần đổi model phải fit lại và không có số liệu cho model mới.

## Quyết định
- **Giao diện router theo tier** (`routers/base.py`, đổi bất biến 1 và 4): router fit một lần trên trận
  giữa các tier 1 (yếu) → K (mạnh) và trả `tier_scores(prompts)` dạng `(n, K)`;
  `P = σ(θ[tier Strong] − θ[tier Small])`, cặp tier chỉ biết lúc chạy. Router không còn nhận tên model.
- **Dữ liệu EmbedLLM** (`data/sources/embedllm.py`, đổi bất biến 2): bảng correctness
  `prompt_id, prompt, category, model, correct` là định dạng gốc mới; tier tính từ độ chính xác trên phần
  train (`data/tiers.py: compute_tiers`, cùng DP tối thiểu phương sai, tier 1 = yếu nhất); nhãn đúng/sai
  đổi thành trận giữa các tier (đúng thắng sai, cùng đúng/cùng sai là hoà) theo schema battle cũ. Model
  chuyên toán bị loại theo regex trong config trước khi chia tier.
- **Chia theo câu hỏi** train/val/test (`data/split.py`); α là phân vị trên tập tham chiếu = val
  (`reference_scores.npz`), nên đổi cặp tier hay thanh trượt không cần fit lại.
- **Cổng toán** (`gate/`): logistic regression trên embedding, τ chọn trên val theo precision mục tiêu; mốc
  so sánh là gate từ khoá.
- **Mốc bắt buộc**: random và `logreg` (BT tuyến tính theo embedding) trên cùng tập test (bất biến 7).
- **Xoá** nguồn Arena, GPT-4 judge, benchmark RouteLLM, dữ liệu toy và các thí nghiệm cũ; benchmark mới là
  phần test của EmbedLLM, báo theo từng bộ gốc (MMLU, GSM8K, GPQA, MathQA…) và số chung.

## Phương án đã cân nhắc
- Giữ giao diện cặp model và thêm alias model mới → tier: vẫn phải fit lại cho mỗi cặp, và tên model
  trong UI không khớp tên trong dữ liệu.
- Tier bằng Bradley-Terry trên trận giữa từng cặp model (như bài báo): 112 model × 36k câu sinh ~200 triệu
  trận; độ chính xác cho cùng thứ tự với chi phí nhỏ hơn nhiều, và thiết kế chọn cách này.
- Giữ Arena/judge làm nguồn tuỳ chọn: người dùng chọn xoá hẳn; số liệu cũ còn trong git và `LOG.md`.

## Hệ quả
- Mọi thí nghiệm cũ (`sw_ranking_arena*`, `*_toy`) không chạy lại được trên code mới; số liệu giữ làm lịch
  sử trong `docs/experiments/LOG.md`. Báo cáo LaTeX vẫn dùng số đã xuất trong `report/common/generated/`.
- State router đổi `SCHEMA_VERSION` 1 → 2; router cũ phải fit lại.
- ADR 0001, 0003, 0005 bị thay thế. ADR 0004 (APGR hình thang) vẫn giữ.
