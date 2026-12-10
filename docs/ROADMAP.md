# Lộ trình

Cập nhật khi một router đổi trạng thái hoặc khi có kết quả thí nghiệm mới (mạch dự án và bảng kết quả ở
`docs/experiments/LOG.md`, chi tiết từng thuật toán ở `docs/experiments/log/`). Giữ file ngắn: nó được nạp
vào mọi phiên qua CLAUDE.md. Thiết kế đầy đủ: `docs/thiet-ke-3-vai-tro.md`; quyết định đổi khung: ADR 0006.

## Giai đoạn

Mỗi giai đoạn chỉ bắt đầu khi giai đoạn trước qua cổng kiểm tra. Chỉ giai đoạn 4 cần host model.

1. **Dữ liệu và router** — EmbedLLM → tier battles, 5 tier, SW Ranking, cổng toán, mốc logreg (laptop).
   ← đang làm: khung + code xong (2026-12-10), chưa chạy trên dữ liệu thật.
   *Cổng*: SW và cổng toán thắng random và logistic regression trên val.
2. **Router API** — FastAPI `/v1/chat/completions`, cấu hình SQLite, dự phòng, log chi phí (`api/`, `store/`).
   *Cổng*: tập test qua API khớp kết quả `evaluate`.
3. **Giao diện và Thư viện model** — Streamlit 4 màn hình, Kiểm tra kết nối, Đo nhanh, gợi ý cấu hình
   (`ui/`, `library/`). *Cổng*: cấu hình 1, 2, 3 model định tuyến đúng (test tầng 1).
4. **Host model và hiệu chỉnh** — Math/Small/Strong thật; gán nhãn 300–500 câu thường (có tiếng Việt) +
   ~200 câu toán; chốt ngưỡng. *Cổng*: ≥ 90% chất lượng Strong với ≤ 50% lượt gọi Strong (đề xuất).
5. **MF và đánh giá đầy đủ** — Matrix Factorization, so với SW; đổi cặp model qua UI; chạy ngầm so với Strong.

## Trạng thái thành phần

| Thành phần | Trạng thái | Tài liệu | Ghi chú |
| --- | --- | --- | --- |
| `random` | xong, có test | — | mốc, APGR ≈ 0.50 |
| `sw_ranking` | xong, có test | `docs/experiments/sw_ranking.md`, log `log/sw_ranking.md` | chuyển sang tier (2026-12-10); số Arena cũ chỉ còn trong LOG.md |
| `logreg` | xong, có test | `docs/experiments/logreg.md`, log `log/logreg.md` | mốc bắt buộc của cổng G1 |
| cổng toán `logreg` / `keyword` | xong, có test | `docs/experiments/math_gate.md`, log `log/math_gate.md` | τ theo precision trên val |
| `matrix_factorization` | chưa bắt đầu | — | giai đoạn 5, CPU được |
| API, SQLite, thư viện model, UI | stub | `src/llmrouter/{api,store,library,ui}` | giai đoạn 2–3 |

## Việc tiếp theo của giai đoạn 1

- `prepare-data` (tải ~3,3 GB) → `info`: config đã chỉnh theo mẫu thật (2026-12-10); kiểm số câu mỗi phần,
  tier của các model trong `eval.pairs` và overlay giấu model, RAM.
- Kiểm tra phụ (ADR 0007): giấu bộ (`*_embedllm_lobo.yaml`, xoay 10 bộ), giấu model (`*_embedllm_lomo.yaml`).
- `make smoke` (2000 câu, bge-small), rồi chạy đầy đủ với bge-m3 (hỏi trước: lâu trên CPU).
- Chọn số tier trên val: 3, 5, 7, 10 (`--set data.n_tiers=…`); quét `gamma`, `top_k`; `tie_policy` half/drop.
- Báo cáo LaTeX (`report/`) chưa cập nhật theo khung mới.

## Câu hỏi mở

- Chốt chỉ số thành công; bộ model chính (họ Llama 8B/70B qua API miễn phí hay khác).
- Có cho câu toán khó leo thang lên Strong khi đủ 3 vai trò không (v1: không).
- Benchmark ngoài: tập test tự gán nhãn bằng model thật (giai đoạn 4) và LLMRouterBench (model đời mới).
