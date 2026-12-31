# Lộ trình

Cập nhật khi một router đổi trạng thái hoặc khi có kết quả thí nghiệm mới (mạch dự án và bảng kết quả ở
`docs/experiments/LOG.md`, chi tiết từng thuật toán ở `docs/experiments/log/`). Giữ file ngắn: nó được nạp
vào mọi phiên qua CLAUDE.md. Thiết kế đầy đủ: `docs/thiet-ke-3-vai-tro.md`; quyết định đổi khung: ADR 0006.

## Giai đoạn

Mỗi giai đoạn chỉ bắt đầu khi giai đoạn trước qua cổng kiểm tra. Chỉ giai đoạn 4 cần host model.

1. **Dữ liệu và router** — EmbedLLM → tier battles, 5 tier, SW Ranking, cổng toán (laptop).
   ← đang làm: khung + code xong, dữ liệu EmbedLLM đã chia tier (2026-12-10); quét `gamma`/`top_k` trên val với bge-small (2026-12-29): SW tinh chỉnh APGR test 0,60–0,70, random ≈ 0,50. Cổng đạt theo mốc của ADR 0010 với bge-small, nhưng chỉ cho loại câu đã gặp (giấu bộ: 0,50–0,55). bge-m3 (2026-12-30): APGR test 0,62–0,72, giấu bộ 0,50–0,58.
   *Cổng*: SW thắng random, cổng toán thắng `keyword` (ADR 0010; trước đó đòi thắng cả logreg).
2. **Router API** — FastAPI `/v1/chat/completions`, cấu hình SQLite, dự phòng, log chi phí (`api/`, `store/`).
   ← bản tối thiểu xong (2026-12-13, ADR 0008), chạy được với 3 model thật trên máy (Ollama CPU, 2026-12-30);
   chưa kiểm cổng (tập test qua API).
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
| `sw_ranking` | xong, có test | `docs/experiments/sw_ranking.md`, log `log/sw_ranking.md` | bge-small: `gamma = 1e4`, `top_k = 100` chọn trên val (2026-12-29); bge-m3: `gamma = 100`, `top_k = 100` (2026-12-30); số Arena cũ chỉ còn trong LOG.md |
| `logreg` | xong, có test | `docs/experiments/logreg.md`, log `log/logreg.md` | tuỳ chọn, không còn là mốc (ADR 0010) |
| cổng toán `logreg` / `keyword` | xong, có test | `docs/experiments/math_gate.md`, log `log/math_gate.md` | τ theo precision trên val |
| `matrix_factorization` | xong bản theo tier, có test | `docs/experiments/matrix_factorization.md`, log `log/matrix_factorization.md` | bge-m3 (2026-12-31): `lr = 1e-2`, 30 epoch chọn trên val, đã sát trần; APGR test 0,63–0,71, random ≈ 0,50; kém SW tinh chỉnh ở tier 5/2 và 5/3, hai cặp kia chưa rõ; giấu bộ còn 0,50–0,55, không tốt hơn SW |
| API, SQLite, thư viện model, UI | bản tối thiểu, có test | ADR 0008, log `log/khung.md` | làm song song giai đoạn 1 (2026-12-13); `make api`, `make ui`; đã chạy với 3 model Ollama trên CPU (2026-12-30); chưa Đo nhanh |

## Việc tiếp theo của giai đoạn 1

- ~~`prepare-data` → `info`~~ xong 2026-12-10: 35.673 câu × 112 model; train/val/test 28.502 / 3.528 / 3.431;
  5 tier trên 102 model; 4 cặp trong `eval.pairs` là tier 5 / tier 4 (`log/khung.md`). Embed bge-m3 trên CPU: khoảng 95 phút.
- Kiểm tra phụ (ADR 0007): ~~giấu bộ~~ xong 2026-12-29 với bge-small: SW gần như chỉ hiệu quả với loại câu có trong train
  (APGR gộp 0,50–0,55 so với 0,60–0,70), cổng toán vẫn tốt (recall 0,85–0,97). Còn giấu model (`*_embedllm_lomo.yaml`).
- ~~`make smoke`~~ xong 2026-12-12; ~~chạy đầy đủ bge-small~~ xong 2026-12-13 (`*_full_small`, LOG.md vấn đề
  mở C, H, I, J); ~~quét `gamma`/`top_k` với bge-small~~ xong 2026-12-29 (`sw_ranking_tuned_small`). Tiếp: mốc
  trung bình theo bộ; ~~bge-m3~~ xong 2026-12-30 (`sw_ranking_tuned_m3`, `gate_embedllm`); giấu bộ cho `logreg`; ~~app dùng bge-m3~~ xong 2026-12-30;
  thanh trượt còn lệch với câu đề thi, cả Anh lẫn Việt (25% thành 46–48%: `log/sw_ranking.md`).
- ~~Chọn số tier trên val~~ xong 2026-12-30: giữ 5 (ADR 0011). ~~`tie_policy`~~: giữ `half`, hơn `drop` 0,017 APGR val. `sweep` chưa quét được `data.*` (ADR 0009).
- Báo cáo LaTeX: khung `report/` và `progress-report/` dựng lại theo 3 vai trò (2026-12-30, `log/khung.md`); còn các chỗ `\TODO`.

## Câu hỏi mở

- Chốt chỉ số thành công; bộ model chính (họ Llama 8B/70B qua API miễn phí hay khác).
- Có cho câu toán khó leo thang lên Strong khi đủ 3 vai trò không (v1: không).
- Benchmark ngoài: tập test tự gán nhãn bằng model thật (giai đoạn 4) và LLMRouterBench (model đời mới).
