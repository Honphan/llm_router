---
name: add-router
description: Cài một thuật toán định tuyến dễ/khó mới theo tier (matrix_factorization, bert, causal_llm, hoặc biến thể) vào khung llm-router theo đúng giao diện Router, kèm test, cấu hình và tài liệu. Dùng khi người dùng muốn thêm, cài đặt hay tái hiện một router.
argument-hint: <tên_router>
arguments: [name]
---

# Thêm router `$name`

Làm tuần tự; không nhảy bước. Mỗi bước xong thì đánh dấu trong task list.

## 1. Hiểu thuật toán trước khi code
- Đọc phần tương ứng của bài báo RouteLLM (mục 4.2) và `docs/` liên quan. Viết ra (trong kế hoạch,
  chưa vào code): đầu vào, tham số học được, hàm mất mát, cách ra điểm `θ[t]` cho từng tier (để
  `P = σ(θ[strong] − θ[weak])` dùng được cho mọi cặp tier), siêu tham số mặc định.
- Nếu `$name` cần GPU, ghi rõ cấu hình tối thiểu và đường chạy CPU nhỏ để test.
- Vào plan mode, trình kế hoạch, chờ người dùng duyệt.

## 2. Phần toán, có test trước
- Tạo `src/llmrouter/routers/$name/` với module toán thuần (không I/O).
- Viết `tests/test_$name.py`: một ví dụ nhỏ tính tay hoặc so với lời giải tham chiếu; kiểm shape,
  không NaN, tính đơn điệu khi dữ liệu nghiêng hẳn về tier cao. Dữ liệu nhỏ lấy từ `tests/synthetic.py`
  và fixture `tier_battles` trong `tests/conftest.py`.

## 3. Router
- Theo khung trong [router_template.md](router_template.md). Tuân thủ `.claude/rules/routers.md`.
- Đăng ký `@ROUTERS.register("$name")`, import trong `routers/__init__.py`.
- Không sửa `cli.py`, `evaluation/`, `calibrate`. Nếu bắt buộc, dừng lại và đề xuất ADR.

## 4. Cấu hình và chạy thử
- Thêm router vào vòng CLI của `tests/test_e2e.py` (dữ liệu giả lập định dạng EmbedLLM, embedder `hashing`):
  kỳ vọng APGR hơn random rõ rệt; nếu không, tìm lỗi trước khi đi tiếp.
- Tạo `configs/experiments/${name}_embedllm.yaml` (include `../embeddings/bge_m3.yaml`, `../data/embedllm.yaml`).
- Chạy thử trên mẫu nhỏ dữ liệu thật (hỏi người dùng trước nếu chưa có `data/processed/embedllm_correctness.parquet`):
  `fit`, `calibrate`, `evaluate` với `--set data.sample_questions=2000 --set name=${name}_smoke`; so với
  `random` và `sw_ranking` trên cùng cặp.

## 5. Tài liệu và trạng thái
- Viết `docs/experiments/$name.md` theo khung của `docs/experiments/sw_ranking.md`: trực giác, bảng công
  thức ↔ vị trí code, khác biệt so với bài báo, bảng núm vặn, thí nghiệm gợi ý.
- Tạo `docs/experiments/log/$name.md` theo khuôn ở đầu `docs/experiments/log/sw_ranking.md`, với mục đầu
  tiên cho đợt cài đặt này: router trước vướng gì, router này giải thế nào, kết quả kèm random và sw_ranking.
- Thêm một mục vào "Dòng thời gian" của `docs/experiments/LOG.md` (vấn đề của bước trước → cách giải →
  kết quả → vấn đề còn lại).
- Báo cáo tiến độ LaTeX: `Copy-Item progress-report/_template.tex progress-report/$name.tex`, điền các
  mục (số liệu chỉ qua `\res{<exp>}{<cặp>/<bộ>}{<key>}`), chạy `python report/tools/export_results.py` rồi `cd progress-report && latexmk $name.tex`.
  Khi router đã có kết quả thật, bổ sung chương tương ứng trong `report/chapters/`.
- Cập nhật bảng trạng thái trong `docs/ROADMAP.md`.
- Chạy `make test`. Nhờ subagent `code-reviewer` rà lại diff trước khi báo xong.

## Báo cáo cuối
Nêu: file đã tạo, kết quả (cặp, bộ, APGR, CPT(50%), mốc random, so với sw_ranking), việc còn lại (ví dụ chạy đầy đủ cần GPU).
