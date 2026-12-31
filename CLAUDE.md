# llm-router

Định tuyến mỗi câu hỏi tới **đúng một** trong ba vai trò model: **Math** (câu toán), **Small** (câu thường,
dễ), **Strong** (câu thường, khó). Người dùng chọn model cho từng vai trò; router làm việc trên **tier năng
lực 1 (yếu) → 5 (mạnh)** nên không train lại khi đổi model. Nền: RouteLLM (Ong et al., ICLR 2025), mở
rộng lên 3 vai trò; dữ liệu train EmbedLLM. Thiết kế: `docs/thiet-ke-3-vai-tro.md`. Quyết định đổi khung:
ADR 0006. Trạng thái và việc đang làm: @docs/ROADMAP.md

## Lệnh thường dùng

- Cài: `uv venv --python 3.11 && source .venv/bin/activate && uv pip install -e ".[dev,openai,hf,plot]"`
- Test nhanh (offline, dữ liệu giả lập): `make test` hoặc `python -m pytest -q -m "not slow and not network"`
- Lint/format: `ruff check --fix . && ruff format .`
- Tải + chuyển EmbedLLM (~3,3 GB, một lần): `python -m llmrouter prepare-data --config configs/experiments/sw_ranking_embedllm.yaml`
- Chạy nhanh trên mẫu 2000 câu, bge-small: `make smoke`; một thí nghiệm đầy đủ: `make run EXP=<tên>`
- Vòng đời router: `python -m llmrouter {info|fit|calibrate|evaluate|report} --config configs/experiments/<x>.yaml`
- Chọn siêu tham số trên val (lưới ở `sweep.grid`, ADR 0009): `python -m llmrouter sweep --config configs/experiments/sw_ranking_embedllm_small_sweep.yaml`
- Cổng toán: `python -m llmrouter {gate-fit|gate-evaluate} --config configs/experiments/gate_embedllm.yaml`
- Chọn vai trò cho câu hỏi: `python -m llmrouter route --config configs/serving/demo.yaml --prompt "..."`
- Ghi đè cấu hình một lần: `--set router.params.gamma=5`, `--set data.sample_questions=2000`
- App (ADR 0008): `make api` (`python -m llmrouter.api --config configs/serving/app.yaml`) rồi `make ui`
  (Streamlit); cài thêm extra `app`; khoá mã hoá API key trong biến `LLMROUTER_SECRET_KEY`

Thêm gói Python: sửa `pyproject.toml` rồi `uv pip install -e ".[...]"`. Không `pip install` lẻ.

## Bản đồ code

- `src/llmrouter/data/` — schema (correctness, battle, benchmark), nguồn EmbedLLM, chia train/val/test theo
  câu, tier theo độ chính xác + trận giữa các tier (`tiers.py`), nhiễm chéo
- `src/llmrouter/routers/base.py` — giao diện `Router`: `fit`, `tier_scores`, `strong_win_rate(prompts, strong_tier, weak_tier)`, `save`, `load`
- `src/llmrouter/routers/<tên>/` — mỗi thuật toán một thư mục (`random`, `sw_ranking`, `matrix_factorization`, `logreg`), đăng ký `@ROUTERS.register`
- `src/llmrouter/gate/` — cổng toán `MathGate` (`logreg`, mốc `keyword`), τ theo precision
- `src/llmrouter/routing/roles.py` — chọn vai trò theo bảng 1/2/3 model, α từ tập tham chiếu
- `src/llmrouter/embeddings/` — `Embedder` + provider, cache theo (dữ liệu, embedder)
- `src/llmrouter/evaluation/` — PGR, APGR, CPT; benchmark cặp model/tier từ bảng correctness; chỉ số cổng toán
- `src/llmrouter/llm/` — chi phí token (client OpenAI ở giai đoạn 2)
- `src/llmrouter/{api,store,library,ui}/` — app bản tối thiểu: FastAPI (`api/app.py`), SQLite + key mã hoá
  (`store/`), tra tier và kiểm tra/gợi ý cấu hình (`library/`), Streamlit chỉ gọi API (`ui/`); gọi model ở
  `llm/client.py`
- `configs/` — embeddings/, data/ (`embedllm.yaml`: split, tier, cặp đánh giá), experiments/, serving/
- `experiments/<tên>/` — đầu ra do CLI sinh ra (`router/`, `tiers.json`, `reference_scores.npz`, `eval/<cặp>/<bộ>/`)
- `tests/synthetic.py` — dữ liệu giả lập định dạng EmbedLLM, **chỉ dùng trong test**
- `docs/experiments/LOG.md` — log chung: dòng thời gian, bảng kết quả, bảng dữ liệu
- `docs/experiments/log/<router>.md` — log riêng từng thuật toán (cả `math_gate.md`); `log/khung.md` — phần dùng chung
- `docs/decisions/` — nhật ký quyết định (ADR); `docs/experiments/<router>.md` — giải thích từng thuật toán
- `report/` — khóa luận LaTeX; `report/common/` — style, `refs.bib`, số liệu do `report/tools/export_results.py`
  sinh từ `experiments/` (dùng `\res{exp}{<cặp>/<bộ>}{key}`, không gõ số tay). Theo khung 3 vai trò; chỗ chưa viết đánh dấu `\TODO`.
- `progress-report/<router>.tex` — báo cáo tiến độ từng thuật toán; khuôn `_template.tex`
- Build (pdfLaTeX + biber qua `latexmkrc`): `cd report && latexmk` (`-pvc -view=none` để tự build lại; một chương: bỏ chú thích
  `\includeonly` trong `main.tex`), `cd progress-report && latexmk sw_ranking.tex`; cập nhật số: `python report/tools/export_results.py`

## Bất biến (không phá vỡ)

1. **Một giao diện router theo tier.** Router mới chỉ cài `tier_scores()` (+ `fit()` nếu học tham số),
   trả `(n, n_tiers)`; `P = σ(θ[strong] − θ[weak])` do lớp cơ sở tính. Router không biết tên model; cặp
   tier chỉ đến lúc chạy. Không sửa `cli.py`, `pipeline.py`, `evaluation/` để phục vụ riêng một router;
   nếu buộc phải sửa phần dùng chung, ghi ADR trong `docs/decisions/` trước.
2. **Hai định dạng dữ liệu.** Nguồn gốc đổi về bảng correctness `prompt_id, prompt, category, model,
   correct`; router fit trên battle `prompt, model_a, model_b, winner, source, weight` + `tier_a, tier_b`
   (tier 1 = yếu nhất), `winner ∈ {model_a, model_b, tie}`. Chuyển đổi nằm trong `data/`, không nằm trong router.
3. **Cấu hình tách khỏi code.** Model, embedder, dữ liệu, regex loại model / nhận câu toán, siêu tham số
   đi qua YAML hoặc `--set`. Không hard-code tên model, đường dẫn, khóa API, giá token trong `src/`.
4. **`P ≥ α → Strong`, `p_math ≥ τ → Math`.** α chỉ đến từ phân vị trên tập tham chiếu (val, qua
   `calibrate`); τ chỉ đến từ `gate-fit` (precision mục tiêu trên val). Router và gate không tự đặt ngưỡng.
5. **Kết quả không sửa tay.** `experiments/` chỉ do CLI ghi. Muốn số khác thì chạy lại, không sửa file.
6. **Không rò rỉ dữ liệu đánh giá.** Chia theo câu hỏi; tier và router chỉ dùng train; siêu tham số chọn
   trên val; số báo cáo chỉ từ test, sau khi loại câu có cosine ≥ 0.95 với câu train.
7. **So với baseline.** Mọi con số router báo cáo phải kèm `random` (cùng test, cùng seed); khi có
   `matrix_factorization` thì so SW và MF với nhau (ADR 0010). Cổng toán kèm mốc `keyword`.

## Quy trình làm việc

- Việc lớn (router mới, đổi phần dùng chung, thêm nguồn dữ liệu): vào plan mode, viết kế hoạch,
  chờ duyệt rồi mới sửa code.
- Cài thuật toán mới: dùng `/add-router <tên>`. Thứ tự cố định: đọc bài báo/tài liệu → test toán
  học trên dữ liệu nhỏ → router → test end-to-end (`tests/test_e2e.py`) → tài liệu `docs/experiments/<tên>.md` →
  log `docs/experiments/log/<tên>.md` → ROADMAP.
- Làm việc trên dữ liệu thật (EmbedLLM, mẫu nhỏ bằng `data.sample_questions` khi cần nhanh); dữ liệu giả
  lập chỉ dùng trong test.
- **Có thay đổi là ghi log**, trong cùng lượt làm việc, để dùng viết báo cáo. Thay đổi của một router
  hoặc cổng toán (code, siêu tham số, dữ liệu fit, lần chạy thí nghiệm) → một mục có ngày trong
  `docs/experiments/log/<router>.md`; thay đổi phần dùng chung (`data/`, `evaluation/`, `embeddings/`,
  `llm/`, `routing/`, `cli.py`, `pipeline.py`) → `docs/experiments/log/khung.md`; mốc đáng kể (router mới,
  nguồn dữ liệu mới, kết quả đổi kết luận) → thêm mục "vấn đề bước trước → cách giải → kết quả → vấn đề còn
  lại" vào dòng thời gian của `docs/experiments/LOG.md`. Khuôn một mục ở đầu `log/sw_ranking.md`. Không tạo
  file ghi chép ngoài ba chỗ này. Sửa vặt (chính tả, format, đổi tên) không cần ghi.
- Chạy và so sánh thí nghiệm: `/run-experiment`, `/compare-experiments`. Phân tích câu bị định
  tuyến sai: `/analyze-misroutes`. Ghi quyết định: `/log-decision`.
- Mỗi thay đổi code phải có test đi kèm và `make test` xanh trước khi báo xong.
- Commit nhỏ, thông điệp tiếng Anh dạng `router(sw): add top_k cutoff`. Không commit `data/`,
  `experiments/`, `.env`.

## Chi phí và khóa API

- Tải EmbedLLM và embed bằng model local là miễn phí nhưng nặng (3,3 GB; bge-m3 trên CPU cho ~36k câu có
  thể mất hàng giờ): hỏi trước khi chạy lần đầu hoặc chạy đầy đủ.
- Chỉ gọi API trả phí khi người dùng yêu cầu, và nêu ước lượng chi phí (số câu × token × giá) trước khi chạy.
- Khóa API đọc từ biến môi trường (`.env`); không đọc, in hay ghi giá trị khóa vào bất kỳ file nào.
- Lệnh tốn tiền hoặc tốn GPU (sinh câu trả lời, gán nhãn tập hiệu chỉnh, Đo nhanh, huấn luyện BERT/LLM)
  luôn hỏi trước, kể cả khi đang ở chế độ tự động.

## Phong cách

- Python 3.10+, type hints đầy đủ, `ruff` là chuẩn; numpy vector hoá thay vì vòng lặp Python khi xử lý
  battle/embedding.
- Tài liệu và giải thích cho người dùng viết tiếng Việt; tên biến, docstring, commit viết tiếng Anh.
- Khi tóm tắt kết quả: luôn nêu cặp (tier/model), bộ benchmark, dữ liệu huấn luyện, APGR, CPT(50%), CPT(80%)
  và mốc random.
