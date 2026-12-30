# Nhật ký khung dùng chung

Nhật ký của phần mà mọi router dùng chung: schema và nguồn dữ liệu, tier, embedding, hiệu chỉnh ngưỡng,
đánh giá (PGR / APGR / CPT), chọn vai trò (`routing/`), CLI, và baseline `random`. Mỗi thay đổi một mục có ngày, mới nhất ở trên,
theo khuôn ở [`sw_ranking.md`](sw_ranking.md#khuôn-một-mục). Mạch chung của dự án: [`../LOG.md`](../LOG.md).
Quyết định có phương án bị loại ghi thành ADR ở `docs/decisions/`; ở đây chỉ tóm tắt và trỏ sang.

## Mục lục

| Ngày | Thay đổi | ADR | Ảnh hưởng tới số liệu cũ |
| --- | --- | --- | --- |
| 2026-12-30 | app chuyển sang router và cổng toán bge-m3 (`configs/serving/app.yaml`) | không | không |
| 2026-12-30 | so `tie_policy` half và drop trên val với SW, bge-m3: giữ `half` | không | không |
| 2026-12-30 | chọn số tier trên val (3, 5, 7, 10) với SW, bge-m3: giữ 5 | 0011 | không |
| 2026-12-30 | chạy app với 3 model thật trên máy cá nhân (Ollama, CPU): `qwen2-math:7b`, `gemma:2b`, `llama3:8b` | không | không |
| 2026-12-30 | thay khung báo cáo LaTeX bằng bản mới, bỏ `export_results.py` và `progress-report/`; test xuất số liệu bỏ qua khi không có script; app dùng `sw_ranking_tuned_small`, tăng thời gian chờ | không | không |
| 2026-12-30 | dựng lại báo cáo LaTeX theo khung 3 vai trò (`report/`, `progress-report/`), `export_results.py` đọc cấu trúc `eval/<cặp>/<bộ>/`; build bằng `latexmk` | không | không; chỉ đọc `experiments/` |
| 2026-12-29 | mốc bắt buộc của router chỉ còn `random`, sau này so với MF | 0010 | không; số `logreg` cũ giữ nguyên |
| 2026-12-29 | lệnh `sweep`: quét lưới `router.params`, chấm trên val (`evaluation/sweep.py`, `pipeline.sweep`); bỏ qua test xuất báo cáo khi `report/` trống | 0009 | không; `fit`, `calibrate`, `evaluate` giữ nguyên |
| 2026-12-13 | Router API (FastAPI) + SQLite + UI Streamlit bản tối thiểu (`api/`, `store/`, `library/`, `ui/`, `llm/client.py`); `fakes.py` cho test | 0008 | không; chỉ đọc `experiments/` |
| 2026-12-10 | tải EmbedLLM thật; nhãn trùng (câu, model) lấy trung bình thay vì giữ dòng đầu; chia tier lần đầu | 0007 | chưa có số liệu theo khung mới |
| 2026-12-10 | config EmbedLLM theo dữ liệu thật (cắt few-shot, bỏ boilerplate, 10 nhóm bộ, câu toán); chia theo nhóm câu; giấu bộ / giấu model | 0007 | chưa có số liệu theo khung mới |
| 2026-12-10 | sửa sau rà soát: chia theo nội dung câu, lọc nhiễm chéo cả val và cổng toán, α trên câu không phải toán, kiểm tier so với `tiers.json`, embed một lần mỗi bước, `evaluate` không dừng vì một tập con | 0006 | chưa có số liệu theo khung mới |
| 2026-12-10 | đổi khung sang 3 vai trò: bảng correctness + EmbedLLM, tier theo độ chính xác (1 = yếu), trận giữa tier, chia train/val/test theo câu, giao diện router theo tier, cổng toán, chọn vai trò, benchmark theo cặp và theo bộ; xoá Arena/judge/RouteLLM/toy | 0006 | mọi thí nghiệm cũ không chạy lại được; số liệu giữ trong `LOG.md` |
| 2026-11-30 | báo cáo LaTeX trong repo: `report/` (khóa luận), `progress-report/` (từng thuật toán); script xuất số liệu | không | không; chỉ đọc `experiments/` |
| 2026-11-14 | nguồn dữ liệu `gpt4_judge`; `check_pair` chỉ cấm hai model cùng tier | 0005 | không; thí nghiệm Arena-only giữ nguyên |
| 2026-11-11 | pipeline dữ liệu thật: tải và chuyển đổi Arena 55k, ba benchmark; embedder local | 0003 | chưa có số liệu trước đó |
| 2026-11-11 | khung cơ bản chạy end-to-end offline với router `random`; APGR hình thang | 0003, 0004 | chưa có số liệu trước đó |

## Nhật ký

### 2026-12-30 — App chuyển sang bge-m3

- **Mục tiêu.** Với bge-small, thanh trượt 25% gần như không gửi câu tiếng Việt nào lên Strong và cổng toán chỉ nhận 26% câu toán tiếng Việt
  ([`sw_ranking.md`](sw_ranking.md), mục VMLU).
- **Thay đổi.** `configs/serving/app.yaml`: `router_experiment` → `experiments/sw_ranking_tuned_m3`, `gate_experiment` → `experiments/gate_embedllm`. Không
  đổi code; tier của các model giữ nguyên (`tiers.json` hai thí nghiệm giống nhau). α ở mức 25%: 0,660 → 0,689; τ = 0,468.
- **Quy trình chạy.** `python -m llmrouter.api --config configs/serving/app.yaml`, rồi gửi 7 câu qua `/v1/chat/completions`.
- **Sự cố.** Không có.
- **Kết quả.** 7/7 câu có câu trả lời, không phải dự phòng: 2 câu toán (1 tiếng Việt) vào Math; câu phân tích lịch sử tiếng Việt và câu Lesch-Nyhan
  vào Strong; 3 câu dễ vào Small, gồm "What is the capital of France?" (trước đó vào Strong). RAM còn trống 6,9 GiB khi nạp cả 3 model và bge-m3.
- **Hạn chế.** Thử 7 câu chỉ để kiểm đường chạy. `llama3:8b` trả lời câu hỏi tiếng Việt bằng tiếng Anh. Thanh trượt vẫn lệch với câu kiểu đề thi,
  cả tiếng Anh lẫn tiếng Việt (25% thành 46–48%, `sw_ranking.md`).

### 2026-12-30 — `tie_policy`: giữ `half`

#### Mục tiêu / vấn đề cần giải

`half` (câu hòa tính nửa trận thắng mỗi bên) chưa từng được so với `drop` (bỏ câu hòa). Giữa tier 5 và tier 2, phần hòa trung bình trên val là 67%.

#### Thay đổi

Không đổi code hay config.

#### Quy trình chạy

```bash
# T = half, drop; 8 cặp model thật cố định của lần chọn số tier
python -m llmrouter sweep --config configs/experiments/sw_ranking_embedllm_tier_sweep.yaml --set data.tie_policy=T \
  --set "sweep.grid.gamma=[1.0e+2, 10.0, 1.0e+4, 1.0e+6]" --set "sweep.grid.top_k=[100, 50, 300, 1000]" --set name=sw_ranking_tie_m3_T
```

CPU, 0 USD. CI bootstrap theo câu và phần "mọi cặp model" tính **ngoài CLI**. Không dùng test.

#### Sự cố

Không có.

#### Kết quả

SW, bge-m3, 5 tier, fit trên EmbedLLM train, chấm trên **val** 3.419 câu, mỗi cách dùng tham số tốt nhất của nó (`half`: 100 / 100; `drop`: 1e4 / 300):

| | `half` | `drop` | Random | Hiệu APGR [CI 95%] |
| --- | --- | --- | --- | --- |
| 8 cặp: APGR / CPT(50%) / CPT(80%) | 0,703 / 26,9% / 48,6% | 0,686 / 29,1% / 50,7% | 0,502 / 49,7% / 79,7% | +0,017 [+0,007, +0,025] |
| 3.586 cặp khác tier, lệch từ 0,05: APGR | 0,719 | 0,705 | — | +0,015 [+0,010, +0,020] |

`half` hơn ở cả 16 điểm lưới, ở cả 8 cặp (4 cặp có CI không chứa 0) và ở 80% trong 3.586 cặp. `drop` làm `P` trải rộng hơn: khoảng α 20–80% của
Llama-3 70B / 8B là 0,156 so với 0,061.

#### Nhận xét

`P` trải rộng hơn không có nghĩa là xếp hạng tốt hơn. Bỏ câu hòa làm mất thông tin "gọi model nào cũng như nhau", là điều router cần biết để
tiết kiệm lượt gọi Strong.

#### Hạn chế và việc tiếp theo

Mới thử với SW và bge-m3. Tham số chọn và chấm trên cùng val.

### 2026-12-30 — Chọn số tier trên val: giữ 5

#### Mục tiêu / vấn đề cần giải

Vấn đề mở D: số tier 5 chưa từng được kiểm. Tier chia theo độ chính xác trên train nên không đổi theo embedder, nhưng chất lượng router với
mỗi cách chia thì có.

#### Thay đổi

Config mới `configs/experiments/sw_ranking_embedllm_tier_sweep.yaml`: 8 cặp model thật cố định (chốt trước khi chạy) và lưới nhỏ 3 × 3
`gamma`, `top_k`. Không đổi code.

#### Quy trình chạy

```bash
# K = 3, 5, 7, 10
python -m llmrouter sweep --config configs/experiments/sw_ranking_embedllm_tier_sweep.yaml --set data.n_tiers=K --set name=sw_ranking_tiers_m3_K
```

Khoảng 3 phút cho cả bốn, CPU, 0 USD. Phần "mọi cặp model" và CI bootstrap theo câu tính **ngoài CLI**. Không dùng test.

#### Sự cố

Không có.

#### Kết quả

SW, bge-m3, `gamma = 100`, `top_k = 100`, fit trên EmbedLLM train, chấm trên **val** 3.419 câu. Cặp cùng tier không định tuyến được nên tính 0,5
(random theo định nghĩa ≈ 0,50):

| Số tier | 8 cặp cố định | Hiệu so với 5 tier [CI 95%] | 3.632 cặp lệch từ 0,05 | Hiệu so với 5 tier [CI 95%] | Cặp rơi vào cùng tier |
| --- | --- | --- | --- | --- | --- |
| 3 | 0,648 | [−0,069, −0,041] | 0,681 | −0,035 [−0,041, −0,030] | 17,8% |
| 5 | 0,703 | — | 0,717 | — | 1,3% |
| 7 | 0,704 | [−0,004, +0,008] | 0,719 | +0,002 [0,000, +0,003] | 0,2% |
| 10 | 0,705 | [−0,004, +0,009] | 0,721 | +0,004 [+0,002, +0,005] | 0,0% |

Trên 2.979 cặp mà cả bốn cách chia đều tách được: 0,720 / 0,722 / 0,721 / 0,723. Với lưới `gamma`, `top_k`, điểm tốt nhất của 5 / 7 / 10 tier là
0,7027 / 0,7059 / 0,7063 trên 8 cặp.

Số model mỗi tier: 5 tier 16 / 24 / 20 / 29 / 13; 10 tier 10 / 6 / 12 / 12 / 15 / 12 / 21 / 4 / 7 / 3.

#### Nhận xét

Số tier hầu như không đổi khả năng xếp hạng câu. Nó chủ yếu quyết định có tách được hai model hay không, và 5 tier đã tách được 98,7% số cặp.

#### Hạn chế và việc tiếp theo

- `gamma`, `top_k` = (100, 100) vốn chọn với 5 tier, hơi có lợi cho 5 tier.
- Mới thử với SW; thiết kế yêu cầu thử cả với Matrix Factorization. `tie_policy` chưa thử. Chưa xem số tier với giấu bộ.

### 2026-12-30 — Chạy app với 3 model thật trên máy cá nhân (Ollama, CPU)

#### Mục tiêu / vấn đề cần giải

App (ADR 0008) mới chỉ thử với endpoint không gọi được. Cần biết máy cá nhân có host nổi cả 3 vai trò không và đường đi
đầy đủ (định tuyến → gọi model → trả lời → log) có chạy không.

#### Thay đổi

- Không đổi code. `configs/serving/app.yaml`: router `sw_ranking_tuned_small`; thời gian chờ model 300 s, UI 620 s.
- Máy: i7-13700, RAM 32 GB, không có GPU rời. Ollama 0.40.26, model ở `D:\ollama\models`. Biến môi trường mức User:
  `OLLAMA_MODELS`, `OLLAMA_MAX_LOADED_MODELS=3`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_KEEP_ALIVE=30m`.
- Vai trò (lưu trong `data/app/llmrouter.sqlite`), thanh trượt 25% Strong:

| Vai trò | Model | Lượng tử | Tier | RAM khi nạp | Token/giây |
| --- | --- | --- | --- | --- | --- |
| Math | `qwen2-math:7b` | Q4_0 | — | 4,82 GB | 11,6 |
| Small | `gemma:2b-instruct-q4_K_M` | Q4_K_M | 1 | 1,95 GB | 26,2 |
| Strong | `llama3:8b-instruct-q4_K_M` | Q4_K_M | 4 | 5,58 GB | 9,4 |

#### Quy trình chạy

```bash
winget install --id Ollama.Ollama -e
ollama pull qwen2-math:7b
ollama pull gemma:2b-instruct-q4_K_M
ollama pull llama3:8b-instruct-q4_K_M
.venv/Scripts/python.exe -m llmrouter.api --config configs/serving/app.yaml
.venv/Scripts/python.exe -m streamlit run src/llmrouter/ui/app.py --server.address 127.0.0.1
```

#### Sự cố

- `qwen2.5-math` không có trong thư viện chính thức của Ollama: dùng `qwen2-math:7b`. `configs/serving/demo.yaml` vẫn ghi tên cũ.
- "Kiểm tra kết nối" của Math báo được nhưng câu trả lời rỗng, và câu trả lời của nó hay mở đầu bằng `:` hoặc xuống dòng.
  Có thể do template của Ollama thiếu xuống dòng sau `<|im_start|>assistant`; chưa kiểm chứng.

#### Kết quả

- Cả 3 model cùng nằm trong RAM (12,4 GB, 100% CPU); RAM trống từ 16,2 xuống 5,1 GiB. Tốc độ đo một lần mỗi model, tối đa 120 token.
- 10 câu qua `/v1/chat/completions` (tính ngoài CLI, tối đa 40 token) đều có câu trả lời. Ở 25%: 2 câu toán tiếng Anh sang Math
  (`p_math` 0,997 và 0,988), 6 câu còn lại có 1 sang Strong, 5 sang Small. Thanh trượt 100% đưa câu thử sang Strong.
- Dự phòng: đổi tên model Math thành tên không tồn tại thì Small trả lời, `fallback_from = math`; đã khôi phục.
- Bốn trang UI chạy không lỗi với API thật (`AppTest`), một câu chat có câu trả lời. Cổng 11434, 8000, 8501 chỉ nghe 127.0.0.1.

#### Nhận xét

- Định tuyến chạy đúng cơ chế nhưng vài quyết định không hợp lý: "What is the capital of France?" sang Strong (`P` 0,674, α 0,660),
  còn câu về hội chứng Lesch-Nyhan sang Small (0,644). Chỉ là vài câu ngoài phân phối train, không phải số đo chất lượng;
  phù hợp với vấn đề mở I (router chủ yếu nhận ra bộ).
- Câu toán tiếng Việt có `p_math` 0,402 < τ 0,632 nên sang Small: embedder bge-small chỉ cho tiếng Anh.

#### Hạn chế và việc tiếp theo

Strong chỉ là 8B (tier 4), chưa phải tier 5 của thiết kế. Chưa đưa tập test qua API (cổng giai đoạn 2). Chưa đặt giá nên phần
chi phí trên UI trống. Thử bge-m3 cho tiếng Việt.

### 2026-12-30 — Thay khung báo cáo, bỏ script xuất số liệu; đổi cấu hình app

#### Mục tiêu / vấn đề cần giải

Người dùng chủ động thay `report/` bằng khung mới, nên mục "Dựng lại báo cáo LaTeX" ngay dưới chỉ còn là lịch sử. Ba test của
`report/tools/export_results.py` lỗi vì script không còn.

#### Thay đổi

- `report/`: khung XeLaTeX mới (`chuong/`, `preamble.tex`, `thongtin.tex`, `thamkhao.bib`). Không còn `report/tools/`,
  `report/common/` và `progress-report/`.
- `tests/test_report_export.py`: bỏ qua khi không có `report/tools/export_results.py` (trước đó chỉ bỏ qua khi `report/` trống).
- `configs/serving/app.yaml` (người dùng sửa): `router_experiment` từ `sw_ranking_full_small` sang `sw_ranking_tuned_small`;
  `models.request_timeout_s` 120 → 300, `ui.request_timeout_s` 180 → 620, vì model chạy CPU có thể mất vài phút cho một câu.

#### Quy trình chạy

`python -m pytest -q -m "not slow and not network"`; chưa chạy lại app với cấu hình mới.

#### Sự cố

Không có.

#### Kết quả

213 test qua, 3 test bỏ qua.

#### Nhận xét

Không có.

#### Hạn chế và việc tiếp theo

- Số liệu không còn tự sinh vào báo cáo.
- `CLAUDE.md` và `docs/ROADMAP.md` vẫn mô tả khung báo cáo cũ.

### 2026-12-30 — Dựng lại báo cáo LaTeX theo khung 3 vai trò

#### Mục tiêu / vấn đề cần giải

`report/` và `progress-report/` trống trên máy này: git chỉ lưu gitlink (`b2d1f4f`, `c7a7abc`), không có `.gitmodules`, và không
tìm thấy bản gốc. Bản cũ (mục 2026-11-30) cũng viết cho khung gpt-4 / Mixtral và chỉ đọc `eval/<bộ>/`.

#### Thay đổi

- `report/`: `main.tex`, `frontmatter/`, `chapters/01–07`, `appendices/a_tai_hien.tex`. Có nội dung ngắn từ tài liệu thiết kế
  và log; phần chưa có là `\TODO{...}`. Tên thí nghiệm khai báo một chỗ trong `main.tex` (`\expSW`, `\expSWdef`, `\expGate`).
- `report/common/llmrouter.sty`: T5 + TeX Gyre Termes, `newtxmath`, biblatex/biber, `siunitx` dấu phẩy thập phân; macro `\res`,
  `\resrow`, `\resrandom`, `pgrplot`/`\pgrline`, `\code`. `\res` không có số thì in `??` và cảnh báo trong log.
- `report/tools/export_results.py`: `bench` là đường dẫn dưới `eval/` (`tier2_vs_tier5/all`); thêm `gate` (mốc từ khoá mang tiền
  tố `b`), `calib/<cặp>` và `tiers`. Test mới `test_export_reads_pair_gate_and_tier_layout`.
- `progress-report/`: `_template.tex`, `sw_ranking.tex`. Chưa viết lại `random.tex`.
- Bỏ `build.ps1`; cấu hình build nằm trong `latexmkrc`. Sửa `CLAUDE.md` và skill `add-router` theo.

#### Quy trình chạy

```bash
python report/tools/export_results.py
cd report && latexmk                          # build/main.pdf
cd progress-report && latexmk sw_ranking.tex  # build/sw_ranking.pdf
```

#### Sự cố

- `build.ps1` không chạy được: Group Policy đặt `MachinePolicy = Restricted`. Dùng thẳng `latexmk`.
- `siunitx` tách nhóm cả phần thập phân (`0,600.5`): đặt `group-digits=integer`.
- biblatex không có chuỗi tiếng Việt: ánh xạ sang tiếng Anh rồi định nghĩa lại các chuỗi cần dùng.

#### Kết quả

Khóa luận 20 trang, báo cáo `sw_ranking` 2 trang, không lỗi, không tràn lề, không tham chiếu hỏng. TeX Live 2026: build từ đầu
khoảng 19 giây (chạy cùng lúc với báo cáo tiến độ), sửa một chương khoảng 3,5 giây. Số trong PDF khớp log (tier 5 / tier 2: APGR
0,663, CPT(50%) 30,5%, CPT(80%) 55,5%, random 0,499).

#### Hạn chế và việc tiếp theo

- Hai gitlink đã gỡ khỏi index, file báo cáo nằm thẳng trong repo này, kể cả `common/generated/` (khoảng 1.060 file, 1,1 MB) để
  build được khi không có `experiments/`.
- Khoảng tin cậy và phép gộp giấu bộ tính ngoài CLI, chưa đưa vào báo cáo.
- Bìa, công trình liên quan, thảo luận và ảnh giao diện còn là `\TODO`.

### 2026-12-29 — Bỏ `logreg` khỏi so sánh bắt buộc

#### Mục tiêu / vấn đề cần giải

Người dùng chọn chỉ so SW Ranking với `random`, sau đó với Matrix Factorization
([ADR 0010](../../decisions/0010-drop-logreg-baseline.md)).

#### Thay đổi

Sửa mốc trong `CLAUDE.md`, `.claude/` (rules, skills, agent), ROADMAP, thiết kế, tài liệu router, và `make smoke` (không
còn chạy `logreg`). Code router `logreg`, test, config, cổng toán `logreg` và `experiments/logreg_*` giữ nguyên.

#### Quy trình chạy

Không có lần chạy nào.

#### Sự cố

Không có.

#### Kết quả

Không có số mới.

#### Nhận xét

Cổng G1 dễ qua hơn trước. Ở tham số mặc định `logreg` từng hơn SW 0,011–0,013 APGR (2026-12-13); báo cáo nên nêu.

#### Hạn chế và việc tiếp theo

Chưa so `logreg` với SW đã tinh chỉnh.

### 2026-12-29 — Lệnh `sweep`: chọn siêu tham số trên val

#### Mục tiêu / vấn đề cần giải

`evaluate` chỉ chấm trên test, nên chưa có cách quét `gamma`, `top_k` đúng bất biến 6 mà kết quả vẫn do CLI ghi
([ADR 0009](../../decisions/0009-sweep-on-val.md)). Ngoài ra 2 test trong `tests/test_report_export.py` đỏ trên máy
mới vì `report/` trống (mục 2026-12-22 của [`sw_ranking.md`](sw_ranking.md)).

#### Thay đổi

- `evaluation/sweep.py`: `expand_grid` (tích Descartes của `sweep.grid`, báo lỗi khi lưới rỗng hoặc giá trị không
  phải danh sách) và `select_best` (`mean_apgr` cao nhất; hoà thì lấy điểm đứng trước).
- `pipeline.sweep`: embed một lần; mỗi điểm lưới `fit` trên train rồi chấm APGR, CPT(50%), CPT(80%) trên val đã lọc
  nhiễm chéo, theo `eval.pairs`, kèm `random`. Ghi thêm `alpha_range_20_80` (độ rộng khoảng α ứng với 80% → 20% câu
  gửi Strong) để theo dõi việc `P` phẳng. Cặp không tính được APGR trên val thì bỏ qua và ghi vào `skipped_pairs`.
- Đầu ra chỉ có `sweep.json` và `config.resolved.json`; không lưu router, không tự áp dụng tham số thắng.
- `cli.py`: thêm lệnh `sweep`.
- `configs/experiments/sw_ranking_embedllm_small_sweep.yaml`: lưới 7 `gamma` (10 → 1e16) × 7 `top_k` (null → 20) =
  49 điểm, bge-small; giá trị mặc định đứng đầu.
- `tests/test_report_export.py`: bỏ qua khi `report/` không có hoặc trống; có nội dung mà thiếu script thì vẫn đỏ.
- Test mới: `tests/test_sweep.py`; `test_sweep_scores_val_only` trong `tests/test_e2e.py` (đảo nhãn test thì kết quả
  không đổi, đảo nhãn val thì đổi).

#### Quy trình chạy

```bash
python -m pytest -q -m "not slow and not network"   # 213 passed, 2 skipped
python -m llmrouter sweep --config configs/experiments/sw_ranking_embedllm_small_sweep.yaml
```

#### Sự cố

Không có.

#### Kết quả

Lệnh chạy hết 49 điểm trong khoảng 2 phút 45 giây (CPU). Số liệu ở mục 2026-12-29 của [`sw_ranking.md`](sw_ranking.md).

#### Nhận xét

Không có.

#### Hạn chế và việc tiếp theo

- Val vừa để chọn siêu tham số vừa là tập tham chiếu cho α, nên APGR val của cấu hình thắng là lạc quan; số báo cáo
  vẫn chỉ lấy từ test.
- Chưa quét được `data.*` (số tier, `tie_policy`).
- Tiếp: ghi tham số thắng vào config riêng rồi `fit` → `calibrate` → `evaluate` một lần trên test.

### 2026-12-13 — Router API, SQLite và giao diện Streamlit (bản tối thiểu)

#### Mục tiêu / vấn đề cần giải

Có ứng dụng để chọn model cho từng vai trò, chat qua router và theo dõi chi phí (giai đoạn 2–3 của
thiết kế), dùng lõi định tuyến hiện có mà không sửa. Làm song song với giai đoạn 1 theo lựa chọn của người
dùng ([ADR 0008](../../decisions/0008-router-api-and-ui.md)).

#### Thay đổi

- `store/db.py`, `store/crypto.py`: SQLite (`models`, `profiles`, `config` có lịch sử, `requests`,
  `feedback`); API key mã hoá Fernet, khoá từ biến môi trường `secrets.env_var`.
- `library/profiles.py`: tra tier trong `tiers.json`, khớp đúng tên chuẩn hoá hoặc gần đúng (`difflib`, cùng
  cỡ tham số, trừ 0,25 khi khác phiên bản chính). `library/suggest.py`: lỗi bắt buộc từ
  `RoleConfig.validate`, cảnh báo theo bảng quy tắc của thiết kế, gợi ý vai trò cho cả thư viện.
- `llm/client.py`: gọi `/chat/completions` bằng httpx, retry 429/5xx với backoff mũ, token ước lượng khi
  endpoint không trả `usage`.
- `api/app.py` (+ `__main__.py`): `/v1/chat/completions` (định tuyến bằng `pipeline.build_role_router` +
  `RoleRouter.decide`, dự phòng Math/Strong → Small, Small → Strong, trường `routing`), `/v1/models`,
  `/api/{status,tiers,models,config,feedback,stats}`.
- `ui/`: Streamlit 4 trang (Chat, Cấu hình vai trò, Thư viện model, Thống kê), chỉ gọi API qua `ui/client.py`.
- `configs/serving/app.yaml`; `pyproject.toml` extra `app`; `make api`, `make ui` (nghe `127.0.0.1`).
- Test: `test_{api,db,crypto,profiles,suggest,llm_client,ui_client,ui_pages}.py`; gate/router giả lập của
  `test_roles.py` chuyển sang `tests/fakes.py`.

#### Quy trình chạy

```bash
uv pip install -e ".[dev,app,hf]"
python -m pytest -q -m "not slow and not network"          # 208 passed
python -m llmrouter.api --config configs/serving/app.yaml   # hoặc make api
streamlit run src/llmrouter/ui/app.py                       # hoặc make ui
```

Kiểm tra tay với `sw_ranking_smoke` + `gate_smoke` rồi `sw_ranking_full_small` + `gate_full_small` (DB tạm,
không có Ollama trên máy): thêm 3 model, gợi ý cấu hình, chat 3 câu, xem 4 trang bằng `AppTest` nối API thật.

#### Sự cố

- Khớp tên `llama3:70b` xếp `Llama-2-70b-chat` trên `Meta-Llama-3-70B` (tên chuẩn hoá gần như trùng): thêm
  phạt khi khác phiên bản chính.
- Streamlit mặc định nghe mọi địa chỉ mạng: `make ui` đặt `--server.address 127.0.0.1`.
- Rà soát (agent code-reviewer) tìm ra và đã sửa, mỗi mục có test hồi quy:
  - key bị lộ qua thân lỗi 401 của endpoint (vào log, bảng `requests`, response): giờ được lọc;
  - đổi base URL thì key cũ bị gửi tới host mới: giờ key bị xoá; base URL chỉ nhận http(s) có host;
  - API không kiểm header Host: thêm `TrustedHostMiddleware` (`api.allowed_hosts`); lỗi 422 lặp lại body có
    key: thêm handler bỏ `input`;
  - giải mã key thất bại, URL hỏng, key không-ASCII làm 500 và bỏ qua dự phòng: đổi thành lỗi có kiểm soát;
  - UI báo đã gửi 👍/👎 kể cả khi lỗi;
  - `stream=true` bị bỏ qua âm thầm: giờ trả 400;
  - `update_model` không nguyên tử; `recent`/`limit` không giới hạn;
  - lý do dự phòng không được lưu: thêm cột `fallback_error`.

#### Kết quả

Toàn bộ test xanh (120 → 208). Với các thí nghiệm smoke, câu toán sang Math (p_math 0,95 ≥ τ 0,72). Hai câu
thường đều sang Small vì `P` phẳng: 0,600 và 0,596 so với α 0,603 ở 25% Strong. Model không gọi được thì
dự phòng được thử, câu lỗi được ghi log (HTTP 502). Với `sw_ranking_full_small`, α cho 20/50/80% Strong là
0,6005 / 0,5978 / 0,5950. Thanh trượt hoạt động, nhưng cả dải `P` chỉ rộng khoảng 0,006.

#### Nhận xét

`P` phẳng (vấn đề mở B) lộ ra rõ trên UI: α đổi ở chữ số thứ ba. Định tuyến vẫn đúng theo thứ hạng, nhưng
con số khó giải thích với người dùng.

#### Hạn chế và việc tiếp theo

Chưa có Đo nhanh và điểm toán, "So sánh với Strong", giá máy/giờ, streaming, xác thực. Chi phí "gửi hết
Strong" dùng cùng số token nên thấp hơn thực tế. Cần thử với Ollama thật (Kiểm tra kết nối, chat có câu trả
lời) và so `sw_ranking_full_small` với `logreg_full_small` trong app.

### 2026-12-10 — Tải EmbedLLM và chia tier lần đầu

#### Mục tiêu / vấn đề cần giải

Có dữ liệu thật để chia tier và kiểm các giả định của bộ đọc.

#### Thay đổi

- `data/sources/embedllm.py`: dòng trùng (câu, model) được **gộp bằng trung bình nhãn** thay vì giữ dòng đầu;
  log số cặp có nhãn mâu thuẫn. Test `test_convert_embedllm_averages_repeated_evaluations`.
- Bộ nhớ (pandas 3.1, chuỗi mặc định là Arrow): `prepare.convert_all` ghi cột văn bản dạng category;
  `io.load_correctness` đọc dạng dictionary rồi trả về cột object dùng chung một `str` mỗi giá trị
  (`io.shared_strings`); `schema.validate_correctness` không dùng `astype(str)` (`_object_strings`);
  `filters.filter_short_prompts` và chia dữ liệu trong `pipeline.prepare_data` tính theo câu duy nhất.
  Converter ghép văn bản câu bằng category. Test `test_correctness_round_trip_shares_prompt_strings`.

#### Quy trình chạy

```
python -m llmrouter prepare-data --config configs/experiments/sw_ranking_embedllm.yaml
```
Lần 1: tải 5 file (3,28 GB) + chuyển đổi, 21:38 → 21:44 (khoảng 7 phút). Lần 2–3 (sau khi sửa): chỉ chuyển
đổi, khoảng 1 phút, file thô giữ nguyên. Rồi:
```
python -m llmrouter info --config configs/experiments/sw_ranking_embedllm.yaml        # 89 giây
python -m llmrouter info --config configs/experiments/sw_ranking_embedllm_lomo.yaml
```
Phân tích thêm (tổng bình phương sai lệch theo số tier, ví dụ trận của một câu) bằng script tạm ngoài CLI.

#### Sự cố

Lần 1 báo bỏ 590.912 dòng trùng. Kiểm ngoài CLI (đọc lại các cột id/nhãn của ba file): 4.586.288 dòng thô
(train 3.814.272, val 383.488, test 388.528) nhưng chỉ 3.995.376 cặp (câu, model) duy nhất = 35.673 × 112.
Trùng nằm ở 4.943 câu (đủ 112 model mỗi câu), chủ yếu GPQA (397.040 cặp) và GSM8K (147.728): EmbedLLM gán
một `prompt_id` cho văn bản giống hệt của nhiều biến thể harness (GPQA main ⊂ extended, n-shot và generative;
GSM8K chấm hai lần) nhưng giữ nhãn từng lần chấm; 31.024 cặp mang hai category khác nhau. 77.581 cặp có nhãn
mâu thuẫn (trung bình 0,49), nên giữ dòng đầu là chọn ngẫu nhiên một lần chấm. Sửa: lấy trung bình.

`info` lần đầu: `ArrowMemoryError: malloc of size 1470942656 failed` khi đọc parquet (798 MB): cột prompt
lặp 112 lần thành một bộ đệm Arrow liền 1,47 GB, và `astype(str)` của pandas 3 sao chép thêm. Sửa như mục
"Thay đổi"; parquet còn 37 MB, `info` chạy được.

#### Kết quả

Bảng correctness: 3.995.376 dòng, 35.673 câu, 112 model; `correct` ∈ [0, 1] (phần lớn 0/1, cặp trùng có giá
trị trung gian). Sau lọc ≥ 16 ký tự: 3.971.632 dòng, 35.461 câu → 30.262 nhóm chia → train 28.502 / val 3.528
/ test 3.431 câu. 10 model chuyên toán bị loại (llemma ×2, MetaMath ×2, WizardLM-Math, deepseek-math,
zephyr-beta-math, llama2-13b-math, Sakura-…-Math, Moe-4x7b-math-reason-code), còn 102 model.

| Tier | Số model | Độ chính xác (train) | Trung bình ± độ lệch | Ví dụ |
| --- | --- | --- | --- | --- |
| 1 | 16 | 0,214–0,292 | 0,248 ± 0,022 | Qwen1.5-0.5B, gemma-2b/7b-it, pythia-12b, dolly-v2 |
| 2 | 24 | 0,305–0,366 | 0,342 ± 0,018 | Llama-2-7b-chat, vicuna-7b, CodeLlama-13/34b |
| 3 | 20 | 0,379–0,425 | 0,399 ± 0,014 | Mistral-7B-Instruct-v0.1, Llama-2-13b-chat, zephyr-7b-beta |
| 4 | 29 | 0,429–0,486 | 0,454 ± 0,015 | Llama-3-8B-Instruct 0,478, Qwen1.5-7B-Chat 0,430, Llama-2-70b-chat |
| 5 | 13 | 0,504–0,587 | 0,538 ± 0,024 | Llama-3-70B-Instruct 0,587, Yi-34B-Chat, Qwen1.5-32B-Chat 0,504 |

Tổng bình phương sai lệch trong tier (ngoài CLI): K = 1: 0,812; 2: 0,269; 3: 0,130; 4: 0,057; 5: 0,033;
7: 0,020; 10: 0,008. 710.176 dòng trận trên train (10 cặp tier × 28.502 câu, tổng trọng số 285.020).
Cả 4 cặp model trong config hợp lệ (Llama-3-70B-I tier 5 / 8B-I tier 4; Qwen1.5-32B tier 5 / 7B tier 4).
Giấu 4 model đó: tier gán theo val trùng tier khi có mặt (val 0,585 / 0,487 / 0,515 / 0,441).

#### Nhận xét

Category của một câu trùng lấy từ dòng đầu tiên gặp; với GPQA chỉ khác biến thể con, không đổi nhóm `gpqa`.
Độ chính xác đo "đúng trong harness này", không phải cỡ model: alpaca-dragon-72b đứng cuối tier 1 (0,214),
nhiều khả năng do không theo định dạng trả lời. Độ chính xác tối đa chỉ 0,587 vì GPQA/MedMCQA khó.

#### Hạn chế và việc tiếp theo

`info` → bảng tier; dữ liệu cũ (Arena, judge, RouteLLM, toy, cache embedding cũ) chờ người dùng xoá (luật
deny chặn Claude xoá `data*` / `experiments*`).

### 2026-12-10 — Config EmbedLLM theo dữ liệu thật; giao thức giấu bộ và giấu model

#### Mục tiêu / vấn đề cần giải

Config viết trước khi xem dữ liệu. Xem trực tiếp trên Hugging Face (`question_order.csv` 20 MB, `model_order.csv`,
40 MB đầu `train.csv`, tải vào scratchpad, không vào `data/`): 35.673 câu, 112 model, 80 category thuộc 10
bộ; `train.csv` có đủ cột `prompt`, `model_name`, `category`; EmbedLLM chia theo ô (câu, model) nên model 0
có 34.056 câu ở train. Ba lỗi: (1) GPQA 4.720 prompt chỉ là 546 câu gốc (biến thể xáo đáp án) → rò rỉ
giữa các phần; (2) mẫu cắt few-shot chỉ khớp GPQA n-shot (vốn không có ví dụ), không khớp GSM8K (5 ví dụ
giải, trung vị 2.955 ký tự) và TruthfulQA (6 cặp Q/A); (3) nhóm bộ chỉ có 4/10, regex câu toán không neo.
Thêm: chỉ có EmbedLLM nên cần cách kiểm tra ngoài phân phối (ADR 0007).

#### Thay đổi

- `configs/data/embedllm.yaml`: `fewshot_header_pattern` khớp cả `Question:` / `Q:` đầu prompt,
  `question_pattern` nhận cả `.Question:`; `strip_patterns` bỏ dòng đầu MMLU, tiền tố GPQA zero-shot,
  `Let's think step by step`, `Answer:` / `A:` cuối; `split_group_patterns` bỏ phần `Choices:`; 10 nhóm
  `eval.benchmark_groups` có neo; `gate.math_categories` = gsm8k, mathqa, asdiv, 3 môn toán MMLU, abstract
  algebra; khoá `holdout_groups`, `holdout_models` (rỗng).
- Overlay `configs/data/embedllm_lobo.yaml` (giấu gsm8k), `embedllm_lomo.yaml` (giấu Llama-3-70B/8B-Instruct,
  Qwen1.5-32B/7B-Chat, 4 cặp theo tên + `tier2_vs_tier5`); thí nghiệm `{random,sw_ranking,logreg}_embedllm_{lobo,lomo}.yaml`;
  `make lobo EXP=... [LOBO_GROUPS=...]`.
- `data/sources/embedllm.py`: `extract_question(..., strip_patterns)`, bước nào làm rỗng prompt thì bỏ qua.
- `data/tiers.py`: `assign_by_accuracy` (tier có trung bình độ chính xác gần nhất, hoà về tier thấp).
- `pipeline.py`: khoá nhóm chia (`_group_keys`), giấu bộ (cả nhóm câu sang test, nhóm sai tên báo lỗi), giấu
  model (bỏ khỏi tier, gán tier theo val, `PreparedData.side` / `model_tiers`), `info` và `tiers.json` ghi
  phần giấu, `summary.json` ghi `holdout_groups` và `held_out` từng bên; cặp cùng tier bị bỏ qua vào
  `skipped_pairs` thay vì dừng.
- `evaluation/benchmarks.py`: `pair_benchmark(..., model_tiers)`: tên model tra ở bảng rộng, `tier:K` chỉ
  gồm model đã chia tier. Metric không đổi.
- Test: mẫu config trên prompt tự viết theo từng dạng harness, `assign_by_accuracy`, model giấu không vào
  trung bình tier, chia theo nhóm, giấu bộ, giấu model (đơn vị và e2e qua CLI, kể cả cặp bị bỏ qua).

#### Quy trình chạy

Kiểm mẫu trên dữ liệu thật bằng script tạm trong scratchpad (ngoài CLI), rồi
`python -m pytest -q -m "not slow and not network"`.

#### Sự cố

Test `assign_by_accuracy` lần đầu đỏ: điểm hoà 0,45 giữa 0,25 và 0,65 lệch do làm tròn số thực; đổi sang
số biểu diễn chính xác.

#### Kết quả

Trên mẫu thật (ngoài CLI, ~95% số câu): GSM8K trung vị 2.955 → 222 ký tự, TruthfulQA 631 → 50, MMLU 391 →
299; GPQA 4.720 prompt → 546 nhóm, MMLU 11.680 → 11.627 nhóm; không prompt nào rỗng, 185 câu PIQA ngắn hơn
16 ký tự bị lọc; không nhóm nào trải qua hai bộ. 127 test xanh.

#### Nhận xét

Câu toán chiếm khoảng 17% (gsm8k 1.095, mathqa 2.468, asdiv 1.916, toán MMLU ~720).

#### Hạn chế và việc tiếp theo

- Các cặp model ở overlay giấu model có thể rơi cùng tier; chỉ biết sau `info` trên dữ liệu thật.
- Máy hiện không có `make`: chạy vòng lặp `lobo` bằng tay (lệnh trong overlay).
- Chưa chạy trên dữ liệu thật: `prepare-data` (3,3 GB) → `info`.

### 2026-12-10 — Sửa lỗi tích hợp sau rà soát khung 3 vai trò

#### Mục tiêu / vấn đề cần giải

Subagent `code-reviewer` rà khung mới: công thức đúng, nhưng có rò rỉ và lỗi dễ vỡ khi chạy EmbedLLM thật.
(1) chia theo `prompt_id` nên cùng một câu (sau khi bỏ few-shot) có thể ở cả train và test; (2) tập tham
chiếu α (val) và số liệu cổng toán không lọc nhiễm chéo (bất biến 6); (3) α tính trên mọi câu val, kể cả câu
toán mà cổng đã gửi sang Math, nên thanh trượt lệch khi đủ 3 vai trò; (4) `calibrate`/`evaluate` tính lại
tier từ config, đổi `--set data.n_tiers` sau `fit` thì lệch im lặng; (5) một cặp/tập con không xác định
PGR làm `evaluate` dừng giữa chừng; (6) khoá cache embedding theo cả tập nên mỗi tập con là một lần embed
mới (bge-m3 trên CPU: phút đến giờ), và `route` ghi câu người dùng vào cache; (7) `prompt_id` đánh số riêng
theo file sẽ gộp nhầm câu.

#### Thay đổi

- `pipeline.py`: chia train/val/test theo văn bản chuẩn hoá (`strip` + `casefold`); `_load_router` so tier
  với `tiers.json`, sai thì dừng; `_check_pairs` kiểm mọi cặp trước khi ghi file; `calibrate` lọc nhiễm chéo
  val, lưu `is_math` cùng `reference_scores.npz`, ghi `n_reference_removed`, `n_reference_math`;
  `evaluate` tính `tier_scores` một lần cho cả test sạch rồi lấy từng cặp, tập con lỗi ghi `undefined`;
  `gate-fit`/`gate-evaluate` lọc nhiễm chéo val/test, ghi `target_reached`, `n_contaminated_removed`;
  `_is_math` tra theo category duy nhất; `route` dùng embedder không cache.
- `embeddings/cache.py`: `CachingEmbedder.prime(texts)` embed toàn bộ câu một lần (một mục cache), các lần
  gọi sau trên tập con lấy từ bộ nhớ.
- `routing/roles.py`: `RoleRouter(..., reference_is_math)`; khi Math có model, α tính trên câu tham chiếu
  không phải toán; `alpha` gọi `check_pair`; `RoleConfig.validate` từ chối tier < 1.
- `data/sources/embedllm.py`: cùng `prompt_id` mà khác văn bản giữa các file thì báo lỗi.
- Test: `prime`, α bỏ câu toán, tier < 1, id trùng khác văn bản, chia theo văn bản, đổi `n_tiers` sau
  `fit` thì `evaluate` lỗi, các trường mới trong `calibrate` / `gate-*`.

#### Quy trình chạy

`python -m pytest -q -m "not slow and not network"`; `ruff check . && ruff format --check .`

#### Sự cố

Không có.

#### Kết quả

120 test xanh.

#### Nhận xét

Mục bộ nhớ của rà soát (bảng correctness ~4 triệu dòng, mỗi dòng một chuỗi prompt) không sửa:
`pyarrow` khử trùng chuỗi khi đọc parquet và converter chỉ giữ văn bản một lần mỗi câu, nên chuỗi được dùng
chung. Kiểm tra lại RAM khi chạy `info` trên dữ liệu thật.

#### Hạn chế và việc tiếp theo

- Regex `gate.math_categories` không neo (`math` khớp cả `mmlu_*mathematics`, `mathqa`): chốt sau khi xem
  danh sách category thật.
- `np.add.at` trong `battles_to_tensor` chậm với ~1 triệu trận; đổi sang `np.bincount` nếu thấy chậm.

### 2026-12-10 — Đổi khung sang router 3 vai trò theo tier

#### Mục tiêu / vấn đề cần giải

Thiết kế mới (`docs/thiet-ke-3-vai-tro.md`, ADR 0006): ba vai trò Math / Small / Strong do người dùng chọn,
router không train lại khi đổi model, dữ liệu train EmbedLLM. Khung cũ gắn với một cặp model đặt tên cố định.

#### Thay đổi

- `data/schema.py`: thêm bảng correctness `prompt_id, prompt, category, model, correct` (`validate_correctness`).
- `data/sources/embedllm.py` (mới): đọc `train/val/test.csv` theo khúc, gộp, tên model `org__name` →
  `org/name`, tự dùng `model_order.csv` / `question_order.csv` nếu file dòng thiếu cột; `extract_question`
  bỏ phần few-shot theo regex trong config. `prepare.py` chỉ còn converter `embedllm` (khối `data.prepare.tables`).
- `data/tiers.py` (viết lại): `model_accuracy`, `exclude_models` (regex), `compute_tiers` (DP cũ, đảo quy ước:
  1 = yếu), `tier_correctness`, `tier_battles` (trọng số `p_j(1−p_i)`, `p_i(1−p_j)`, hoà phần còn lại;
  `tie_policy` half/drop), `battles_to_tensor`. Xoá `compute_ratings`, `check_pair`, alias model.
- `data/split.py`: `split_prompt_ids` (train/val/test theo câu), `sample_prompt_ids` (giữ tỉ lệ category).
  `data/filters.py`: `filter_short_prompts`. Xoá `sources/{arena,gpt4_judge,routellm_bench}.py`, `toy.py`.
- `routers/base.py`: giao diện `tier_scores` + `strong_win_rate(prompts, strong_tier, weak_tier)`;
  `fit` nhận embedding theo câu duy nhất (`unique_prompts`), không theo trận; `SCHEMA_VERSION` 2.
- `gate/` (mới), `routing/roles.py` (mới), registry `GATES`.
- `evaluation/benchmarks.py` (mới): benchmark cặp model hoặc `tier:K` từ bảng correctness, nhóm theo bộ gốc;
  `evaluation/gate_metrics.py` (mới); `runner.write_results` giữ `prompt_id`, `category`.
- `llm/cost.py`: `mixed_cost_usd` cho n vai trò thay `routed_cost_usd` 2 model; bỏ khối chi phí trong `evaluate`.
- `pipeline.py`, `cli.py` (viết lại): `prepare-data, info, fit, calibrate, evaluate, gate-fit, gate-evaluate,
  route, report`. `calibrate` lưu `reference_scores.npz` (θ mọi tier trên val) và `thresholds.json` cho các
  cặp đánh giá; `evaluate` chấm từng cặp trong `eval.pairs` trên test, tổng và theo `eval.benchmark_groups`;
  `fit` ghi thêm `tiers.json`.
- `configs/`: thêm `data/embedllm.yaml`, `embeddings/bge_m3.yaml`, `experiments/{random,sw_ranking,logreg,gate}_embedllm.yaml`,
  `serving/demo.yaml`; xoá `data/routellm_public.yaml`, `models/`, các thí nghiệm Arena/judge/toy.
- Stub `api/`, `store/`, `library/`, `ui/` (chỉ docstring). `scikit-learn` vào dependency chính.
- Công cụ Claude (`.claude/`): rules, skills (`add-router`, `add-data-source`, `compare-experiments`,
  `analyze-misroutes`, `run-experiment`) và agents theo khung tier; xoá skill `label-domain-data` và
  `paper_baselines.md`; hook đầu phiên đọc `eval/<cặp>/all/summary.json`; bỏ quyền `make toy`, `toy-data`.
- Test: `tests/synthetic.py` (dữ liệu giả lập định dạng EmbedLLM, chỉ cho test) thay `data/toy.py`;
  `test_embedllm.py` thay `test_sources.py`; `test_e2e.py` thay `test_e2e_toy.py`; mới `test_gate.py`,
  `test_roles.py`, `test_logreg.py`.

#### Quy trình chạy

```
python -m pytest -q -m "not slow and not network"
ruff check . && ruff format --check .
```

#### Sự cố

- Regex trong YAML viết bằng chuỗi ngoặc kép bị đọc sai escape (`\s`); đổi sang chuỗi ngoặc đơn.
- Test vai trò: câu dài hơn mọi câu trong tập tham chiếu vẫn sang Strong ở mức 0% (α = max P tham chiếu);
  đúng hành vi, test mở rộng tập tham chiếu.
- Trên dữ liệu giả lập e2e, SW và logreg chỉ hơn random ~0,08 APGR: chỉ nhóm câu dễ (25%) phân biệt được
  tier nên trần APGR khoảng 0,62; ngưỡng test đặt +0,05.

#### Kết quả

116 test xanh (khoảng 8 giây). Chưa chạy trên EmbedLLM thật.

#### Nhận xét

Một đường xử lý cho mọi cấu hình 1–3 model; α và τ đều đến từ val, đổi model hay thanh trượt không cần fit lại.

#### Hạn chế và việc tiếp theo

- Kiểm tra định dạng EmbedLLM thật (`prepare-data`, `info`), chỉnh regex few-shot, category toán, nhóm bộ.
- Nguồn câu tiếng Việt cho cổng toán và tập hiệu chỉnh: giai đoạn 4.
- `report/tools/export_results.py` đọc `eval/<bench>/summary.json`; cấu trúc mới là `eval/<cặp>/<bộ>/`.

### 2026-11-30 — Báo cáo LaTeX trong repo và script xuất số liệu

#### Mục tiêu / vấn đề cần giải

Báo cáo tiến độ cũ nằm ngoài repo (`D:\Thesis\progress-report`) và không còn nữa, nên các link trong log và
`docs/experiments/sw_ranking.md` bị chết. Cần chỗ viết cả khóa luận lẫn báo cáo từng thuật toán, build nhanh
tại máy, và số liệu trong PDF không gõ tay (bất biến 5).

#### Thay đổi

- `report/`: khóa luận (`main.tex`, KOMA `scrreprt` 13pt, A4, lề trái 3 cm), `frontmatter/`, `chapters/01–07`,
  `appendices/`. Chương 1–4 có nội dung từ log và ADR; chương 5–7 là khung với `\TODO{...}`.
- `report/common/llmrouter.sty` (dùng chung): pdflatex, T5 + Times (`vntex`) cho tiếng Việt, T1 cho đoạn
  tiếng Anh, `newtxmath`, biblatex/biber, `siunitx` dấu thập phân phẩy, macro `\res`, `\resrandom`,
  `\pgrplot`/`\pgrline`, `\code`. `report/common/refs.bib`.
- `report/tools/export_results.py`: đọc `experiments/*/eval/*/summary.json` và `thresholds.json`, ghi
  `report/common/generated/results.tex` (`\resdef{exp}{bench}{key}{value}`) và `curves/<exp>__<bench>.dat`.
  Chỉ đọc `experiments/`. Test: `tests/test_report_export.py`.
- `progress-report/`: `sw_ranking.tex`, `random.tex`, `_template.tex`, `progress.sty`; mỗi file một PDF.
- `latexmkrc` + `build.ps1` ở mỗi thư mục, `report/tools/build-common.ps1`. Chế độ build (`-Draft`, `-Only`)
  được ghi vào `buildmode.tex` để latexmk tự build lại khi đổi chế độ.
- `.gitignore`: `build/` và `buildmode.tex` của hai thư mục. `.claude/skills/add-router/SKILL.md`: thêm bước
  tạo báo cáo tiến độ. `docs/experiments/sw_ranking.md`: trỏ sang `progress-report/sw_ranking.tex`.

#### Quy trình chạy

```
cd report;          .\build.ps1 -Export       # hoặc -Watch, -Only 04_sw_ranking, -Draft
cd progress-report; .\build.ps1 -Doc sw_ranking
```

Kiểm tra trong phiên bằng `latexmk` trực tiếp (bash), vì PowerShell bị chặn trong phiên làm việc.

#### Sự cố

- `newtxtext` không có T5 (font thay thế sai); `txtt` không có Type 1 ở T5 nên MiKTeX sinh font bitmap,
  chậm thêm khoảng 1 phút. Dùng `ptm` (Times) và `cmtt` (VNTT) của `vntex`.
- `\code{...}` với `_` trong chú thích bảng làm hỏng file `.lot` ở lượt hai: đổi sang lệnh robust dùng
  `\nolinkurl` (cho phép ngắt dòng sau `_ . / -`).
- `latexmk -usepretex` thay cả lệnh pdflatex và làm mất dấu `\` trên Windows: thay bằng `buildmode.tex`.
- Thử precompile preamble bằng `mylatexformat` (một lượt từ 5,4 s xuống 2,6 s) nhưng biblatex mất trích dẫn,
  nên bỏ.
- Chạy `build.ps1` trong PowerShell: "MiKTeX could not find the script engine 'perl'". `latexmk` của MiKTeX
  cần perl trong PATH; Git for Windows có `Git\usr\bin\perl.exe` nhưng chỉ đưa `Git\cmd` vào PATH. Sửa:
  `Initialize-Perl` trong `report/tools/build-common.ps1` tự nối thư mục đó (hoặc Strawberry Perl) vào PATH
  của tiến trình build; không có perl thì báo cách cài.

#### Kết quả

Khóa luận 31 trang, báo cáo `sw_ranking` 6 trang, `random` 2 trang, không lỗi, không tràn lề ở khóa luận.
Thời gian trên máy này: build đầy đủ từ đầu khoảng 1 phút (4 lượt pdflatex + 2 lần biber); sửa một chương
là một lượt, 5–10 giây tùy tải máy; `-Only` một chương khoảng 4 giây mỗi lượt. Số trong PDF khớp
`summary.json` (ví dụ `sw_ranking_arena` / MMLU: APGR 0,549, CPT(50%) 42,3%).

#### Hạn chế và việc tiếp theo

- Số liệu tính ngoài CLI (AUC leave-one-out, mốc độ dài prompt, hiệu trên tập câu chung) vẫn chép từ log,
  đánh dấu †; script chẩn đoán cũ (`../progress-report/scripts/*.py`) mất cùng báo cáo cũ.
- Mốc bài báo trong bảng gõ tay từ `paper_baselines.md`.
- Thông tin bìa (tên, trường, giảng viên) còn là `\TODO`.

### 2026-11-14 — Nguồn `gpt4_judge` và nới kiểm tra tier

#### Mục tiêu / vấn đề cần giải

Thí nghiệm Arena + judge của SW Ranking cần nạp `routellm/gpt4_judge_battles`. Khi gộp nguồn này, rating
toàn cục xếp model yếu (Mixtral, 1148, tier 0) trên model mạnh (GPT-4-1106, 922, tier 2), và
`check_pair` dừng `prepare_data` vì đòi tier model mạnh phải tốt hơn.

#### Thay đổi

- `src/llmrouter/data/sources/gpt4_judge.py` (mới): `convert_gpt4_judge`, dùng lại `convert_arena` vì cột
  thô giống Arena 55k; `source = gpt4_judge`.
- `src/llmrouter/data/sources/arena.py`: thông báo lỗi và dòng log dùng tên nguồn thay cho chữ "arena"
  cố định.
- `src/llmrouter/data/prepare.py`: thêm kind `gpt4_judge` đọc parquet, không nạp hai cột câu trả lời.
- `src/llmrouter/data/tiers.py::check_pair`: chỉ báo lỗi khi hai model cùng tier hoặc thiếu tier; khi
  model yếu ở tier tốt hơn thì `log.warning` (ADR 0005).
- `configs/data/routellm_public.yaml`: mục tải và chuyển đổi nguồn judge.
- Test: `tests/test_sources.py`, `tests/test_tiers.py`, `tests/test_sw_ranking.py`. 93 test offline xanh.
- Trạng thái git ngày 2026-11-15: các thay đổi này chưa commit.

#### Kết quả và hệ quả

- Tier và kết quả của các thí nghiệm Arena-only không đổi; không số liệu nào phải chạy lại.
- "Tier 0 = tốt nhất" từ nay chỉ đúng theo nhãn của dữ liệu fit, không còn là thứ bậc năng lực khi có
  nguồn judge.
- Kết quả thí nghiệm dùng thay đổi này: [`sw_ranking.md`](sw_ranking.md), mục 2026-11-14.

#### Hạn chế và việc tiếp theo

Phương án đối chứng "tier chỉ tính từ Arena" (bị loại trong ADR 0005 vì khác repo gốc) chưa chạy.

### 2026-11-11 — Pipeline dữ liệu thật và embedder local

Viết bù ngày 2026-11-15 từ commit `b483452`, ADR 0003, bảng dữ liệu của `../LOG.md` và
`experiments/sw_ranking_arena/`.

#### Mục tiêu / vấn đề cần giải

Khung mới chỉ chạy trên dữ liệu giả lập với embedder `hashing`. Để đo router trên MT Bench, MMLU và GSM8K
cần nạp Chatbot Arena, ba benchmark của repo RouteLLM, và một embedder có ngữ nghĩa chạy được không tốn
tiền.

#### Thay đổi

- `src/llmrouter/data/download.py`, `prepare.py`: tải dữ liệu công khai về `data/raw/` và chuyển đổi sang
  `data/processed/`.
- `src/llmrouter/data/sources/arena.py` (Arena 55k về schema chuẩn) và `routellm_bench.py` (MT Bench,
  MMLU, GSM8K về 3 cột `prompt, strong_score, weak_score`).
- `src/llmrouter/embeddings/providers.py`: provider `sentence_transformers`; sửa `cache.py`.
- `src/llmrouter/cli.py`, `pipeline.py`: lệnh `prepare-data` (tải dữ liệu công khai và chuyển đổi).
- `configs/data/routellm_public.yaml`, `configs/embeddings/bge_small.yaml`.
- Test: `tests/test_sources.py`, `tests/test_embeddings.py`, `tests/test_e2e_toy.py`.

#### Dữ liệu

- Arena 55k (`lmarena-ai/arena-human-preference-55k`): 57.477 trận thô, 55.361 sau lọc; model_a thắng
  19.335, hoà 17.120, model_b thắng 18.906. Số dòng sau lọc khớp số dòng embedding của repo gốc (55.361).
- Benchmark lấy từ repo RouteLLM, commit `0b64fdaf`. Repo gốc chưa clone; đối chiếu bằng cách đọc mã nguồn
  tại commit đó (ADR 0003, phần cập nhật).
- Chi phí: 0 USD.

#### Kết quả

Kiểm tra nhiễm chéo (cosine ≥ 0,95, embedder bge-small, dữ liệu fit là Arena) loại 8 câu MT Bench, 153 câu
MMLU, 9 câu GSM8K. Router `random` trên ba benchmark đã lọc (20 seed, CI 95%): APGR 0,485 ± 0,021 (MT Bench),
0,499 ± 0,004 (MMLU), 0,510 ± 0,009 (GSM8K), tức quanh 0,50 như kỳ vọng.

#### Hạn chế và việc tiếp theo

- Ngưỡng 0,95 là của bài báo (embedder OpenAI). Với bge-small nó loại 153 câu MMLU, trong khi repo gốc
  loại 5; cần xem lại ngưỡng theo embedder.
- Thời gian chạy và sự cố của đợt này: không có ghi chép.

### 2026-11-11 — Khung cơ bản và baseline `random`

Viết bù ngày 2026-11-15 từ commit `587e6ac`, ADR 0003 và 0004, `experiments/random_toy/`.

#### Mục tiêu / vấn đề cần giải

Repo mới chỉ có cấu hình và tài liệu. Cần một khung chạy trọn vòng `fit → calibrate → evaluate` offline,
với giao diện router đủ gọn để cắm thuật toán mới, trước khi có router thật (ADR 0003: viết khung từ đầu,
không fork repo RouteLLM).

#### Thay đổi

- `src/llmrouter/routers/base.py`: giao diện `Router` (`fit`, `strong_win_rate`, `route`, `save`, `load`);
  `registry.py`: đăng ký router theo tên.
- `src/llmrouter/routers/random/router.py`: router ngẫu nhiên làm baseline.
- `src/llmrouter/data/`: `schema.py` (schema battle và benchmark), `io.py`, `filters.py` (bỏ prompt ngắn
  hơn 16 ký tự, lấy lượt người dùng đầu tiên), `split.py` (tách tập calibrate theo prompt), `tiers.py`
  (rating toàn cục + chia 10 tier), `contamination.py` (cosine lớn nhất giữa câu benchmark và câu fit),
  `toy.py` (dữ liệu giả lập). Test của các module này nằm trong commit `587e6ac`; file nguồn thì tới
  commit `b483452` mới vào git.
- `src/llmrouter/evaluation/`: `metrics.py` (PGR, APGR, CPT), `calibrate.py` (ngưỡng α theo tỉ lệ gọi
  model mạnh), `runner.py`.
- `src/llmrouter/embeddings/`: `Embedder`, provider `hashing`, cache.
- `src/llmrouter/llm/cost.py`: chi phí token theo giá trong `configs/models/`.
- `src/llmrouter/config.py` (YAML + `include:` + `--set`), `cli.py`, `pipeline.py`.
- `configs/embeddings/hashing.yaml`, `configs/models/toy.yaml`, `configs/models/gpt4_mixtral.yaml`,
  `configs/experiments/random_toy.yaml`; `make toy`, `make test`.

#### Quyết định về APGR (ADR 0004)

Tính đúng câu chữ phương trình 8 bài báo (trung bình PGR tại 10 mức 10%…100%) thì router ngẫu nhiên ra
0,55 chứ không phải 0,50. Khung tính APGR bằng tích phân hình thang trên 11 điểm 0%…100%; đã đối chiếu
`apgr_metric` của repo gốc (dùng `np.trapz`) và giữ cách này. Khác biệt nhỏ còn lại: repo gốc lấy ngưỡng
theo phân vị điểm (`pd.qcut`), ở đây mỗi mức gọi đúng tỉ lệ và tách hoà theo thứ tự ổn định.

#### Quy trình chạy

```
make toy
```

tương đương `toy-data`, `fit`, `calibrate --pct 0.3 --pct 0.5 --pct 0.8`, `evaluate` với
`configs/experiments/random_toy.yaml`. Không cần mạng, chi phí 0.

#### Kết quả

Benchmark toy, 300 câu; dữ liệu fit: 2.000 trận giả lập (tách 10% để calibrate, 200 prompt); embedder
`hashing`.

| Thí nghiệm | APGR | CPT(50%) | CPT(80%) | Random 20 seed: APGR | Random: CPT(50%) / CPT(80%) |
| --- | --- | --- | --- | --- | --- |
| `random_toy` (seed 0) | 0,547 | 42,3% | 67,0% | 0,495 ± 0,020 | 48,8% / 79,2% |

Một lần chạy đơn của router ngẫu nhiên dao động quanh 0,50 (seed 0 cho 0,547); trung bình 20 seed là
0,495, đúng kỳ vọng. Vì vậy mọi so sánh dùng trung bình 20 seed chứ không dùng một lần chạy.

#### Hạn chế và việc tiếp theo

Khung mới được kiểm trên dữ liệu giả lập; bước tiếp theo là pipeline dữ liệu thật (mục trên) và router
tham chiếu SW Ranking ([`sw_ranking.md`](sw_ranking.md)).
