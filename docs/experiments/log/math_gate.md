# Nhật ký cổng toán

Nhật ký riêng của cổng toán (`gate/`). Giải thích: [`../math_gate.md`](../math_gate.md). Khuôn một mục:
[`sw_ranking.md`](sw_ranking.md#khuôn-một-mục).

## Mục lục

| Ngày | Biến thể | Thí nghiệm | Precision / recall (test) | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-13 | đầy đủ EmbedLLM, bge-small | `gate_full_small` | 0,953 / 0,979 (keyword 0,627 / 0,653) | đạt precision mục tiêu trên test; nhãn theo bộ, cần lobo |
| 2026-12-12 | smoke: EmbedLLM mẫu 2.000 câu, bge-small | `gate_smoke` | 0,955 / 0,955 (keyword 0,591 / 0,591) | đạt precision mục tiêu, hơn keyword rõ; 44 câu toán, chưa chắc |
| 2026-12-10 | cài đặt đầu tiên: `logreg` + mốc `keyword` | chưa chạy dữ liệu thật | — | τ theo precision trên val; có test |

## Nhật ký

### 2026-12-13 — Chạy đầy đủ EmbedLLM với bge-small

#### Mục tiêu / vấn đề cần giải

Cổng toán trên toàn bộ dữ liệu (smoke chỉ có 44 câu toán trong test).

#### Thay đổi

Không đổi code. `c = 1`, `balanced = true`, `target_precision = 0,95`; embedder bge-small qua `--set`.

#### Quy trình chạy

Hai lệnh cuối ở [sw_ranking, 2026-12-13](sw_ranking.md) (`--set name=gate_full_small`); khoảng 2 phút.

#### Sự cố

Không có.

#### Kết quả

Toàn bộ EmbedLLM (`sample_questions = null`, seed 0): 35.461 câu → 30.262 nhóm, train / val / test = 24.210 / 3.026 / 3.026 nhóm (28.502 / 3.528 / 3.431 câu); 710.176 dòng trận giữa 5 tier, 26.337 câu train có trận. Nhiễm chéo (cosine ≥ 0,95 với train): loại 297 / 3.431 câu test (8,7%), 280 câu val. Test còn 3.134 câu. τ = 0,629 (val 2.999 câu, 664 câu toán: precision 0,950, recall 0,973; đạt mục tiêu). Test 2.935
câu (loại 291 nhiễm chéo), 626 câu toán:

| Cổng | τ | Precision | Recall | F1 | Tỷ lệ gửi Math | TP / FP / FN |
| --- | --- | --- | --- | --- | --- | --- |
| `logreg` | 0,629 | 0,953 | 0,979 | 0,966 | 21,9% | 613 / 30 / 13 |
| `keyword` | 0,5 | 0,627 | 0,653 | 0,640 | 22,2% | 409 / 243 / 217 |

#### Nhận xét

Kết quả smoke giữ nguyên trên mẫu lớn: precision đạt mục tiêu trên test, hơn keyword khoảng 0,33 F1.

#### Hạn chế và việc tiếp theo

Nhãn toán theo bộ gốc (gsm8k, mathqa, asdiv) nên cổng có thể chỉ nhận định dạng bộ (vấn đề H): kiểm bằng
giấu bộ (lobo) và câu toán ngoài EmbedLLM. Chưa xem 30 câu FP thuộc bộ nào (`/analyze-misroutes`).

### 2026-12-12 — Smoke đầu tiên trên EmbedLLM (mẫu 2.000 câu, bge-small)

#### Mục tiêu / vấn đề cần giải

Chạy cổng toán trên dữ liệu thật lần đầu, so với mốc `keyword`.

#### Thay đổi

Không đổi code. Embedder `BAAI/bge-small-en-v1.5`; `c = 1`, `balanced = true`, `target_precision = 0,95`.

#### Quy trình chạy

Hai lệnh `gate-fit` / `gate-evaluate` cuối khối lệnh ở [sw_ranking, 2026-12-12](sw_ranking.md)
(`--set name=gate_smoke`); khoảng 1 phút.

#### Sự cố

Không có.

#### Kết quả

Mẫu 2.002 câu phân tầng theo category (`data.sample_questions=2000`) → 1.930 nhóm chia: train / val / test = 1.544 / 193 / 193 nhóm (1.604 câu train; 198 câu test, loại 5 câu nhiễm chéo ≥ 0,95 còn 193). Tier tính lại trên mẫu: 40.148 dòng trận; Llama-3-70B-I vẫn tier 5, 8B-I tier 4. τ = 0,719 (precision trên val 0,974). Test 192 câu, 44 câu toán (gsm8k, mathqa, asdiv):

| Cổng | τ | Precision | Recall | F1 | Tỷ lệ gửi Math | TP / FP / FN |
| --- | --- | --- | --- | --- | --- | --- |
| `logreg` | 0,719 | 0,955 | 0,955 | 0,955 | 22,9% | 42 / 2 / 2 |
| `keyword` | 0,5 | 0,591 | 0,591 | 0,591 | 22,9% | 26 / 18 / 18 |

#### Nhận xét

Cổng logreg đạt mục tiêu precision trên test và hơn keyword rất rõ. Mốc keyword không đạt precision 0,95
trên val ở mức nào nên τ lùi về mức có precision cao nhất (0,5). FP = FN ở cả hai cổng là trùng hợp: đã
kiểm `gate_metrics` chỉ so `p ≥ τ`.

#### Hạn chế và việc tiếp theo

44 câu toán là quá ít (một câu sai đổi precision ~2 điểm). Nhãn "toán" là theo bộ gốc nên cổng có thể chỉ
học nhận dạng định dạng gsm8k / mathqa / asdiv; cần kiểm tra với giấu bộ (lobo) và câu toán ngoài EmbedLLM.

### 2026-12-10 — Cài đặt cổng toán

#### Mục tiêu / vấn đề cần giải

Thiết kế 3 vai trò: câu toán đi thẳng sang Math khi vai này có model; τ chọn để precision cao.

#### Thay đổi

`gate/base.py` (`MathGate`, `threshold_for_precision`), `gate/logreg.py`, `gate/keywords.py`,
`evaluation/gate_metrics.py`; lệnh `gate-fit`, `gate-evaluate`; `configs/experiments/gate_embedllm.yaml`
(`target_precision: 0.95`, regex mốc có cả từ tiếng Việt); nhãn theo `gate.math_categories` trong
`configs/data/embedllm.yaml`.

#### Quy trình chạy

`python -m pytest -q tests/test_gate.py tests/test_e2e.py`

#### Sự cố

Không có.

#### Kết quả

τ và precision/recall khớp ví dụ tính tay; trên dữ liệu giả lập precision ≥ 0,95, recall > 0,8.

#### Nhận xét

Không có.

#### Hạn chế và việc tiếp theo

Kiểm tra danh sách category toán thật; thêm câu tiếng Việt tự gán nhãn (giai đoạn 4).
