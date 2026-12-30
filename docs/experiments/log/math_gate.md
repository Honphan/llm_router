# Nhật ký cổng toán

Nhật ký riêng của cổng toán (`gate/`). Giải thích: [`../math_gate.md`](../math_gate.md). Khuôn một mục:
[`sw_ranking.md`](sw_ranking.md#khuôn-một-mục).

## Mục lục

| Ngày | Biến thể | Thí nghiệm | Precision / recall (test) | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-30 | bge-m3: chạy đầy đủ và giấu bộ | `gate_embedllm`, `gate_m3_lobo_<bộ>` | 0,948 / 0,992 (keyword 0,638 / 0,660) | recall cao hơn bge-small, precision test hụt nhẹ dưới 0,95; toán tiếng Việt khá hơn rõ trong thử nhanh |
| 2026-12-29 | giấu bộ (LOBO): gsm8k, mathqa, asdiv | `gate_full_small_lobo_<bộ>` | recall trên bộ giấu 0,967 / 0,850 / 0,945 (keyword 0,862 / 0,467 / 0,759) | nhận được bộ toán chưa gặp; mathqa bỏ sót khoảng 15% |
| 2026-12-22 | chạy lại trên máy mới (CPU fp32), không đổi gì | `gate_full_small` | 0,953 / 0,979 (keyword 0,627 / 0,653) | tái hiện được 2026-12-13, cùng TP / FP / FN |
| 2026-12-13 | đầy đủ EmbedLLM, bge-small | `gate_full_small` | 0,953 / 0,979 (keyword 0,627 / 0,653) | đạt precision mục tiêu trên test; nhãn theo bộ, cần lobo |
| 2026-12-12 | smoke: EmbedLLM mẫu 2.000 câu, bge-small | `gate_smoke` | 0,955 / 0,955 (keyword 0,591 / 0,591) | đạt precision mục tiêu, hơn keyword rõ; 44 câu toán, chưa chắc |
| 2026-12-10 | cài đặt đầu tiên: `logreg` + mốc `keyword` | chưa chạy dữ liệu thật | — | τ theo precision trên val; có test |

## Nhật ký

### 2026-12-30 — Chuyển sang bge-m3

#### Mục tiêu / vấn đề cần giải

Khi chạy app, câu toán tiếng Việt lọt khỏi cổng dùng bge-small ([`khung.md`](khung.md), 2026-12-30). Chạy lại cổng với bge-m3 (đa ngữ).

#### Thay đổi

Không đổi code hay config: `gate_embedllm.yaml` vốn trỏ tới bge-m3.

#### Quy trình chạy

`gate-fit` rồi `gate-evaluate` với `gate_embedllm.yaml`, và thêm `--set "data.holdout_groups=[<bộ>]" --set name=gate_m3_lobo_<bộ>` cho gsm8k, mathqa,
asdiv. Embedding lấy từ cache ([sw_ranking, 2026-12-30](sw_ranking.md)); 0 USD.

#### Sự cố

Không có.

#### Kết quả

Test 3.112 câu (656 câu toán, loại 114): precision 0,948, recall 0,992, FP 36, FN 5, τ = 0,468. `keyword`: 0,638 / 0,660. Trên 2.931 câu chung với
bge-small (**ngoài CLI**): bge-m3 0,948 / 0,992 (FP 34, FN 5), bge-small 0,953 / 0,979 (FP 30, FN 13).

Giấu bộ, recall trên bộ bị giấu (**ngoài CLI**): gsm8k 0,989, mathqa 0,869, asdiv 0,997 (bge-small 0,967 / 0,850 / 0,945).

Thử nhanh 14 câu tiếng Việt tự soạn (**ngoài CLI**, chỉ để dò lỗi): bge-m3 đúng 13, bge-small đúng 11. bge-small bỏ sót 3 / 6 câu toán (chứng minh căn 2
vô tỉ, diện tích hình chữ nhật, xác suất xúc xắc); bge-m3 nhận đủ 6 nhưng nhận nhầm "Uống bao nhiêu nước mỗi ngày là đủ?" (0,80).

#### Nhận xét

bge-m3 bỏ sót ít câu toán hơn, đổi lại precision trên test hụt nhẹ mục tiêu 0,95 (chọn τ trên val đạt 0,950).

#### Hạn chế và việc tiếp theo

14 câu quá ít để kết luận về tiếng Việt: cần tập câu tiếng Việt có nhãn, gồm cả câu đời thường có "bao nhiêu".

### 2026-12-29 — Giấu bộ (LOBO): cổng toán nhận được bộ toán chưa gặp

#### Mục tiêu / vấn đề cần giải

Vấn đề H: nhãn toán lấy theo bộ gốc nên cổng có thể chỉ nhận định dạng của gsm8k, mathqa, asdiv. Giấu từng bộ rồi đo recall
trên bộ đó. Mốc chốt trước: recall dưới 0,8 thì coi là chưa tổng quát.

#### Thay đổi

Không đổi code hay config.

#### Quy trình chạy

```bash
S="--set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384"
for g in gsm8k mathqa asdiv; do for step in gate-fit gate-evaluate; do
  python -m llmrouter $step --config configs/experiments/gate_embedllm.yaml $S --set "data.holdout_groups=[$g]" --set name=gate_full_small_lobo_$g
done; done
```

Chạy chung đợt với [sw_ranking, 2026-12-29](sw_ranking.md); 0 USD.

#### Sự cố

Không có.

#### Kết quả

Recall trên bộ bị giấu **tính ngoài CLI** (mọi câu của bộ, đã lọc nhiễm chéo); precision từ `eval/gate/summary.json`, trên test gồm
cả bộ giấu và 10% câu của các bộ khác:

| Bộ bị giấu (số câu) | τ | Recall trên bộ giấu | Recall của `keyword` | Recall trên câu test gốc: giấu / không giấu | Precision (`keyword`) | FP |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k (1.319) | 0,666 | 0,967 | 0,862 | 0,991 / 0,991 | 0,984 (0,856) | 28 |
| mathqa (2.972) | 0,610 | 0,850 | 0,467 | 0,871 / 0,986 | 0,990 (0,875) | 29 |
| asdiv (2.303) | 0,754 | 0,945 | 0,759 | 0,923 / 1,000 | 0,990 (0,892) | 27 |

#### Nhận xét

Cả ba bộ đều trên mốc 0,8 và hơn `keyword`. Cổng không chỉ học định dạng của từng bộ. mathqa giảm nhiều nhất: khoảng 15% câu
của bộ này bị bỏ sót khi chưa gặp. Precision ở đây cao hơn lần chạy thường (0,953) vì test có nhiều câu toán hơn; số FP hầu như
không đổi (27–29 so với 30), nên không phải cổng tốt lên.

#### Hạn chế và việc tiếp theo

- Khi giấu một bộ, train vẫn còn hai bộ toán đố khác và các câu toán MMLU, nên đây là phép thử khá nhẹ.
- Chưa có câu toán ngoài EmbedLLM và câu tiếng Việt.

### 2026-12-22 — Chạy lại bản đầy đủ trên máy mới (tái hiện 2026-12-13)

#### Mục tiêu / vấn đề cần giải

Kiểm tra cổng toán có tái hiện được trên máy mới không. Không tuning.

#### Thay đổi

Không đổi code hay config; embed bằng CPU fp32 thay vì GPU fp16.

#### Quy trình chạy

Chung với [sw_ranking, 2026-12-22](sw_ranking.md).

#### Sự cố

Không có.

#### Kết quả

Test 2.935 câu (loại 291), 626 câu toán. `logreg`: precision 0,953, recall 0,979, F1 0,966, TP / FP / FN 613 / 30 / 13.
`keyword`: 0,627 / 0,653 / 0,640, 409 / 243 / 217. Tất cả trùng máy cũ, trừ τ = 0,632 (máy cũ 0,629).

#### Nhận xét

τ lệch 0,003 nhưng số đếm TP / FP / FN trên test không đổi.

#### Hạn chế và việc tiếp theo

Giữ như mục 2026-12-13.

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
