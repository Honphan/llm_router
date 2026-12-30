# SW Ranking (similarity-weighted ranking)

Router dễ/khó tham chiếu, theo mục 4.2 bài báo RouteLLM (phương trình 9–10), chuyển sang khung tier của
thiết kế 3 vai trò (ADR 0006). Code: `src/llmrouter/routers/sw_ranking/`.

## Trực giác

Không huấn luyện gì trước. Khi có câu hỏi mới, router tìm xem trong dữ liệu train những câu **giống**
câu này thì tier cao thắng tier thấp thường xuyên tới mức nào:

1. Embed câu hỏi, tính cosine với mọi câu train đã lưu.
2. Câu càng giống thì trọng số càng lớn.
3. Cộng ma trận thắng–thua giữa các tier của từng câu train (theo trọng số) thành một ma trận cho câu hỏi
   này, rồi fit Bradley-Terry để ra hệ số `θ[t] = log strength[t]` cho mỗi tier.
4. Lúc chạy mới biết vai Small và Strong đang ở tier nào: `P = σ(θ[tier Strong] − θ[tier Small])`.
   Giá trị này so với ngưỡng α tính từ tập tham chiếu.

Dữ liệu train là nhãn đúng/sai của EmbedLLM: trên một câu, tier `j` thắng tier `i` khi tier `j` trả lời
đúng còn `i` sai; cùng đúng hoặc cùng sai là hoà (`data/tiers.py: tier_battles`). Một lần fit dùng được cho
mọi cặp model, vì router chỉ biết tier.

## Công thức ↔ code

| Bài báo | Ý nghĩa | Code |
| --- | --- | --- |
| pt 9: `ω_i = γ^(1 + S(q, q_i))` | trọng số câu train i với câu q; `S` là cosine chia cho cosine lớn nhất | `bradley_terry.similarity_weights` (+ `top_k_weights`) |
| pt 10: `argmin_ξ Σ ω_i · ℓ(l_i, σ(ξ_wi − ξ_li))` | Bradley-Terry có trọng số, hoà = nửa thắng mỗi bên | `bradley_terry.aggregate_prompt_wins` + `fit_bradley_terry_batch` |
| `P(win_s \| q) = σ(ξ_s − ξ_w)` | xác suất tier Strong thắng tier Small | `Router.pair_probability` (lớp cơ sở) |
| phụ lục A: tier theo Elo, chia đoạn tối thiểu phương sai | ở đây theo độ chính xác, 5 tier, 1 = yếu | `data/tiers.py: compute_tiers` (dùng chung) |

## Khác bài báo / repo gốc

1. **Tier thay cho cặp model, cặp chọn lúc chạy.** Trận là giữa các tier (`tier-1` … `tier-5`), không giữa
   model; `strong_win_rate(prompts, strong_tier, weak_tier)` nhận cặp tier lúc suy luận.
2. **Tier theo độ chính xác.** Bài báo xếp tier theo Elo Arena; ở đây theo độ chính xác trên phần train của
   EmbedLLM, sau khi loại model chuyên toán.
3. **Embedder.** Bài báo dùng `text-embedding-3-small`; mặc định ở đây là `BAAI/bge-m3` (đa ngữ, chạy local).
4. **Cách giải và state.** Repo gốc chạy một `LogisticRegression` trên toàn bộ trận cho mỗi câu hỏi. Ở đây
   state là một embedding và một ma trận thắng K×K cho mỗi câu train khác nhau; ma trận của câu hỏi là tổ
   hợp tuyến tính theo trọng số (một phép nhân ma trận), rồi giải Bradley-Terry cho cả lô bằng MM. Cùng
   nghiệm tối ưu (test so với sklearn, dung sai 1e-4; test so với cộng từng trận một).
5. **Trận cùng tier bị bỏ** (không mang thông tin về thứ tự tier).
6. **`top_k` (tuỳ chọn).** Chỉ giữ k câu train giống nhất cho mỗi câu hỏi; mặc định giữ tất cả như bài báo.
7. **Tập tham chiếu cho α** là phần val (10% câu hỏi), không nằm trong dữ liệu fit.

Lịch sử: trước 2026-12-10 router chạy trên trận Arena (và GPT-4 judge) cho cặp gpt-4 / Mixtral, 10 tier
theo Elo; số liệu các lần đó ở `docs/experiments/LOG.md` và `log/sw_ranking.md`.

## Núm vặn (`router.params`)

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `gamma` | 10 | cơ số trọng số; lớn hơn thì câu giống được ưu tiên mạnh hơn. `gamma=1` → mọi câu ngang nhau, mọi câu hỏi ra cùng một xác suất |
| `normalize_by_max` | true | chia cosine cho cosine lớn nhất của câu đó (như repo gốc) |
| `top_k` | null | chỉ giữ k câu train giống nhất; null = tất cả |
| `prior` | 0.0 | số trận ảo thắng/thua với đối thủ trung bình; 0 = MLE thuần như bài báo |
| `max_iter`, `tol` | 5000, 1e-9 | điều kiện dừng của MM |
| `batch_size` | 256 | số câu hỏi mỗi lô lúc suy luận; bộ nhớ khoảng lô × số câu train × 8 byte |
| `store_dtype` | float32 | kiểu lưu embedding trong state; `float16` giảm nửa dung lượng |

Tham số dữ liệu dùng chung (`configs/data/embedllm.yaml`): `data.n_tiers` (5), `data.tie_policy`
(`half`: hoà là nửa thắng mỗi bên; `drop`: bỏ hoà), `data.exclude_models`.

State trong `experiments/<tên>/router/`: `meta.json` (tham số, embedder, `n_tiers`) và `state.npz`
(`embeddings`, `wins`). Không lưu prompt. Bảng model → tier của lần fit: `experiments/<tên>/tiers.json`.

### Lưu ý khi hiệu chỉnh

- **`gamma` là nhiệt độ viết theo cách khác.** Khi `prior = 0`, nhân mọi trọng số với một hằng số không đổi
  nghiệm, nên `gamma^(1+S)` tương đương `exp(-(1 - S) / tau)` với `tau = 1 / ln(gamma)`. Quét theo lưới đều
  trên `ln(gamma)`: 10, 1e2, 1e4, 1e8.
- **Đổi `gamma` phải chạy lại `fit` và `calibrate`** (tham số lưu trong `router/meta.json`; thang điểm đổi
  nên tập tham chiếu phải tính lại). Embedding lấy từ cache.
- **Viết số mũ đúng kiểu YAML trong `--set`**: `router.params.gamma=1.0e+8`. `1e8` bị đọc thành chuỗi.
- **`gamma ≥ 2e19` tràn float32** (trọng số lớn nhất là `gamma^2`).
- **`prior` tính theo đơn vị trọng số**, nằm trong `[gamma, gamma^2]` mỗi câu: đặt theo bội của `gamma^2`.
- **Không chọn tham số theo test** (bất biến 6): chọn trên val bằng `python -m llmrouter sweep` (ADR 0009).
- **Khuyến nghị cho bge-small, 5 tier**: `gamma = 1e4`, `top_k = 100` (quét 49 điểm trên val, 2026-12-29;
  `configs/experiments/sw_ranking_embedllm_small_tuned.yaml`). Mặc định trong code vẫn theo bài báo. Đổi embedder
  thì phải quét lại vì phân bố cosine khác.

## Thí nghiệm gợi ý

- ~~Quét `gamma`, `top_k` với bge-small~~ (xong 2026-12-29). ~~`tie_policy`, quét lại với bge-m3~~ (xong 2026-12-30: giữ `half`; `gamma = 100`, `top_k = 100`).
- Số tier 3, 5, 7, 10 (`--set data.n_tiers=…`), chọn theo APGR trên val (câu hỏi mở của thiết kế).
- So với `random` (và `matrix_factorization` khi có) trên cùng cặp, cùng bộ test, cùng seed.
- Đổi embedder: `bge-m3` so với `bge-small` (tiếng Anh) để đo giá của đa ngữ.
