# Matrix Factorization (`matrix_factorization`)

Router dễ/khó theo mục 4.2 bài báo RouteLLM (phương trình 11–12), chuyển sang khung tier (ADR 0006). Là đối trọng của
SW Ranking theo [ADR 0010](../decisions/0010-drop-logreg-baseline.md). Code: `src/llmrouter/routers/matrix_factorization/`.
Kết quả: [`log/matrix_factorization.md`](log/matrix_factorization.md).

## Trực giác

Giống hệ gợi ý phim, thay "người dùng × phim" bằng "câu hỏi × tier":

1. Mỗi tier có một vector học được `v_t`.
2. Embedding câu hỏi được chiếu vào cùng không gian: `z(q) = W₁ᵀ e(q) + b`. Phép chiếu học chiều nào của embedding cho
   biết câu khó hay dễ; SW Ranking thì dùng cosine cố định.
3. Điểm của tier là mức khớp giữa hai vector: `θ_t(q) = w₂ᵀ (v_t ⊙ z(q))`.
4. Lúc chạy mới biết cặp tier: `P = σ(θ[tier Strong] − θ[tier Small])`, rồi so với ngưỡng α.

Mọi tham số học bằng cross-entropy trên các trận giữa các tier (`data/tiers.py: tier_battles`). Lúc có câu hỏi mới chỉ
cần vài phép nhân ma trận, không phải so với toàn bộ câu train như SW Ranking.

## Công thức ↔ code

| Bài báo | Ý nghĩa | Code |
| --- | --- | --- |
| pt 12: `δ(M, q) = w₂ᵀ (v_m ⊙ (W₁ᵀ v_q + b))` | điểm của một tier trên câu hỏi | `bilinear.tier_logits` (numpy, lúc suy luận) |
| pt 11: `P(win_s \| q) = σ(δ(M) − δ(M'))` | xác suất tier Strong thắng tier Small | `Router.pair_probability` (lớp cơ sở) |
| pt 1: cực đại hợp lý trên các trận | `Σ wins[p,i,j] · softplus(−(θ_i − θ_j)) / Σ wins` | `bilinear.fit_bilinear` (PyTorch) |
| Adam, lô 64, lr 3e-4, weight decay 1e-5, khoảng 10 epoch | cách huấn luyện | tham số mặc định của router |

## Khác bài báo / repo gốc

Đối chiếu ngày 2026-12-31 với bài báo (arXiv 2406.18665v4, mục 4.2) và `model.py`, `train_matrix_factorization.py` của
repo `lm-sys/RouteLLM`.

1. **Vector theo tier, không theo model.** Router không biết tên model, một lần fit dùng cho mọi cặp tier.
2. **Lô là 64 câu hỏi**, mỗi câu gồm mọi cặp tier; repo gốc lấy 64 trận.
3. **Trận hoà tính nửa thắng mỗi bên** (`data.tie_policy: half`, giống SW Ranking); repo gốc bỏ trận hoà.
4. **Bias `b`** có trong bài báo, không có trong repo gốc; ở đây có.
5. **Chuẩn hoá `v_t`** về độ dài 1 theo repo gốc; bài báo không nêu.
6. **`dim = 128`** theo repo gốc; bài báo không nêu số chiều.
7. **Số epoch và nhiễu.** Bài báo ghi khoảng 10 epoch và không nói tới nhiễu; repo gốc chạy 100 epoch và cộng nhiễu Gauss
   0,1 vào embedding lúc train. Mặc định theo bài báo, cả hai là tham số để quét trên val.
8. **Embedder** là `BAAI/bge-m3` thay cho `text-embedding-3-small`.

## Giới hạn của bản theo tier

Với một cặp tier, `θ_s − θ_w = e(q) · u + c` với `u = W₁ (w₂ ⊙ (v_s − v_w))`: một hàm **tuyến tính** của embedding. Khi
`dim ≥ n_tiers`, phép phân rã biểu diễn được mọi hàm tuyến tính như vậy (có test), nên với 5 tier nó không ràng buộc gì.
Lợi ích của phân rã trong bài báo đến từ việc nhiều model dùng chung `W₁`; ở đây trận đã gộp về 5 tier.

Hệ quả: tăng `dim` không làm tăng khả năng biểu diễn (nó vẫn có thể đổi kết quả qua cách tối ưu). Muốn hơn phải đổi embedding, dữ liệu, hoặc học vector theo từng model
(cần đổi dữ liệu dùng chung, phải có ADR).

## Núm vặn (`router.params`)

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `dim` | 128 | số chiều không gian chung |
| `lr` | 3e-4 | tốc độ học của Adam |
| `weight_decay` | 1e-5 | phạt L2 kiểu Adam (không phải AdamW), như repo gốc |
| `batch_size` | 64 | số câu hỏi mỗi lô |
| `epochs` | 10 | số vòng qua dữ liệu train; không dừng sớm |
| `noise_std` | 0.0 | độ lệch chuẩn của nhiễu cộng vào embedding, chỉ lúc train |
| `init_seed` | null | seed cho khởi tạo, thứ tự lô và nhiễu; null = dùng `seed` |

- **Đừng đổi `seed` để đo độ dao động**: `seed` của thí nghiệm còn quyết định cách chia train/val/test. Đổi `init_seed`.
- **Fit cần PyTorch** (`uv pip install -e ".[mf]"`, CPU là đủ). Suy luận chỉ dùng numpy, nên app không cần PyTorch.
- Viết số mũ kiểu `1.0e-4`; YAML đọc `1e-4` thành chuỗi.

State trong `experiments/<tên>/router/`: `meta.json` (tham số, embedder, `n_tiers`) và `state.npz` (`proj`, `bias`, `tiers`,
`out`; khoảng 132 nghìn số với bge-m3). Không lưu câu hỏi hay embedding train.

## Cấu hình

- `configs/experiments/matrix_factorization_embedllm.yaml`: tham số bài báo.
- `configs/experiments/matrix_factorization_embedllm_sweep.yaml`: quét `epochs`, `noise_std`, `weight_decay` trên val.
- `configs/experiments/matrix_factorization_embedllm_lr_sweep.yaml`: quét `lr`, `batch_size`, `epochs`.
- `configs/experiments/matrix_factorization_embedllm_dim_sweep.yaml`: quét `dim`, `weight_decay`.
- `configs/experiments/matrix_factorization_embedllm_tuned.yaml`: bản chốt trên val, chỉ cho bge-m3: `lr = 1e-2`, 30 epoch, lô 64, `dim = 128`,
  `weight_decay = 1e-6`, không nhiễu.

Kết quả rất ít nhạy với tham số khi đã hội tụ (2026-12-31): `dim` từ 8 đến 512 và lô từ 16 đến 1024 chỉ chênh nhau khoảng 0,003 APGR trên val.
`lr` lớn hơn chủ yếu giúp cần ít epoch hơn; 3e-2 thì quá lớn.

## Thí nghiệm gợi ý

- ~~Giấu bộ (LOBO, ADR 0007)~~ xong 2026-12-31: MF mất phần lớn lợi thế với loại câu chưa gặp, không tốt hơn SW.
- Học vector theo từng model rồi lấy trung bình theo tier.
