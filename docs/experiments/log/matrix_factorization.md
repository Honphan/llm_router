# Nhật ký Matrix Factorization

Nhật ký riêng của router `matrix_factorization`, mới nhất ở trên. Giải thích thuật toán:
[`../matrix_factorization.md`](../matrix_factorization.md). Khuôn một mục: [`sw_ranking.md`](sw_ranking.md#khuôn-một-mục).

Số liệu chép từ `experiments/<tên>/` (do CLI ghi); phần tính ngoài CLI được nói rõ trong từng mục.

## Mục lục

| Ngày | Biến thể | Thí nghiệm | APGR (cặp, bộ) | Kết luận ngắn |
| --- | --- | --- | --- | --- |
| 2026-12-31 | giấu bộ (LOBO) với tham số đã chốt | `matrix_factorization_tuned_m3_v2_lobo_<bộ>` | gộp, giấu bộ: tier5/2 0,520; Llama-3 70B/8B 0,554 | mất phần lớn lợi thế như SW; **kém SW rõ ở tier 4/1**, ba cặp kia chưa rõ; đổi thuật toán không giải được câu lạ |
| 2026-12-31 | quét `lr`, `batch_size`, `dim` trên **val**, đo lại **test** | `matrix_factorization_{lr,dim,seed}_sweep_m3_*`, `matrix_factorization_tuned_m3_v2` | all: tier5/2 0,665; Llama-3 70B/8B 0,635 | chọn `lr = 1e-2`, 30 epoch; val +0,0018 nhưng **test không đổi**; MF đã sát trần của bản theo tier, vẫn kém SW tinh chỉnh ở tier 5/2 và 5/3 |
| 2026-12-31 | quét `epochs`, `noise_std`, `weight_decay` trên **val**, đo **test** với điểm thắng | `matrix_factorization_sweep_m3_*`, `matrix_factorization_tuned_m3` | all: tier5/2 0,666; Llama-3 70B/8B 0,636 | chọn 100 epoch, không nhiễu, `weight_decay = 1e-6`; **vẫn kém SW tinh chỉnh** ở tier 5/2 và 5/3; tier 4/1 và Llama-3 chưa rõ |
| 2026-12-31 | sửa lỗi train chậm do số denormal | `matrix_factorization_embedllm` (chạy lại) | không đổi | mỗi epoch từ 27–95 giây về khoảng 2 giây; kết quả không đổi |
| 2026-12-31 | cài đặt đầu tiên, tham số bài báo, bge-m3, toàn bộ EmbedLLM | `matrix_factorization_embedllm` | all: tier5/2 0,659; Llama-3 70B/8B 0,635 | hơn random và SW mặc định ở cả 4 cặp; kém SW tinh chỉnh ở 3 cặp tier, Llama-3 chưa rõ |

## Nhật ký

### 2026-12-31 — Giấu bộ (LOBO): MF không giữ lợi thế với loại câu lạ tốt hơn SW

#### Mục tiêu / vấn đề cần giải

SW mất phần lớn lợi thế khi gặp loại câu chưa có trong train ([`sw_ranking.md`](sw_ranking.md), 2026-12-29 và 2026-12-30). MF học chiều nào của embedding
cho biết câu khó, nên có thể tổng quát tốt hơn. Kiểm tra bằng đúng giao thức đã dùng cho SW (ADR 0007).

#### Thay đổi

Không đổi code, config hay siêu tham số.

#### Quy trình chạy

Với mỗi `g` trong 10 bộ: `fit`, `calibrate`, `evaluate`; `init_seed = 0` là kết quả chính, chạy thêm 1 và 2 để đo dao động:

```
python -m llmrouter <bước> --config configs/experiments/matrix_factorization_embedllm_tuned.yaml \
  --set "data.holdout_groups=[$g]" --set name=matrix_factorization_tuned_m3_v2_lobo_$g
# init_seed k = 1, 2: thêm --set router.params.init_seed=$k, tên thêm đuôi _seed$k
```

30 lần chạy, 3 tiến trình × 1 luồng, khoảng 20 phút, CPU, 0 USD.

Gộp **ngoài CLI** như của SW: mỗi câu lấy `P` từ lần chạy đã giấu bộ của nó, đổi sang phân vị so với các câu test của 9 bộ còn lại trong lần
chạy đó. Trên cùng 3.130 câu, script cho lại đúng số đã ghi của SW (0,584 / 0,529 / 0,502 / 0,529).

#### Sự cố

Không có.

#### Kết quả

Gộp trên 3.130 câu, mỗi ô APGR / CPT(50%) / CPT(80%); random là trung bình 20 seed; CI bootstrap ghép cặp 1.000 lần (**tính ngoài CLI**):

| Cặp | random | SW giấu bộ | MF giấu bộ | MF không giấu | Hiệu APGR MF − SW khi giấu bộ |
| --- | --- | --- | --- | --- | --- |
| tier 4 / 1 | 0,503 / 49,3% / 79,5% | 0,584 / 37,3% / 69,6% | 0,541 / 42,5% / 76,1% | 0,710 / 24,0% / 48,2% | −0,043 [−0,058, −0,028] |
| tier 5 / 2 | 0,498 / 50,3% / 80,2% | 0,529 / 44,4% / 74,8% | 0,520 / 46,4% / 74,5% | 0,669 / 30,8% / 52,2% | −0,009 [−0,025, +0,007] |
| tier 5 / 3 | 0,496 / 50,5% / 80,4% | 0,502 / 48,1% / 77,8% | 0,499 / 49,4% / 78,3% | 0,665 / 31,0% / 54,5% | −0,003 [−0,023, +0,015] |
| Llama-3 70B / 8B | 0,497 / 50,2% / 79,8% | 0,529 / 46,6% / 76,4% | 0,554 / 41,5% / 72,2% | 0,623 / 34,1% / 61,0% | +0,025 [−0,010, +0,064] |

CI 95% của MF giấu bộ: [0,525, 0,557], [0,505, 0,536], [0,480, 0,517], [0,518, 0,595]. APGR theo `init_seed` 0 / 1 / 2: 0,541 / 0,553 / 0,549;
0,520 / 0,510 / 0,507; 0,499 / 0,480 / 0,486; 0,554 / 0,550 / 0,541.

Trên đủ 3.317 câu test: MF 0,538 / 0,511 / 0,490 / 0,546, SW 0,583 / 0,527 / 0,500 / 0,529; hiệu ở tier 5/2 là −0,016 [−0,031, −0,001].
Bỏ mmlu khỏi phép gộp (1.890 câu): MF 0,482 / 0,480 / 0,443 / 0,519, SW 0,481 / 0,482 / 0,447 / 0,502.

APGR trên từng bộ bị giấu, MF / SW, chép từ `summary.json`; trong ngoặc là ô có Strong − Small dưới 0,1, không diễn giải:

| Bộ bị giấu (số câu) | tier 4 / 1 | tier 5 / 2 | tier 5 / 3 | Llama-3 70B / 8B |
| --- | --- | --- | --- | --- |
| mmlu (14.015) | 0,532 / 0,569 | 0,508 / 0,511 | 0,504 / 0,501 | 0,502 / 0,480 |
| gpqa (5.666) | (0,539 / 0,686) | (0,528 / 0,557) | (0,520 / 0,533) | (0,497 / 0,459) |
| medmcqa (4.183) | 0,600 / 0,564 | 0,545 / 0,517 | 0,521 / 0,506 | 0,506 / 0,539 |
| mathqa (2.973) | 0,485 / 0,501 | 0,474 / 0,499 | 0,476 / 0,507 | 0,545 / 0,540 |
| asdiv (2.304) | (0,480 / 0,484) | (0,411 / 0,444) | (0,636 / 0,632) | (0,510 / 0,483) |
| social_iqa (1.930) | (không có nghĩa) | (không có nghĩa) | (không có nghĩa) | (không có nghĩa) |
| piqa (1.606) | 0,526 / 0,495 | (0,555 / 0,518) | (0,527 / 0,511) | (0,523 / 0,503) |
| gsm8k (1.319) | 0,498 / 0,485 | 0,495 / 0,497 | 0,498 / 0,503 | 0,549 / 0,525 |
| truthfulqa (814) | 0,463 / 0,501 | 0,492 / 0,507 | 0,500 / 0,497 | (0,479 / 0,610) |
| logiqa (651) | (0,628 / 0,595) | 0,546 / 0,552 | 0,561 / 0,567 | 0,525 / 0,630 |

Tỉ lệ câu của bộ bị giấu được gửi Strong khi α đặt cho 50% (tier 5 / 2, tính ngoài CLI):

| Bộ | Strong − Small | MF | SW |
| --- | --- | --- | --- |
| gsm8k | 0,492 | 1,6% | 1,1% |
| mmlu | 0,291 | 76% | 86% |
| medmcqa | 0,252 | 67% | 79% |
| mathqa | 0,158 | 62% | 44% |
| truthfulqa | 0,150 | 24% | 20% |
| logiqa | 0,144 | 55% | 85% |
| piqa | 0,048 | 16% | 5% |
| gpqa | 0,027 | 29% | 65% |
| asdiv | 0,014 | 95% | 85% |
| social_iqa | 0,003 | 54% | 22% |

#### Nhận xét

1. **Giả thuyết "MF tổng quát tốt hơn" không được ủng hộ.** MF kém SW rõ ở tier 4/1; ba cặp kia CI của hiệu chứa 0.
2. MF mất phần lớn phần APGR vượt 0,5: từ 0,665–0,710 còn 0,499–0,541 ở ba cặp tier. Ở tier 5/3 không hơn random.
3. Phần còn lại chủ yếu do nhận ra mmlu là bộ khó; bỏ mmlu thì cả hai router về quanh hoặc dưới 0,5.
4. gsm8k vẫn sai nặng nhất với cả hai: Strong có lợi nhiều nhất nhưng chỉ 1–2% câu được gửi Strong. α không chuyển sang bộ mới.
5. Llama-3 70B/8B là cặp duy nhất MF cao hơn SW ở cả ba `init_seed`, nhưng CI còn chứa 0.

#### Hạn chế và việc tiếp theo

- Siêu tham số chọn trên val có đủ 10 bộ nên số giấu bộ hơi lạc quan (SW cũng vậy). Phép gộp bằng phân vị là phân tích hậu kiểm.
- CI chỉ gồm sai số do chọn câu; dao động do khởi tạo khi giấu bộ (tới 0,02) lớn hơn khi không giấu.
- Đổi embedder và đổi thuật toán đều không giải được câu lạ. Hướng đáng thử hơn: dữ liệu train đa dạng hơn, gần câu người dùng thật.

### 2026-12-31 — Quét `lr`, `batch_size`, `dim` trên val

#### Mục tiêu / vấn đề cần giải

Lần quét trước chỉ gồm `epochs`, `noise_std`, `weight_decay`; `lr`, `batch_size`, `dim` vẫn theo bài báo và repo gốc. Mục này quét nốt để so
với SW khi MF ở điểm hội tụ tốt nhất, tức là số epoch cho APGR val cao nhất, không phải loss train thấp nhất.

Quy tắc chốt trước khi chạy: 5 điểm tốt nhất và cấu hình đang dùng được chạy lại với `init_seed` 0–4 trên val. Chỉ đổi cấu hình (và chỉ đo lại
test) khi điểm cao nhất hơn cấu hình đang dùng trên 0,001 APGR trung bình. Test đã được xem một lần với cấu hình đang dùng, nên nếu
có đo lại thì đó là lần thứ hai.

#### Thay đổi

- `configs/experiments/matrix_factorization_embedllm_lr_sweep.yaml`: `batch_size` × `lr` × `epochs`, 48 điểm.
- `configs/experiments/matrix_factorization_embedllm_dim_sweep.yaml`: `dim` × `weight_decay`, 20 điểm, ở điểm thắng của lưới trên.
- `configs/experiments/matrix_factorization_embedllm_tuned.yaml`: đổi sang `lr = 1e-2`, 30 epoch, tên `matrix_factorization_tuned_m3_v2`. Bản trước
  (`matrix_factorization_tuned_m3`) là `lr = 3e-4`, 100 epoch, các tham số khác giống nhau. Không đổi code.

#### Quy trình chạy

Mỗi lưới chia thành 3 lần chạy song song, `OMP_NUM_THREADS=1`, CPU, 0 USD. Gộp các file `sweep.json` và chọn điểm cao nhất **ngoài CLI**.

Bước 1, 19 phút, với `<b>` là 64, 256, 1024:

```
python -m llmrouter sweep --config configs/experiments/matrix_factorization_embedllm_lr_sweep.yaml \
  --set name=matrix_factorization_lr_sweep_m3_b<b> --set "sweep.grid.batch_size=[<b>]"
```

Điểm thắng (`lr = 3e-3`, lô 64, 30 epoch) nằm ở mép `lr` và `batch_size` nên mở rộng một lần, 14 điểm, 4 phút, cùng cấu hình với
`--set name=matrix_factorization_lr_sweep_m3_ext_<tên>` và `--set sweep.grid.{batch_size,lr,epochs}`:

| `<tên>` | `batch_size` | `lr` | `epochs` |
| --- | --- | --- | --- |
| `b64` | 64 | 1.0e-2, 3.0e-2 | 10, 30, 100 |
| `b16a` | 16 | 1.0e-3, 3.0e-3 | 10, 30 |
| `b16b` | 16 | 3.0e-4, 1.0e-2 | 10, 30 |

Bước 2, 4 phút, `<tên>` / `<dim>` là `d512` / 512, `d128_32` / 128,32, `d2_8` / 2,8:

```
python -m llmrouter sweep --config configs/experiments/matrix_factorization_embedllm_dim_sweep.yaml \
  --set name=matrix_factorization_dim_sweep_m3_<tên> --set "sweep.grid.dim=[<dim>]"
```

Bước 3, 7 phút: cấu hình `..._lr_sweep.yaml` với `--set "sweep.grid.batch_size=[64]" --set "sweep.grid.init_seed=[0,1,2,3,4]"`, tên
`matrix_factorization_seed_sweep_m3_{current,lr3e-3,lr3e-3_wd0,lr1e-2}`, `lr` và `epochs` theo bảng bước 3 (bản `wd0` thêm
`--set router.params.weight_decay=0.0`).

Đo test: `fit`, `calibrate`, `evaluate` với `matrix_factorization_embedllm_tuned.yaml`; `init_seed` 1–4 thêm
`--set name=matrix_factorization_tuned_m3_v2_seed<k> --set router.params.init_seed=<k>`.

#### Sự cố

Không có.

#### Kết quả

Bước 1–3 là APGR trung bình 4 cặp trên **val** (3.419 câu; random 0,500; SW tinh chỉnh 0,6934); bước 1 và 2 dùng `init_seed = 0`.

Bước 1, `dim = 128`, `weight_decay = 1e-6`, không nhiễu:

| Lô | `lr` | 10 epoch | 30 epoch | 100 epoch | 300 epoch |
| --- | --- | --- | --- | --- | --- |
| 16 | 3e-4 | 0,6784 | 0,6822 | — | — |
| 16 | 1e-3 | 0,6820 | 0,6839 | — | — |
| 16 | 3e-3 | 0,6822 | 0,6838 | — | — |
| 16 | 1e-2 | 0,6818 | 0,6789 | — | — |
| 64 | 1e-4 | 0,6704 | 0,6777 | 0,6820 | 0,6815 |
| 64 | 3e-4 | 0,6774 | 0,6815 | 0,6842 (đang dùng) | 0,6799 |
| 64 | 1e-3 | 0,6805 | 0,6839 | 0,6840 | 0,6806 |
| 64 | 3e-3 | 0,6816 | **0,6851** | 0,6846 | 0,6820 |
| 64 | 1e-2 | 0,6821 | 0,6847 | 0,6851 | — |
| 64 | 3e-2 | 0,6812 | 0,6802 | 0,6793 | — |
| 256 | 1e-4 | 0,6543 | 0,6729 | 0,6793 | 0,6811 |
| 256 | 3e-4 | 0,6717 | 0,6785 | 0,6826 | 0,6813 |
| 256 | 1e-3 | 0,6787 | 0,6829 | 0,6836 | 0,6802 |
| 256 | 3e-3 | 0,6804 | 0,6836 | 0,6840 | 0,6800 |
| 1024 | 1e-4 | 0,6042 | 0,6496 | 0,6725 | 0,6795 |
| 1024 | 3e-4 | 0,6472 | 0,6714 | 0,6788 | 0,6816 |
| 1024 | 1e-3 | 0,6707 | 0,6780 | 0,6830 | 0,6810 |
| 1024 | 3e-3 | 0,6781 | 0,6829 | 0,6835 | 0,6805 |

Bước 2, `lr = 3e-3`, lô 64, 30 epoch:

| `dim` | `weight_decay` 0 | 1e-6 | 1e-5 | 1e-4 |
| --- | --- | --- | --- | --- |
| 2 | 0,6705 | 0,6698 | 0,6687 | 0,6655 |
| 8 | 0,6826 | 0,6822 | 0,6827 | 0,6798 |
| 32 | 0,6825 | 0,6841 | 0,6841 | 0,6804 |
| 128 | 0,6846 | **0,6851** | 0,6835 | 0,6794 |
| 512 | 0,6813 | 0,6824 | 0,6826 | 0,6782 |

Bước 3, 5 điểm tốt nhất và cấu hình đang dùng, 5 `init_seed` mỗi điểm (lô 64, `dim = 128`; trung bình tính ngoài CLI):

| `lr` | epoch | `weight_decay` | `init_seed = 0` | trung bình 5 lần | độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- |
| **1e-2** | **30** | **1e-6** | 0,6847 | **0,6845** | 0,0015 |
| 1e-2 | 100 | 1e-6 | 0,6851 | 0,6841 | 0,0019 |
| 3e-3 | 30 | 1e-6 | 0,6851 | 0,6838 | 0,0010 |
| 3e-3 | 30 | 0 | 0,6846 | 0,6835 | 0,0011 |
| 3e-3 | 100 | 1e-6 | 0,6846 | 0,6828 | 0,0018 |
| 3e-4 | 100 | 1e-6 (đang dùng) | 0,6842 | 0,6827 | 0,0009 |

Điểm cao nhất hơn cấu hình đang dùng 0,0018, vượt ngưỡng 0,001 đã chốt nên đổi cấu hình và đo lại test.

**Test** (lần xem thứ hai), all 3.317 câu (loại 114 câu nhiễm chéo), seed 0, fit trên EmbedLLM train (28.502 câu, 5 tier). Mỗi ô là APGR /
CPT(50%) / CPT(80%); random là trung bình 20 seed; MF là `init_seed = 0`:

| Cặp | random | SW tinh chỉnh | MF bản trước | MF bản mới |
| --- | --- | --- | --- | --- |
| tier 4 / 1 | 0,501 / 49,8% / 79,6% | 0,721 / 23,0% / 46,9% | 0,715 / 22,7% / 47,5% | 0,713 / 23,5% / 47,7% |
| tier 5 / 2 | 0,500 / 49,8% / 79,9% | 0,679 / 29,6% / 52,4% | 0,666 / 30,8% / 52,8% | 0,665 / 31,2% / 52,8% |
| tier 5 / 3 | 0,501 / 49,6% / 79,8% | 0,682 / 29,3% / 53,2% | 0,665 / 30,1% / 55,7% | 0,667 / 30,9% / 54,5% |
| Llama-3 70B / 8B | 0,501 / 49,2% / 79,8% | 0,623 / 37,2% / 60,9% | 0,636 / 34,0% / 63,7% | 0,635 / 32,5% / 60,7% |

Hiệu APGR của MF bản mới (bootstrap ghép cặp theo câu 1.000 lần, CI 95%) và dao động qua 5 `init_seed`, **tính ngoài CLI**:

| Cặp | − SW tinh chỉnh | − MF bản trước | trung bình ± độ lệch chuẩn, 5 `init_seed` |
| --- | --- | --- | --- |
| tier 4 / 1 | −0,008 [−0,017, +0,000] | −0,002 [−0,006, +0,001] | 0,713 ± 0,0008 |
| tier 5 / 2 | −0,014 [−0,023, −0,004] | −0,000 [−0,004, +0,003] | 0,666 ± 0,0007 |
| tier 5 / 3 | −0,015 [−0,028, −0,003] | +0,002 [−0,003, +0,007] | 0,665 ± 0,0021 |
| Llama-3 70B / 8B | +0,012 [−0,015, +0,036] | −0,001 [−0,014, +0,012] | 0,634 ± 0,0031 |

#### Nhận xét

1. **MF đã sát trần của bản theo tier.** Trong 82 điểm, các cỡ lô từ 16 đến 1024 đều dừng ở 0,683–0,685; `dim` từ 8 đến 512 dừng ở
   0,682–0,685. Mức hơn 0,0018 trên val không thấy lại trên test.
2. `lr` và lô chủ yếu đổi tốc độ tới đích: `lr = 1e-2` cần 30 epoch, `lr = 3e-4` cần 100. Với `lr` và lô đủ để hội tụ, 300 epoch
   kém đi dù loss train còn giảm, tức là bắt đầu học thuộc câu train.
3. `dim = 2` kém khoảng 0,015, nhiều nhất ở Llama-3 70B/8B (0,603 so với 0,648 trên val); từ `dim = 8` trở lên không có lợi rõ. Khớp với lập luận
   "`dim` ≥ số tier là đủ".
4. Kết luận so với SW tinh chỉnh không đổi: MF kém ở tier 5/2 và 5/3; tier 4/1 và Llama-3 70B/8B chưa kết luận được.

#### Hạn chế và việc tiếp theo

- Đã xem test hai lần. Giữ bản mới vì quy tắc chọn trên val chốt trước, không phải vì số test.
- `noise_std` chỉ quét ở `lr = 3e-4`, lô 64. Trung bình bước 3 của điểm thắng hơi lạc quan vì được chọn trong 5 điểm.
- Quét thêm tham số ít có khả năng giúp. Hướng tiếp theo: giấu bộ (LOBO) cho MF; học vector theo từng model (cần ADR).

### 2026-12-31 — Quét siêu tham số trên val, đo test với điểm thắng

#### Mục tiêu / vấn đề cần giải

Tham số bài báo cho MF kém SW tinh chỉnh, nhưng so như vậy chưa cân vì chỉ SW đã chọn tham số trên val. Mục này chọn tham số MF
trên val (ADR 0009) rồi đo test.

#### Thay đổi

- `configs/experiments/matrix_factorization_embedllm_tuned.yaml`: điểm thắng. Không đổi code.

#### Quy trình chạy

Lưới 18 điểm chia thành 3 lần chạy song song theo `weight_decay`, `OMP_NUM_THREADS=1`, 9 phút, CPU, 0 USD:

```
C=configs/experiments/matrix_factorization_embedllm_sweep.yaml
python -m llmrouter sweep --config $C --set name=matrix_factorization_sweep_m3_wd1e-5 --set "sweep.grid.weight_decay=[1.0e-5]"
python -m llmrouter sweep --config $C --set name=matrix_factorization_sweep_m3_wd1e-4 --set "sweep.grid.weight_decay=[1.0e-4]"
python -m llmrouter sweep --config $C --set name=matrix_factorization_sweep_m3_wd1e-3 --set "sweep.grid.weight_decay=[1.0e-3]"
```

Điểm thắng (100 epoch, `weight_decay = 1e-5`) nằm ở góc lưới nên mở rộng một lần, 5 điểm, 10 phút. Cả ba lệnh thêm
`--set "sweep.grid.noise_std=[0.0]"`:

```
... --set name=matrix_factorization_sweep_m3_ext_wd1e-5 --set "sweep.grid.weight_decay=[1.0e-5]" --set "sweep.grid.epochs=[300]"
... --set name=matrix_factorization_sweep_m3_ext_wd1e-6 --set "sweep.grid.weight_decay=[1.0e-6]" --set "sweep.grid.epochs=[100,300]"
... --set name=matrix_factorization_sweep_m3_ext_wd0    --set "sweep.grid.weight_decay=[0.0]"    --set "sweep.grid.epochs=[100,300]"
```

Điểm thắng chung chọn **ngoài CLI**: APGR trung bình cao nhất trong 6 file `sweep.json`.

Đo test: `fit`, `calibrate`, `evaluate` với `matrix_factorization_embedllm_tuned.yaml`. `init_seed = 0` là kết quả chính, chốt trước khi
xem test. Bốn lần `init_seed` 1–4 (`--set name=matrix_factorization_tuned_m3_seed<k> --set router.params.init_seed=<k>`) chỉ để đo độ dao động.

#### Sự cố

- Lần quét đầu (4 luồng, một tiến trình) dừng sớm vì ước tính 84 phút; lần thứ hai bị chậm do số denormal (mục dưới) và cũng bị dừng.
  Thư mục `experiments/matrix_factorization_sweep_m3/` còn lại chỉ có `config.resolved.json`.

#### Kết quả

APGR trung bình 4 cặp trên **val** (3.419 câu, loại 109 câu nhiễm chéo; random 0,500; SW tinh chỉnh 0,6934). Mỗi ô: không nhiễu / nhiễu 0,1:

| `weight_decay` | 10 epoch | 30 epoch | 100 epoch | 300 epoch |
| --- | --- | --- | --- | --- |
| 0 | — | — | 0,6817 / — | 0,6790 / — |
| 1e-6 | — | — | **0,6842** / — | 0,6799 / — |
| 1e-5 | 0,6774 / 0,6624 | 0,6812 / 0,6638 | 0,6834 / 0,6637 | 0,6826 / — |
| 1e-4 | 0,6725 / 0,6597 | 0,6799 / 0,6626 | 0,6830 / 0,6629 | — |
| 1e-3 | 0,6454 / 0,6447 | 0,6607 / 0,6519 | 0,6642 / 0,6551 | — |

**Test**, all 3.317 câu (loại 114 câu nhiễm chéo), seed 0, fit trên EmbedLLM train (28.502 câu, 5 tier). Mỗi ô là APGR / CPT(50%) /
CPT(80%); random là trung bình 20 seed; MF tinh chỉnh là `init_seed = 0`:

| Cặp | random | SW tinh chỉnh | MF (bài báo) | MF tinh chỉnh |
| --- | --- | --- | --- | --- |
| tier 4 / 1 | 0,501 / 49,8% / 79,6% | 0,721 / 23,0% / 46,9% | 0,708 / 24,1% / 49,0% | 0,715 / 22,7% / 47,5% |
| tier 5 / 2 | 0,500 / 49,8% / 79,9% | 0,679 / 29,6% / 52,4% | 0,659 / 31,9% / 53,9% | 0,666 / 30,8% / 52,8% |
| tier 5 / 3 | 0,501 / 49,6% / 79,8% | 0,682 / 29,3% / 53,2% | 0,657 / 32,9% / 55,0% | 0,665 / 30,1% / 55,7% |
| Llama-3 70B / 8B | 0,501 / 49,2% / 79,8% | 0,623 / 37,2% / 60,9% | 0,635 / 32,0% / 60,2% | 0,636 / 34,0% / 63,7% |

Hiệu APGR của MF tinh chỉnh, bootstrap ghép cặp theo câu 1.000 lần, CI 95%, **tính ngoài CLI**:

| Cặp | MF tinh chỉnh − SW tinh chỉnh | MF tinh chỉnh − SW mặc định | MF tinh chỉnh − MF bài báo |
| --- | --- | --- | --- |
| tier 4 / 1 | −0,006 [−0,014, +0,002] | +0,039 [+0,028, +0,050] | +0,007 [+0,002, +0,013] |
| tier 5 / 2 | −0,013 [−0,023, −0,004] | +0,024 [+0,014, +0,034] | +0,007 [+0,001, +0,013] |
| tier 5 / 3 | −0,017 [−0,030, −0,004] | +0,025 [+0,012, +0,040] | +0,008 [−0,001, +0,016] |
| Llama-3 70B / 8B | +0,013 [−0,015, +0,039] | +0,039 [+0,011, +0,064] | +0,001 [−0,017, +0,017] |

Độ dao động APGR trên test qua 5 `init_seed` (tính ngoài CLI):

| Cặp | trung bình | độ lệch chuẩn | thấp nhất – cao nhất |
| --- | --- | --- | --- |
| tier 4 / 1 | 0,714 | 0,0013 | 0,713 – 0,715 |
| tier 5 / 2 | 0,666 | 0,0015 | 0,664 – 0,668 |
| tier 5 / 3 | 0,664 | 0,0017 | 0,661 – 0,665 |
| Llama-3 70B / 8B | 0,638 | 0,0020 | 0,636 – 0,640 |

#### Nhận xét

1. Tăng epoch từ 10 lên 100 thêm khoảng 0,006 với `weight_decay = 1e-5`; 300 epoch thì giảm nhẹ.
2. Nhiễu 0,1 như repo gốc làm kém đi ở cả 9 cặp điểm so được.
3. Bốn giá trị `weight_decay` từ 0 đến 1e-4 ở 100 epoch chỉ chênh nhau 0,0025, nên lựa chọn 1e-6 không chắc hơn hẳn các giá trị kia.
4. **Trên test, MF tinh chỉnh vẫn kém SW tinh chỉnh** ở tier 5/2 và 5/3. Ở tier 4/1 và Llama-3 70B/8B, CI chứa 0 nên chưa kết luận
   được. Trong bài báo gốc MF là router mạnh; ở đây trận đã gộp về 5 tier nên MF chỉ là hàm tuyến tính của embedding. Đó có thể là
   lý do, chưa kiểm chứng.
5. Tinh chỉnh chỉ thêm 0,007 APGR ở tier 4/1 và 5/2; hai cặp kia CI chứa 0.
6. Khởi tạo ngẫu nhiên ít ảnh hưởng (độ lệch chuẩn tối đa 0,002), nhỏ hơn khoảng cách với SW ở tier 5/2 và 5/3.
7. MF và SW xếp hạng câu không giống hẳn nhau (tương quan hạng của `P` 0,76–0,84).

#### Hạn chế và việc tiếp theo

- Mỗi điểm quét chỉ một `init_seed`. Chưa quét `lr`, `batch_size`, `dim`.
- CI bootstrap chỉ gồm sai số do chọn câu test, không gồm dao động do khởi tạo; bốn cặp xét riêng, chưa hiệu chỉnh so sánh nhiều lần.
- Test cùng 10 bộ với train; chưa giấu bộ (LOBO) cho MF, nên chưa biết MF có giữ lợi thế với loại câu mới hơn SW không.
- Hướng sau: LOBO cho MF; học vector theo từng model (cách B, cần ADR vì phải đổi dữ liệu dùng chung).

### 2026-12-31 — Sửa lỗi train chậm do số denormal

#### Mục tiêu / vấn đề cần giải

Lần quét `epochs` × `noise_std` × `weight_decay` trên val chậm dần: lúc đầu khoảng 2 giây/epoch, sau đó 27–95 giây/epoch.

#### Thay đổi

- `src/llmrouter/routers/matrix_factorization/bilinear.py`: `_flush_subnormals()` bật chế độ làm tròn số denormal về 0
  (`torch.set_flush_denormal`) trong lúc train, xong thì trả lại chế độ cũ. Công thức và siêu tham số không đổi.
- `tests/test_matrix_factorization.py`: thêm `test_fit_leaves_no_subnormals_and_restores_cpu_mode`; test đỏ khi bỏ bản sửa.

#### Quy trình chạy

Đo thời gian bằng script tạm ngoài repo (**ngoài CLI**): dữ liệu ngẫu nhiên cùng cỡ (26.337 × 1.024), cùng dạng mô hình,
`weight_decay = 1e-3`, 1 luồng CPU.

#### Sự cố

- Nguyên nhân: `weight_decay` kéo các hệ số không còn dùng về dưới 1e-38 (số denormal), CPU tính với loại số này rất chậm.
  `weight_decay` càng lớn thì chậm càng sớm.
- Ban đầu đoán nhầm là do Ollama của việc khác chiếm CPU. Đo lại khi Ollama vẫn chạy: một tiến trình train mới chỉ mất khoảng
  2 giây/epoch, nên đó không phải nguyên nhân chính.
- Lần quét cũ bị dừng khi xong 12/18 điểm, chưa ghi `sweep.json`. Chạy lại đủ 18 điểm bằng code đã sửa.

#### Kết quả

| Script đo, `weight_decay = 1e-3` | epoch đầu | epoch thứ 5 | tỉ lệ denormal trong `W₁` ở epoch thứ 5 |
| --- | --- | --- | --- |
| trước khi sửa | 1,8 giây | 84,2 giây | 18% |
| sau khi sửa | 1,8 giây | 1,8 giây | 0% |

Cả 12 điểm có trong hai lần quét cho cùng APGR val đến 4 chữ số. Fit lại `matrix_factorization_embedllm` bằng code đã sửa: `P`
trên 3.317 câu test lệch tối đa 4·10⁻⁹ so với lần trước (so ngoài CLI).

#### Nhận xét

Lỗi chỉ ảnh hưởng tốc độ. Số liệu với tham số bài báo ở mục dưới giữ nguyên.

#### Hạn chế và việc tiếp theo

- `torch.set_flush_denormal` đặt theo luồng CPU; mới đo tốc độ với 1 luồng (`OMP_NUM_THREADS=1`).

### 2026-12-31 — Cài đặt theo tier và đo với tham số bài báo

#### Mục tiêu / vấn đề cần giải

SW Ranking dùng cosine cố định, không học được chiều nào của embedding cho biết câu khó. ADR 0010 chọn MF làm router để so
với SW. Đợt này cài bản theo tier (giữ nguyên giao diện `Router`) và đo với tham số bài báo, chưa tinh chỉnh.

#### Thay đổi

- `src/llmrouter/routers/matrix_factorization/`: `bilinear.py` (toán, fit bằng PyTorch, suy luận bằng numpy), `router.py`.
- `configs/experiments/matrix_factorization_embedllm.yaml`, `matrix_factorization_embedllm_sweep.yaml`.
- `pyproject.toml`: nhóm `mf` (`torch`). App và các router khác không cần PyTorch (có test).
- `tests/test_matrix_factorization.py`, thêm một vòng CLI trong `tests/test_e2e.py`.
- Không sửa `cli.py`, `pipeline.py`, `evaluation/`, `data/`. Các điểm khác bài báo và repo gốc: xem tài liệu thuật toán.

#### Quy trình chạy

```
python -m llmrouter fit       --config configs/experiments/matrix_factorization_embedllm.yaml
python -m llmrouter calibrate --config configs/experiments/matrix_factorization_embedllm.yaml
python -m llmrouter evaluate  --config configs/experiments/matrix_factorization_embedllm.yaml
```

`dim = 128`, `lr = 3e-4`, `weight_decay = 1e-5`, lô 64 câu, 10 epoch, không nhiễu, `init_seed = 0`. CPU, `OMP_NUM_THREADS=4`,
0 USD; `fit` mất 92 giây kể cả nạp dữ liệu, trong lúc máy còn chạy việc khác. Embedding bge-m3 lấy từ cache.

#### Sự cố

- Test trên dữ liệu giả lập ban đầu hỏng sát ngưỡng (APGR 0,599, đòi trên 0,6). Nguyên nhân: 30 epoch là quá ít với bộ 168 câu
  train. Trần của bộ này khoảng 0,615; 100 epoch cho 0,606–0,609 với 6 seed. Sửa số epoch trong test, giữ ngưỡng.

#### Kết quả

Fit trên EmbedLLM train: 28.502 câu (26.337 câu khác nhau có trận), 5 tier, 710.176 dòng trận; loss train 0,681 → 0,674. Test, all
3.317 câu (loại 114 câu nhiễm chéo), seed 0. Mỗi ô là APGR / CPT(50%) / CPT(80%); random là trung bình 20 seed:

| Cặp | random | SW mặc định | SW tinh chỉnh | MF (bài báo) |
| --- | --- | --- | --- | --- |
| tier 4 / 1 | 0,501 / 49,8% / 79,6% | 0,676 / 25,2% / 54,0% | 0,721 / 23,0% / 46,9% | 0,708 / 24,1% / 49,0% |
| tier 5 / 2 | 0,500 / 49,8% / 79,9% | 0,642 / 33,2% / 56,6% | 0,679 / 29,6% / 52,4% | 0,659 / 31,9% / 53,9% |
| tier 5 / 3 | 0,501 / 49,6% / 79,8% | 0,640 / 33,4% / 58,6% | 0,682 / 29,3% / 53,2% | 0,657 / 32,9% / 55,0% |
| Llama-3 70B / 8B | 0,501 / 49,2% / 79,8% | 0,597 / 35,0% / 67,7% | 0,623 / 37,2% / 60,9% | 0,635 / 32,0% / 60,2% |

Hiệu APGR của MF, bootstrap ghép cặp theo câu 1.000 lần, CI 95%, **tính ngoài CLI**:

| Cặp | MF − SW mặc định | MF − SW tinh chỉnh |
| --- | --- | --- |
| tier 4 / 1 | +0,032 [+0,023, +0,040] | −0,013 [−0,020, −0,005] |
| tier 5 / 2 | +0,017 [+0,009, +0,025] | −0,020 [−0,029, −0,011] |
| tier 5 / 3 | +0,018 [+0,008, +0,029] | −0,025 [−0,036, −0,013] |
| Llama-3 70B / 8B | +0,039 [+0,017, +0,055] | +0,013 [−0,014, +0,036] |

#### Nhận xét

1. Cùng dùng tham số bài báo thì MF hơn SW ở cả bốn cặp.
2. So với SW đã tinh chỉnh thì MF kém ở ba cặp tier; cặp Llama-3 chưa kết luận được. So sánh này chưa cân: SW đã chọn tham
   số trên val, MF thì chưa.
3. `P` của MF không bị phẳng như SW mặc định: độ lệch chuẩn 0,029–0,076 so với 0,002–0,005.

#### Hạn chế và việc tiếp theo

- Quét `epochs`, `noise_std`, `weight_decay` trên val rồi mới so với SW tinh chỉnh.
- Mới một `init_seed`; cần đo độ dao động giữa các lần khởi tạo.
- CI chỉ gồm sai số do chọn câu test.
