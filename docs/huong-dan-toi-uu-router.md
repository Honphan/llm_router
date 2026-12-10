# Hướng dẫn tối ưu router bằng các thuật toán ngoài SW Ranking

> **Ghi chú 2026-12-10 (ADR 0006).** Tài liệu này viết cho khung cũ (một cặp model mạnh/yếu, dữ liệu
> Arena/judge). Khung hiện tại là router 3 vai trò theo tier: router trả `tier_scores` cho 5 tier và
> `P = σ(θ[strong] − θ[weak])` với cặp tier chọn lúc chạy; dữ liệu là EmbedLLM. Ý tưởng thuật toán vẫn dùng
> được: chỗ nào viết "model mạnh/yếu" hiểu là "tier Strong/Small", và mục 8 ("cắm vào `llmrouter`") theo
> giao diện mới trong `src/llmrouter/routers/base.py`. Mốc `logreg` (mục 3.3 "linear probe") đã cài.

Tài liệu định hướng cho giai đoạn 2 và 4 của [`ROADMAP.md`](ROADMAP.md): sau SW Ranking thì cài thuật
toán nào, vì sao, mỗi thuật toán sửa được điểm yếu nào đã đo, và còn nâng cấp tiếp được gì. Gồm cả nhóm
không cần Deep Learning (numpy / scikit-learn, chạy CPU) và nhóm cần Deep Learning (PyTorch, có hoặc
không có GPU).

Cách đọc các con số trong tài liệu này:

- **Số của dự án** chép từ [`experiments/LOG.md`](experiments/LOG.md) và
  [`experiments/log/sw_ranking.md`](experiments/log/sw_ranking.md), không tính lại.
- **Số của bài báo RouteLLM** chép từ `.claude/skills/compare-experiments/paper_baselines.md`.
- **Số của các bài báo khác** là số do chính tác giả báo cáo trên dữ liệu của họ, chưa tái hiện ở đây.
- **Mọi "cải thiện kỳ vọng" là giả thuyết cần đo**, chưa phải kết quả. Chưa thuật toán nào dưới đây
  được cài trong repo. Khi cài, đi qua `/add-router <tên>` và ghi log như thường lệ.

Mục lục: [1. Điểm xuất phát](#1-điểm-xuất-phát-sw-ranking-vướng-ở-đâu) ·
[2. Khung chọn thuật toán](#2-khung-chọn-thuật-toán) ·
[3. Nhóm không cần Deep Learning](#3-nhóm-không-cần-deep-learning) ·
[4. Nhóm cần Deep Learning](#4-nhóm-cần-deep-learning) ·
[5. Nâng cấp dùng chung](#5-nâng-cấp-dùng-chung-cho-mọi-router) ·
[6. Chọn siêu tham số không rò rỉ](#6-chọn-siêu-tham-số-mà-không-rò-rỉ-benchmark) ·
[7. Lộ trình đề xuất](#7-lộ-trình-đề-xuất) ·
[8. Cắm vào khung](#8-cắm-vào-khung-llmrouter) ·
[9. Tài liệu tham khảo](#9-tài-liệu-tham-khảo)

## 1. Điểm xuất phát: SW Ranking vướng ở đâu

Mỗi dòng là một điểm yếu đã đo, và loại thuật toán nhắm vào nó. Đây là lý do của cả tài liệu.

| # | Điểm yếu đã đo | Số liệu | Nguyên nhân | Loại thuật toán sửa được |
| --- | --- | --- | --- | --- |
| 1 | `P(strong)` gần hằng số | độ lệch chuẩn 0,001–0,003; ba ngưỡng α cách nhau ≈ 0,003 | số mẫu hiệu dụng bằng 96% dữ liệu: router gần như là một Bradley-Terry toàn cục | ước lượng cục bộ thật sự (kNN, mục 3.2) hoặc mô hình có tham số học ranh giới (mục 3.3 trở đi) |
| 2 | Không gian embedding lệch tâm | hai prompt bất kỳ đã có cosine ≈ 0,46 (bge-small) | embedder huấn luyện cho truy hồi ngữ nghĩa, không cho "độ khó" | trừ trung bình / whitening (mục 5.1); học lại biểu diễn (mục 4.4, 4.5) |
| 3 | Phần tier không còn đóng góp khi có judge | Bradley-Terry 10 tier và ước lượng trực tiếp lệch AUC ≤ 0,006 | 110 nghìn trận nằm đúng một cặp tier | mô hình nhị phân trực tiếp trên cặp mạnh/yếu (mục 3.2–3.4); hoặc dùng embedding theo model thay cho tier (mục 4.1) |
| 4 | Trần xếp hạng trong phân phối thấp | AUC leave-one-out 0,740, tốt nhất 0,770 ở `gamma = 1e8` | kernel cosine cố định, không học được chiều nào của embedding quan trọng | mô hình học trọng số theo chiều (tuyến tính, MF, MLP, encoder fine-tune) |
| 5 | Lệch phân phối sang MMLU | APGR 0,549 → 0,510 khi thêm judge, trong khi AUC trong phân phối vẫn 0,74 | prompt judge khác câu trắc nghiệm | dữ liệu trong miền + phương pháp cục bộ; cân trọng số theo nguồn (mục 5.3); đặc trưng không phụ thuộc chủ đề (mục 3.1) |
| 6 | Thua một điểm số tầm thường | `log(độ dài prompt)`: APGR 0,552 / 0,581 / 0,598, hơn SW Ranking Arena + judge ở MMLU và GSM8K | embedding ngữ nghĩa bỏ qua tín hiệu bề mặt | router đặc trưng bề mặt làm baseline bắt buộc (mục 3.1); ghép đặc trưng (mục 5.2) |
| 7 | Suy luận đắt | mỗi câu hỏi nhân với 144.232 embedding; state ≈ 221 MB; đã hết RAM ở lô 256 | không tham số: mang cả dữ liệu fit theo | mô hình có tham số: suy luận O(d), state vài KB đến vài MB (mục 3.3, 4.1, 4.2) |
| 8 | α mong manh | ba ngưỡng cách nhau 0,002–0,003 | điểm dồn vào khoảng hẹp, sai số số học cỡ `float16` đã đủ đổi quyết định | bất kỳ router nào cho điểm trải rộng hơn; hiệu chỉnh xác suất (mục 5.4) |

Hai điều rút ra trước khi chọn thuật toán:

1. **APGR và CPT chỉ phụ thuộc thứ hạng câu hỏi**, không phụ thuộc giá trị tuyệt đối của `P(strong)`.
   Làm điểm "trải rộng hơn" (điểm 1, 8) giúp ngưỡng α ổn định và dễ diễn giải, nhưng tự nó không tăng
   APGR. Muốn tăng APGR phải đổi **thứ hạng**: điểm 2–6.
2. **Trong bài báo RouteLLM, dữ liệu quyết định nhiều hơn thuật toán.** Trên MT Bench, chuyển từ Arena
   sang Arena + judge nâng APGR của cả bốn router lên 0,11–0,36, còn khoảng cách giữa router tốt nhất và
   kém nhất trên cùng dữ liệu Arena + judge là 0,12 (0,679–0,802). Vì vậy thuật toán mới nên được chọn
   theo ba tiêu chí, không chỉ APGR: (a) thứ hạng tốt hơn trên cùng dữ liệu, (b) chịu lệch phân phối tốt
   hơn, (c) rẻ hơn lúc suy luận và dễ cập nhật khi có dữ liệu tiếng Việt (giai đoạn 3).

## 2. Khung chọn thuật toán

Mọi router trong khung đều trả lời một câu: với câu hỏi `q`, xác suất model mạnh cho câu trả lời tốt hơn
là bao nhiêu. Các thuật toán khác nhau ở ba trục:

- **Biểu diễn câu hỏi**: đặc trưng bề mặt → embedding đóng băng → embedding đã chỉnh (trừ trung bình,
  whitening) → encoder fine-tune → LLM.
- **Bộ ước lượng**: không tham số (láng giềng) → tuyến tính → cây → mạng nông → mạng sâu.
- **Cách dùng nhãn**: chỉ trận của cặp mạnh/yếu → mọi trận qua tier → mọi trận qua embedding của model.

SW Ranking nằm ở góc (embedding đóng băng, không tham số với kernel gần phẳng, mọi trận qua tier). Mỗi
thuật toán dưới đây dịch chuyển một hoặc hai trục, nên thí nghiệm cho biết trục nào đáng tiền.

| Thuật toán | Tên router đề xuất | Deep Learning | Phần cứng | Sửa điểm yếu (mục 1) | Suy luận mỗi câu | Ưu tiên |
| --- | --- | --- | --- | --- | --- | --- |
| Đặc trưng bề mặt + hồi quy logistic | `prompt_features` | không | CPU | 6 (và làm mốc cho mọi router) | O(1), không cần embedder | 1 |
| kNN có co (shrinkage) | `knn` | không | CPU | 1, 3, 8 | O(N·d) hoặc ANN | 1 |
| Hồi quy logistic trên embedding / Bradley-Terry theo ngữ cảnh | `linear_probe` | không | CPU | 1, 3, 4, 7, 8 | O(d) | 1 |
| Cây tăng cường / rừng ngẫu nhiên | `gbdt` | không | CPU | 4, 6 (tương tác phi tuyến) | O(số cây) | 2 |
| Router theo cụm | `cluster` | không | CPU | 1, 7 | O(K·d) | 3 |
| Matrix Factorization (RouteLLM) | `matrix_factorization` | nông, PyTorch | CPU hoặc GPU nhỏ | 3, 4, 7 | O(d) | 2 |
| MLP trên embedding đóng băng | `mlp` | nông, PyTorch | CPU | 4, 7 | O(d·h) | 2 |
| Embedding định tuyến học đối chiếu + kNN | `contrastive` | có | GPU 4–8 GB | 2, 4 | như kNN | 3 |
| Encoder fine-tune (BERT / DeBERTa) | `bert` | có | GPU 16–24 GB | 2, 4, 6 | một lượt encoder | 3 |
| LLM nhân quả / Prompt-to-Leaderboard | `causal_llm` | có | nhiều GPU lớn | 2, 4 | một lượt LLM 7–8B | 4 (trích bài báo) |
| GNN (GraphRouter), IRT, EmbedLLM | — | có | GPU nhỏ | chủ yếu cho bài toán nhiều model | — | ngoài phạm vi 2 model |

Ưu tiên 1 là những việc chạy được ngay trên máy hiện có (CPU, RTX 3050 4 GB), không tốn tiền, và cho
biết phần còn lại có đáng làm không.

## 3. Nhóm không cần Deep Learning

Chung cho cả nhóm: fit trong vài giây đến vài phút trên CPU, không cần thuê GPU, cập nhật được ngay khi
có thêm nhãn (quan trọng cho giai đoạn 3: dữ liệu tiếng Việt sẽ đến từng đợt nhỏ).

### 3.1 Đặc trưng bề mặt của prompt (`prompt_features`)

**Ý tưởng.** Không dùng embedding. Rút vài chục đặc trưng rẻ từ chuỗi prompt rồi hồi quy logistic:

```
x(q) = [ log(số ký tự), log(số từ), số dòng, tỉ lệ chữ số, có ký hiệu toán, có khối code,
         có khuôn trắc nghiệm (A. B. C. D.), số dấu hỏi, tỉ lệ ký tự không phải ASCII, ... ]
P(strong | q) = σ(wᵀ x(q) + b)
```

**Vì sao nên làm, và làm đầu tiên.**

- Dự án đã thấy một đặc trưng duy nhất, `log(độ dài)`, cho APGR 0,552 / 0,581 / 0,598 trên MT Bench /
  MMLU / GSM8K, hơn SW Ranking Arena + judge ở hai trên ba benchmark. Đó mới là kiểm tra nhanh ngoài CLI.
  Chưa có router này thì không thể nói một router phức tạp "học được độ khó" hay chỉ học được độ dài.
- Bất biến 7 yêu cầu so với random; về phương pháp luận, một baseline tầm thường nhưng có thông tin là
  mốc chặt hơn random. Mọi router ở dưới phải được báo cáo kèm cả hai.
- `uses_embeddings = False`: không embedder, không cache, suy luận gần như miễn phí.

**Cải thiện so với SW Ranking.** Bắt tín hiệu mà embedding ngữ nghĩa bỏ sót (điểm yếu 6). Đặc trưng
không gắn với chủ đề nên ít nhạy với lệch phân phối chủ đề (điểm yếu 5), nhưng lại nhạy với lệch **định
dạng** (xem rủi ro).

**Nâng cấp.**

- Thêm đặc trưng ngôn ngữ (tiếng Việt / tiếng Anh) khi sang giai đoạn 3.
- Dùng làm khối đặc trưng phụ ghép vào mọi router khác (mục 5.2), hoặc làm một thành viên của tổ hợp
  (mục 5.5).

**Rủi ro.** Độ dài có thể là tạo tác của benchmark: MMLU và GSM8K là prompt few-shot nên dài theo khuôn,
không giống câu hỏi người dùng thật. Một router thắng nhờ độ dài trên benchmark có thể vô dụng trong sản
phẩm. Vì vậy luôn báo cáo riêng `prompt_features` và báo cáo router khác **có và không** ghép đặc trưng
bề mặt.

**Siêu tham số.** `features` (danh sách), `C` (nghịch đảo hệ số L2), `tie_as` (xem mục 5.3).

### 3.2 kNN có co về trung bình toàn cục (`knn`)

**Ý tưởng.** Bỏ Bradley-Terry trên tier. Lấy `k` trận gần câu hỏi nhất **trong các trận của cặp
mạnh/yếu** (hoặc cặp tier của chúng khi chỉ có Arena) và lấy trung bình kết quả, co về tỉ lệ toàn cục:

```
N_k(q) = k trận có cosine với q lớn nhất
y_i    = 1 nếu model mạnh thắng, 0,5 nếu hoà, 0 nếu model yếu thắng
ω_i    = exp(cos(q, q_i) / τ)          (τ → ∞: kNN đều; τ nhỏ: ưu tiên trận gần nhất)
P(strong | q) = (Σ_{i∈N_k} ω_i·y_i + m·p₀) / (Σ_{i∈N_k} ω_i + m)
p₀     = tỉ lệ toàn cục,  m = số "trận ảo" (độ co)
```

**Vì sao nên dùng.**

- Đây là phiên bản "sửa đúng bệnh" của SW Ranking. Chẩn đoán 2026-11-15 cho thấy kernel càng sắc càng
  tốt tới `gamma ≈ 1e8` (AUC 0,740 → 0,770), khi đó số mẫu hiệu dụng chỉ còn 6% dữ liệu: router tốt nhất
  thực chất đã là một kNN mềm. `top_k` cắt cứng làm điều đó trực tiếp, không cần `gamma` khổng lồ dễ tràn
  số.
- Cùng chẩn đoán cho thấy khi có dữ liệu judge, ước lượng trực tiếp ngang Bradley-Terry 10 tier (AUC
  lệch ≤ 0,006) và ở kernel sắc thì ước lượng trực tiếp **có co** cho log-loss tốt hơn hẳn (0,481 so với
  0,506). Tức là bỏ được phần tier mà không mất gì, lại hết luôn rắc rối tier đảo chiều (ADR 0005).
- Có cơ sở trong tài liệu: RouterBench dùng kNN làm baseline dự đoán (cấu hình tốt nhất của họ là
  `k = 40`); Li (2025) báo cáo kNN chỉnh kỹ ngang hoặc hơn nhiều router học phức tạp trên bộ benchmark
  chuẩn hoá của tác giả và giải thích bằng tính cục bộ của không gian embedding; Eagle (Zhao và cộng sự,
  2024) dùng đúng cấu trúc "điểm toàn cục + điểm cục bộ từ N láng giềng" và nhấn mạnh việc cập nhật tăng
  dần rẻ.

**Cải thiện so với SW Ranking.**

| Mặt | SW Ranking hiện tại | kNN có co |
| --- | --- | --- |
| Số mẫu hiệu dụng | 96% dữ liệu (gần toàn cục) | đúng `k`, điều khiển được |
| Độ trải của `P(strong)` | 0,002–0,003 | kỳ vọng cỡ 0,05–0,15 (leave-one-out ở kernel sắc đã cho 0,049–0,113) |
| Lời giải mỗi câu | giải Bradley-Terry 10 tier bằng MM | một phép chia |
| Phụ thuộc tier | có, và tier đảo khi gộp judge | không (khi có đủ trận cặp mạnh/yếu) |
| Giải thích quyết định | hệ số tier | liệt kê được `k` trận láng giềng và nhãn của chúng (`route --explain`) |

**Nâng cấp.**

1. Trừ vector trung bình hoặc whitening trước khi tính cosine (mục 5.1): cosine nền 0,46 giảm về ≈ 0,
   láng giềng "thật" tách khỏi nền rõ hơn.
2. `k` thích nghi: lấy mọi trận có cosine ≥ ngưỡng, tối thiểu `k_min`; câu lạ (ít láng giềng) tự động co
   mạnh về `p₀`.
3. Độ co `m` chọn bằng empirical Bayes (ước lượng phương sai giữa các vùng) thay vì đặt tay.
4. Chỉ mục gần đúng (FAISS / HNSW) khi dữ liệu vượt vài trăm nghìn trận; với 144 nghìn trận × 384 chiều
   thì nhân ma trận + `np.argpartition` là đủ.
5. Nén state: PCA xuống 128 chiều + `float16` giảm khoảng 6 lần dung lượng.
6. Khi chỉ có Arena (3.757 trận ở cặp tier đích): lùi về phiên bản lai, kNN trên mọi trận rồi mới
   Bradley-Terry tier trên `k` trận đó. Đây chính là SW Ranking với `top_k`.

**Rủi ro.** Vẫn mang dữ liệu theo lúc suy luận (điểm yếu 7 chưa hết). Không ngoại suy: câu hỏi khác xa dữ
liệu fit (MMLU so với prompt judge) thì láng giềng không liên quan, kết quả về gần `p₀` — tốt hơn là đoán
sai một cách tự tin, nhưng không tạo ra tín hiệu.

**Siêu tham số.** `k` (10–500), `tau`, `shrinkage` (`m`), `center` (bool), `pair_only` (bool).

### 3.3 Hồi quy logistic trên embedding (`linear_probe`) và Bradley-Terry theo ngữ cảnh

**Ý tưởng, bản đơn giản.** Chỉ dùng trận của cặp mạnh/yếu, học một siêu phẳng trong không gian
embedding:

```
P(strong | q) = σ(wᵀ e(q) + b)
min_{w,b}  −Σ_i ω_i [ y_i·log p_i + (1 − y_i)·log(1 − p_i) ] + λ‖w‖²
```

`y_i ∈ {0, 0,5, 1}`; hoà với nhãn mềm 0,5 tương đương nhân đôi dòng đó với trọng số một nửa cho mỗi lớp,
nên dùng được `sklearn.linear_model.LogisticRegression` với `sample_weight`. Với bge-small đó là 385
tham số trên hơn 100 nghìn trận.

**Bản tổng quát: Bradley-Terry theo ngữ cảnh.** Khi cặp mạnh/yếu có ít trận (chỉ Arena), dùng mọi trận
bằng cách cho mỗi tier (hoặc mỗi model) một hệ số phụ thuộc câu hỏi:

```
ξ_t(q) = θ_t + u_tᵀ e(q)                      (θ_t: sức mạnh toàn cục, u_t: sức mạnh theo hướng của q)
P(a thắng b | q) = σ(ξ_a(q) − ξ_b(q))
P(strong | q)    = σ(ξ_strong(q) − ξ_weak(q))
```

Đặt `u_t = 0` thì đây là Bradley-Terry toàn cục, tức đúng cái SW Ranking đang suy biến về. Về mặt hình
thức, SW Ranking giải bài này "tại chỗ" cho từng câu bằng trọng số kernel; bản có tham số giải **một
lần** lúc fit. Với 10 tier × 384 chiều là 3.850 tham số, vẫn fit được trên CPU bằng L-BFGS. Đây cũng là
Matrix Factorization của mục 4.1 khi bỏ phép chiếu và tầng phân loại, nên nó là bậc thang tự nhiên giữa
SW Ranking và MF.

**Vì sao nên dùng.**

- Sửa điểm yếu 4: kernel cosine coi 384 chiều ngang nhau; siêu phẳng học được chiều nào của embedding
  liên quan tới "cần model mạnh". Đây là kiểm tra rẻ nhất cho câu hỏi "embedding đóng băng có chứa tín
  hiệu độ khó ở dạng tuyến tính không". Nếu AUC kiểm định chéo vượt 0,77 (trần của kernel), mọi mô hình
  có tham số phía sau đều đáng làm; nếu không, nút thắt là biểu diễn và cần sang mục 4.4–4.5.
- Sửa điểm yếu 7 triệt để: state là một vector, suy luận là một tích vô hướng. Không còn chuyện hết RAM.
- Sửa điểm yếu 1 và 8: đầu ra sigmoid trải theo khoảng cách tới ranh giới.
- Lồi, có nghiệm duy nhất, không phụ thuộc seed: tái lập hoàn toàn và so được với
  `sklearn.LogisticRegression` trong test (đúng quy ước test toán học của dự án).
- Hệ số chuẩn hoá `λ` chọn được bằng kiểm định chéo trên dữ liệu fit, không đụng benchmark.

**Cải thiện so với SW Ranking.** Thứ hạng (kỳ vọng, cần đo), chi phí suy luận (chắc chắn: từ O(N·d)
xuống O(d)), dung lượng state (từ 221 MB xuống vài KB), độ trải của điểm (chắc chắn).

**Nâng cấp.**

1. Ghép đặc trưng bề mặt của mục 3.1 vào `e(q)` (mục 5.2).
2. Chuẩn hoá đầu vào: trừ trung bình, chia độ lệch chuẩn theo chiều, hoặc PCA-whitening — với mô hình
   tuyến tính có L2, bước này đổi nghiệm và thường giúp.
3. Cân trọng số theo nguồn (`ω_i` theo `source`) để tập judge 109 nghìn trận không lấn át Arena (mục 5.3).
4. Đặc trưng ngẫu nhiên Fourier (random Fourier features) hoặc Nyström để xấp xỉ kernel RBF: thêm phi
   tuyến mà vẫn là bài toán lồi.
5. Bản Bradley-Terry theo ngữ cảnh: ràng buộc hạng thấp cho ma trận `U = [u_t]` (U = A·Bᵀ) — tới đây thì
   thành MF.

**Rủi ro.** Ranh giới tuyến tính có thể không đủ. Ngoại suy tự tin ra ngoài phân phối: khác với kNN, mô
hình tuyến tính cho điểm cực đoan ở vùng không có dữ liệu, nên phải kiểm tra riêng trên MMLU.

**Siêu tham số.** `C`, `standardize`, `center`, `pair_only` / `contextual_bt`, `source_weights`, `tie_as`.

### 3.4 Cây tăng cường và rừng ngẫu nhiên (`gbdt`)

**Ý tưởng.** Phân loại nhị phân (hoặc hồi quy nhãn mềm) trên vector
`[PCA_r(e(q)), đặc trưng bề mặt]` bằng `HistGradientBoostingClassifier` của scikit-learn (không thêm phụ
thuộc mới ngoài scikit-learn) hoặc LightGBM.

**Vì sao nên dùng.**

- Bắt tương tác phi tuyến mà tuyến tính bỏ sót, ví dụ "prompt dài **và** thuộc vùng toán". Cây xử lý tốt
  đặc trưng bề mặt có thang đo lộn xộn (đếm, tỉ lệ, cờ nhị phân) mà không cần chuẩn hoá.
- Có tiền lệ: RoRF của Not Diamond (2024) là rừng ngẫu nhiên trên embedding prompt cho đúng bài toán
  định tuyến cặp đôi; xác suất lấy từ tỉ lệ cây bỏ phiếu. Kết quả họ công bố là số tự báo cáo của công
  ty, chưa có kiểm chứng độc lập, nên chỉ coi là tiền lệ về cách làm.
- Cho độ quan trọng của đặc trưng, hữu ích cho chương phân tích lỗi của luận văn.

**Cải thiện so với SW Ranking.** Điểm yếu 4 và 6. Suy luận không phụ thuộc số trận fit.

**Nâng cấp.** Giảm chiều embedding bằng PCA (32–64 chiều) trước khi đưa vào cây — cây chia theo từng
trục nên kém trên 384 chiều dày đặc; ràng buộc đơn điệu cho đặc trưng độ dài nếu muốn; dừng sớm theo
fold kiểm định.

**Rủi ro.** Trên embedding dày đặc thuần, cây thường không hơn hồi quy logistic; giá trị của nó chủ yếu ở
khối đặc trưng bề mặt. Nhiều siêu tham số hơn, dễ quá khớp việc chọn siêu tham số.

**Siêu tham số.** `pca_dim`, `max_iter`, `learning_rate`, `max_leaf_nodes`, `l2_regularization`.

### 3.5 Router theo cụm (`cluster`)

**Ý tưởng.** K-means trên embedding fit thành `K` cụm; mỗi cụm lưu tỉ lệ model mạnh thắng (có co về
`p₀`). Câu hỏi mới nhận tỉ lệ của cụm gần nhất, hoặc trung bình mềm theo khoảng cách tới vài tâm cụm.

**Vì sao nên dùng.** Là kNN đã nén: state chỉ còn `K` tâm cụm (vài trăm), suy luận O(K·d). Các cụm đọc
được bằng mắt (cụm lập trình, cụm toán, cụm tán gẫu), tiện cho phân tích lỗi và cho giai đoạn 3 khi cần
biết miền nào thiếu nhãn. Jitkrittum và cộng sự (2025) dùng biểu diễn theo cụm để định tuyến cả với model
chưa từng thấy lúc huấn luyện; với bài toán hai model cố định ở đây thì lợi ích đó chưa cần.

**Cải thiện so với SW Ranking.** Điểm yếu 1 và 7. **Rủi ro.** Thô hơn kNN; ranh giới cụm cứng. Chỉ nên
làm sau khi kNN cho thấy tính cục bộ có ích. **Siêu tham số.** `n_clusters`, `shrinkage`, `soft_top`.

## 4. Nhóm cần Deep Learning

Lệnh huấn luyện của nhóm này tốn GPU: theo `CLAUDE.md`, luôn hỏi trước khi chạy và nêu ước lượng chi
phí. Mỗi router cần một đường chạy CPU thu nhỏ trên dữ liệu `toy` để test offline.

### 4.1 Matrix Factorization (`matrix_factorization`) — RouteLLM mục 4.2

**Ý tưởng.** Mỗi model `M` có một vector học được `v_M`; câu hỏi được chiếu về cùng không gian; điểm
của model trên câu hỏi là một hàm song tuyến tính:

```
δ(M, q) = w₂ᵀ ( v_M ⊙ (W₁ᵀ e(q) + b) )
P(a thắng b | q) = σ(δ(a, q) − δ(b, q))
```

Huấn luyện bằng cross-entropy trên **mọi** trận, mọi cặp model. Theo phụ lục bài báo: `v_M` 128 chiều,
Adam, learning rate 3e-4, weight decay 1e-5, lô 64, khoảng 10 epoch trên GPU 8 GB (đối chiếu lại với mã
nguồn repo gốc khi cài).

**Vì sao nên dùng.**

- Là router tốt nhất của bài báo trên MT Bench với Arena + judge: APGR 0,802, CPT(50%) 13,40%, CPT(80%)
  31,31%; và tốt nhất trong nhóm chỉ dùng Arena trên MMLU (0,524, ba router còn lại ≤ 0,502). Là mốc phải
  có để luận văn so với RouteLLM.
- Sửa điểm yếu 3 đúng cách: tier là một cách thô để chia sẻ thông tin giữa 64 model (gộp cứng thành 10
  nhóm). MF thay bằng embedding liên tục cho từng model, nên 55 nghìn trận Arena giữa các model khác vẫn
  dạy được trục "câu này phân biệt model giỏi với model kém", kể cả khi cặp đích chỉ có 3.757 trận. Không
  còn bước tính tier, nên không còn vấn đề tier đảo chiều.
- Sửa điểm yếu 4 và 7: phép chiếu `W₁` học chiều nào của embedding quan trọng; suy luận là một phép
  nhân ma trận nhỏ, state vài trăm KB.
- Nhẹ: khoảng 200 nghìn tham số với embedding 1536 chiều, ít hơn với 384 chiều. Chạy được trên CPU; lấy
  embedding đã cache nên không tốn thêm lượt embed.

**Cải thiện so với SW Ranking.** Theo bài báo trên cùng dữ liệu: MT Bench 0,802 so với 0,759 (Arena +
judge), MMLU 0,524 so với 0,473 (Arena), GSM8K ngang nhau (0,565 so với 0,568). Lưu ý SW Ranking của dự
án đã đạt 0,792 trên MT Bench với khoảng tin cậy [0,65; 0,96] trên 73 câu: chênh lệch cỡ 0,01–0,04 trên
MT Bench **không thể kết luận** được, phải nhìn MMLU và GSM8K, và so cặp trên tập câu chung bằng
bootstrap như log 2026-11-14.

**Nâng cấp.**

1. Khởi tạo `v_M` từ rating toàn cục (Bradley-Terry) để hội tụ nhanh và ổn định giữa các seed.
2. Thêm số hạng độ lệch `θ_M` (sức mạnh toàn cục) tách khỏi phần phụ thuộc câu hỏi; chuẩn hoá mạnh phần
   phụ thuộc câu hỏi → mô hình tự lùi về Bradley-Terry toàn cục khi dữ liệu thiếu.
3. Ghép đặc trưng bề mặt vào `e(q)`.
4. Trung bình nhiều seed (bài báo huấn luyện một seed; phương sai giữa các seed của mô hình nhỏ này đáng
   được báo cáo).
5. Dừng sớm theo fold kiểm định thay vì số epoch cố định.

**Rủi ro.** Không lồi, phụ thuộc seed (quy ước dự án: cố định seed `numpy`/`torch`, ghi vào state). Với
dữ liệu judge chỉ có một cặp model, phần lớn tín hiệu dồn vào hai vector `v_strong`, `v_weak`; khi đó MF
gần tương đương `linear_probe` có phép chiếu hạng thấp — nên so trực tiếp hai router này.

**Siêu tham số.** `dim`, `lr`, `weight_decay`, `epochs`, `batch_size`, `use_proj`, `seed`.

### 4.2 MLP trên embedding đóng băng (`mlp`)

**Ý tưởng.** `P(strong | q) = σ(MLP([e(q), đặc trưng bề mặt]))`, một hoặc hai tầng ẩn 100–256 nơ-ron,
dropout, weight decay, dừng sớm. RouterBench báo cáo cấu hình MLP tốt nhất của họ là hai tầng ẩn 100
nơ-ron trên embedding câu.

**Vì sao nên dùng.** Phép thử rẻ nhất cho câu hỏi "ranh giới có phi tuyến không" sau `linear_probe`: cùng
đầu vào, chỉ thêm tầng ẩn. Nếu MLP không hơn tuyến tính trong kiểm định chéo thì nút thắt là biểu diễn,
không phải bộ phân loại, và nên chuyển thẳng sang 4.4–4.5 thay vì chỉnh mạng.

**Cải thiện so với SW Ranking.** Như `linear_probe`, cộng khả năng phi tuyến. **Nâng cấp.** Nhãn mềm,
mixup trong không gian embedding, trung bình nhiều seed. **Rủi ro.** Dễ quá khớp khi chỉ có Arena.
**Phần cứng.** CPU, vài phút.

### 4.3 Embedding định tuyến học đối chiếu, rồi kNN hoặc tuyến tính (`contrastive`)

**Ý tưởng.** Không thay bộ ước lượng mà thay **không gian**. Fine-tune embedder nhỏ (bge-small, 33 triệu
tham số) với mục tiêu đối chiếu sao cho hai prompt gần nhau khi chúng **cùng kết cục định tuyến**, không
chỉ cùng chủ đề; sau đó dùng lại `knn` hoặc `linear_probe` trên embedding mới. RouterDC (Chen và cộng
sự, NeurIPS 2024) là nguồn của ý tưởng: encoder nhỏ (mDeBERTaV3-base) + embedding học được cho từng LLM,
huấn luyện bằng hai mất mát đối chiếu — mẫu–LLM (kéo câu hỏi về phía model làm tốt, đẩy khỏi model làm
kém) và mẫu–mẫu (giữ các câu cùng cụm gần nhau để huấn luyện ổn định).

**Vì sao nên dùng.**

- Nhắm thẳng điểm yếu 2 và 4, là gốc của điểm yếu 1: với bge-small gốc, "giống nhau" nghĩa là cùng chủ
  đề, mà cùng chủ đề chưa chắc cùng độ khó. Sau khi học đối chiếu, khoảng cách mang nghĩa định tuyến, nên
  mọi phương pháp cục bộ (SW Ranking, kNN) đều hưởng lợi mà không đổi code của chúng.
- Giữ được ưu điểm của nhóm không tham số: cập nhật bằng cách thêm trận, giải thích bằng láng giềng.
- Vừa với máy hiện có: bge-small fine-tune được trên GPU 4 GB với lô nhỏ và fp16 (prompt judge dài đã
  buộc lô 16 khi chỉ suy luận, nên huấn luyện cần lô nhỏ hơn hoặc cắt `max_seq_length`).
- Là hướng có chỗ cho đóng góp riêng của luận văn (ADR 0003): "SW Ranking / kNN trên không gian embedding
  học cho định tuyến" là một biến thể chưa có trong bài báo RouteLLM.

**Cải thiện so với SW Ranking.** Kỳ vọng nâng trần AUC trong phân phối (hiện 0,77). Chưa có cơ sở để kỳ
vọng nó sửa lệch phân phối sang MMLU.

**Nâng cấp.** Khai thác mẫu âm khó (cùng chủ đề, khác kết cục); thêm mất mát giữ cấu trúc ngữ nghĩa gốc
(chưng cất từ embedder gốc) để không quên khả năng tổng quát; chỉ huấn luyện một tầng chiếu tuyến tính
trên embedding đóng băng (rẻ, chạy CPU, là bản thu nhỏ nên thử trước).

**Rủi ro.** Embedder trở thành một phần của router: khoá cache embedding phải đổi theo checkpoint, và
kiểm tra nhiễm chéo (bất biến 6) phải cố định một embedder tham chiếu để số câu bị loại so được giữa các
thí nghiệm. Thay đổi cách tính cache là sửa phần dùng chung → cần ADR trước.

### 4.4 Encoder fine-tune làm bộ phân loại (`bert`)

**Ý tưởng.** Đưa thẳng chuỗi prompt qua encoder (BERT-base / XLM-R / DeBERTa-v3), lấy vector `[CLS]`,
tầng tuyến tính ra logit, fine-tune toàn bộ. RouteLLM dùng BERT-base với đầu ra 3 lớp (mạnh thắng, hoà,
yếu thắng); theo phụ lục bài báo: khoảng 2.000 bước, learning rate 1e-5, weight decay 0,01, lô 16, độ dài
tối đa 512, trên 2 GPU L4 24 GB. Hybrid LLM (Ding và cộng sự, ICLR 2024) dùng encoder họ DeBERTa cho cùng
bài toán với nhãn chất lượng liên tục.

**Vì sao nên dùng.**

- Bỏ nút thắt "embedding đóng băng": mô hình đọc từng token nên thấy được cả cấu trúc bề mặt (độ dài,
  khuôn trắc nghiệm, code) lẫn ngữ nghĩa, tức gộp điểm yếu 2, 4, 6 vào một mô hình.
- Một lượt encoder ~110 triệu tham số mỗi câu: rẻ hơn nhiều so với một lời gọi LLM, không cần kho trận.
- Hybrid LLM đóng góp một ý dùng được ngay cho dữ liệu của dự án — **biến đổi nhãn**. Thay vì nhãn
  "model nhỏ có ngang model lớn không", họ dùng `y(t) = Pr[chất lượng nhỏ ≥ chất lượng lớn − t]` và chọn
  `t` sao cho nhãn phân tán nhất, cho tín hiệu huấn luyện mạnh hơn khi hai model chênh nhau nhiều. Dữ liệu judge
  của dự án lệch đúng kiểu đó theo chiều ngược lại (model yếu "thắng" 68,5%, model mạnh thắng 9,3%), nên
  cách định nghĩa lại nhãn này áp dụng được cho **mọi** router ở trên, không riêng BERT (mục 5.3).

**Cảnh báo từ chính bài báo.** BERT là router **kém nhất** khi chỉ có Arena: MT Bench 0,391 (dưới
random), GSM8K 0,438; chỉ khi thêm judge mới lên 0,751 và 0,531. Encoder fine-tune cần nhiều dữ liệu;
với 55 nghìn trận nhiễu nó học tạo tác. Chỉ nên chạy với Arena + judge trở lên, và kỳ vọng thực tế trên
MT Bench là ngang SW Ranking (0,751 so với 0,759 trong bài báo), không phải hơn.

**Cải thiện so với SW Ranking.** Chi phí suy luận không phụ thuộc dữ liệu; đọc được tín hiệu bề mặt.
Về APGR, bài báo không cho thấy lợi thế.

**Nâng cấp.** Encoder đa ngữ (XLM-R, mDeBERTa) cho giai đoạn 3; đầu ra hồi quy nhãn mềm thay cho 3 lớp;
LoRA để vừa GPU nhỏ; cắt prompt giữ đầu và cuối (prompt judge có phân vị 90 là 1.132 ký tự); chưng cất
từ router lớn hơn.

**Phần cứng và chi phí.** BERT-base, fp16, lô 8–16, 512 token: cần 8–16 GB VRAM cho thoải mái; trên RTX
3050 4 GB phải dùng lô 2–4 với tích luỹ gradient và sẽ chậm. Thuê GPU: 156 nghìn mẫu × 3 epoch trên một
GPU 16–24 GB ước vài giờ — phải đo thử trên 1% dữ liệu rồi mới ước lượng tiền, và hỏi trước khi chạy.

### 4.5 LLM nhân quả và Prompt-to-Leaderboard (`causal_llm`)

**Ý tưởng.** Fine-tune một LLM 7–8 tỉ tham số để đọc prompt và sinh ra dự đoán. RouteLLM dùng Llama 3 8B
ở dạng làm theo chỉ dẫn, nhãn là token đặc biệt, lấy xác suất trên các token nhãn; theo phụ lục bài báo
huấn luyện trên 8 GPU A100 80 GB. Prompt-to-Leaderboard (Frick và cộng sự, ICML 2025) tổng quát hoá: LLM
nhận prompt và trả ra **hệ số Bradley-Terry của từng model** cho riêng prompt đó; xác suất thắng là
sigmoid của hiệu hai hệ số. Đó chính là "Bradley-Terry theo ngữ cảnh" của mục 3.3 với hàm `ξ_t(q)` do
một LLM tính thay cho một phép tuyến tính.

**Vì sao đáng biết.** Là router tốt nhất của bài báo trên GSM8K với Arena + judge (APGR 0,622, CPT(80%)
63,26%; SW Ranking 0,568) — benchmark mà độ khó nằm ở số bước suy luận, thứ embedding câu nắm kém. Cho
thấy trần của hướng "biểu diễn mạnh hơn".

**Vì sao không ưu tiên.** Trên MT Bench nó kém hơn cả SW Ranking (0,679 so với 0,759). Chi phí huấn
luyện vượt ngân sách luận văn, và router 8B làm tăng độ trễ lẫn chi phí của chính việc định tuyến — đi
ngược mục tiêu "chi phí thấp nhất". Theo ADR 0003, router này chỉ trích số từ bài báo khi so sánh. Nếu
muốn một bản thu nhỏ: LLM 0,5–1,5 tỉ tham số + LoRA, coi như một `bert` lớn.

### 4.6 Các hướng dành cho bài toán nhiều model (ngoài phạm vi hiện tại)

GraphRouter (ICLR 2025: GNN trên đồ thị tác vụ – câu hỏi – LLM), IRT-Router (2025: lý thuyết ứng đáp câu
hỏi, học "năng lực" model và "độ khó" câu hỏi), EmbedLLM (2024: học embedding nén cho từng LLM) giải bài
toán chọn một trong **nhiều** model và tổng quát sang model mới. Với hai model cố định, chúng rút về gần
MF hoặc `linear_probe`. Đáng quay lại khi câu hỏi mở "cặp model đích cho sản phẩm" trong ROADMAP đòi đổi
cặp model mà không gán nhãn lại: khi đó tham số "độ khó của câu hỏi" kiểu IRT dùng lại được giữa các cặp.

Các phương pháp **thác tầng** (FrugalGPT, AutoMix: gọi model yếu trước, chấm câu trả lời, rồi mới quyết
định gọi model mạnh) không thuộc phạm vi: dự án định tuyến mỗi câu tới đúng **một** model trước khi sinh
câu trả lời, và router không được gọi LLM (`.claude/rules/routers.md`).

## 5. Nâng cấp dùng chung cho mọi router

### 5.1 Sửa không gian embedding

- **Trừ vector trung bình** của dữ liệu fit rồi chuẩn hoá lại. Chẩn đoán 2026-11-15: cosine nền giữa
  hai prompt ngẫu nhiên giảm từ 0,463 về 0,000. Rẻ nhất, áp dụng được cho SW Ranking, kNN, cụm. Cơ sở:
  Mu và Viswanath (2018), "All-but-the-Top".
- **Whitening** (PCA rồi chia theo độ lệch chuẩn từng thành phần), có thể kèm cắt còn 128–256 chiều: đưa
  các chiều về cùng thang, giảm state. Cơ sở: Su và cộng sự (2021).
- **Đổi embedder**: `bge-m3` (đa ngữ, cần cho tiếng Việt), `text-embedding-3-small` (để so trực tiếp với
  bài báo, tốn tiền nên phải hỏi trước). Mỗi embedder có phân bố cosine riêng, nên `k`, `tau`, ngưỡng
  nhiễm chéo phải chọn lại theo embedder.

Vector trung bình và ma trận whitening tính **chỉ từ dữ liệu fit** và lưu trong state của router. Nếu
đặt chúng vào tầng `embeddings/` thì là sửa phần dùng chung, cần ADR.

### 5.2 Ghép đặc trưng bề mặt

`x(q) = [e(q), đặc trưng bề mặt đã chuẩn hoá]` cho `linear_probe`, `gbdt`, `mlp`, MF. Luôn báo cáo cả
bản không ghép để tách đóng góp của ngữ nghĩa khỏi đóng góp của độ dài (rủi ro ở mục 3.1).

### 5.3 Xử lý nhãn và trọng số

- **Hoà**: ba lựa chọn — nhãn mềm 0,5 (như SW Ranking hiện tại), bỏ, hoặc gộp vào "model yếu đủ tốt". Với
  nhãn judge, "hoà" và "yếu thắng" đều có nghĩa là không cần model mạnh, nên mục tiêu nhị phân "model mạnh
  thắng hẳn so với phần còn lại" khớp với quyết định định tuyến hơn. Log 2026-11-15 đã đo cả hai kiểu AUC
  (0,770 và 0,754 ở kernel tốt nhất).
- **Nhãn hai nguồn khác nghĩa**: phiếu Arena là so kè trực tiếp, nhãn judge là "đủ tốt". Thêm hệ số chặn
  riêng theo `source` lúc fit (bỏ đi lúc suy luận) để mô hình không phải giải thích chênh lệch tỉ lệ nền
  giữa hai nguồn bằng nội dung prompt.
- **Trọng số theo nguồn**: cột `weight` đã có trong schema. Hiện cả hai nguồn là 1,0 nên judge (109
  nghìn) lấn Arena (55 nghìn). Thử cân bằng tổng trọng số hai nguồn.
- **Trọng số theo mật độ** (importance weighting) cho lệch phân phối: huấn luyện một bộ phân loại "prompt
  này giống dữ liệu fit hay giống miền đích" và nhân trọng số mẫu theo tỉ số mật độ. Miền đích phải là
  **prompt không nhãn và không phải câu benchmark** (ví dụ câu hỏi tiếng Việt thu thập ở giai đoạn 3),
  nếu không sẽ vi phạm bất biến 6.
- **Dữ liệu vàng trong miền**: bài báo đạt 0,57–0,60 trên MMLU với cả bốn router nhờ thêm nhãn đúng/sai
  từ một phần tách riêng của MMLU. Đây là thêm nguồn dữ liệu (`/add-data-source`), không phải thuật toán;
  phương pháp cục bộ (kNN, SW Ranking) hưởng lợi ngay vì các câu mới nằm đúng vùng lân cận của benchmark.
  Phải dùng phần tách không trùng benchmark và vẫn qua kiểm tra cosine ≥ 0,95.

### 5.4 Hiệu chỉnh xác suất

Platt scaling hoặc hồi quy đẳng trương (isotonic) trên một phần giữ lại của dữ liệu fit. Vì là biến đổi
đơn điệu, nó **không đổi APGR / CPT**; lợi ích là `P(strong)` có nghĩa xác suất thật (để quy đổi chi phí
kỳ vọng, để trộn nhiều router ở mục 5.5) và ngưỡng α ổn định hơn. Không thay thế `calibrate`: α vẫn chỉ
đến từ `calibrate` (bất biến 4).

### 5.5 Tổ hợp router

Trung bình logit hoặc trung bình hạng của vài router khác loại: một cục bộ (`knn`), một có tham số
(`linear_probe` hoặc MF), một bề mặt (`prompt_features`). Ba loại sai theo những cách khác nhau: cục bộ
tốt ở vùng dày dữ liệu, tham số ngoại suy được, bề mặt bắt tín hiệu định dạng. Trọng số tổ hợp học bằng
stacking trên dự đoán ngoài-fold của dữ liệu fit. Cài thành một router `ensemble` nhận danh sách router
con qua cấu hình — không cần sửa phần dùng chung.

## 6. Chọn siêu tham số mà không rò rỉ benchmark

Bất biến 6 cấm dùng benchmark để chọn siêu tham số. Giao thức đề xuất, mở rộng từ leave-one-out của log
2026-11-15:

1. **Kiểm định chéo K-fold trên dữ liệu fit, chia theo prompt** (cùng prompt không nằm ở hai fold), và
   loại khỏi fold huấn luyện mọi trận có cosine ≥ 0,95 với một prompt của fold kiểm định — prompt judge
   có nhiều câu cùng khuôn, không loại thì AUC đẹp giả.
2. **Thước đo**: AUC thắng/thua (bỏ hoà) và AUC "mạnh thắng hẳn so với phần còn lại" cho thứ hạng — đây
   là đại diện của APGR vì APGR cũng chỉ phụ thuộc thứ hạng; log-loss cho chất lượng xác suất. Báo trung
   bình và độ lệch chuẩn giữa các fold.
3. **Kiểm định ngoài phân phối bằng chính dữ liệu fit**: huấn luyện trên một nguồn, đo trên nguồn kia
   (fit judge → đo Arena và ngược lại), hoặc chia fold theo cụm K-means (cả cụm chủ đề nằm ngoài tập
   huấn luyện). Lý do: AUC trong phân phối 0,74 đã không chuyển sang MMLU. Siêu tham số nên được chọn
   theo thước đo ngoài phân phối này khi mục tiêu là benchmark khác miền.
4. **Chốt siêu tham số, fit lại trên toàn bộ dữ liệu fit, rồi mới `calibrate` và `evaluate` một lần.**
   Ghi vào log bảng kiểm định chéo đầy đủ, kể cả cấu hình thua.
5. **So sánh hai router**: bootstrap theo cặp trên tập câu chung (như log 2026-11-14), báo khoảng tin
   cậy 95% của hiệu APGR. Trên MT Bench (72–73 câu) hầu hết chênh lệch sẽ không có ý nghĩa thống kê; MMLU
   (13,7 nghìn câu) và GSM8K (1,3 nghìn câu) mới phân xử được.

Bước 1–3 nên thành một công cụ dùng chung thay cho script ngoài repo hiện tại. Đó là thêm vào phần dùng
chung (`evaluation/` hoặc một lệnh CLI mới) → cần ADR và plan mode trước khi cài.

## 7. Lộ trình đề xuất

Mỗi bước có một câu hỏi phải trả lời và một điều kiện để đi tiếp.

| Bước | Việc | Câu hỏi cần trả lời | Đi tiếp khi |
| --- | --- | --- | --- |
| 0 | Công cụ kiểm định chéo trên dữ liệu fit (mục 6) + router `prompt_features` | Mốc "tầm thường" chính thức là bao nhiêu trên ba benchmark? | có số qua CLI, kèm random |
| 1 | `knn` (có và không trừ trung bình) | Sửa đúng kernel thì SW Ranking lên được bao nhiêu? Tính cục bộ có ích không? | AUC kiểm định chéo ≥ mức `gamma = 1e8` (0,77) |
| 2 | `linear_probe` (bản cặp đôi và bản Bradley-Terry theo ngữ cảnh) | Embedding đóng băng có tín hiệu tuyến tính về độ khó không? | so được với `knn` và `prompt_features` |
| 3 | `matrix_factorization`, `mlp` | Phi tuyến và embedding theo model có thêm gì trên bản tuyến tính? Tái hiện được dòng MF của Bảng 1–3 không? | — |
| 4 | `gbdt` + ghép đặc trưng, `ensemble` | Ba loại tín hiệu (cục bộ, tham số, bề mặt) có bổ sung nhau không? | — |
| 5 | `contrastive` (bản chiếu tuyến tính trước, rồi fine-tune bge-small) | Học lại không gian có nâng trần của phương pháp cục bộ không? | cần duyệt vì tốn GPU |
| 6 | `bert` (thuê GPU) | Encoder fine-tune có đáng tiền so với bước 2–5 không? | cần duyệt chi phí |
| — | `causal_llm` | — | chỉ trích số bài báo (ADR 0003) |

Cách đọc kết quả để rẽ nhánh:

- Bước 2 hơn hẳn bước 1 → tín hiệu là toàn cục, tuyến tính: dồn sức cho MF và đặc trưng, bỏ nhánh cụm.
- Bước 1 hơn bước 2 → tín hiệu cục bộ, nhiều vùng nhỏ: dồn sức cho bước 5 (học không gian) và dữ liệu
  trong miền.
- Cả hai không vượt `prompt_features` trên MMLU / GSM8K → vấn đề là dữ liệu và biểu diễn, không phải bộ
  ước lượng: ưu tiên dữ liệu vàng trong miền (mục 5.3) và bước 5–6 trước khi thêm router có tham số.
- Mọi router ngang nhau trong kiểm định chéo nhưng khác nhau trên benchmark → khác biệt do lệch phân
  phối; báo cáo theo kiểm định ngoài phân phối của mục 6.

## 8. Cắm vào khung `llmrouter`

Giao diện hiện tại đủ cho mọi router ở trên mà không sửa `cli.py`, `evaluation/`, `calibrate`:

- `fit(battles, embeddings, embedder)` đã nhận đủ: bảng trận theo schema chuẩn kèm `tier_a` / `tier_b`,
  `weight`, `source`, và embedding của từng prompt. Router cặp đôi tự lọc trận của `strong_model` /
  `weak_model`; MF dùng `model_a` / `model_b`.
- `strong_win_rate(prompts)` nhận chuỗi thô. Router dùng embedding gọi `self._embedder`; router đọc token
  (`bert`, `causal_llm`) và `prompt_features` đặt `uses_embeddings = False`.
- Chiều của xác suất: router cặp đôi cho trực tiếp `P(model mạnh thắng)`, không qua tier, nên không dính
  ADR 0005. Giá trị vẫn sẽ thấp (quanh 0,2) với dữ liệu judge; α từ `calibrate` xử lý việc đó.
- State: chỉ lưu thứ cần để suy luận lại y hệt — `w, b` (tuyến tính), cây (gbdt), trọng số mạng + seed
  (MF, MLP, BERT), tâm cụm, vector trung bình / ma trận whitening. `knn` buộc phải lưu embedding trận như
  SW Ranking.
- Phụ thuộc: scikit-learn đang nằm ở nhóm `dev`; router dùng nó lúc chạy thì thêm một nhóm tuỳ chọn
  (ví dụ `ml`) trong `pyproject.toml`. PyTorch đã đi kèm nhóm `hf`. LightGBM, FAISS chỉ thêm khi đo thấy
  cần.
- Mỗi router: một thư mục `routers/<tên>/` với module toán thuần + `router.py`, test so với lời giải tham
  chiếu (`linear_probe` so với sklearn; `knn` so với vòng lặp tính tay trên 5–6 trận; MF kiểm tra giảm
  mất mát và tính đơn điệu trên `toy`), cấu hình `configs/experiments/<tên>_toy.yaml`, tài liệu
  `docs/experiments/<tên>.md`, log `docs/experiments/log/<tên>.md`.

Những việc **cần ADR trước** vì chạm phần dùng chung: công cụ kiểm định chéo (mục 6), biến đổi embedding
đặt ở tầng `embeddings/` (mục 5.1), khoá cache theo checkpoint embedder (mục 4.3), nguồn dữ liệu vàng
(mục 5.3).

## 9. Tài liệu tham khảo

Thông tin về nơi công bố đã đối chiếu ngày 2026-11-16; kiểm lại trước khi đưa vào danh mục tham khảo của
luận văn. Siêu tham số huấn luyện của RouteLLM (mục 4.1, 4.4, 4.5) ghi theo phụ lục bài báo, cần đối
chiếu với mã nguồn repo gốc khi cài.

- Ong và cộng sự. *RouteLLM: Learning to Route LLMs with Preference Data.* ICLR 2025. Nguồn của SW
  Ranking, MF, BERT, Causal LLM và các mốc trong `paper_baselines.md`.
- Ding và cộng sự. *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing.* ICLR 2024.
  <https://arxiv.org/abs/2404.14618> — router encoder, nhãn xác suất và biến đổi nhãn.
- Hu và cộng sự. *RouterBench: A Benchmark for Multi-LLM Routing System.* 2024.
  <https://arxiv.org/abs/2403.12031> — baseline kNN và MLP.
- Li. *Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers.*
  2025, bản thảo. <https://arxiv.org/abs/2505.12601>
- Zhao, Jin, Mao. *Eagle: Efficient Training-Free Router for Multi-LLM Inference.* 2024.
  <https://arxiv.org/abs/2409.15518> — điểm ELO toàn cục + cục bộ từ láng giềng.
- Not Diamond. *RoRF: Routing on Random Forests.* 2024. <https://www.notdiamond.ai/blog/rorf>,
  <https://github.com/Not-Diamond/RoRF> — bài viết và mã nguồn của công ty, không qua bình duyệt.
- Chen và cộng sự. *RouterDC: Query-Based Router by Dual Contrastive Learning for Assembling Large
  Language Models.* NeurIPS 2024. <https://arxiv.org/abs/2409.19886>
- Frick và cộng sự. *Prompt-to-Leaderboard.* ICML 2025. <https://arxiv.org/abs/2502.14855>
- Somerstep và cộng sự. *CARROT: A Cost Aware Rate Optimal Router.* 2025.
  <https://arxiv.org/abs/2502.03261> — ước lượng riêng chất lượng và chi phí của từng model rồi chọn theo
  đánh đổi; đáng đọc khi chuyển sang giá token thực tế của cặp model sản phẩm.
- Jitkrittum và cộng sự. *Universal Model Routing for Efficient LLM Inference.* 2025 — biểu diễn theo cụm,
  định tuyến với model mới.
- Feng và cộng sự. *GraphRouter: A Graph-based Router for LLM Selections.* ICLR 2025.
  <https://arxiv.org/abs/2410.03834>
- Zhuang và cộng sự. *EmbedLLM: Learning Compact Representations of Large Language Models.* 2024.
  <https://arxiv.org/abs/2410.02223>
- Song và cộng sự. *IRT-Router.* 2025.
- Chen, Zaharia, Zou. *FrugalGPT.* 2023; Madaan và cộng sự. *AutoMix.* 2023 — thác tầng, ngoài phạm vi.
- Mu, Viswanath. *All-but-the-Top: Simple and Effective Postprocessing for Word Representations.* ICLR
  2018; Su và cộng sự. *Whitening Sentence Representations for Better Semantics and Faster Retrieval.*
  2021 — sửa không gian embedding lệch tâm.
