# Tài liệu thiết kế — LLM Router 3 vai trò (Math / Small / Strong)

## Tổng quan và mục tiêu

Ứng dụng nhận câu hỏi của người dùng và gửi mỗi câu tới **đúng một** trong ba vai trò model: Math, Small, Strong. Mục đích là giảm chi phí mà vẫn giữ chất lượng gần với việc luôn dùng Strong. Người dùng tự chọn model cho từng vai trò trên giao diện; router không phải train lại khi đổi model.

Thiết kế dựa trên bài báo RouteLLM (Ong et al., ICLR 2025), mở rộng từ 2 model lên 3 vai trò, và dùng lại repo `llm-router` (router SW Ranking đã có, kèm test).

**Mục tiêu**

- Định tuyến đúng: câu toán vào Math; câu thường dễ vào Small; câu thường khó vào Strong.
- Cấu hình tùy ý: đổi model của bất kỳ vai trò nào chỉ bằng UI, có gợi ý và kiểm tra cấu hình.
- Chi phí phát triển và demo 0 đồng (GPU miễn phí, máy chủ miễn phí, API miễn phí).
- Đo được: mọi quyết định định tuyến có log, chi phí thực tế so được với phương án gửi hết sang Strong.

**Chỉ số thành công (đề xuất, cần chốt)**

- Trên tập test: đạt ≥ 90% chất lượng của Strong với ≤ 50% lượt gọi Strong.
- Router (SW hoặc MF) thắng mốc random về APGR; so SW với MF (ADR 0010).
- Đổi sang một cặp Small/Strong khác chỉ bằng UI mà chỉ số trên vẫn đạt.

## Phạm vi

Phiên bản đầu (v1) tập trung vào định tuyến 3 vai trò, cấu hình model qua UI và đo lường chi phí; các phần mở rộng để sau.

| Trong phạm vi v1 | Ngoài phạm vi v1 |
| --- | --- |
| Cổng toán (toán hay không toán) | Định tuyến giữa hơn 3 model chung (N-way) |
| Router dễ/khó: SW Ranking và Matrix Factorization | Router BERT, Causal LLM (cần GPU 24 GB trở lên) |
| Thư viện model, Đo nhanh, gợi ý vai trò, kiểm tra cấu hình | Tự fine-tune model |
| API tương thích OpenAI (`/v1/chat/completions`) | Nhiều người dùng, phân quyền, đăng nhập |
| UI: Thư viện model, Cấu hình vai trò, Chat, Thống kê | Streaming từng token (làm sau nếu kịp) |
| Log quyết định, chi phí, phản hồi 👍/👎 | Tự động train lại router từ phản hồi |
| Câu hỏi tiếng Việt và tiếng Anh | Ngôn ngữ khác |

## Thuật ngữ

Tài liệu tách rõ **vai trò** (người dùng chọn, hiển thị trên UI) và **tier** (mức năng lực, router dùng để tính toán).

| Thuật ngữ | Nghĩa |
| --- | --- |
| Vai trò | Ô mà model được đặt vào trên UI: Math, Small, Strong. Do người dùng chọn |
| Tier | Mức năng lực trên thang có thứ tự 1 (yếu) → 5 (mạnh). Chỉ áp dụng cho model chung; model chuyên toán không nằm trên thang |
| Cổng toán | Bộ phân loại câu hỏi là toán hay không. Chạy khi vai Math đã có model |
| Router dễ/khó | Ước lượng xác suất Strong trả lời tốt hơn Small cho từng câu. Chạy khi cả Small và Strong đã có model |
| P | Xác suất Strong thắng Small cho câu hỏi đang xét: P = σ(θ\[tier Strong\] − θ\[tier Small\]) |
| Ngưỡng α | P ≥ α thì gửi Strong. α tính từ thanh trượt "tỉ lệ gọi Strong mong muốn" |
| Hồ sơ model | Tier, điểm toán, giá, độ trễ, token trung bình mỗi câu, nguồn số liệu, ngày đo |
| Đo nhanh | Chạy một bộ câu hỏi chuẩn trên model để lập hồ sơ. Mỗi model chỉ đo một lần, có lưu lại |
| Model mốc | Model đã biết tier, dùng để người dùng hình dung các mức và để quy đổi điểm đo về cùng thang |

## Kiến trúc tổng thể

Ứng dụng gồm ba lớp: giao diện, Router API, và các endpoint model. Router API là nơi duy nhất quyết định gọi model nào.

```mermaid
flowchart TB
  subgraph UI["Giao diện (Streamlit)"]
    L[Thư viện model] --- C[Cấu hình vai trò] --- CH[Chat] --- TK[Thống kê]
  end
  subgraph API["Router API (FastAPI)"]
    E["Embedding<br/>bge-m3, CPU"] --> G["Cổng toán<br/>p_math ≥ τ ?"] --> R["Router dễ/khó<br/>SW / MF theo tier"] --> V["Chọn vai trò<br/>so P với α"]
  end
  UI -- "API giống OpenAI" --> API
  G -- "câu toán" --> M["Math<br/>câu toán"]
  V -- "P < α" --> S["Small<br/>câu thường, dễ"]
  V -- "P ≥ α" --> ST["Strong<br/>câu thường, khó"]
  API -. "đọc/ghi" .- DB[("SQLite<br/>cấu hình, hồ sơ, log")]
```

*Mỗi câu hỏi chỉ gọi đúng một model. Model chạy trên Ollama, vLLM hoặc API tương thích OpenAI; đổi bằng base URL trên UI.*

Thư viện model gọi trực tiếp các endpoint để Kiểm tra kết nối và Đo nhanh; router đọc cấu hình và hồ sơ từ SQLite và ghi log mọi quyết định. Khi model được chọn không phản hồi, router chuyển sang model dự phòng.

## Logic định tuyến

Hệ thống có hai thành phần độc lập: cổng toán và router dễ/khó. Mỗi thành phần tự bật khi đủ vai trò nó cần, nên mọi tổ hợp 1–3 model dùng chung một đường xử lý.

| Vai trò đã có model | Cổng toán | Router dễ/khó | Hành vi |
| --- | --- | --- | --- |
| Chỉ 1 model | tắt | tắt | Mọi câu vào model đó; UI ghi rõ không có tối ưu chi phí |
| Math + 1 model chung | bật | tắt | Toán → Math, còn lại → model chung |
| Small + Strong | tắt | bật | P ≥ α → Strong, ngược lại → Small (câu toán cũng qua router) |
| Math + Small + Strong | bật | bật | Toán → Math; câu khác mới qua router |

**Xử lý một câu hỏi**

1. Lấy câu hỏi cuối của người dùng, tính embedding (bge-m3, chạy CPU).
2. Nếu cổng toán bật và p\_math ≥ τ: gửi Math, kết thúc.
3. Nếu router bật: tính P = σ(θ\[tier Strong\] − θ\[tier Small\]) bằng SW Ranking hoặc MF.
4. So P với α. α = phân vị (1 − t) của P trên tập câu hỏi tham chiếu, với t là tỉ lệ gọi Strong đặt trên thanh trượt. Phép tính không cần gọi model, nên đổi model hay kéo thanh trượt có hiệu lực ngay.
5. Gọi model đã chọn, gửi kèm toàn bộ lịch sử hội thoại.
6. Ghi log: vai trò, P, p\_math, α, token, chi phí, độ trễ.

**Ngưỡng cổng toán τ** chọn để độ chính xác (precision) cao: gửi nhầm câu chat sang Math thường hỏng nặng hơn gửi nhầm câu toán sang model chung.

**Dự phòng khi model không phản hồi** (timeout hoặc lỗi): Math hoặc Strong lỗi → Small; Small lỗi → Strong. Mỗi lần dự phòng được ghi log riêng để tách lỗi hạ tầng khỏi lỗi định tuyến.

**Hội thoại nhiều lượt**: v1 định tuyến theo câu hỏi cuối. Đổi model giữa hội thoại vẫn đúng vì model mới nhận đủ lịch sử.

## Dữ liệu và huấn luyện

Router được train chủ yếu bằng dữ liệu công khai đã có sẵn kết quả đúng/sai của nhiều model, nên không cần host model. Chỉ một tập nhỏ vài trăm câu phải chạy bằng model thật.

| Mục đích | Nguồn | Cần chạy model? |
| --- | --- | --- |
| Dựng thang 5 tier, train SW và MF | [EmbedLLM](https://huggingface.co/datasets/RZ412/EmbedLLM): nhãn đúng/sai của 112 model trên 36.054 câu (MMLU, GSM8K, GPQA, MathQA…) | Không |
| Bổ sung model mới hơn (tùy chọn) | [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench): 33 model, 21 bộ dữ liệu | Không |
| Dữ liệu chat mở (tùy chọn) | Arena và GPT-4 judge của RouteLLM, đã có trong repo | Không |
| Train cổng toán | Câu toán (GSM8K, MATH) và câu không phải toán (MMLU, Arena, câu tiếng Việt); nhãn theo nguồn | Không |
| Hiệu chỉnh ngưỡng và đánh giá cuối | 300–500 câu không phải toán (có tiếng Việt) và khoảng 200 câu toán, chạy bằng đúng model sẽ dùng | Có, một lần |

**Dựng thang tier**

1. Loại các model chuyên toán khỏi EmbedLLM (deepseek-math, MetaMath, WizardLM-Math…): toán là lĩnh vực, không phải mức năng lực.
2. Tính độ chính xác trung bình của từng model còn lại trên cùng bộ câu hỏi.
3. Chia thành 5 tier bằng `compute_tiers` (đổi Elo thành độ chính xác).
4. Chuyển nhãn đúng/sai thành trận đấu giữa các cặp tier: đúng thắng sai, cùng đúng hoặc cùng sai là hòa.

**Router**

- SW Ranking: dùng code hiện có, Bradley-Terry trên 5 tier, không cần train. Thử `top_k`, `gamma`.
- Matrix Factorization: học vector cho từng tier, train trên CPU (Adam, lr 3e-4, batch 64, khoảng 10 epoch theo bài báo).
- Mốc so sánh: random; SW và MF so với nhau (ADR 0010 bỏ mốc logistic regression).

**Quy tắc dữ liệu**

- Chia train/val/test theo câu hỏi, không theo trận.
- Loại câu test có cosine ≥ 0,95 với câu train.
- Embedding: bge-m3 (đa ngôn ngữ, chạy tại máy) cho cả train và lúc chạy thật.
- Tập hiệu chỉnh dùng đúng model, đúng mức lượng tử, đúng prompt kiểu chat như lúc chạy thật.

## Thư viện model và Đo nhanh

Mỗi model được lập hồ sơ một lần; vai trò do người dùng chọn, hồ sơ chỉ dùng để gợi ý và kiểm tra cấu hình.

**Luồng thêm model**

1. Người dùng gõ tên; ô tìm kiếm gợi ý tên từ dữ liệu train.
2. Đã có trong bộ nhớ đệm (cùng tên, base URL, mức lượng tử) → dùng luôn hồ sơ cũ.
3. Có trong dữ liệu train → hiện hồ sơ ngay. Khớp gần đúng (ví dụ `llama3.1:8b` với `Meta-Llama-3-8B-Instruct`) → hỏi xác nhận. Vẫn gợi ý đo lại vì nhà cung cấp, phiên bản, mức lượng tử có thể khác.
4. Model lạ → bắt buộc nhập base URL và API key, bấm Kiểm tra kết nối, rồi Đo nhanh; hoặc tự chọn tier theo model mốc.
5. Lưu hồ sơ, ghi rõ nguồn số liệu (dữ liệu train / đo thực tế) và ngày đo.

**Đo nhanh**

- 50–100 câu kiến thức chung lấy từ chính bộ câu dựng thang tier, ưu tiên câu phân biệt tốt giữa các tier (50 câu ngẫu nhiên có sai số khoảng ±13%).
- 20 câu toán (GSM8K) để lấy điểm toán.
- Ghi độ trễ, token/giây, số token trung bình mỗi câu (model suy luận trả lời dài hơn hẳn).
- Chạy ngầm có thanh tiến độ; tự chờ và thử lại khi gặp lỗi 429; giới hạn `max_tokens`.
- Quy đổi về cùng thang với dữ liệu train: chạy Đo nhanh trên 3–5 model mốc, so với điểm trong dữ liệu, tính độ lệch. Lý do: dữ liệu train chấm bằng lm-evaluation-harness, còn Đo nhanh hỏi kiểu chat.

**Gán vai Math theo tên**

Tên khớp `math | mathstral | metamath | wizardmath | llemma | prover`, hoặc nằm trong danh sách model toán đã biết → điền sẵn vai Math với nhãn "gợi ý theo tên". Người dùng luôn đổi tay được. Khi có kết quả Đo nhanh, so điểm toán của Math với model chung; Math thua rõ thì cảnh báo.

**Quy tắc kiểm tra cấu hình**

| Vai trò | Bắt buộc (sai thì báo lỗi) | Khuyến nghị (sai thì cảnh báo) |
| --- | --- | --- |
| Small | Tier thấp hơn Strong | Rẻ hơn Strong rõ rệt; thường tier 1–3 |
| Strong | Tier cao hơn Small | Cách Small ít nhất 2 tier |
| Math | Có ít nhất một model chung trong cấu hình | Điểm toán ≥ model chung; rẻ hơn Strong |

Trường hợp đặc biệt: một model vừa rẻ hơn vừa mạnh hơn model kia → gợi ý dùng nó cho cả hai vai. Một model ở hai vai (Math = Small) là hợp lệ. Ba model mà không model nào ở vai Math → hỏi lại, vì v1 chưa định tuyến 3 model chung.

**Gợi ý vai trò** có hai mức: khi thêm từng model ("thường hợp vai …"), và nút Gợi ý cấu hình xét cả thư viện: Strong = tier cao nhất trong mức giá chấp nhận; Small = rẻ nhất mà thấp hơn Strong ít nhất 2 tier; Math = điểm toán trên mỗi đồng chi phí tốt nhất.

## Giao diện người dùng

Bản MVP dùng Streamlit (chỉ cần Python), gồm bốn màn hình; mọi thao tác đều gọi qua Router API nên sau này thay giao diện khác không ảnh hưởng phần lõi.

| Màn hình | Thành phần chính |
| --- | --- |
| Thư viện model | Ô tên có gợi ý từ dữ liệu train; base URL, API key (hiện •••• sau khi lưu), giá vào/ra ($/1M token) hoặc giá máy/giờ; nút Kiểm tra kết nối, Đo nhanh (thanh tiến độ, hủy được); thẻ hồ sơ: tier và model mốc, điểm toán, token/giây, nguồn số liệu, "thường hợp vai …" |
| Cấu hình vai trò | Ba ô Math / Small / Strong chọn từ thư viện; thanh trượt "Tiết kiệm ↔ Chất lượng" (tỉ lệ gọi Strong mong muốn); nút Gợi ý cấu hình; dòng trạng thái thành phần nào đang bật; lỗi và cảnh báo theo quy tắc kiểm tra |
| Chat | Mỗi câu trả lời kèm nhãn vai trò (Toán / Dễ / Khó), tên model, P, token, chi phí, độ trễ; nút 👍/👎; công tắc "So sánh với Strong" (gọi Strong song song, chỉ dùng khi thử nghiệm) |
| Thống kê | Tổng chi phí thực tế so với gửi hết sang Strong (số tiền tiết kiệm); tỉ lệ từng vai; độ trễ trung bình; tỉ lệ 👍; số lần dự phòng |

Chi phí của model tự host: người dùng nhập giá máy/giờ, app quy ra giá theo token từ tốc độ đo được, để so sánh công bằng với API trả phí.

## API và lưu trữ

Router API viết bằng FastAPI, giống hệt API của OpenAI ở phần chat, nên mọi giao diện tương thích OpenAI (kể cả Open WebUI) gắn được ngay. Dữ liệu lưu trong SQLite.

| Phương thức | Đường dẫn | Mục đích |
| --- | --- | --- |
| POST | `/v1/chat/completions` | Nhận câu hỏi, định tuyến, trả lời kèm trường `routing` |
| GET | `/v1/models` | Trả về model `router` |
| GET, POST, PUT, DELETE | `/api/models` | Thư viện model |
| POST | `/api/models/{id}/test` | Kiểm tra kết nối |
| POST | `/api/models/{id}/measure` | Bắt đầu Đo nhanh, trả về mã công việc |
| GET | `/api/jobs/{id}` | Tiến độ Đo nhanh |
| GET, PUT | `/api/config` | Cấu hình vai trò và thanh trượt (PUT chạy quy tắc kiểm tra) |
| POST | `/api/config/suggest` | Gợi ý cấu hình từ thư viện |
| POST | `/api/feedback` | Ghi 👍/👎 cho một câu trả lời |
| GET | `/api/stats` | Số liệu cho màn hình Thống kê |

**Cấu hình vai trò (ví dụ)**

```json
{
  "math":   {"model_id": 3},
  "small":  {"model_id": 1},
  "strong": {"model_id": 2},
  "target_strong_pct": 25,
  "router": "sw_ranking"
}
```

**Bảng SQLite**

| Bảng | Nội dung |
| --- | --- |
| `models` | tên, base URL, API key (mã hóa), mức lượng tử, giá vào/ra hoặc giá máy/giờ |
| `profiles` | tier, điểm toán, token/giây, token trung bình, nguồn, ngày đo; khóa = (tên, base URL, mức lượng tử) |
| `config` | cấu hình vai trò hiện tại và lịch sử thay đổi |
| `requests` | câu hỏi, vai trò, model, P, p\_math, α, token, chi phí, độ trễ, dự phòng |
| `feedback` | 👍/👎, kết quả so sánh với Strong |
| `jobs` | công việc Đo nhanh và kết quả từng phần |

**Bảo mật API key**: lưu mã hóa phía server; UI chỉ hiện •••• sau khi lưu; không ghi key vào log; chỉ server gọi API model, trình duyệt không bao giờ nhận lại key.

## Hạ tầng và triển khai

Train router chỉ cần laptop; model chỉ cần khi gán nhãn tập nhỏ và khi chạy ứng dụng. Vì mọi model gọi qua endpoint tương thích OpenAI, chuyển giữa các phương án dưới đây chỉ là sửa base URL trên UI.

| Giai đoạn | Router + UI | Math | Small | Strong | Chi phí |
| --- | --- | --- | --- | --- | --- |
| Train router | Laptop (CPU) | — | — | — | 0 |
| Gán nhãn tập nhỏ | — | Kaggle (2× T4) | Kaggle | API miễn phí (cùng model như lúc demo) | 0 |
| Phát triển và demo | Laptop, hoặc cùng VM AWS với model | Ollama trên máy cá nhân (GPU 8 GB) **hoặc** Ollama trên VM AWS | Ollama trên máy cá nhân (GPU 8 GB) **hoặc** Ollama trên VM AWS | Ollama/vLLM trên VM AWS GPU 24 GB (g6.xlarge hoặc g5.xlarge) | Máy cá nhân: 0; VM: ~0,8–1 USD/giờ, trừ vào credit |
| Demo chất lượng cao | Cùng VM AWS với model | Cả 3 model trên một VM AWS: g6.xlarge (24 GB, vừa sát) hoặc g6e.xlarge (48 GB, thoải mái) | (cùng máy) | (cùng máy) | ~1–2 USD mỗi giờ bật máy |

**Quy tắc triển khai**

- Máy chạy model nằm trong mạng riêng (VPC/VCN, hoặc Tailscale nếu khác nhà cung cấp); cổng Ollama chỉ mở cho máy router vì Ollama không có xác thực.
- Một bộ model, một mức lượng tử từ gán nhãn đến demo; đổi model thì chạy lại tập hiệu chỉnh.
- Trên CPU, câu toán dài mất 30–60 giây: chấp nhận cho demo, không dùng cho phục vụ thật.
- Không lập nhiều tài khoản để lấy thêm hạn mức miễn phí (vi phạm điều khoản Kaggle, Oracle, AWS).

**Phương án đang chọn**: Math và Small chạy Ollama trên máy cá nhân. Hai model 7B + 9B (Q4) chạy cùng lúc cần khoảng 11 GB RAM; máy 8 GB nên dùng model 1,5–4B. Nếu router đặt trên Oracle/EC2, nối tới máy cá nhân qua Tailscale, không mở cổng 11434 ra Internet; máy tắt thì router dự phòng sang Strong. Muốn chuyển Math và Small lên VM AWS thì chỉ cần cài Ollama trên VM và đổi base URL trên UI; khi đó kiểm tra `ollama ps` để chắc cả 3 model đều chạy 100% trên GPU.

## Đánh giá và kiểm thử

Mọi con số báo cáo cuối cùng đo trên tập test với đúng model, đúng prompt kiểu chat; dữ liệu công khai chỉ dùng để train.

**Chỉ số**

- APGR, CPT(50%), CPT(80%) cho nhánh dễ/khó (định nghĩa như bài báo), quét α để vẽ đường chất lượng – tỉ lệ gọi Strong.
- PGR toàn hệ thống = (điểm router − điểm "chỉ dùng cổng") / (điểm Strong − điểm "chỉ dùng cổng").
- Chi phí thực tế ($ hoặc GPU-giây mỗi câu), tỉ lệ gọi từng vai, độ trễ.
- Độ chính xác của cổng toán (precision, recall), và điểm toán theo mức 1–5 của MATH.

**Mốc so sánh**: gửi hết Strong; gửi hết Small; "chỉ dùng cổng" (không bao giờ gọi Strong); random cùng ngân sách; oracle (model rẻ nhất mà vẫn đạt điểm cao nhất).

**Thí nghiệm**

- SW Ranking so với MF, cùng dữ liệu, cùng tập test.
- Chỉ dữ liệu công khai so với có thêm tập hiệu chỉnh của mình.
- Đổi sang cặp Small/Strong thứ hai chỉ bằng UI, đo lại: chứng minh router không phụ thuộc model.
- Đo mức đồng thuận nhãn "khó" (Cohen's kappa) giữa cặp model thật và cặp tier tương ứng.

**Bốn tầng kiểm thử ứng dụng**

1. Test quyết định (pytest): khoảng 20 câu cố định với vai trò mong đợi, cộng các cấu hình 1/2/3 model và các quy tắc kiểm tra.
2. Khớp với đánh giá offline: đưa tập test qua API của ứng dụng; tỉ lệ gọi Strong và độ chính xác phải gần trùng kết quả `evaluate`.
3. Thử bằng tay trên UI: xem nhãn vai trò, bấm 👍/👎.
4. Chạy ngầm: với 5–10% câu gửi sang Small, gọi thêm Strong và dùng judge so sánh, đo tỉ lệ gửi nhầm câu khó và thu nhãn mới.

## Rủi ro và câu hỏi mở

Rủi ro lớn nhất là nhãn từ dữ liệu công khai lệch với model thật; tập hiệu chỉnh nhỏ và phép quy đổi bằng model mốc là hai lớp chặn chính.

| Rủi ro | Ảnh hưởng | Giảm thiểu |
| --- | --- | --- |
| Model trong dữ liệu train (đời 2024) khác model người dùng chọn | Router đánh giá sai độ khó, ngưỡng lệch | Tier thay vì tên model; ngưỡng theo thanh trượt; tập hiệu chỉnh với model thật |
| Điểm Đo nhanh và điểm dữ liệu train khác thang (harness so với chat) | Xếp sai tier | Quy đổi bằng 3–5 model mốc; ưu tiên câu phân biệt tốt |
| Sai số Đo nhanh với ít câu (khoảng ±13% ở 50 câu) | Xếp nhầm sang tier bên cạnh | 100 câu hoặc câu chọn lọc; cho người dùng sửa tier |
| Gán Math theo tên sai | Câu toán vào model yếu hơn | Chỉ điền sẵn; so điểm toán và cảnh báo |
| Câu tiếng Việt ít trong dữ liệu | Router và cổng toán kém với tiếng Việt | bge-m3; tự gán nhãn câu tiếng Việt trong tập hiệu chỉnh |
| Hạn mức API miễn phí thay đổi hoặc hết | Demo gián đoạn | Dự phòng sang Small; cấu hình được nhiều nhà cung cấp |
| Model trên CPU chậm | Trải nghiệm demo kém | Model nhỏ khi phát triển; GPU theo giờ khi demo chính thức |
| Lộ API key, cổng Ollama mở | Mất tiền, bị lạm dụng | Mã hóa key; mạng riêng; không mở cổng ra Internet |

**Câu hỏi mở**

- [ ] Chốt chỉ số thành công (90% chất lượng Strong với ≤ 50% lượt gọi Strong là đề xuất).
- [ ] Chọn bộ model chính: phương án họ Llama (8B/70B qua API miễn phí) hay model khác.
- [ ] Chọn số tier bằng thí nghiệm: chia thang thành 3, 5, 7, 10 mức; với mỗi mức, train SW và MF rồi đo APGR trên tập val; chọn mức có APGR cao nhất (ngang nhau thì chọn ít mức hơn). Loại các mức làm Small và Strong rơi vào cùng một tier. *2026-12-30: đã thử với SW, giữ 5 (ADR 0011); còn thử với MF.*
- [ ] Có cho câu toán khó leo thang lên Strong khi đủ 3 vai trò không (v1 hiện: không).
- [ ] Oracle A1 có tạo được máy ở vùng gần không; nếu không, dùng EC2 free tier chỉ cho router.

## Lộ trình triển khai

Dự án chia 5 giai đoạn; mỗi giai đoạn chỉ bắt đầu khi giai đoạn trước qua cổng kiểm tra của nó.

```mermaid
flowchart TB
  P1["1. Dữ liệu và router<br/>EmbedLLM → trận đấu, 5 tier, SW Ranking, cổng toán (laptop)"]
  G1{{"Cổng: router và cổng toán thắng mốc (random, keyword) trên tập val"}}
  P2["2. Router API<br/>FastAPI /v1/chat/completions, cấu hình SQLite, dự phòng, log chi phí"]
  G2{{"Cổng: tập test qua API khớp kết quả evaluate"}}
  P3["3. Giao diện và Thư viện model<br/>Streamlit 4 màn hình, Kiểm tra kết nối, Đo nhanh, gợi ý cấu hình"]
  G3{{"Cổng: cấu hình 1, 2, 3 model định tuyến đúng (test tầng 1)"}}
  P4["4. Host model và hiệu chỉnh<br/>Host Math/Small/Strong; gán nhãn 300–500 câu, chốt ngưỡng"]
  G4{{"Cổng: đạt chỉ số thành công trên tập test"}}
  P5["5. MF và đánh giá đầy đủ<br/>Thêm MF, so với SW, đổi cặp model qua UI, chạy ngầm so với Strong"]
  P1 --> G1 --> P2 --> G2 --> P3 --> G3 --> P4 --> G4 --> P5
```

*Chỉ giai đoạn 4 mới cần host model.*

Giai đoạn 1–3 chạy trên laptop với dữ liệu công khai, Đo nhanh thử bằng API miễn phí; chỉ giai đoạn 4 mới cần host model, nên lỗi thiết kế lộ ra trước khi tốn công dựng hạ tầng.
