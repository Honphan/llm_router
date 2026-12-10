# 0007. Giao thức đánh giá trên EmbedLLM: chia theo nhóm câu, giấu bộ, giấu model

- Ngày: 2026-12-10
- Trạng thái: chấp nhận

## Bối cảnh

Chỉ có EmbedLLM để train và benchmark. Xem dữ liệu thật (`question_order.csv` và phần đầu `train.csv`)
cho thấy ba vấn đề:

1. Một câu GPQA xuất hiện dưới khoảng 12 biến thể (n-shot, zero-shot, CoT, generative; diamond ⊂ main ⊂
   extended; thứ tự đáp án bị xáo): 4.720 prompt chỉ là 546 câu gốc. Chia theo văn bản sẽ để cùng một câu
   nằm cả ở train lẫn test.
2. Phần test ngẫu nhiên cùng phân phối với train (cùng 10 bộ), nên số liệu lạc quan và không cho biết
   router có tổng quát sang loại câu mới không.
3. Lời hứa chính của thiết kế ("đổi model không cần train lại") chưa được kiểm: mọi model trong cặp đánh
   giá đều đã góp vào tier và trận lúc fit.

## Quyết định

- **Chia theo nhóm câu** (`data.split_group_patterns`): khoá nhóm là prompt sau khi bỏ các regex này
  (mặc định phần `Choices:` trở đi), gộp khoảng trắng, không phân biệt hoa thường. Cả nhóm vào một phần.
- **Giấu bộ** (`data.holdout_groups`, overlay `configs/data/embedllm_lobo.yaml`, `make lobo`): mọi câu của
  các nhóm `eval.benchmark_groups` này (và mọi câu cùng khoá nhóm) vào test; train/val gồm các bộ còn lại.
- **Giấu model** (`data.holdout_models`, overlay `configs/data/embedllm_lomo.yaml`): các model này không
  góp vào tier và trận; mỗi model được gán tier có độ chính xác trung bình trên **val** gần nhất
  (`tiers.assign_by_accuracy`), như "Đo nhanh" một model mới. Chúng dùng được trong `eval.pairs` theo tên
  nhưng không nằm trong trung bình `tier:K` (`pair_benchmark(..., model_tiers=...)`).
- Cặp đánh giá có hai bên cùng tier (chỉ dữ liệu mới biết, nhất là với model bị giấu) được bỏ qua và ghi vào
  `skipped_pairs`, không làm dừng `calibrate` / `evaluate`. Tên model hay tier sai vẫn báo lỗi.

Số báo cáo chính vẫn là test ngẫu nhiên theo nhóm câu; giấu bộ và giấu model là hai kiểm tra phụ.

## Phương án đã cân nhắc

- Chỉ dựa vào lọc nhiễm chéo cosine ≥ 0,95: biến thể GPQA khác thứ tự đáp án vẫn có thể dưới ngưỡng, và lọc
  chỉ áp lúc đánh giá, không ngăn câu đó vào train cùng lúc với val.
- Gán tier cho model bị giấu theo độ chính xác trên train: dùng chính các câu router đã fit, không giống
  tình huống thật (model mới chỉ đo trên một tập nhỏ riêng).
- Benchmark ngoài (LLMRouterBench, tập tự gán nhãn): vẫn cần, nhưng tốn công/tiền hơn; để sau.

## Hệ quả

- Đổi cách chia làm đổi tier và mọi số liệu; chưa có số liệu khung mới nên không phải chạy lại gì.
- Giấu bộ lớn (MMLU ≈ 1/3 câu) làm train nhỏ đi đáng kể: so số giấu bộ với test ngẫu nhiên phải nêu rõ cỡ train.
- Model bị giấu có tier gán từ val, nên val vừa là tập tham chiếu α vừa là tập "đo nhanh"; không dùng test.
