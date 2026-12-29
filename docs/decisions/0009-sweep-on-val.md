# 0009. Lệnh `sweep`: chọn siêu tham số trên val

- Ngày: 2026-12-29
- Trạng thái: chấp nhận

## Bối cảnh

Bất biến 6 yêu cầu siêu tham số chọn trên val, nhưng `evaluate` chỉ chấm trên test. Muốn quét `gamma` và
`top_k` của SW Ranking thì hoặc phải nhìn test, hoặc phải viết script ngoài CLI mà kết quả không nằm trong
`experiments/`. Router sau (Matrix Factorization) và embedder bge-m3 cũng sẽ cần đúng bước này.

## Quyết định

- Thêm `python -m llmrouter sweep --config <x>.yaml` (`pipeline.sweep`), dùng chung cho mọi router. Lưới khai
  báo ở `sweep.grid` trong config: tên tham số của `router.params` → danh sách giá trị; quét tích Descartes.
- Mỗi điểm lưới: tạo router từ `router.params` + điểm đó, `fit` trên train, chấm trên **val** đã lọc nhiễm chéo
  với cùng `eval.pairs`, cùng metric (APGR, CPT) như `evaluate`. Không chấm câu test.
- **Tiêu chí chọn cố định trong code** (`evaluation/sweep.select_best`): APGR trung bình các cặp cao nhất trên
  toàn bộ câu val; hoà thì lấy điểm đứng trước trong lưới (nên đặt giá trị mặc định lên đầu).
- Ghi `experiments/<tên>/sweep.json` với mọi điểm lưới, kể cả điểm thua. Lệnh không tự áp dụng tham số thắng:
  người dùng ghi vào một config riêng rồi `fit` → `calibrate` → `evaluate` một lần trên test.

## Phương án đã cân nhắc

- Thêm cờ `--split val` cho `evaluate`: phải `fit` và lưu một thư mục cho mỗi điểm lưới (49 lần đọc bảng 4 triệu
  dòng), và dễ chạy nhầm trên test.
- Script ngoài CLI: nhanh hơn nhưng không tái hiện được từ config, trái tinh thần bất biến 5.
- Kiểm định chéo K-fold trên train (`docs/huong-dan-toi-uu-router.md`, mục 6): ít nhiễu hơn, nhưng thêm phức tạp;
  val có khoảng 3.200 câu, chấp nhận được. Có thể thêm sau nếu các điểm lưới quá sát nhau.

## Hệ quả

- Số liệu cũ không đổi: `fit`, `calibrate`, `evaluate` giữ nguyên.
- Val giờ vừa để chọn siêu tham số vừa là tập tham chiếu cho α, nên APGR trên val của cấu hình thắng là lạc quan;
  số báo cáo vẫn chỉ lấy từ test.
- Quét `data.*` (số tier, `tie_policy`) chưa hỗ trợ: các tham số đó đổi cả benchmark `tier:K`, nên APGR giữa các
  điểm không so trực tiếp được.
