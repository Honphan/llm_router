---
paths:
  - "configs/**"
  - "experiments/**"
  - "docs/experiments/**"
---

# Cấu hình và thí nghiệm

- Một thí nghiệm = một file `configs/experiments/<router>_<dữ liệu>_<biến thể>.yaml`, ghép embedder và
  dữ liệu (`configs/data/embedllm.yaml`: split, tier, cặp đánh giá) bằng `include:`. Biến thể nhỏ thì dùng
  `--set` và ghi lệnh đầy đủ vào nhật ký. Cấu hình vai trò cho `route` ở `configs/serving/`.
- Regex trong YAML viết bằng chuỗi ngoặc đơn (`'\d+'`), không ngoặc kép.
- Giá trị chứa `${...}` trong dạng `{a: b}` một dòng phải nằm trong ngoặc kép.
- Khóa API chỉ xuất hiện dưới dạng `${TEN_BIEN}`, không bao giờ là giá trị thật.
- `experiments/<tên>/` do CLI ghi, không sửa tay; `config.resolved.json` là nguồn sự thật cho cấu hình đã chạy.
- So sánh bằng mốc `random` (và `matrix_factorization` khi có, ADR 0010) trên cùng cặp, cùng bộ test; số bài báo RouteLLM (cặp gpt-4 /
  Mixtral) không còn so trực tiếp được.

## Ghi log (hai tầng, đều trong `docs/experiments/`)

- **Log riêng** `docs/experiments/log/<router>.md` (phần dùng chung: `log/khung.md`): mỗi lần chạy thí
  nghiệm, mỗi biến thể, mỗi thay đổi code hay cấu hình thêm một mục có ngày, mới nhất ở trên, theo khuôn ở
  đầu `log/sw_ranking.md` — mục tiêu / vấn đề cần giải, thay đổi, quy trình chạy (lệnh đầy đủ), sự cố, kết
  quả, nhận xét, hạn chế và việc tiếp theo. Cập nhật luôn bảng "Mục lục" của file đó.
- **Log chung** `docs/experiments/LOG.md`: sau mỗi lần `evaluate` có ý nghĩa thêm một dòng vào "Bảng kết
  quả tổng hợp" (ngày, tên thí nghiệm, router, dữ liệu fit, benchmark, APGR, CPT(50%), CPT(80%), mốc bài báo
  nếu có, một câu nhận xét, liên kết log riêng). Khi kết quả là một mốc của dự án (router mới, nguồn dữ
  liệu mới, biến thể làm đổi kết luận) thêm một mục vào "Dòng thời gian": vấn đề của bước trước → cách giải
  quyết → kết quả → vấn đề còn lại. Cập nhật mục "Vấn đề mở" khi một vấn đề được giải hoặc phát sinh.
- Mọi con số kèm router `random` trên cùng cặp, bộ và seed, chép từ `summary.json`; phần tính ngoài CLI
  phải nói rõ là tính ngoài CLI.
- Lần chạy hỏng cũng ghi (mục "Sự cố"): nguyên nhân và cách sửa là tư liệu cho báo cáo.
- Không tạo file ghi chép ngoài `LOG.md` và `log/`; tài liệu khác chỉ trỏ về đó.
