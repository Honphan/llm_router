# 0010. Mốc bắt buộc của router chỉ còn `random`; so tiếp với Matrix Factorization

- Ngày: 2026-12-29
- Trạng thái: chấp nhận (sửa mốc so sánh của 0006)

## Bối cảnh

Từ ADR 0006, mọi số của router phải kèm `random` và `logreg`, và cổng giai đoạn 1 (G1) đòi SW Ranking thắng cả
hai. Người dùng quyết định (2026-12-29) chỉ so SW Ranking với `random`, sau đó với Matrix Factorization: hai
router chính của khóa luận đều lấy từ bài báo RouteLLM.

## Quyết định

- Mốc bắt buộc của router: `random` (cùng test, cùng seed). Khi có `matrix_factorization` thì so SW và MF với nhau.
- Cổng G1: SW Ranking thắng `random` trên val; cổng toán thắng mốc `keyword`.
- Giữ code router `logreg`, test, config và mọi số liệu cũ. `logreg` thành router tuỳ chọn, không phải chạy kèm.
- Cổng toán `gate/logreg.py` không liên quan tới quyết định này và giữ nguyên.

## Phương án đã cân nhắc

- Giữ `logreg` làm mốc và tinh chỉnh cả hai trên val: so sánh chặt hơn, nhưng người dùng không chọn.
- Xoá hẳn router `logreg`: gọn hơn, nhưng mất khả năng kiểm lại số cũ.

## Hệ quả

- **Điều đã biết không biến mất**: ngày 2026-12-13, với tham số mặc định, `logreg` hơn SW 0,011–0,013 APGR ở cả 4 cặp
  (CI 95% không chứa 0). Số này nằm trong `LOG.md`; báo cáo nên nêu, vì "thắng random" là mốc yếu.
- Cổng G1 dễ qua hơn trước. Khi báo G1 đã qua phải ghi rõ là theo mốc của ADR này.
