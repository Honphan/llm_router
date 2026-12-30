# Template báo cáo UET (tiếng Việt)

Dựng trên lớp `uet-awesome-thesis` của Phong Tran (CC BY 4.0):
https://www.overleaf.com/latex/templates/uet-awesome-thesis/qcjbqxmvwrks

Biên dịch (cần TeX Live bản đầy đủ): chạy `latexmk` trong thư mục `report/`, kết quả ở `build/main.pdf`.
Trong VS Code có LaTeX Workshop, mở gốc repo hoặc `report/` đều được, lưu file là tự biên dịch.

| Muốn sửa | Mở file |
| --- | --- |
| Bìa: đề tài, tên, giảng viên, học phần | `thongtin.tex` |
| Bật/tắt trang, thứ tự chương, ẩn hộp gợi ý | `main.tex` |
| Cam đoan, xác nhận, cảm ơn, tóm tắt | `frontmatter/` |
| Từ viết tắt, ký hiệu toán | `frontmatter/kyhieu.tex` |
| Nội dung | `chapters/` |
| Tài liệu tham khảo | `refs.bib` |
| Định dạng riêng cho tiếng Việt | `viethoa.tex` |

`uet-awesome-thesis.cls` giữ nguyên bản gốc; mọi thay đổi nằm trong `viethoa.tex`.
