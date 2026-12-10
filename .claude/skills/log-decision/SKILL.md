---
name: log-decision
description: Ghi một quyết định kỹ thuật thành ADR trong docs/decisions/ (vì sao chọn cách này, phương án bị loại, hệ quả). Dùng khi sửa phần dùng chung, chọn khác bài báo, hoặc người dùng muốn ghi lại quyết định.
argument-hint: <tiêu đề quyết định>
---

# Ghi quyết định: $ARGUMENTS

1. Tìm số thứ tự kế tiếp trong `docs/decisions/` (dạng `NNNN-slug.md`).
2. Tạo file theo [template.md](template.md), viết tiếng Việt, ngắn: mỗi mục 1–4 câu.
3. Nếu quyết định làm số liệu cũ không còn so sánh được, liệt kê thí nghiệm cần chạy lại.
4. Thêm dòng liên kết vào bảng trong `docs/decisions/README.md`.
