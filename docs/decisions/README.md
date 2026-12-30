# Nhật ký quyết định (ADR)

Một file một quyết định, đánh số tăng dần. Tạo bằng `/log-decision <tiêu đề>`.

| Số | Quyết định | Trạng thái |
| --- | --- | --- |
| [0001](0001-sw-ranking-first.md) | Làm SW Ranking trước các router có tham số | thay thế bởi 0006 |
| [0002](0002-claude-code-setup.md) | Cấu trúc Claude Code: CLAUDE.md ngắn, rules theo đường dẫn, skills, hooks | chấp nhận |
| [0003](0003-routellm-as-baseline.md) | RouteLLM là nền tham chiếu; thuật toán riêng phát triển trên khung tự viết | thay thế bởi 0006 |
| [0004](0004-apgr-trapezoid.md) | APGR tính bằng tích phân hình thang trên 0%–100%, khớp repo gốc | chấp nhận |
| [0005](0005-tier-order-with-judge-data.md) | Cho phép tier model yếu xếp trên model mạnh khi gộp dữ liệu judge; chỉ cấm cùng tier | thay thế bởi 0006 |
| [0006](0006-three-roles-tier-router.md) | Router 3 vai trò theo tier (cặp tier lúc chạy), dữ liệu EmbedLLM, cổng toán | chấp nhận |
| [0007](0007-embedllm-eval-protocols.md) | Đánh giá trên EmbedLLM: chia theo nhóm câu, giấu bộ (LOBO), giấu model (LOMO) | chấp nhận |
| [0008](0008-router-api-and-ui.md) | Router API FastAPI + SQLite và UI Streamlit (bản tối thiểu), key mã hoá Fernet | chấp nhận |
| [0009](0009-sweep-on-val.md) | Lệnh `sweep`: chọn siêu tham số của router trên val | chấp nhận |
| [0010](0010-drop-logreg-baseline.md) | Mốc bắt buộc của router chỉ còn `random`; so tiếp với Matrix Factorization | chấp nhận |
| [0011](0011-keep-five-tiers.md) | Giữ 5 tier: 3 tier gộp mất nhiều cặp model, 7 và 10 tier gần như không hơn | chấp nhận |
