# 0008. Router API (FastAPI + SQLite) và giao diện Streamlit, bản tối thiểu

- Ngày: 2026-12-13
- Trạng thái: chấp nhận

## Bối cảnh

Thiết kế (`docs/thiet-ke-3-vai-tro.md`, mục "API và lưu trữ", "Giao diện người dùng") cần một ứng dụng để
chọn model cho từng vai trò, chat và đo chi phí; `api/`, `store/`, `library/`, `ui/` mới là stub. ROADMAP yêu
cầu giai đoạn 1 qua cổng trước (hiện SW ≈ logreg), nhưng người dùng chọn làm song song (2026-12-13): lõi định
tuyến không đổi, nên app dùng được với bất kỳ thí nghiệm nào đã `fit` + `calibrate` và `gate-fit`.

## Quyết định

- **UI chỉ gọi qua API** (`ui/client.py`), đúng kiến trúc thiết kế; API nạp router và cổng toán một lần bằng
  `pipeline.build_role_router`, mỗi câu hỏi đi qua `RoleRouter.decide` sẵn có. Cấu hình vai trò đọc từ SQLite
  ở mỗi request: đổi model hay thanh trượt có hiệu lực ngay, α vẫn chỉ từ `reference_scores.npz`.
- **Gọi model bằng httpx** (`llm/client.py`), `POST {base_url}/chat/completions`, retry 429/5xx với backoff
  mũ; không cần SDK `openai`. Dự phòng: Math/Strong lỗi → Small, Small lỗi → Strong, ghi `fallback_from`.
- **API key mã hoá Fernet trong SQLite** (`store/crypto.py`), khoá Fernet lấy từ biến môi trường có tên ở
  `secrets.env_var`. Đây là ngoại lệ có chủ ý so với `.claude/rules/llm-and-embeddings.md` ("khoá đọc từ env
  lúc gọi"), vì thiết kế cho người dùng nhập key trên UI. Key không trả về qua API, không log, không ghi vào
  bảng `requests`; thân lỗi của endpoint được lọc key trước khi vào thông báo lỗi; đổi base URL mà không
  nhập key mới thì key bị xoá; base URL chỉ nhận http(s) có host. Thiếu biến môi trường thì chỉ lưu được
  model không cần key.
- **Chưa có xác thực**: API chỉ nghe `127.0.0.1` và chỉ nhận header Host trong `api.allowed_hosts` (chặn
  DNS rebinding); lỗi 422 không lặp lại body. Muốn mở ra ngoài phải đặt reverse proxy có xác thực.
- **Entrypoint riêng** `python -m llmrouter.api` (và `make api`, `make ui`), không thêm lệnh vào `cli.py`.
- **Tier** tra trong `tiers.json` của thí nghiệm router: khớp đúng tên chuẩn hoá thì điền luôn; khớp gần đúng
  (cùng cỡ tham số, phạt khi khác phiên bản chính) thì người dùng xác nhận; không thì tự chọn tier.
- Chi phí "nếu gửi hết Strong" tính với **cùng số token** theo giá Strong: là ước tính thấp, ghi rõ trên UI.

## Phương án đã cân nhắc

- UI Streamlit gọi thẳng `RoleRouter`: nhanh hơn nhưng giai đoạn 2 phải viết lại UI, và không dùng được với
  client OpenAI khác (Open WebUI).
- Khoá API chỉ trong `.env`, mỗi model một biến: an toàn hơn nhưng không thêm model qua UI được.
- Thêm lệnh `serve` vào `cli.py`: phải sửa phần dùng chung chỉ để phục vụ app; entrypoint riêng đủ dùng.

## Hệ quả

- Mặc định dùng `experiments/sw_ranking_full_small` + `gate_full_small` (toàn bộ EmbedLLM, bge-small); đổi
  router (ví dụ `logreg_full_small`) hay embedder chỉ cần sửa `serving.*_experiment` trong
  `configs/serving/app.yaml`. Router và cổng toán nên dùng cùng
  embedder, nếu không mỗi câu bị embed hai lần.
- Chưa có: Đo nhanh (`jobs`), điểm toán, công tắc "So sánh với Strong", giá máy/giờ, streaming
  (`stream=true` bị từ chối rõ ràng), xác thực người dùng.
- SQLite lưu nguyên văn câu hỏi của người dùng (bảng `requests`, trả lại qua `/api/stats`): file
  `data/app/llmrouter.sqlite` là dữ liệu nhạy cảm, không chia sẻ hay commit.
- Không số liệu thí nghiệm nào phải chạy lại.
