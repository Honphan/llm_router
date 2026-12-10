---
name: run-experiment
description: Chạy trọn vòng fit → calibrate → evaluate (hoặc gate-fit → gate-evaluate) cho một cấu hình thí nghiệm, ghi kết quả vào nhật ký. Chỉ chạy khi người dùng gọi /run-experiment, vì có thể tốn thời gian CPU/GPU hoặc tiền API.
argument-hint: <configs/experiments/x.yaml> [--set k=v ...]
disable-model-invocation: true
allowed-tools: Bash(python -m llmrouter *) Bash(make smoke) Bash(make test)
---

# Chạy thí nghiệm: $ARGUMENTS

1. Đọc file cấu hình (và các file `include:`). Xác định: router hoặc cổng, embedder, số tier, mẫu câu
   (`data.sample_questions`), cặp đánh giá (`eval.pairs`).
2. **Kiểm tra chi phí trước.** Embedder gọi API trả phí: ước lượng số câu × token trung bình × giá, báo con
   số và chờ đồng ý. Embedder local trên toàn bộ ~36k câu (bge-m3 trên CPU có thể hàng giờ) và
   `prepare-data` lần đầu (~3,3 GB): hỏi trước. Embedding đã có trong cache thì bỏ qua.
3. Chạy `python -m llmrouter info --config <file>` và kiểm tra số câu theo split, model theo tier, số trận
   theo cặp tier, model bị loại.
4. Router: `fit`, rồi `calibrate`, rồi `evaluate`. Cổng toán: `gate-fit`, rồi `gate-evaluate`.
5. Đọc `experiments/<tên>/eval/<cặp>/<bộ>/summary.json` (cổng: `eval/gate/summary.json`). Không sửa file
   nào trong `experiments/`.
6. Ghi log theo `.claude/rules/configs-experiments.md`:
   - thêm một mục có ngày vào `docs/experiments/log/<router>.md` (cổng: `log/math_gate.md`) theo khuôn ở
     đầu `log/sw_ranking.md` (mục tiêu, thay đổi, lệnh đã chạy kể cả `--set`, sự cố, kết quả kèm random và
     logreg, nhận xét, hạn chế); lần chạy hỏng cũng ghi;
   - thêm một dòng vào "Bảng kết quả tổng hợp" của `docs/experiments/LOG.md`;
   - nếu kết quả làm đổi kết luận so với bước trước, thêm một mục vào "Dòng thời gian" của `LOG.md`.
7. Báo lại ngắn gọn: cặp, bộ, APGR, CPT(50%), CPT(80%), so với random và logreg; một câu nhận định.
