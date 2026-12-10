---
name: compare-experiments
description: So sánh kết quả các thí nghiệm đã chạy với nhau và với các mốc random, logreg (APGR, CPT theo cặp tier/model và theo bộ benchmark), và cổng toán với mốc keyword. Dùng khi người dùng hỏi router nào tốt hơn hay muốn bảng tổng hợp.
argument-hint: "[tên thí nghiệm ...]"
allowed-tools: Bash(python -m llmrouter report *)
---

# So sánh thí nghiệm

1. Chạy `python -m llmrouter report --markdown` để lấy bảng tổng hợp; nếu người dùng nêu tên
   ($ARGUMENTS), chỉ giữ các thí nghiệm đó.
2. Với mỗi thí nghiệm, đối chiếu `config.resolved.json` để biết embedder, số tier, mẫu câu
   (`data.sample_questions`), seed chia dữ liệu. Chỉ so những thí nghiệm cùng cặp (`eval/<cặp>/`), cùng
   bộ (`<bộ>/`), cùng seed chia; nêu rõ khi buộc phải so khác điều kiện (vd số tier khác → tier của
   cặp model đổi).
3. Đặt cạnh mốc `random` (trong `summary.json`) và thí nghiệm `logreg` cùng điều kiện. Router chưa thắng
   `logreg` trên val thì chưa qua cổng giai đoạn 1.
4. Cổng toán: so precision, recall, tỉ lệ gửi Math của gate với mốc keyword trong `eval/gate/summary.json`.
5. Kết luận bằng một bảng (thí nghiệm × cặp × bộ: APGR, CPT(50%), CPT(80%), Δ so với random, Δ so với
   logreg) và tối đa ba câu nhận định. Không sửa file trong `experiments/`.
