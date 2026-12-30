# 0011. Giữ 5 tier năng lực

- Ngày: 2026-12-30
- Trạng thái: chấp nhận (xem lại khi có Matrix Factorization)

## Bối cảnh

Thiết kế để mở số tier: thử 3, 5, 7, 10 trên val, chọn mức có APGR cao nhất, ngang nhau thì chọn ít mức hơn, loại mức làm Small và
Strong rơi vào cùng tier. Không thể so bằng cặp `tier:K`, vì đổi số tier thì mỗi tier là một nhóm model khác (ADR 0009).

## Quyết định

- Giữ `data.n_tiers: 5`.
- So các số tier trên **cặp model thật cố định**, bằng `sweep` với `configs/experiments/sw_ranking_embedllm_tier_sweep.yaml`.

Lý do (SW, bge-m3, val 3.419 câu; mọi cặp model lệch độ chính xác từ 0,05, cặp cùng tier tính 0,5):

- 3 tier kém 5 tier 0,035 APGR, vì 17,8% cặp rơi vào cùng tier, trong đó có Llama-3 70B / 8B.
- 7 và 10 tier chỉ hơn 5 tier 0,002 và 0,004. Trên 8 cặp cố định, CI của hiệu đều chứa 0. Coi là ngang nhau nên chọn ít mức hơn.

## Phương án đã cân nhắc

- 10 tier: hơn có ý nghĩa thống kê trên toàn bộ cặp nhưng rất nhỏ (+0,0038 [+0,0017, +0,0051]). Có tier chỉ 3–4 model, và người dùng
  khó gán đúng tier cho model mới hơn.
- 7 tier: không có lợi rõ so với 5.
- 3 tier: bị loại theo tiêu chí Small và Strong cùng tier.

## Hệ quả

- Không thí nghiệm hay cấu hình app nào phải chạy lại.
- Mức chênh nào thì coi là "ngang nhau" không được định trước; đây là đánh giá sau khi xem số.
- Nếu cần dùng cặp model rất sát nhau (lệch dưới 0,05) thì xem lại 7 hoặc 10 tier.
