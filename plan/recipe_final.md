# Recipe cuối (khóa) — Khang đã duyệt

Nguồn: `plan/week6.md`, `reports/week6/backbone.md`, `docs/RUN_GUIDE.md`. Khang đã chọn split (mục 1) và duyệt backbone (mục 2).

## 1. Split

- **Bundle của Đạt: 504 NN / 231 PV** (Khang chọn). `week6.md` ghi 505/236 trên `main`, nhưng mọi run tuần 6 chạy trên 504/231. Số trên 505/236 không đưa vào bảng.
- Split theo expression, seed 42, không đổi khi đổi seed train. Internal test đóng cho đến 12 run cuối.

## 2. Backbone (theo `backbone.md`; Khang đã duyệt)

| Task | Backbone | Revision |
|---|---|---|
| NN | `microsoft/deberta-v3-base` | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` |
| PV | `bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` |

- NN: DeBERTa đạt điều kiện đổi (Spearman dương cả 3 seed, CI gộp dương, không output nào RMSE kém đi).
- PV: DeBERTa không đạt CI Spearman, RoBERTa không đạt Spearman dương mọi seed → giữ BERT.
- RoBERTa: bỏ.
- Chọn trên split 504/231.

## 3. Huấn luyện (giữ nguyên mọi thứ ngoài backbone)

- Head, loss, tiền xử lý, `align`, `IRREGULAR`, `overrides`, fallback về expression: không đổi.
- `lr` 2e-5, batch 8 × accumulation 2, tối đa 8 epochs, patience 2, `max_length` 128.
- Chọn checkpoint theo **dev Spearman** (selector S). Không refit trên train+dev.
- Seed 42, 43, 44. Không chọn seed theo điểm test.

## 4. 12 run cuối

NN/PV × B1/B2 × seed 42, 43, 44; NN dùng DeBERTa, PV dùng BERT. Chỉ 12 run này đặt `EVALUATE_LOCAL_TEST=True`. `SMOKE=True` trước mỗi cấu hình mới. B1 DeBERTa NN: smoke seed 42 chạy không lỗi ngày 24/12 trên Kaggle ([report](../reports/week6/Khang.md) mục 6); notebook trong repo chưa chạy lại.

## 5. Đổi recipe

Lỗi buộc phải sửa recipe: dừng, báo cả nhóm, ghi lý do vào file này. Không đổi sau khi đã xem điểm internal test.

## 6. Duyệt

- [x] Khang duyệt (24/12: chỉ cần Khang duyệt; Cương, Đạt, Phát không cần approve).
