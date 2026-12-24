# Tuần 6, Phát: DeBERTa-v3 B2 seed 43/44 (viết hộ bởi Khang)

- **Đã làm:** theo audit của Cương, Dataset v1 đã có DeBERTa-v3 B2 seed 42/43/44 cho NN và PV (tức 4 run seed 43/44: NN43, NN44, PV43, PV44), đều qua kiểm inventory, config, checkpoint và tính lại metric. Chưa có xác nhận từ Phát về việc ai chạy và khi nào.
- **Kaggle:** chưa có link saved version. Chỉ có Dataset v1: [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1), [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1).
- **Số run (T4, phút train; best epoch 1-based):** NN43 10,95 (4), NN44 10,94 (4), PV43 6,34 (5), PV44 4,52 (3).
- **Fallback và truncation:** như BERT và RoBERTa (NN dev 14/504, PV dev 43/231, truncation 0); bảng ở [reports/week6/Khang.md](../../reports/week6/Khang.md) mục 3.
- **Kết luận:** DeBERTa tăng Spearman ở mọi output và seed; NN đạt rule đổi backbone, PV chưa (CI chứa 0). Số từng seed ở [backbone.md](../../reports/week6/backbone.md). Report cá nhân của Phát: chưa có.
- **Còn dở:**
  - 4 smoke B1 (DeBERTa và RoBERTa, NN và PV): chưa thấy bằng chứng. Recipe chỉ cần B1 DeBERTa NN.
  - Gửi results ZIP RoBERTa PV và DeBERTa cho Cương: chưa xác nhận; Cương đã có đủ 18 nguồn qua Dataset.
  - `reports/week6/Phat.md` và link saved version: Phát bổ sung.
