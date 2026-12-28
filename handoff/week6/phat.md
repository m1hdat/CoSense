# Tuần 6, Phát · B1 smoke và bàn giao B2

- **Đã làm.** Bốn smoke B1 của RoBERTa và DeBERTa-v3 trên NN/PV đều PASS. Các run dùng bundle 505 NN / 236 PV, seed train và seed split 42, mỗi run một epoch trên mẫu tối đa 16 dòng mỗi partition. [Báo cáo tuần 6](../../reports/week6/Phat.md)
- **Kaggle.** Version 1 của [NN RoBERTa](https://www.kaggle.com/code/hnphat/cosense-week-6-nn-roberta-b1-seed-42-smoke/output), [NN DeBERTa-v3](https://www.kaggle.com/code/hnphat/cosense-week-6-nn-debertav3-b1-seed-42-smoke/output), [PV RoBERTa](https://www.kaggle.com/code/hnphat/cosense-week-6-pv-roberta-b1-seed-42-smoke/output) và [PV DeBERTa-v3](https://www.kaggle.com/code/hnphat/cosense-week-6-pv-debertav3-b1-seed-42-smoke/output).
- **Bàn giao B2.** Ngày 24/12, Phát ghi nhận đã tải 9 ZIP lên Drive, ghi link vào sheet nội bộ và xác nhận Cương có quyền xem. Việc tải ZIP của Cương chưa được xác nhận.
- **Kết luận.** Smoke xác nhận pipeline B1 chạy được trên 505/236. Bảng chọn backbone dùng Dataset v1 trên split 504/231. Recipe đã duyệt chọn DeBERTa-v3 cho NN và BERT cho PV. [Bảng backbone](../../reports/week6/backbone.md) · [Recipe](../../plan/recipe_final.md)
- **Còn dở.** Xác nhận việc nhận ZIP nếu cần đối soát bàn giao. So sánh của Cương đã có đủ nguồn Dataset v1.
- **Chạy lại.** Dùng notebook tương ứng trong scripts/week6/phat, gắn dataset hnphat/cosense-semeval-2027-data và dùng GPU. [Notebook và saved versions](../../reports/week6/Phat.md)
