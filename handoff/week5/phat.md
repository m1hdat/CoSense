# Tuần 5, Phát: DeBERTa-v3 B2

- **Đã làm:** Khóa pilot NN/PV B2 seed 42; tạo hai notebook standalone và gate train/dev. Audit hai vòng Kaggle failure, thêm dtype guard, FP32 encoder master weights và finite-prediction check. Full test suite ngày 11/12: 37 passed.
- **Thiết kế:** Chỉ đổi BERT → `microsoft/deberta-v3-base` cùng tokenizer; giữ split/head/loss/optimizer/budget. Internal test tắt. Không gộp split 505/236 với handoff cũ 504/231.
- **Kaggle:** [NN Version #10](https://www.kaggle.com/code/hnphat/nn-debertav3-b2-seed42-kaggle?scriptVersionId=378751395) và [PV Version #5](https://www.kaggle.com/code/hnphat/pv-debertav3-b2-seed42-kaggle/output) đều hoàn tất full run trên GPU T4 x2.
- **Kết quả:** NN: 11m43s, training 558.39s, best epoch 3; epoch cuối 5 đạt mean Spearman 0.601915/RMSE 0.747814 trên 505 rows. PV: 5m17s, training 199.11s, best epoch 2; epoch cuối 4 đạt Spearman 0.714693/RMSE 0.835620 trên 236 rows. Mỗi complete ZIP khoảng 2.94 GB; NN/PV results ZIP khoảng 156.48 KB/61.9 KB.
- **Hậu kiểm:** Hai results ZIP qua CRC/member layout; manifest byte-identical với BERT B2, cùng 505/236 dev IDs/order, không duplicate, không internal test, non-backbone config giống nhau. Tái tính Spearman/RMSE/MAE từ predictions khớp metrics JSON.
- **Checkpoint:** Hai complete ZIP có đúng 23 members, full CRC PASS và embedded results bundle khớp bản tải riêng. NN/PV best checkpoint strict-load bằng PyTorch CPU, epoch 3/2 khớp metadata và forward pass hữu hạn. `resume.pt` qua CRC nhưng chưa thử resume training.
- **Decision:** ModAvg `better` (+0.059736 Spearman, RMSE giảm 0.112481); HeadAvg `better` (+0.135601, giảm 0.059956); PV `better` (+0.196456, giảm 0.144561). Delta MAE ModAvg xấu hơn 0.010320; kết luận chỉ tạm thời cho seed 42.
- **Chạy tiếp:** Review ngân sách trước khi mở seeds 43/44; giữ internal test đóng. Official-test inference và resume rehearsal chưa thực hiện; full suite hiện PASS trên Windows UTF-8.
- **Report:** [reports/week5/Phat.md](../../reports/week5/Phat.md)
