# Tuần 6, Đạt: đủ 7/7 full run trên bundle đã chọn

- **Đã làm:** đủ BERT B2 NN/PV seed43/44 và RoBERTa B2 NN seed42/43/44, audit results/model archives và tính lại metrics. Baseline seed44 được reuse và kiểm lại; seed43 rerun không tính thêm seed. Tổng hợp NN qua ba seed với baseline seed42 envmatch.
- **Bằng chứng:** người dùng xác nhận đã upload Drive và không cần bổ sung Kaggle URLs; agent không xác minh Drive hoặc suy đoán link. Metadata xác nhận Tesla T4.
- **Kết luận:** phần chạy/audit/report tuần 6 trên bundle504/231 hoàn thành; RoBERTa không đạt điều kiện thay BERT NN theo rule per-seed. [Report](../../reports/week6/Dat.md).
- **Giới hạn:** plan nhóm ghi505/236, khác lựa chọn người dùng; không gộp hai split. Không tự xác nhận PR tuần5, khóa recipe hoặc final runs tuần7. Checkpoint mới được kiểm archive, chưa replay inference trong task này.

## Chạy lại

Không cần train thêm cho bảy cấu hình đã chọn. Lệnh audit và tổng hợp ở [README](../../scripts/week6/dat/README.md); kết quả từng seed và mean ± SD ở report. [Week7 preparation](../week7/dat.md) vẫn phải theo recipe cuối đã được nhóm duyệt trước khi mở test.
