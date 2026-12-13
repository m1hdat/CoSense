# Tuần 6, Đạt: smoke đã kiểm, còn full RoBERTa

- **Đã làm:** kiểm sáu ZIP smoke, tính lại metrics và đối chiếu source/manifest; xác minh bốn full BERT B2 NN/PV seed43/44 cũ để tái sử dụng trên bundle 504/231. Chuẩn bị lại ba notebook, mặc định full sau smoke đã đạt.
- **Kaggle:** chưa có link saved version do người dùng cung cấp; ZIP xác nhận Tesla T4. Không suy đoán URL.
- **Kết luận:** phần smoke và baseline reuse đã xong; Week 6 chưa xong. [Report](../../reports/week6/Dat.md).
- **Còn dở:** full RoBERTa NN seeds42/43/44, links, thống nhất split với nhóm và PR/review PREDICT tuần 5. Không gộp split 504/231 và 505/236.

## Chạy lại

Xem [hướng dẫn và lệnh audit](../../scripts/week6/dat/README.md). Chạy full RoBERTa một seed mỗi saved version; tải model/results/ARTIFACTS, giữ test đóng. Phần tuần 7 mới là preparation, xem [handoff](../week7/dat.md).
