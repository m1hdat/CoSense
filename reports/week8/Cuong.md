# Tuần 8 — Cương: final runs và bảng test

**Kết luận:** đã nhận và kiểm **2/4 run của Cương**: PV B2 BERT seed42/43, đủ dev/test; bảng test tạm đã có. Nhóm hiện có **2/12 cặp artifacts được kiểm tại đây**, tuần 8 chưa hoàn thành.

| Run | GPU / phút train | Saved version | Trạng thái |
|---|---|---|---|
| NN B1 DeBERTa-v3 seed42 | Chưa chạy | Chưa có | Chờ Khang smoke bản repo PASS |
| NN B1 DeBERTa-v3 seed43 | Chưa chạy | Chưa có | Chờ cùng smoke trên |
| PV B2 BERT seed42 | Tesla T4 / 2,56 | [388007743](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388007743) | Dev/test artifacts PASS |
| PV B2 BERT seed43 | Tesla T4 / 1,91 | [388013354](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388013354) | Dev/test artifacts PASS |

- **Đã làm:** bốn notebook riêng, guard recipe/split/seed, ZIP test nhỏ và report có thể tạo lại; giữ nguyên code train/model/metric. [Cách chạy](../../scripts/week8/cuong/README.md).
- **Kết quả test tạm:** PV 236 dòng/24 expressions, B2 mean ± sample SD qua **hai seed 42/43**: Spearman **0,588175 ± 0,024163**, RMSE **0,941062 ± 0,043643**. B0 fit chỉ 1.100 train IDs; RMSE test 1,110702, Spearman NA. [Bảng đầy đủ](results.md); [dev final-runs](../../scripts/week8/cuong/dev_summary_metrics.csv) và [dev tuần 7](../week7/results.md) để riêng. Chưa có B1 test nên chưa tính CI B2 − B1; không chọn seed/recipe từ test.
- **Kiểm chứng trước commit:** **190 passed/4 skipped**, 29 cases tuần8 đạt. Tạo lại audit, tự kiểm hai FINAL_RUN markers; ba CSV số liệu giữ nguyên byte. [Nguồn nhận](../../scripts/week8/cuong/received_pv_sources.json), [audit hiện tại](../../scripts/week8/cuong/audit.json), [review](Cuong_review.md).
- **Giới hạn:** phút là training invocation, chưa có tổng thời gian notebook. Links do người dùng cung cấp; web tool chưa mở được. Exporter báo có best.pt nhưng chưa nhận/strict-load model. Drive/Sheet chưa xác minh. 22 ZIP dev cũ vẫn giữ riêng trong [inventory](../../scripts/week8/cuong/existing_artifacts.json).
- **Còn dở:** hai NN B1 của Cương sau Khang smoke PASS; nhận8 run của nhóm để đủ ba seed và B1 cho CI; hoàn thiện checkpoint/Sheet/Drive/runtime. NN dùng chung còn guard chặn final/seed khác42, cần Khang/Đạt sửa bản riêng theo [review](Cuong_review.md). Hạn run15:00, report/PR20:00 ngày26/12; Khang merge. Bàn giao tiến độ trên nhánh `cuong/week8`; Khang review/merge PR.
