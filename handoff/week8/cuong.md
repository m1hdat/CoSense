# Tuần 8, Cương: bốn final runs và bảng internal test

- **Đã làm:** trên nhánh `cuong/week8`, kiểm6 file PV B2 seed42/43 và bảng test tạm với train-only B0. Rà soát trước commit: sửa nhãn source-only trong delivery, URL Kaggle có/không www, kiểm marker tùy chọn và tự sinh bảng từng seed/nguồn run; tách chứng nhận results khỏi bàn giao model. [Review](../../reports/week8/Cuong_review.md), [scripts](../../scripts/week8/cuong/README.md). Agent không train GPU mới.
- **Kaggle:** người dùng cung cấp [PV B2 seed42, version388007743](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388007743) và [seed43, version388013354](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388013354). Web tool chưa mở được hai trang; mapping version theo người dùng, artifacts đã kiểm độc lập.
- **Kết luận:** PV B2 hai seed đã kiểm, 2/4 run Cương và2/12 group slots có artifacts tại đây; tuần8 còn dở ([report](../../reports/week8/Cuong.md)).
- **Kiểm chứng:**190 passed/4 skipped,29 cases tuần8 đạt. Audit thật và markers PASS; ba CSV số liệu nguyên byte, chưa bootstrap vì thiếu B1 test. Không đổi model/training/metric formula hoặc notebook dùng chung. PDF triển khai v0.16.8 build PASS; chi tiết ở [validation JSON](../../scripts/week8/cuong/validation.json).
- **Còn dở:** NN B1 Cương sau Khang repo smoke PASS, rồi nhận8 run của nhóm để tính CI. Khang/Đạt cần bản NN B2 final: gỡ guard chọn recipe và nối evaluate_test đúng flag; source NN B1 còn khóa seed44 của Đạt. Các file đó được giữ nguyên, xem review. Model/runtime/Drive/Sheet/peer web check chưa xác minh. Bàn giao tiến độ trên nhánh `cuong/week8` theo yêu cầu commit/push ngày25/12; Khang review/merge PR.

## Chạy lại

Theo [README](../../scripts/week8/cuong/README.md): tiếp tục hai notebook NN sau Khang smoke PASS; Dataset `minhdat27/cosense-data`, GPU + Internet, giữ full settings và split. PV B2 seeds42/43 đã được nhận/kiểm, không là nguồn dev cũ trong inventory22 ZIP.

Lượt hiện tại dùng `results/week8_pv_received_20261225/runs.json` (đã khai báo hai final_run_marker), raw bundle `results/week5_cuong_received/cosense-data.zip`, output `results/week8_cuong_precommit_20261225/`. Chạy lại tool với output directory mới; bổ sung slots khi nhận thêm. Lệnh kiểm cả repo và tuần8 ở review/README. Chỉ đưa source và aggregate vào Git; ZIP/model/predictions/notebook có output để ngoài Git. Overleaf/tổng duyệt thuộc tuần9.
