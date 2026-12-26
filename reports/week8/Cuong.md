# Tuần 8 — Cương: final runs và bảng test

**Kết luận:** đã nhận và kiểm **2/4 run của Cương**: PV B2 BERT seed42/43, đủ dev/test; bảng test tạm đã có. Nhóm hiện có **2/12 cặp artifacts được kiểm tại đây**, tuần 8 chưa hoàn thành.

| Run | GPU / phút train | Saved version | Trạng thái |
|---|---|---|---|
| NN B1 DeBERTa-v3 seed42 | Chưa vào train | [388314365](https://www.kaggle.com/code/azoncx/nn-b2/log?scriptVersionId=388314365) | Fail cell cấu hình, guard đã sửa local |
| NN B1 DeBERTa-v3 seed43 | Chưa nhận output | Chưa có | Bản bỏ guard smoke sẵn sàng |
| PV B2 BERT seed42 | Tesla T4 / 2,56 | [388007743](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388007743) | Dev/test artifacts PASS |
| PV B2 BERT seed43 | Tesla T4 / 1,91 | [388013354](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388013354) | Dev/test artifacts PASS |

- **Đã làm:** bốn notebook riêng, guard recipe/split/seed, ZIP test nhỏ và report có thể tạo lại; giữ nguyên code train/model/metric. [Cách chạy](../../scripts/week8/cuong/README.md).
- **Kết quả test tạm:** PV 236 dòng/24 expressions, B2 mean ± sample SD qua **hai seed 42/43**: Spearman **0,588175 ± 0,024163**, RMSE **0,941062 ± 0,043643**. B0 fit chỉ 1.100 train IDs; RMSE test 1,110702, Spearman NA. [Bảng đầy đủ](results.md); [dev final-runs](../../scripts/week8/cuong/dev_summary_metrics.csv) và [dev tuần 7](../week7/results.md) để riêng. Chưa có B1 test nên chưa tính CI B2 − B1; không chọn seed/recipe từ test.
- **Kiểm chứng26/12:** **195 passed/4 skipped**; bỏ URL smoke vẫn giữ guard seed/split/recipe. Core NN giữ nguyên và trùng full seed44 của Đạt; PV source/ba CSV số liệu nguyên byte. [Nguồn nhận](../../scripts/week8/cuong/received_pv_sources.json), [audit hiện tại](../../scripts/week8/cuong/audit.json), [review25/12](Cuong_review.md).
- **Giới hạn:** phút là training invocation, chưa có tổng thời gian notebook. Links do người dùng cung cấp; web tool chưa mở được. Exporter báo có best.pt nhưng chưa nhận/strict-load model. Drive/Sheet chưa xác minh. 22 ZIP dev cũ vẫn giữ riêng trong [inventory](../../scripts/week8/cuong/existing_artifacts.json).
- **Sửa lỗi26/12:** source của run388314365 xác nhận NN B1 seed42 dừng ở guard URL smoke, chưa train. Hai notebook mới bỏ guard này, giữ recipe và ba cell core. Dùng [full seed44 cùng core đã audit của Đạt](../../scripts/week8/cuong/nn_b1_validation.json) làm validation thay smoke riêng; không xác nhận Khang đã có repo smoke hoặc nhóm đã đổi plan3.1. [Failure metadata](../../scripts/week8/cuong/failure_388314365.json).
- **Còn dở:** Cương sẽ nhờ thành viên khác chạy source NN đã sửa42/43; chưa có tên/người chạy hoặc outputs mới. Hướng dẫn bàn giao ở [README mục7](../../scripts/week8/cuong/README.md). Tiếp nhận artifacts nhóm và hoàn thiện CI/checkpoint/Sheet/Drive/runtime. Source bàn giao trên `cuong/week8` theo yêu cầu commit/push26/12; tuần8 chưa hoàn thành.
