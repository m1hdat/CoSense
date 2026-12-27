# Tuần 8 — Cương: final runs và bảng test

**Kết luận26/12:** đã nhận và kiểm **4/4 run của Cương**, đủ dev/test. Bạn tự chạy trên `azoncx`, **không cần nhờ thành viên khác**. Audit local có4/12 group pairs; bảng đầy đủ và CI của nhóm còn dở.

| Run | GPU / phút train | Saved version | Trạng thái |
|---|---|---|---|
| NN B1 DeBERTa-v3 seed42 | Tesla T4 / 15,15 | [388449663](https://www.kaggle.com/code/azoncx/nn-b1/notebook?scriptVersionId=388449663) | Dev/test artifacts PASS |
| NN B1 DeBERTa-v3 seed43 | Tesla T4 / 14,42 | [388449836](https://www.kaggle.com/code/azoncx/nn-b1/notebook?scriptVersionId=388449836) | Dev/test artifacts PASS |
| PV B2 BERT seed42 | Tesla T4 / 2,56 | [388007743](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388007743) | Dev/test artifacts PASS |
| PV B2 BERT seed43 | Tesla T4 / 1,91 | [388013354](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388013354) | Dev/test artifacts PASS |

- **Test mean ± sample SD, hai seed42/43:** NN B1 ModAvg Spearman **0,601325 ± 0,038738**, RMSE **0,926919 ± 0,020562**; HeadAvg Spearman **0,497952 ± 0,006633**, RMSE **0,742302 ± 0,015379**. PV B2 Spearman **0,588175 ± 0,024163**, RMSE **0,941062 ± 0,043643**. NN test507/67 expressions, PV236/24; B0 fit chỉ train2479 NN/1100 PV. [Bảng chi tiết](results.md), [dev riêng](../../scripts/week8/cuong/dev_summary_metrics.csv); giữ [dev tuần7](../week7/results.md) riêng. Chưa có NN B2/PV B1 final tại đây nên chưa CI B2−B1, không chọn seed từ test.
- **Kiểm chứng:** sau gộp metadata:46/46 tests tuần8 đạt; full suite trước đó211 passed/2 failed, cả2 lỗi grid tuần7 tái hiện trên main sạch. Không sửa pipeline peer. Bốn pairs/markers, recipe/manifest/IDs, selected dev checkpoint, metric/raw gold/text, train-only B0 và mean/sample SD đều PASS. NN B1 dự đoán cố định trong mỗi expression; Delta MAE bằng B0 và giống qua seed là đúng thiết kế. [Nguồn NN/PV và audit](../../scripts/week8/cuong/artifacts.json).
- **Giới hạn:** phút là training invocation, chưa có tổng runtime notebook. URLs/mapping seed do bạn cung cấp; public source của hai saved NN versions chưa tải được. Exporter báo best.pt hiện diện, chưa nhận/strict-load model hoặc xác minh Drive/Sheet. Không thay bằng các22 ZIP dev cũ.
- **Lỗi cũ đã được thay thế:** run388314365 fail guard trước train; markers mới ghi validation basis full seed44 cùng core, không tạo URL smoke giả. Không cần chạy lại NN/PV đã kiểm. Việc bỏ smoke riêng không xác nhận nhóm sửa plan3.1.
- **Tích hợp main26/12:** đã pull bằng chế độ không commit, kết hợp tài liệu của cả nhóm; gỡ review/inventory/metadata lỗi đã cũ. [Metadata và kiểm chứng](../../scripts/week8/cuong/artifacts.json) và [hướng dẫn](../../scripts/week8/cuong/README.md) giữ bằng chứng hiện tại;7 JSON được gộp, thư mục scripts còn14 file. Kế hoạch tuần9 trên main còn ghi hai NN chưa chạy cần đối chiếu report mới, không chạy trùng.
- **Còn dở:** nhận8 pairs Khang/Đạt để đủ ba seed và paired CI; hoàn thiện model/Sheet/Drive/tổng runtime. Đã hủy nhu cầu nhờ chạy hộ theo xác nhận của bạn. Người dùng đã yêu cầu commit đợt bàn giao; chưa push. Trạng thái công bố tra Git refs.
