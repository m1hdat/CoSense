# Tuần 6 — Cương

**Kết luận:** Trên dataset Đạt do người dùng chọn, đề xuất **DeBERTa-v3 cho NN; giữ BERT cho PV** theo rule đã ghi. Phần số liệu đã hoàn tất; chưa PR/peer review hoặc khóa recipe chung.

Scope ngày17/12: B2, seeds42/43/44, train/dev/test NN2479/504/507 và PV1100/231/236. Thay lựa chọn505/236 của lượt16/12 theo yêu cầu người dùng; kế hoạch nhóm chưa sửa. Không trộn hai split, không train GPU mới hoặc mở test.

| Task | Backbone | GPU nguồn | Phút training invocation, seeds42 / 43 / 44 |
|---|---|---|---|
| NN | BERT | Tesla T4 | 6.97 / 4.19 / 7.01 |
| NN | RoBERTa | Tesla T4 | 11.39 / 8.51 / 8.52 |
| NN | DeBERTaV3 | Tesla T4 | 11.03 / 10.95 / 10.94 |
| PV | BERT | Tesla T4 | 2.65 / 2.02 / 4.71 |
| PV | RoBERTa | Tesla T4 | 4.79 / 4.10 / 4.77 |
| PV | DeBERTaV3 | Tesla T4 | 2.71 / 6.34 / 4.52 |

Nguồn: [NN B2 v1](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1), [PV B2 v1](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1). Đây là link Dataset, chưa có saved notebook versions đầy đủ; thời gian từ metadata, không phải Kaggle wall-clock. Packages/Python và fallback/truncation: [audit](../../scripts/week6/cuong/audit.json).

| DeBERTa−BERT, pooled | Gain Spearman | CI95 |
|---|---:|---|
| NN ModAvg | +0.065291 | [−0.004857; 0.129926] |
| NN HeadAvg | +0.086070 | [0.033592; 0.138773] |
| PV Avg | +0.112075 | [−0.018996; 0.270835] |

DeBERTa tăng Spearman mọi output/seed. NN đạt vì HeadAvg CI dương và không có RMSE pooled harm; ModAvg CI còn chứa0. PV chưa đạt vì CI Spearman chứa0 dù mean cao hơn. RoBERTa không đạt điều kiện dương cả3 seed. Delta MAE NN của DeBERTa tăng nhẹ ở point estimate nhưng CI chênh lệch chứa0; không kết luận mọi metric đều tốt hơn.

**Sản phẩm/kiểm chứng:**18/18 nguồn qua inventory, full manifest, ID/gold/context, config/revision, checkpoint Spearman và metric recomputation;4 nhóm CI,120 metric rows,10,000 paired expression draws/RNG42. NN67/PV24 expression clusters; CI conditional trên fitted seeds, exploratory/unadjusted. [Bảng đầy đủ](backbone.md), [CSV](../../scripts/week6/cuong/comparison_metrics.csv). Full suite114 passed,2 skipped;420 numeric fields RoBERTa khớp kết quả tuần5 trong1e-12.

Hậu kiểm trước commit:18 nguồn khớp metric của epoch được chọn;360 giá trị A/B/gain và các đầu mút CI khớp CSV/JSON. Không đổi số liệu hoặc kết luận.

**Còn dở:** peer review cách hiểu rule NN theo từng output, bổ sung saved versions và kiểm thời điểm train trước deadline đã qua; Khang khóa recipe sau đồng thuận. Giữ nguyên notebook/pipeline; bàn giao bằng commit trên nhánh `week6+7` theo yêu cầu, chưa push. [Chạy lại](../../scripts/week6/cuong/README.md).
