# Tuần9 — Cương: NN B1 dev, nhóm lỗi và bài báo

**Kết luận27/12:** NN B1 ba seed đã chạy PREDICT trên CPU,504 dòng đúng ID/thứ tự và validator repo đạt; hai model final42/43 đã xác minh. Phần kỹ thuật của Cương đủ để bàn giao.

| NN B1 | ModAvg ρ / RMSE | HeadAvg ρ / RMSE | Fallback |
|---|---|---|---:|
|42 |0,5458 /0,7760 |0,6172 /0,6930 |0 |
|43 |0,5660 /0,7501 |0,6016 /0,7298 |0 |
|44 |0,5236 /0,8786 |0,5939 /0,7838 |0 |
|mean3 |0,5555 /0,7829 |0,6184 /0,7203 |0 |

- **Run nguồn tuần8:** [42](https://www.kaggle.com/code/azoncx/nn-b1/notebook?scriptVersionId=388449663), Tesla T4/15,15 phút train; [43](https://www.kaggle.com/code/azoncx/nn-b1/notebook?scriptVersionId=388449836), T4/14,42 phút train; [44 của Đạt](../week8/Dat.md).
- **Replay tuần9:** input `nn_dev_unlabeled.tsv`, CPU44,62/35,28/28,36s; tổng108,26s (1,80 phút) nạp/tokenize/infer. Metric khớp4 chữ số, fallback khớp; max lệch prediction8e-6, có điểm sát biên khác chuỗi làm tròn4. Chưa chạy Kaggle tuần9/nộp Codabench.
- **Model:** CPU dùng folder `NN_DeBERTaV3_B1_seed{42,43,44}_full/` từ `minhdat27/nn-b1-output` v1, prefix `.`. Final `NN_DeBERTaV3_B1_seed{42,43}_full_complete.zip` có `best.pt` ở root, ZIP prefix `''`; weights/tokenizer/encoder trùng grid, config tương đương. Seed44 đã trùng final Đạt.

| Nhóm B2 mean3, chỉ dev | NN (504) | PV (231) |
|---|---|---|
|Fallback / không |14 /490 |43 /188 |
|<8 /≥8 từ |0 /504 |0 /231 |
|Std cao / thấp |Mod127 /377; Head118 /386 |57 /174 |
|Separated / adjacent / unresolved |— |27 /161 /43 |

Std cao dùng train-only Q3; missing Std0. B2 là hệ tham chiếu hiện tại, cập nhật nếu G3 chọn khác. Nhận xét chỉ mô tả; HeadAvg B1 mean3 cóρ cao hơn ba seed nhưng RMSE kém42, ModAvg kém43. [Bảng chi tiết và đoạn tiền xử lý English](Cuong_analysis.md).

**Bàn giao:** G3 và review quy ước nhóm thuộc phần chung, không chặn commit phần Cương. Overleaf tiếp tục hoãn. [Kiểm chứng](../../scripts/week9/cuong/artifacts.json). Bàn giao theo yêu cầu commit/push; trạng thái công bố tra Git refs.
