# Tuần 8 — Đạt: final seed44 và replay dev

**Kết luận 25/12:** xác minh được **4/4 output Dataset version1**: NN B1/B2 DeBERTa-v3 và PV B1/B2 BERT.
Đúng recipe/split, có full dev/internal-test và bằng chứng replay khớp 4 chữ số/fallback.
PV B2 đã truy cập được khi kiểm lại; phần bốn final run và replay đạt. Hồ sơ repo sẵn sàng bàn giao trên `dat-week8`.

| Task/model, seed44 | GPU | Phút¹ | Output Dataset v1 |
|---|---|---:|---|
| NN B1 DeBERTa-v3 | Tesla T4 | 9,60 | [NN B1](https://www.kaggle.com/datasets/minhdat27/nn-b1-deberta-seed44-output) |
| NN B2 DeBERTa-v3 | Tesla T4 | 11,40 | [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-deberta-seed44) |
| PV B1 BERT | Tesla T4 | 2,51 | [PV B1](https://www.kaggle.com/datasets/jamel27/pv-b1-bert-seed44) |
| PV B2 BERT | Tesla T4 | 4,81 | [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-bert-seed44) |

¹ Thời gian READY: lời gọi train gồm tải/tokenize/train/export nội bộ, chưa gồm replay/đóng gói cuối.
Cả bốn: torch2.11.0+cu130, transformers5.20.2, tokenizers0.23.3, Python3.13.16.

| Run/output | Dev Spearman / RMSE | Internal-test Spearman / RMSE |
|---|---|---|
| NN B1 ModAvg | 0,5236 / 0,8786 | 0,5428 / 1,0352 |
| NN B1 HeadAvg | 0,5939 / 0,7838 | 0,4727 / 0,7607 |
| NN B2 ModAvg | 0,5328 / 0,7574 | 0,5437 / 0,8994 |
| NN B2 HeadAvg | 0,6565 / 0,6661 | 0,5364 / 0,7449 |
| PV B1 Avg | 0,3563 / 1,0368 | 0,3554 / 1,0357 |
| PV B2 Avg | 0,4838 / 0,9168 | 0,6055 / 0,8806 |

NN dev/test504/507; PV231/236. Split train2479 NN/1100 PV. Giữ selector dev Spearman,
không refit; internal test chỉ báo cáo, không dùng chọn seed/model. Đây không phải official test.

**Kiểm chứng:** tải file nhỏ, pin Dataset v1, đối chiếu inventory, source IDs/order/context/gold,
config và manifest; tính lại dev/test metrics khớp. READY và `DEV_REPLAY_VERIFICATION.json`
cùng ghi reload best.pt, feature-only dev, 4 decimals và fallback khớp: NN B1 **0/504**,
NN B2 **14/504**, PV B1 **0/231**, PV B2 **43/231**. Không tải weights hoặc chạy lại inference độc lập sau chuyển Dataset;
replay là bằng chứng xuất từ phiên Kaggle. [Audit JSON](../../scripts/week8/dat/OUTPUT_AUDIT.json),
[số liệu](../../scripts/week8/dat/FINAL_RUN_METRICS.csv).

**Bàn giao:** theo xác nhận 25/12, Đạt tự thêm 4 link notebook saved version có scriptVersionId vào Sheet;
không tạo URL giả hoặc dùng Dataset URL thay thế. Branch bàn giao là `dat-week8` theo yêu cầu người dùng;
Khang review/merge. Sheet/Drive và mở thử run người khác bằng web là bước thủ công chưa được agent xác nhận.
Model inventory không resume.pt, nhưng Dataset có cả working copy/resume.pt; chỉ bàn giao bộ final,
không optimizer. Chưa xác nhận các bước chung hoặc đủ 12 run toàn nhóm.

**Kiểm tra trước bàn giao:** full suite173 passed,1 skipped,3 failed; 10 test mới đạt.
Ba lỗi tuần6/7 tái hiện y hệt trên main sạch (builder NN B1 và cell ensemble thiếu), không phải regression tuần8.
