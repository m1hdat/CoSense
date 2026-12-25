# Tổng duyệt lần 1: từ input không gold đến file nộp

**Trạng thái (25/12/2026): CHƯA CHẠY.** Cần 3 checkpoint mỗi task trên Kaggle; `week8.md` mục 1 dời tổng duyệt đầy đủ sang tuần 9. File này là khung để điền số thật khi chạy; ô trống là chưa đo, không phải 0.

Công cụ: `notebooks/PREDICT_kaggle.ipynb` (ô "Trung bình điểm nhiều seed"). Backbone theo `recipe_final.md`: NN = DeBERTa-v3, PV = BERT. Chạy **bản dev không gold** trước; test chỉ sau khi cả nhóm chốt.

## Các bước

| # | Bước | Cách làm | Giờ (phút) | Lỗi | Người sửa |
|---|---|---|---:|---|---|
| 1 | Chuẩn bị input không gold NN | `nn_dev_unlabeled.tsv` (không cột `ModAvg/HeadAvg/ModStd/HeadStd`; notebook từ chối nếu còn gold) | | | |
| 2 | Chuẩn bị input không gold PV | `pv_dev_unlabeled.tsv` (bỏ `Avg/Std`) | | | |
| 3 | Gắn 3 model NN vào notebook | Add Input, điền `SEED_MODEL_PATHS` (42, 43, 44), `TASK='nn'`, `DEV_LABELED_PATH` | | | |
| 4 | Chạy NN: 3 seed + trung bình | ô ensemble; in `ENSEMBLE_READY` và fallback từng seed | | | |
| 5 | Gắn 3 model PV, chạy PV | như 3–4 với `TASK='pv'`, BERT | | | |
| 6 | `validate_submission` | `write_submission` đã gọi; kiểm lại `en-nn-pred.tsv`, `en-pv-pred.tsv` | | | |
| 7 | So mean với từng seed trên dev | in Spearman/RMSE `seed42/43/44` và `mean` | | | |
| 8 | Nộp thử Codabench | **chưa xác nhận** có được nộp thử và format thật (`task_facts.md`) | | | |

## Kết quả cần điền

| Task | Mean 3 seed (Spearman, RMSE) | Seed 42 | Seed 43 | Seed 44 | Fallback (3 seed bằng nhau?) |
|---|---|---|---|---|---|
| NN ModAvg | | | | | |
| NN HeadAvg | | | | | |
| PV Avg | | | | | |

Quy tắc đọc: mean chỉ được gọi là tốt hơn nếu cao hơn **cả ba** seed ở Spearman hoặc có CI; dev nhỏ (PV 24 expression) nên không kết luận từ chênh lệch nhỏ. Không chọn seed theo test.

## Còn mở

- Format file nộp, official metric, số lượt nộp: đối chiếu Codabench (`task_facts.md`).
- Biên bản G3 (bài nộp chính/dự phòng, khóa code 05/01): ghi sau khi họp, không điền trước.
