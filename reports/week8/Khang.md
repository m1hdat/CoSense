# Report tuần 8: Khang · 4 run cuối (NN B2 DeBERTa, PV B1 BERT; seed 42, 43)

**Kết luận 1 dòng:** 4 run đã xong trên Kaggle và có số dev (NN B2 HeadAvg ρ 0,67, PV B1 ρ 0,35–0,39); số internal test, số Version, GPU, số phút và luật Codabench **chưa có**.

## 1. Bảng run

| Task | Model | Seed | GPU | Số phút | Saved version |
|---|---|---|---|---|---|
| NN | B2 DeBERTa-v3 | 42 | chưa ghi | chưa ghi | [nn-deberta-v3-b2-seed-42](https://www.kaggle.com/code/thaonguyencute/nn-deberta-v3-b2-seed-42), Version chưa ghi |
| NN | B2 DeBERTa-v3 | 43 | chưa ghi | chưa ghi | [nn-deberta-v3-b2-seed-43](https://www.kaggle.com/code/thaonguyencute/nn-deberta-v3-b2-seed-43), Version chưa ghi |
| PV | B1 BERT | 42 | chưa ghi | chưa ghi | [cosense-pv-b1-seed-42](https://www.kaggle.com/code/thaonguyencute/cosense-pv-b1-seed-42), Version chưa ghi |
| PV | B1 BERT | 43 | chưa ghi | chưa ghi | [cosense-pv-b1-seed-43](https://www.kaggle.com/code/thaonguyencute/cosense-pv-b1-seed-43), Version chưa ghi |

Tất cả `Smoke=False`. Notebook sinh bởi `scripts/week8/khang/build_final_notebooks.py` (`EVALUATE_LOCAL_TEST=True`).

## 2. Kết quả dev (Spearman ρ, RMSE)

| Run | Output | N | ρ | RMSE |
|---|---|---|---|---|
| NN B2 seed 42 | ModAvg | 504 | 0,5279 | 0,7421 |
| NN B2 seed 42 | HeadAvg | 504 | 0,6698 | 0,6629 |
| NN B2 seed 43 | ModAvg | 504 | 0,5379 | 0,7876 |
| NN B2 seed 43 | HeadAvg | 504 | 0,6767 | 0,6376 |
| PV B1 seed 42 | Avg | 231 | 0,3870 | 1,0234 |
| PV B1 seed 43 | Avg | 231 | 0,3463 | 1,0295 |

- Trung bình 2 seed (chưa có seed 44, không tính SD): NN ModAvg ρ 0,5329; NN HeadAvg ρ 0,6732; PV ρ 0,3666.
- Hai seed NN gần nhau (HeadAvg ρ chênh 0,007); hai seed PV chênh 0,041, PV chỉ có 231 dòng nên dao động lớn hơn.
- Số lấy từ bảng metrics trong output notebook (Khang chụp tay), chưa đối chiếu với `metrics.json` trong ZIP.

## 3. Chưa có / vướng mắc

- Internal test (`EVALUATE_LOCAL_TEST=True`) chạy nhưng số chưa được ghi; Cương cần cho bảng test.
- Notebook NN B2 gốc có ba guard chặn internal test và cố định `evaluate_test=False`; bản FINAL đã bỏ guard. Chưa kiểm run đã đánh giá test thật (xem `run_metadata.json`).
- `Delta_MAE` của hai run PV trùng nhau (0,787848) dù ρ, RMSE khác; có thể là baseline cố định, chưa xác nhận.
- Chưa tải ZIP về `results/`, chưa upload Drive chung; chưa mở thử run của người khác.
- Codabench 17971, `plan/task_facts.md` và email BTC (việc 3.1 mục 3, hạn 26/12): chưa làm.
