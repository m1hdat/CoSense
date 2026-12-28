# Report tuần 8: Khang · 4 run cuối (NN B2 DeBERTa, PV B1 BERT; seed 42, 43)

**Kết luận (28/12):** 4/4 run đã kiểm từ ZIP kết quả, đủ dev và internal test. Cả nhóm đủ 12/12 run.

## 1. Bảng run

| Run | GPU / phút train | Version | Dev ρ / RMSE | Test ρ / RMSE |
|---|---|---|---|---|
| NN B2 seed 42 ModAvg | T4 / 10,78 | [4](https://www.kaggle.com/code/thaonguyencute/nn-deberta-v3-b2-seed-42) | 0,5279 / 0,7421 | 0,6014 / 0,8746 |
| NN B2 seed 42 HeadAvg | | | 0,6698 / 0,6629 | 0,5296 / 0,7127 |
| NN B2 seed 43 ModAvg | T4 / 11,12 | [1](https://www.kaggle.com/code/thaonguyencute/nn-deberta-v3-b2-seed-43) | 0,5379 / 0,7876 | 0,5736 / 0,9235 |
| NN B2 seed 43 HeadAvg | | | 0,6767 / 0,6376 | 0,5317 / 0,7026 |
| PV B1 seed 42 Avg | T4 / 1,81 | [1](https://www.kaggle.com/code/thaonguyencute/cosense-pv-b1-seed-42) | 0,3870 / 1,0234 | 0,1925 / 1,0900 |
| PV B1 seed 43 Avg | T4 / 2,52 | [1](https://www.kaggle.com/code/thaonguyencute/cosense-pv-b1-seed-43) | 0,3463 / 1,0295 | 0,3239 / 1,1177 |

## 2. Đủ 12 run: mean ± SD của 3 seed (internal test)

| Output | B1 ρ | B2 ρ | B1 RMSE | B2 RMSE |
|---|---|---|---|---|
| NN ModAvg | 0,582 ± 0,044 | 0,573 ± 0,029 | 0,963 ± 0,064 | 0,899 ± 0,025 |
| NN HeadAvg | 0,490 ± 0,015 | 0,533 ± 0,004 | 0,748 ± 0,015 | 0,720 ± 0,022 |
| PV Avg | 0,291 ± 0,086 | 0,594 ± 0,020 | 1,081 ± 0,042 | 0,921 ± 0,047 |

Chỉ mô tả, không dùng để chọn hệ. **Chưa có CI của B2 − B1** (cần dự đoán từng dòng của cả 12 run). [Bảng dev và test](../../scripts/week8/khang/all_runs_summary.csv).

## 3. Kiểm chứng và còn thiếu

- Đã kiểm: config đúng `recipe_final.md`, manifest và ID đúng thứ tự, ρ/RMSE tính lại khớp `metrics.json`. [Script](../../scripts/week8/khang/summarize_final_runs.py).
- Số của Cương và Đạt lấy từ CSV đã commit, lần này không kiểm lại.
- Chưa đối chiếu gold với dữ liệu gốc; chưa kiểm `best.pt`.
- Còn thiếu: link saved version có `scriptVersionId`, upload Drive và sheet, Codabench 17971, `task_facts.md`, email BTC.
