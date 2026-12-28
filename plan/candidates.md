# Bài nộp ứng viên (chọn chỉ theo dev)

**Trạng thái (28/12/2026): đủ số dev của 12 run, chưa chọn bài nộp.** PV B1 chưa có mean3 và chưa có CI. Ô trống là chưa có số, không phải 0. Không chọn theo internal test.

**Quy tắc mặc định** (`week8.md` mục 3.4): chính = trung bình 3 seed của hệ tốt nhất theo dev, từng task riêng; dự phòng = một seed tốt nhất theo dev.

## Số dev đã có (split 504 NN / 231 PV, Spearman ρ, RMSE)

| Task | Hệ | Seed 42 | Seed 43 | Seed 44 | Mean 3 seed | CI |
|---|---|---|---|---|---|---|
| NN HeadAvg | B2 DeBERTa-v3 | 0,6698 / 0,6629 | 0,6767 / 0,6376 | 0,6565 / 0,6661 | 0,6893 / 0,6285 | |
| NN ModAvg | B2 DeBERTa-v3 | 0,5279 / 0,7421 | 0,5379 / 0,7876 | 0,5328 / 0,7574 | 0,5596 / 0,7371 | |
| NN HeadAvg | B1 DeBERTa-v3 | 0,6172 / 0,6930 | 0,6016 / 0,7298 | 0,5939 / 0,7838 | 0,6184 / 0,7203 | |
| NN ModAvg | B1 DeBERTa-v3 | 0,5458 / 0,7760 | 0,5660 / 0,7501 | 0,5236 / 0,8786 | 0,5555 / 0,7829 | |
| PV Avg | B1 BERT | 0,3870 / 1,0234 | 0,3463 / 1,0295 | 0,3563 / 1,0368 | | |
| PV Avg | B2 BERT | 0,4842 / 0,9182 | 0,5237 / 0,9118 | 0,4838 / 0,9168 | 0,5211 / 0,8884 | |

Nguồn: seed đơn ở [reports/week8](../reports/week8/Khang.md); mean3 ở [dev_metrics.csv](../scripts/week9/cuong/dev_metrics.csv) (checkpoint grid tuần 7, không phải final run).

## Chọn (điền sau G3 bù)

| Task | Chính | Dự phòng | Lý do (dev) |
|---|---|---|---|
| NN | | | |
| PV | | | |
