# Bài nộp ứng viên (chọn chỉ theo dev)

**Trạng thái (26/12/2026): KHUNG.** Mới có 4 run của Khang; B0, B1 NN, B2 PV và seed 44 chờ Cương, Đạt (`week8.md`). Ô trống là chưa có số, không phải 0. Không chọn theo internal test.

**Quy tắc mặc định** (`week8.md` mục 3.4): chính = trung bình 3 seed của hệ tốt nhất theo dev, từng task riêng; dự phòng = một seed tốt nhất theo dev.

## Số dev đã có (split 504 NN / 231 PV, Spearman ρ, RMSE)

| Task | Hệ | Seed 42 | Seed 43 | Seed 44 | Mean 3 seed | CI |
|---|---|---|---|---|---|---|
| NN HeadAvg | B2 DeBERTa-v3 | 0,6698 / 0,6629 | 0,6767 / 0,6376 | | | |
| NN ModAvg | B2 DeBERTa-v3 | 0,5279 / 0,7421 | 0,5379 / 0,7876 | | | |
| NN | B1 DeBERTa-v3 | | | | | |
| PV Avg | B1 BERT | 0,3870 / 1,0234 | 0,3463 / 1,0295 | | | |
| PV Avg | B2 BERT | | | | | |

Nguồn: [reports/week8/Khang.md](../reports/week8/Khang.md) (chưa đối chiếu `metrics.json`).

## Chọn (điền sau G3 bù)

| Task | Chính | Dự phòng | Lý do (dev) |
|---|---|---|---|
| NN | | | |
| PV | | | |
