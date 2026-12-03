# Phần việc tuần 4 của Khang: trần type-level và độ co của dự đoán

Kế hoạch nguồn: branch `plans`, mục 4.3 của `plan/week4.md`. Không cần GPU.

## File

| File | Nội dung |
|---|---|
| `week4_khang.py` | Oracle type-level, phân rã phương sai (ANOVA, ICC), SD(dự đoán)/SD(gold), MAE |
| `week4_scores.tsv` | Metrics từng run và oracle |
| `week4_variance.tsv` | Tỉ lệ phương sai gold giữa và trong expression |

## Số hiện có (NN dev, 504 dòng, 67 expression)

| Run | Output | Spearman | MAE | RMSE | SD ratio |
|---|---|---:|---:|---:|---:|
| B3 seed 42 | ModAvg | 0,476 | 0,619 | 0,811 | 0,594 |
| B3 seed 42 | HeadAvg | 0,550 | 0,579 | 0,780 | 0,600 |
| Oracle | ModAvg | 0,768 | 0,390 | 0,507 | 0,840 |
| Oracle | HeadAvg | 0,810 | 0,360 | 0,480 | 0,858 |

Phương sai gold giữa các expression: ModAvg 70,5%, HeadAvg 73,6%. Oracle dùng gold dev nên chỉ là mức trần, không phải hệ thống.

Chưa có trong thư mục này: `ceiling.md`, số của B1/B2, và PV (`Avg`).

## Chạy lại

1. Tải results ZIP vào `results/<nn hoặc pv>/<Model>_seed<N>/` (B3 lấy từ [Kaggle](https://www.kaggle.com/code/thaonguyencute/b3-kaggle), B1/B2 xin của nhóm). Mỗi thư mục chỉ để **một** file có tên chứa `results` và đuôi `.zip`.
2. Từ thư mục repo:

```powershell
.\.venv\Scripts\python.exe handoff/week4/khang/week4_khang.py
```
