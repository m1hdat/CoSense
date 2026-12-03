# Tuần 4, Khang: trần type-level và độ co của dự đoán

Kế hoạch nguồn: branch `plans`, mục 4.3 của `plan/week4.md`.

- **Đã làm:** script tính oracle type-level, phân rã phương sai (ANOVA, ICC), SD(dự đoán)/SD(gold) và MAE; mới có số cho NN B3 seed 42. Không cần GPU.
- **Script và số liệu:** [week4_khang.py](../../scripts/week4/khang/week4_khang.py), [week4_scores.tsv](../../scripts/week4/khang/week4_scores.tsv), [week4_variance.tsv](../../scripts/week4/khang/week4_variance.tsv).
- **Kaggle:** dự đoán B3 lấy từ [saved version B3](https://www.kaggle.com/code/thaonguyencute/b3-kaggle).
- **Kết luận:** chưa có, chưa viết report tuần 4. Oracle dùng gold dev nên chỉ là mức trần, không phải hệ thống.
- **Còn dở:** `reports/week4/Khang.md`, `ceiling.md`, số của B1/B2 và PV (`Avg`).

## Chạy lại

1. Tải results ZIP vào `results/<nn hoặc pv>/<Model>_seed<N>/` (B1/B2 xin của nhóm). Mỗi thư mục chỉ để **một** file có tên chứa `results` và đuôi `.zip`.
2. Từ thư mục repo (script ghi đè hai file TSV cạnh nó):

```powershell
.\.venv\Scripts\python.exe scripts/week4/khang/week4_khang.py
```
