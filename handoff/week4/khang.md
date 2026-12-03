# Tuần 4, Khang: trần type-level và độ co của dự đoán

Kế hoạch nguồn: branch `plans`, mục 4.3 của `plan/week4.md`.

- **Đã làm:** viết report tuần 4 (gồm phần điểm trần, thay cho `ceiling.md`), điền hai ô MAE B3 vào [report tuần 3](../../reports/week3/Khang.md). Chạy script tính oracle type-level, phân rã phương sai (ANOVA, ICC), SD(dự đoán)/SD(gold), Pearson, lệch trung bình và MAE trên 13 results ZIP: NN B1/B2 seed 42/43/44, NN B3 seed 42, PV B1/B2 seed 42/43/44. Cả 13 ZIP đạt CRC, task/model/seed khớp tên thư mục, không phải smoke; dev 504 dòng (NN) và 231 dòng (PV). Số B3 và oracle NN giữ nguyên so với lần chạy trước; trung bình 3 seed của B1/B2 (Spearman, MAE, RMSE) khớp [docs/RESULTS.md](../../docs/RESULTS.md). Không cần GPU.
- **Script và số liệu:** [week4_khang.py](../../scripts/week4/khang/week4_khang.py), [week4_scores.tsv](../../scripts/week4/khang/week4_scores.tsv), [week4_variance.tsv](../../scripts/week4/khang/week4_variance.tsv).
- **Kaggle:** không có run mới. Dự đoán B3 lấy từ [saved version B3](https://www.kaggle.com/code/thaonguyencute/b3-kaggle). B1/B2 là run tuần 3 của Đạt, chưa có link saved version.
- **Kết luận:** (dev, B3 tạm thời) B2 còn cách trần type-level khá xa; RMSE thấp của B3 chủ yếu do lệch trung bình nhỏ hơn, không do co nhiều hơn B2 ([report](../../reports/week4/Khang.md)).
- **Còn dở:** bổ sung RMSE HeadAvg và MAE của B0 NN (máy này chưa có results B0); link saved version B1/B2; Sheet `experiments` chưa kiểm.

## Chạy lại

1. Tải results ZIP vào `results/<nn hoặc pv>/<Model>_seed<N>/` (B1/B2 xin của nhóm). Mỗi thư mục chỉ để **một** file có tên chứa `results` và đuôi `.zip`; gói model gộp `*_all_models_results.zip` không để trong thư mục run.
2. Từ thư mục repo (script ghi đè hai file TSV cạnh nó):

```powershell
.\.venv\Scripts\python.exe scripts/week4/khang/week4_khang.py
```
