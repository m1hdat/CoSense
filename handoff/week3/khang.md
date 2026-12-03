# Phần việc tuần 3 của Khang: B3 (thêm vector cả câu)

Kế hoạch nguồn: branch `plans`, mục 4.3 của `plan/week3.md`.

[Report](../../reports/week3/Khang.md): **không giữ B3** (1 seed, chỉ dev). So với B2 seed 42, B3 trượt cả ba điều kiện giữ; chỉ RMSE giảm.

## Đã chạy

| Mục | Giá trị |
|---|---|
| Run | NN B3 full, seed 42, split seed 42, không đánh giá test |
| Kaggle | https://www.kaggle.com/code/thaonguyencute/b3-kaggle |
| GPU, thời gian train | Tesla T4, ≈ 498 giây |
| Môi trường | Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2 |

## File

| Vị trí | Nội dung |
|---|---|
| [B3_kaggle.ipynb](../../notebooks/B3_kaggle.ipynb) | Notebook nguồn, không kèm output |
| Output của saved version trên Kaggle | `NN_B3_seed42_full_` + `results.zip`, `model.zip`, `metrics.csv`, `history.csv`, `ARTIFACTS.json`. Không đưa lên Git |

## Còn dở

Report còn 2 ô MAE "chưa tính"; số có ở [week4_scores.tsv](../../scripts/week4/khang/week4_scores.tsv) (cột `mae`, run `B3_seed42`).

## Chạy lại (khi cần tái lập)

1. Import `notebooks/B3_kaggle.ipynb` lên Kaggle, Add Input dataset `cosense-kaggle-data` (có TSV và split manifest), bật GPU và Internet.
2. Ở cell cấu hình giữ `TASK='nn'`, `SEED=42`, `SPLIT_SEED=42`, `RESUME=None`, `EVALUATE_LOCAL_TEST=False`. Chạy `SMOKE=True` trước, rồi `SMOKE=False`.
3. Save Version → Save & Run All, đợi `OUTPUTS_READY`. Cần phân tích thì tải results ZIP từ **Output của đúng saved version** về `results/nn/B3_seed42/` (model ZIP chỉ tải khi cần inference).
