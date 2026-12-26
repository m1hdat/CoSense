# Tuần 8 — internal test B0/B1/B2

**Trạng thái:** PARTIAL_FINAL_RUNS; 4/12 run có cặp dev/test hợp lệ.

NN DeBERTaV3, PV BERT; split Đạt: NN train/dev/test 2479/504/507; PV train/dev/test 1100/231/236. Không dùng test để chọn hệ/seed/recipe. [Bảng dev tuần 7](../week7/results.md) giữ riêng; dev của final runs ở CSV riêng trong output local.

B1/B2: mean ± sample SD (ddof=1) trên đúng seeds ghi trong bảng. Một seed: SD chưa xác định. B0 fit chỉ train IDs, một predictor xác định; Spearman NA, không có SD qua seed.

| Output | Model | Seeds | Rows / expressions | Spearman | RMSE | MAE | Delta MAE |
|---|---|---|---|---:|---:|---:|---:|
| NN/HeadAvg | B0 | deterministic | 507 / 67 | NA | 0.860856 | 0.659076 | 0.538962 |
| NN/ModAvg | B0 | deterministic | 507 / 67 | NA | 1.096222 | 0.828286 | 0.561306 |
| NN/HeadAvg | B1 | 42/43 | 507 / 67 | 0.497952 ± 0.006633 | 0.742302 ± 0.015379 | 0.520887 ± 0.014663 | 0.538962 ± 0.000000 |
| NN/ModAvg | B1 | 42/43 | 507 / 67 | 0.601325 ± 0.038738 | 0.926919 ± 0.020562 | 0.664094 ± 0.010665 | 0.561306 ± 0.000000 |
| PV/Avg | B0 | deterministic | 236 / 24 | NA | 1.110702 | 0.930584 | 0.840165 |
| PV/Avg | B2 | 42/43 | 236 / 24 | 0.588175 ± 0.024163 | 0.941062 ± 0.043643 | 0.771374 ± 0.055414 | 0.763985 ± 0.021021 |

## Hiệu B2 − B1

Chưa chạy bootstrap vì chưa có paired final runs. Cấu hình đã khóa: paired expression bootstrap 10,000 draws, RNG 42, percentile CI95; conditional trên fitted seeds, exploratory/unadjusted. Spearman gain = B2 − B1; error gain = B1 − B2 (dương = B2 tốt hơn). Không tính metric bằng cách nối các seed.

| Output | Paired seeds | Metric | B2 − B1 | CI95 B2 − B1 |
|---|---|---|---:|---|

## Kết quả theo seed, dev và test riêng

| Output | Model | Seed | Split | Rows / expressions | Spearman | RMSE | MAE | Delta MAE |
|---|---|---|---|---|---:|---:|---:|---:|
| NN/ModAvg | B1 | 42 | dev | 504 / 67 | 0.545822 | 0.776020 | 0.589519 | 0.585234 |
| NN/HeadAvg | B1 | 42 | dev | 504 / 67 | 0.617209 | 0.693023 | 0.526278 | 0.546115 |
| NN/ModAvg | B1 | 42 | test | 507 / 67 | 0.573933 | 0.941458 | 0.671635 | 0.561306 |
| NN/HeadAvg | B1 | 42 | test | 507 / 67 | 0.502643 | 0.753176 | 0.531255 | 0.538962 |
| NN/ModAvg | B1 | 43 | dev | 504 / 67 | 0.565968 | 0.750133 | 0.575451 | 0.585234 |
| NN/HeadAvg | B1 | 43 | dev | 504 / 67 | 0.601565 | 0.729829 | 0.548229 | 0.546115 |
| NN/ModAvg | B1 | 43 | test | 507 / 67 | 0.628716 | 0.912379 | 0.656553 | 0.561306 |
| NN/HeadAvg | B1 | 43 | test | 507 / 67 | 0.493262 | 0.731427 | 0.510518 | 0.538962 |
| PV/Avg | B2 | 42 | dev | 231 / 24 | 0.484156 | 0.918190 | 0.745761 | 0.734305 |
| PV/Avg | B2 | 42 | test | 236 / 24 | 0.605261 | 0.910202 | 0.732190 | 0.749121 |
| PV/Avg | B2 | 43 | dev | 231 / 24 | 0.523668 | 0.911808 | 0.742831 | 0.769529 |
| PV/Avg | B2 | 43 | test | 236 / 24 | 0.571089 | 0.971923 | 0.810557 | 0.778849 |

## Nguồn run

| Run | Saved version từ input | GPU | Phút train | Best epoch (từ 1) / epochs đã chạy |
|---|---|---|---:|---|
| NN B1 seed42 | [saved version](https://www.kaggle.com/code/azoncx/nn-b1/notebook?scriptVersionId=388449663) | Tesla T4 | 15.15 | 6 / 8 |
| NN B1 seed43 | [saved version](https://www.kaggle.com/code/azoncx/nn-b1/notebook?scriptVersionId=388449836) | Tesla T4 | 14.42 | 7 / 8 |
| PV B2 seed42 | [saved version](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388007743) | Tesla T4 | 2.56 | 2 / 4 |
| PV B2 seed43 | [saved version](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388013354) | Tesla T4 | 1.91 | 1 / 3 |

Phút train lấy từ `elapsed_seconds_this_invocation`, không phải tổng runtime notebook. Link do input registry cung cấp; kiểm định dạng không xác nhận nội dung saved version bằng web.

Marker `NN_DeBERTaV3_B1_seed42_full_FINAL_RUN.json` đã kiểm identity/recipe/test ZIP; best.pt chỉ được exporter báo hiện diện, chưa kiểm weights độc lập.

Marker `NN_DeBERTaV3_B1_seed43_full_FINAL_RUN.json` đã kiểm identity/recipe/test ZIP; best.pt chỉ được exporter báo hiện diện, chưa kiểm weights độc lập.

Marker `PV_B2_seed42_full_FINAL_RUN.json` đã kiểm identity/recipe/test ZIP; best.pt chỉ được exporter báo hiện diện, chưa kiểm weights độc lập.

Marker `PV_B2_seed43_full_FINAL_RUN.json` đã kiểm identity/recipe/test ZIP; best.pt chỉ được exporter báo hiện diện, chưa kiểm weights độc lập.

## Nguồn và giới hạn

Accepted = đã kiểm ZIP/manifest/config/ID/gold/text, metric recomputation và dev checkpoint history. Saved-version URL chỉ kiểm định dạng, chưa chứng minh web accessibility hoặc model-weight integrity. GPU/phút lấy nguyên từ metadata, không đo lại toàn notebook. Không load best.pt trong analyzer. Đếm cặp results hợp lệ không chứng nhận hoàn thành bàn giao model, Drive/Sheet hoặc toàn bộ tuần8.

- Thiếu NN B1 seed44: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu NN B2 seed42: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu NN B2 seed43: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu NN B2 seed44: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu PV B1 seed42: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu PV B1 seed43: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu PV B1 seed44: missing dev_bundle, test_bundle, saved_version_url.
- Thiếu PV B2 seed44: missing dev_bundle, test_bundle, saved_version_url.

[Report Cương](Cuong.md).
