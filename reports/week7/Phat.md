# Tuần 7, Phát — Phân tích lỗi và tiền xử lý

Phân tích dev theo [recipe đã khóa](https://github.com/m1hdat/CoSense/blob/main/plan/recipe_final.md) trên 504 NN / 231 PV. NN dùng DeBERTa-v3, PV dùng BERT, cho cả B1 và B2. Nguồn là 12 lượt dev đã có; việc xác minh final runs và PREDICT thuộc một mốc khác.

## Đoạn tiền xử lý cho bài báo

Đoạn tiếng Anh về định vị thành phần, fallback và tỷ lệ preprocessing đã được tích hợp vào bản thảo LaTeX trong repo. [Đoạn tiền xử lý](../../scripts/week7/cuong/paper/preprocessing.tex) · [Bản thảo](../../scripts/week7/cuong/paper/main.tex)

Nguồn: [mã căn chỉnh](../../src/compartment/data.py), [notebook B2](../../notebooks/B2_kaggle.ipynb), [audit PV](../../scripts/audit_pv_preprocessing.py) và [báo cáo triển khai](../../docs/IMPLEMENTATION_REPORT.tex).

## Bảng phân tích dev

MAE trung bình ± độ lệch chuẩn mẫu qua training seeds 42/43/44. Số trong ngoặc là số dòng dev **mỗi seed**. Các nhóm có thể chồng lấp.

| Task / output | Model | Toàn bộ dev | Fallback | Không fallback | Câu ngắn | Annotation Std cao |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NN ModAvg | B1 | 0.6114 ± 0.0506 (504) | — (0) | 0.6114 ± 0.0506 (504) | 0.6224 ± 0.0596 (130) | 0.8780 ± 0.1123 (127) |
| NN ModAvg | B2 | 0.5827 ± 0.0211 (504) | 0.4815 ± 0.0183 (14) | 0.5856 ± 0.0218 (490) | 0.6133 ± 0.0197 (130) | 0.7997 ± 0.0253 (127) |
| NN HeadAvg | B1 | 0.5492 ± 0.0234 (504) | — (0) | 0.5492 ± 0.0234 (504) | 0.5355 ± 0.0211 (130) | 0.8102 ± 0.0520 (131) |
| NN HeadAvg | B2 | 0.4970 ± 0.0116 (504) | 0.7314 ± 0.0741 (14) | 0.4904 ± 0.0124 (490) | 0.4848 ± 0.0084 (130) | 0.6674 ± 0.0701 (131) |
| PV Avg | B1 | 0.8348 ± 0.0090 (231) | — (0) | 0.8348 ± 0.0090 (231) | 0.7164 ± 0.0222 (65) | 0.7118 ± 0.0221 (60) |
| PV Avg | B2 | 0.7426 ± 0.0032 (231) | 0.7731 ± 0.0443 (43) | 0.7357 ± 0.0121 (188) | 0.6476 ± 0.0264 (65) | 0.5660 ± 0.0180 (60) |

| Nhóm PV | Số dòng | B1 MAE | B2 MAE |
| --- | ---: | ---: | ---: |
| PV tách rời | 27 | 0.7553 ± 0.0165 | 0.8071 ± 0.0362 |
| PV liền kề | 161 | 0.8599 ± 0.0027 | 0.7237 ± 0.0164 |
| PV chưa căn chỉnh | 43 | 0.7907 ± 0.0391 | 0.7731 ± 0.0443 |

B2 giảm MAE trên toàn bộ dev cho cả ba output. Với 27 dòng PV tách rời đã căn chỉnh, MAE trung bình của B2 là 0.8071 so với 0.7553 của B1. Đây là so sánh mô tả theo nhóm, chưa có kiểm định cho riêng nhóm này.

## Đối chiếu với phân tích của Cương

Cả hai phân tích dùng dev 504 NN / 231 PV theo recipe đã khóa. Số dòng fallback B2 khớp ở NN (14) và PV (43). Nhóm PV có 27 dòng tách rời, 161 dòng liền kề và 43 dòng chưa căn chỉnh trong cả hai cách kiểm kê.

| Nội dung | Báo cáo tuần 7 của Phát | Báo cáo tuần 9 của Cương |
| --- | --- | --- |
| Điểm theo nhóm | Tính MAE riêng từng seed cho B1/B2 rồi lấy mean và SD mẫu qua ba seed | Tính Spearman, RMSE và MAE trên dự đoán trung bình ba seed của B2 |
| Câu ngắn | Tứ phân vị dưới của độ dài dev, gồm NN ≤ 18 và PV ≤ 17 từ | Dưới 8 từ. Cả hai task có 0 dòng trong nhóm này |
| Annotation Std cao | Tứ phân vị 75% của dev theo output | Tứ phân vị 75% của train theo output. Ghi riêng hàng thiếu Std |

Khi trích số, ghi kèm cách tổng hợp và ngưỡng tương ứng. Kết quả nhóm PV tách rời ở đây là chênh lệch MAE B1/B2 theo từng seed và mang tính mô tả. [Phân tích tuần 9 của Cương](https://github.com/m1hdat/CoSense/blob/cuong-week9/reports/week9/Cuong_analysis.md)

## Nguồn và cách tái lập

- Bốn Kaggle Dataset Version 1: [NN B1](https://www.kaggle.com/datasets/minhdat27/nn-b1-output/versions/1), [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1), [PV B1](https://www.kaggle.com/datasets/jamel27/pv-b1-output/versions/1), [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1). Dùng 12 run dev khớp backbone, B1/B2 và training seeds 42/43/44. Đã kiểm tra inventory file, đúng recipe và dev IDs/gold/Std đồng nhất giữa seed và biến thể theo task. MAE toàn dev khớp metrics xuất từ từng run.
- Fallback lấy từ `fallback_reason`. B1 dùng canonical expression ngay từ đầu nên không có nhóm fallback. PV tách rời có ít nhất một từ xen giữa hai span đã căn chỉnh. Các dòng thiếu hoặc mơ hồ span được ghi riêng.
- Câu ngắn dùng ngưỡng tứ phân vị dưới của `context_length`, gồm cả giá trị bằng ngưỡng: NN ≤ 18 từ, PV ≤ 17 từ. Annotation Std cao dùng tứ phân vị trên, gồm cả giá trị bằng ngưỡng: NN ModAvg ≥ 1.88562, NN HeadAvg ≥ 1.77639, PV Avg ≥ 1.79196.
- Chạy lại từ gốc repo bằng `python scripts/week7/phat/summarize_recipe_dev.py` với NumPy và pandas. Script chỉ lấy tệp dev nhỏ từ Kaggle và in số liệu tổng hợp. Internal test nằm ngoài lượt phân tích này.
