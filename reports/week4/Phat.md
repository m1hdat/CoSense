# Report tuần 4: Phát · phân tích lỗi PV và giả thuyết G2

**Kết luận 1 dòng:** Trên frozen dev 236 dòng và ba training seed 42/43/44, RoBERTa B2 cải thiện ổn định cả Spearman, RMSE, Delta MAE và prediction MAE so với B1; vẫn cần sửa token-span fallback trước khi mở internal test.

## 1. Đã chạy gì

Không train thêm và không dùng internal test. Phân tích ghép cặp hai results ZIP PV B1/B2 seed 42 trên frozen dev 236 dòng, cùng manifest và môi trường. Script tái tạo: `scripts/build_pv_error_audit.py`. Bảng 20 dòng có context được giữ local tại `results/analysis/pv_errors.tsv`, không đưa lên Git.

## 2. Measured

| Chỉ số dev | B1 | B2 |
|---|---:|---:|
| Spearman ↑ | 0,2239 | 0,5340 |
| RMSE ↓ | 1,0929 | 0,9386 |
| MAE ↓ | 0,8925 | 0,7530 |
| Delta MAE ↓ | 0,9010 | 0,8423 |

B2 giảm absolute error ở 133/236 dòng và tăng ở 103/236 dòng. Alignment B2 gồm 96 exact, 108 inflection, 16 ambiguous và 16 missing. Cả 32 ambiguous/missing dùng expression fallback (13,56%).

| Slice | Số dòng | MAE B1 | MAE B2 |
|---|---:|---:|---:|
| Non-fallback | 204 | 0,8913 | 0,7210 |
| Ambiguous | 16 | 1,0531 | 1,1047 |
| Missing | 16 | 0,7476 | 0,8086 |

Mẫu audit cân bằng, chỉ ghi ID: B2 cải thiện `30740, 31555, 30344, 30377, 31200`; B2 suy giảm `30024, 31413, 30259, 30917, 30580`; ambiguous `30829, 31537, 30011, 30727, 31086`; missing-inflection `30037, 30107, 31036, 31470, 31498`.

## 3. Inference và giả thuyết G2

| ID | Vấn đề → giả thuyết | Một thay đổi | Metric/slice | Giữ/bỏ |
|---|---|---|---|---|
| H1 | Năm dòng ambiguous có nhiều candidate constituents; fallback bỏ context. Giả thuyết: chọn candidate pair đúng sẽ phục hồi lợi ích context. | Trong bước tokenize, chọn cặp có thứ tự và khoảng cách nhỏ nhất khi minimum là duy nhất; không sửa `align`. | Tỷ lệ ambiguous được resolve; MAE ambiguous (mốc 1,1047); Spearman/RMSE toàn dev. | Giữ nếu resolve ≥3/5 dòng audit, MAE ambiguous giảm, Spearman không giảm quá 0,01 và RMSE không tăng quá 0,01; ngược lại bỏ. |
| H2 | Năm dòng missing có dạng sent/led/spoke; span resolver không nối irregular form với lemma. | Chỉ ở bước tokenize của missing rows, thêm lemma/irregular token lookup; không đổi gold hoặc `IRREGULAR/align`. | Số missing được resolve; MAE missing (mốc 0,8086); regression check exact/inflection. | Giữ nếu resolve đủ 5 dòng audit, exact/inflection không đổi và MAE missing giảm; ngược lại bỏ. |
| H3 | Năm lỗi suy giảm lớn cho thấy contextual branch có thể đẩy dự đoán xa type prior ở một số occurrence. | Thêm một learned scalar gate trộn canonical-expression representation với contextual representation; giữ loss/budget khác cố định. | MAE trên 5 ID H3; Spearman, RMSE và Delta MAE toàn dev qua cùng seeds. | Chỉ giữ khi MAE slice H3 giảm, mean Spearman 3 seed tăng và mean RMSE không tăng theo quy tắc SD của plan; dưới 3 seed ghi “tạm thời”. |

## 4. RoBERTa multi-seed

Sáu results ZIP RoBERTa B1/B2 cho seeds 42/43/44 đã được tải và kiểm tra tự động. Tất cả dùng cùng frozen manifest, cùng thứ tự 236 dev IDs, cùng non-seed config và không đánh giá internal test. Script tái tạo: `scripts/aggregate_pv_roberta_multiseed.py`; output cục bộ nằm tại `results/roberta_multiseed/analysis/` và bị Git ignore.

| Model | Spearman ↑ | RMSE ↓ | Delta MAE ↓ | Prediction MAE ↓ |
|---|---:|---:|---:|---:|
| B1 | 0,2584 ± 0,0291 | 1,1277 ± 0,0139 | 0,9010 ± 0,0000 | 0,9291 ± 0,0173 |
| B2 | 0,6481 ± 0,0265 | 0,8629 ± 0,0199 | 0,8312 ± 0,0163 | 0,7047 ± 0,0213 |

Paired gain trung bình của B2 qua ba seed là `+0,3897 ± 0,0474` Spearman; RMSE giảm `0,2647 ± 0,0338`; Delta MAE giảm `0,0698 ± 0,0163`; prediction MAE giảm `0,2244 ± 0,0384`. Dấu cải thiện nhất quán ở cả ba seed. B1 có context-variance correlation không xác định do dự đoán hằng trong mỗi expression; B2 đạt trung bình `0,2162 ± 0,0895`.

Kaggle wall-clock runtime lần lượt là 8 phút 20 giây, 9 phút 54 giây và 6 phút 11 giây cho seeds 42, 43 và 44. Artifact runtime của từng B1/B2 được giữ riêng trong CSV, không đánh đồng với wall-clock runtime của notebook.

## 5. Limitations

Phân tích lỗi 20 dòng vẫn là extreme/diagnostic sample của seed 42, không phải mẫu ngẫu nhiên. Multi-seed chỉ có ba seed nên sample SD còn bất định; đây là bằng chứng dev, không phải kết quả internal test hay official test. Không gộp với handoff cũ 231 dòng. Model ZIP RoBERTa chưa được strict-load offline; results ZIP chỉ xác minh predictions/metrics/config/split. Full suite trong Linux venv đạt 18 passed, 2 skipped; hai skip do không cài PyTorch trong môi trường test nhẹ.

## 6. Đề xuất cho G2

Ưu tiên H1 rồi H2 vì chúng có failure slice và preprocessing gate đo được trước khi train. Chỉ thử H3 sau khi hai lỗi span đã được tách khỏi hiệu ứng model. Không mở internal test cho đến khi khóa recipe. GPU RoBERTa đã dùng theo wall-clock notebook: 24 phút 25 giây trên T4 x2.
