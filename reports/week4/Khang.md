# Report tuần 4: Khang · việc: điểm trần (ceiling) và độ co của dự đoán

**Kết luận (chỉ dev; B3 mới 1 seed nên tạm thời):** B2 còn cách trần type-level khá xa. Dự đoán của B1/B2/B3 có co về trung bình, nhưng xấp xỉ mức bình thường với độ tương quan hiện có. B3 có RMSE thấp hơn B2 cùng seed 42 chủ yếu vì lệch trung bình nhỏ hơn, không phải vì co nhiều hơn.

## 1. Đã chạy gì

Không train mới, không dùng GPU. Chấm lại 13 results ZIP dev bằng [week4_khang.py](../../scripts/week4/khang/week4_khang.py); số từng seed ở [week4_scores.tsv](../../scripts/week4/khang/week4_scores.tsv) và [week4_variance.tsv](../../scripts/week4/khang/week4_variance.tsv). NN: 504 dòng dev, 67 expression. PV: 231 dòng, 24 expression.

| Run dùng lại                     | Task   | Seed       |
| -------------------------------- | ------ | ---------- |
| B1, B2 (Đạt, tuần 3)             | NN, PV | 42, 43, 44 |
| B3 ([tuần 3](../week3/Khang.md)) | NN     | 42         |

## 2. Phần riêng

### 2.1 Điểm trần type-level

**Oracle:** mỗi dòng dev được đoán bằng gold trung bình của expression chứa nó. Chỉ để đo trần, không phải hệ thống. B1, B2: trung bình ± SD (n−1) của 3 seed; seed 42 chạy ở môi trường cũ hơn.

| Output · chỉ số         |             B0 |            B1 |            B2 | B3 (1 seed) | Oracle |
| ----------------------- | -------------: | ------------: | ------------: | ----------: | -----: |
| NN ModAvg · Spearman ↑  | không xác định | 0,446 ± 0,015 | 0,468 ± 0,036 |       0,476 |  0,768 |
| NN ModAvg · RMSE ↓      |          0,938 | 0,925 ± 0,056 | 0,928 ± 0,049 |       0,811 |  0,507 |
| NN ModAvg · MAE ↓       |        chưa có | 0,694 ± 0,045 | 0,701 ± 0,032 |       0,619 |  0,390 |
| NN HeadAvg · Spearman ↑ | không xác định | 0,557 ± 0,013 | 0,582 ± 0,026 |       0,550 |  0,810 |
| NN HeadAvg · RMSE ↓     |        chưa có | 0,783 ± 0,010 | 0,756 ± 0,045 |       0,780 |  0,480 |
| NN HeadAvg · MAE ↓      |        chưa có | 0,571 ± 0,010 | 0,577 ± 0,022 |       0,579 |  0,360 |
| PV Avg · Spearman ↑     | không xác định | 0,363 ± 0,021 | 0,497 ± 0,023 |           – |  0,720 |
| PV Avg · RMSE ↓         |          1,085 | 1,030 ± 0,007 | 0,916 ± 0,003 |           – |  0,720 |
| PV Avg · MAE ↓          |          0,904 | 0,835 ± 0,009 | 0,743 ± 0,003 |           – |  0,551 |

B0 (đoán trung bình train) lấy từ `plan/week4.md` mục 3 (NN) và [docs/RESULTS.md](../../docs/RESULTS.md) (PV).

Giới hạn của oracle: nó dùng gold dev, kể cả của chính dòng đang chấm, nên lạc quan. Với RMSE, đây là mức thấp nhất của mọi hệ cho cùng một điểm cho cả expression; với Spearman và MAE chỉ là mốc tham chiếu. Split chia theo expression, nên hệ thật không được thấy expression dev lúc train.

**Split-half:** không tính được. Loader và [METRICS.md](../../docs/METRICS.md) chỉ có điểm trung bình và độ lệch chuẩn (`ModAvg`/`ModStd`, `HeadAvg`/`HeadStd`, `Avg`/`Std`), không có điểm từng người chấm.

### 2.2 Phương sai gold (ANOVA một chiều)

| Output     | Giữa expression | Trong expression | ICC(1) |
| ---------- | --------------: | ---------------: | -----: |
| NN ModAvg  |           70,5% |            29,5% |   0,66 |
| NN HeadAvg |           73,6% |            26,4% |   0,70 |
| PV Avg     |           55,9% |            44,1% |   0,52 |

### 2.3 Dự đoán có co về trung bình không

| Output · chỉ số                           |           B1 |           B2 |    B3 | Oracle |
| ----------------------------------------- | -----------: | -----------: | ----: | -----: |
| ModAvg · SD(dự đoán)/SD(gold)             |  0,47 ± 0,03 |  0,59 ± 0,03 |  0,59 |   0,84 |
| ModAvg · Pearson r                        |  0,48 ± 0,01 |  0,52 ± 0,02 |  0,52 |   0,84 |
| ModAvg · lệch trung bình (dự đoán − gold) | +0,42 ± 0,13 | +0,46 ± 0,12 | +0,13 |      0 |
| HeadAvg · SD(dự đoán)/SD(gold)            |  0,51 ± 0,03 |  0,59 ± 0,11 |  0,60 |   0,86 |
| HeadAvg · Pearson r                       |  0,59 ± 0,01 |  0,62 ± 0,04 |  0,58 |   0,86 |
| HeadAvg · lệch trung bình                 | +0,19 ± 0,03 | +0,12 ± 0,12 | +0,17 |      0 |
| PV Avg · SD(dự đoán)/SD(gold)             |  0,50 ± 0,03 |  0,59 ± 0,08 |     – |   0,75 |
| PV Avg · Pearson r                        |  0,38 ± 0,02 |  0,56 ± 0,01 |     – |   0,75 |
| PV Avg · lệch trung bình                  | +0,20 ± 0,06 | +0,12 ± 0,09 |     – |      0 |

- **Có co:** cả 20 cặp run × output có SD(dự đoán)/SD(gold) từ 0,44 đến 0,70.
- **Nhưng không co quá mức:** với một phép chỉnh tuyến tính, RMSE nhỏ nhất khi tỉ số này bằng Pearson r. Chỉnh độ trải về đúng mốc đó chỉ giảm được tối đa 4,5% MSE ở bất kỳ run nào (tính trên dev).
- **B3 không co hơn B2**, nên giả thuyết ở report tuần 3 không đúng ở seed 42. ModAvg: MSE của B2 là 0,95 = lệch² 0,32 + phần còn lại 0,63; của B3 là 0,66 = 0,02 + 0,64. HeadAvg: phần còn lại cũng gần bằng nhau (0,587 và 0,578). Lệch² của B2 ModAvg đổi nhiều theo seed, nên chưa quy phần lợi này cho B3.

### 2.4 Kết luận về trần

- B2 còn cách oracle xa: Spearman 0,47 / 0,58 / 0,50 so với 0,77 / 0,81 / 0,72 (ModAvg / HeadAvg / PV).
- Ở NN, 70–74% phương sai gold nằm giữa các expression, nên đoán đúng mức chung của expression là phần lớn nhất. PV có 44% nằm trong expression, còn nhiều chỗ hơn cho việc đọc ngữ cảnh.
- B2 NN chưa khai thác được phần trong expression: Delta MAE 0,618 / 0,583, kém hơn cách cho mọi câu của một expression cùng điểm (0,585 / 0,546). PV B2 tốt hơn nhẹ (0,754 so với 0,788).

## 3. Hiểu thêm được gì, có gì bất ngờ

- Cả 20 cặp run × output đều đoán trung bình **cao hơn** gold dev. Lệch² chiếm 13–34% MSE của B2 ở ModAvg, tối đa 10% ở HeadAvg và 5% ở PV.
- RMSE ModAvg của B2 (0,928) gần như bằng B0 (0,938).

## 4. Bug và vướng mắc

- Bug: không; script chạy hết.
- Còn thiếu: RMSE HeadAvg và MAE của B0 NN (máy này chưa có results B0); link saved version của B1/B2; Sheet `experiments` chưa kiểm.
