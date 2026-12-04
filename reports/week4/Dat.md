# Report tuần 4: Đạt · envmatch và PREDICT

**Kết luận:** đã hoàn tất hai run NN seed42 envmatch và PREDICT không gold trên toàn dev NN/PV. Cả hai PREDICT khớp chính xác bản lưu, kể cả sau round 4 số; internal test vẫn đóng. Chỉ còn bổ sung URL cố định `scriptVersionId` và đồng bộ Sheet, không cần train lại.

Kiểm ngày 04/12/2026 từ `week4_all_outputs.zip`. Đây là **frozen split tuần 3 cũ: NN504/PV231 dev**; không gộp với data bundle hiện tại trên main (NN505/PV236).

## 1. Đã chạy gì

| Run / sản phẩm | Seed | Thiết bị | Thời gian theo metadata | Notebook |
|---|---:|---|---:|---|
| NN B1 envmatch | 42 | Tesla T4 | 10,54 phút train | [01 envmatch](https://www.kaggle.com/code/jamel27/01-nn-b1-b2-seed42-envmatch) |
| NN B2 envmatch | 42 | Tesla T4 | 6,91 phút train | Cùng notebook trên |
| PREDICT NN B2, toàn bộ 504 dev | 43 | Tesla T4 | 11,04 giây | [02 NN](https://www.kaggle.com/code/minhdat27/02-predict-nn-b2-seed43) |
| PREDICT PV B2, toàn bộ 231 dev | 43 | Tesla T4 | 11,55 giây | [03 PV](https://www.kaggle.com/code/minhdat27/03-predict-pv-b2-seed43) |

Notebook envmatch mất 20,31 phút tính cả setup/export; PREDICT đo trích/load model + tokenize + inference, chưa gồm đọc TSV/xuất file. Links do Đạt cung cấp, chưa có version ID; bằng chứng thực thi là notebook/log và artifacts trong ZIP tải về, không phải trạng thái web đã kiểm trực tiếp.

## 2. Seed42 envmatch so với pilot cũ

| Model · output | Spearman pilot | Envmatch | RMSE pilot | Envmatch |
|---|---:|---:|---:|---:|
| B1 · ModAvg | 0,4464 | 0,4464 | 0,8993 | 0,8993 |
| B1 · HeadAvg | 0,5488 | 0,5488 | 0,7943 | 0,7943 |
| B2 · ModAvg | 0,5025 | 0,5025 | 0,9743 | 0,9743 |
| B2 · HeadAvg | 0,5520 | 0,5520 | 0,8079 | 0,8079 |

Toàn bộ dự đoán dev mới trùng pilot; chênh Spearman = 0, RMSE tối đa 1,11e-16 do tính số học. Đây là quan sát của hai run, không chứng minh thay đổi môi trường luôn vô hại. Guard đạt; packages, Python 3.13.16 và GPU khớp cả B1/B2 seeds43/44, config chỉ khác training seed. Pilot được giữ riêng.

## 3. Kiểm PREDICT không gold

| Tiêu chí | NN B2 seed43 | PV B2 seed43 |
|---|---:|---:|
| Số dòng / giá trị | 504 / 1.008 | 231 / 231 |
| max sai lệch với `predictions.tsv` gốc | 0 | 0 |
| Giá trị khác sau round 4 số | 0 | 0 |
| Fallback predict = train | 14 = 14 | 43 = 43 |
| ID thiếu / validator | 0 / đạt | 0 / đạt |

Input hash khớp TSV dev đã bỏ gold/Std. Output đúng thứ tự ID, đủ 2/1 số hữu hạn; TSV không header qua validator. Vấn đề round NN của lần CPU đã hết trên T4 cùng môi trường. Đây là dev replay, chưa phải official-test inference/scorer parity.

## 4. Kiểm chứng và điều hiểu thêm

ZIP ngoài và cả bốn ZIP complete/results đạt CRC; hai ARTIFACTS khớp kích thước/hash. ID, gold/context và frozen manifest khớp dữ liệu gốc; Spearman/RMSE/Delta MAE được tính lại. Hai complete ZIP có best/resume/tokenizer/config; kiểm này chưa phải strict-load/replay weights envmatch. Cả ba notebook có marker thành công, không có error output.

Test trên branch: **35 passed, 3 failed**; ba lỗi được tái hiện trên main sạch (hai lỗi đường dẫn Windows ở test Cương, một lệch helper MAE RoBERTa). Bốn test PREDICT mới đều đạt. LaTeX chưa build vì không có TeX engine trong Windows/WSL đã kiểm.

## 5. Còn dở

Cần fixed saved-version URLs (cả links tuần 3 NN/PV) và cập nhật Sheet. Không lấy notebook URL chung làm immutable version. Chưa nộp CodaBench, chưa chấm internal test, không so trực tiếp với bundle NN505/PV236 mới.

## 6. Bàn giao

[Handoff](../../handoff/week4/dat.md), [code và bằng chứng tổng hợp](../../scripts/week4/dat/). Dữ liệu/weights/ZIP/notebook có output được giữ local dưới `results/week4_dat/received_kaggle/`, không đưa Git. Run mới mất **17,46 phút training**, không tính lại các run tuần 3; giờ làm tay chưa ghi nhận.
