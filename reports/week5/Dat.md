# Report tuần 5: Đạt · đường nộp bài không gold

**Kết luận:** đã hoàn tất phần chạy và kiểm file nộp tuần 5: PREDICT B2 seed43 trên Kaggle/Tesla T4, NN507/PV236 dòng, 0 ID thiếu, validator đạt. CRC/hash input/output đúng; không tính metric test. Không cần chạy thêm notebook cho phần này; Drive do Đạt tự cập nhật, PR/review còn tách riêng.

## 0. Việc tuần 4 còn dở

- [x] Hai NN seed42 envmatch và bảng mới–pilot; PREDICT toàn dev NN/PV khớp chính xác. ([report tuần 4](../week4/Dat.md))
- [ ] Bổ sung immutable `scriptVersionId` tuần 3/4 và Sheet; URL notebook chung đã có.

## 1. Đã chạy / đã làm gì

| Sản phẩm | Task / seed | Thiết bị | Giây | Bằng chứng |
|---|---|---|---:|---|
| Dev replay, đã kiểm tuần 4 | NN B2 / 43 | Tesla T4 | 11,04 | `scripts/week4/dat/VERIFICATION.json` |
| Dev replay, đã kiểm tuần 4 | PV B2 / 43 | Tesla T4 | 11,55 | Cùng file trên |
| Test không gold, 507 dòng | NN B2 / 43 | Tesla T4 | 16,54 | [NN TEST](https://www.kaggle.com/code/jamel27/01-predict-nn-test-b2-seed43) |
| Test không gold, 236 dòng | PV B2 / 43 | Tesla T4 | 9,69 | [PV TEST](https://www.kaggle.com/code/jamel27/01-predict-pv-test-b2-seed43) |

Thời gian/thiết bị lấy từ manifest trong hai ZIP đã tải, gồm trích/load model, tokenize và inference; chưa gồm đọc TSV/xuất file. Môi trường khớp checkpoint seed43 (Python 3.13.16, cùng packages và Tesla T4). Local CPU trước đó đạt 86,68/40,44 giây; không dùng hai thiết bị khác nhau để kết luận hiệu năng. URL do người dùng cung cấp, chưa có `scriptVersionId` và chưa xác minh web trực tiếp.

## 2. Kết quả so sánh dev

Không thử model hoặc recipe mới; không có kết luận tốt hơn/kém hơn cần CI. Dev tuần 4 sai lệch lớn nhất bằng 0 với reference, gồm round 4 số; envmatch trùng pilot. Không dùng test để so/chọn model.

## 3. Phần riêng của Đạt

| Kiểm file nộp test | NN | PV |
|---|---:|---:|
| Số dòng / ID thiếu | 507 / 0 | 236 / 0 |
| Số cột (ID + dự đoán) | 3 | 2 |
| `validate_submission` | Đạt | Đạt |
| Fallback (chỉ từ features) | 16 | 31 |

TSV input chỉ có ContextID, expression/constituents và Context; không gold/Std. Hai ZIP GPU có đúng submission TSV, predictions TSV và manifest ở root, CRC đạt, kích thước/hash output khớp inventory và input hash khớp TSV đã chuẩn bị. ID/order được đối chiếu frozen test; số dự đoán hữu hạn, không header, 3/2 cột, submission khớp predictions khi serialize. ZIP gộp GPU rehearsal có `en-nn-pred.tsv`, `en-pv-pred.tsv` ở root. Không có Spearman/RMSE/MAE hay kết quả CodaBench cho test.

## 4. Hiểu thêm

Checkpoint dùng được khi không có gold; đúng ID và đúng bundle quan trọng như đúng task. Đây là bundle lịch sử NN504/PV231 dev, NN507/PV236 test; không gộp với bundle main mới NN505/PV236 dev.

## 5. Bug và vướng mắc

39 tests passed, 3 lỗi baseline đã xác minh ở tuần 4; bốn case mới tuần 5 đạt, gồm chọn nhầm input, hash hỏng và ID đảo thứ tự. Chỉ còn fixed-version URLs và Khang review; Drive/Sheet do Đạt tự thêm. Branch `mdat-week5` được push riêng; PR qua connector đã bị 403 (không có `gh` local), chưa có PR. PDF chưa build vì thiếu TeX. Bằng chứng tổng hợp: `scripts/week5/dat/KAGGLE_VERIFICATION.json`; ZIP/TSV thật giữ local tại `results/week5_dat/received_kaggle/`.

## 6. Đề xuất tuần 6

Không đề xuất đổi mô hình từ test. Ưu tiên chuẩn bị notebook run cuối theo backbone/recipe nhóm khóa từ dev; chưa dùng test để chọn seed/backbone hay tune preprocessing. ([handoff và cách chạy](../../handoff/week5/dat.md))

Giờ làm tay: chưa ghi nhận · GPU test inference theo metadata: **26,22 giây** · CPU rehearsal trước đó: 127,12 giây.
