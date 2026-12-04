# Report tuần 5: Đạt · đường nộp bài không gold

**Kết luận:** PREDICT B2 seed43 đã xuất đủ file test NN/PV và qua validator ở local, 0 ID thiếu; không tính metric test. Còn chạy hai bản Kaggle để lấy output/thời gian GPU, fixed-version links và Khang review PR.

## 0. Việc tuần 4 còn dở

- [x] Hai NN seed42 envmatch và bảng mới–pilot; PREDICT toàn dev NN/PV khớp chính xác. ([report tuần 4](../week4/Dat.md))
- [ ] Bổ sung immutable `scriptVersionId` tuần 3/4 và Sheet; URL notebook chung đã có.

## 1. Đã chạy / đã làm gì

| Sản phẩm | Task / seed | Thiết bị | Giây | Bằng chứng |
|---|---|---|---:|---|
| Dev replay, đã kiểm tuần 4 | NN B2 / 43 | Tesla T4 | 11,04 | `scripts/week4/dat/VERIFICATION.json` |
| Dev replay, đã kiểm tuần 4 | PV B2 / 43 | Tesla T4 | 11,55 | Cùng file trên |
| Test không gold, 507 dòng | NN B2 / 43 | CPU | 86,68 | `results/week5_dat/local_rehearsal/nn/` |
| Test không gold, 236 dòng | PV B2 / 43 | CPU | 40,44 | `results/week5_dat/local_rehearsal/pv/` |

Thời gian gồm trích/load model, tokenize, inference; chưa gồm đọc TSV/xuất file. CPU/T4 khác nhau nên không dùng các số này để kết luận tốc độ giữa dev/test. Tuần 5 chưa có run GPU.

## 2. Kết quả so sánh dev

Không thử model hoặc recipe mới; không có kết luận tốt hơn/kém hơn cần CI. Dev tuần 4 sai lệch lớn nhất bằng 0 với reference, gồm round 4 số; envmatch trùng pilot. Không dùng test để so/chọn model.

## 3. Phần riêng của Đạt

| Kiểm file nộp test | NN | PV |
|---|---:|---:|
| Số dòng / ID thiếu | 507 / 0 | 236 / 0 |
| Số cột (ID + dự đoán) | 3 | 2 |
| `validate_submission` | Đạt | Đạt |
| Fallback (chỉ từ features) | 16 | 31 |

TSV chỉ có ContextID, expression/constituents và Context; gold/Std không được chọn, parse số, in hoặc chấm. Input theo thứ tự frozen manifest test lịch sử, hash kiểm đúng bundle; output hữu hạn, không header, giữ ID/order. ZIP rehearsal gồm `en-nn-pred.tsv`, `en-pv-pred.tsv` ở root. Local runner vô hiệu hóa các hàm scorer; frame không có giá trị gold. Không có Spearman/RMSE/MAE hay kết quả CodaBench cho test.

## 4. Hiểu thêm

Checkpoint dùng được khi không có gold; đúng ID và đúng bundle quan trọng như đúng task. Đây là bundle lịch sử NN504/PV231 dev, NN507/PV236 test; không gộp với bundle main mới NN505/PV236 dev.

## 5. Bug và vướng mắc

37 tests passed, 3 lỗi baseline đã xác minh ở tuần 4; hai test chống chọn nhầm input mới đều đạt. Cần hai output Kaggle, saved-version URLs, cập nhật Sheet và Khang review. Branch `mdat-week5` đã push; tạo PR qua connector bị 403 (không có `gh` local), chưa có PR. PDF chưa build vì thiếu TeX; không ghi CPU inference thành GPU run.

## 6. Đề xuất tuần 6

Không đề xuất đổi mô hình từ test. Ưu tiên chuẩn bị notebook run cuối theo backbone/recipe nhóm khóa từ dev; chưa dùng test để chọn seed/backbone hay tune preprocessing. ([handoff và cách chạy](../../handoff/week5/dat.md))

Giờ làm tay: chưa ghi nhận · GPU mới: 0 · CPU test inference: 127,12 giây.
