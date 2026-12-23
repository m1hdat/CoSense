# Report tuần 5: Khang · việc: điểm trần, luật thi, báo cáo giữa kỳ

**Kết luận 1 dòng:** `task_facts.md` và `midterm.md` đã viết bù ngày 22/12/2026 (quá hạn 04/12 và 07/12), `midterm.md` cập nhật theo `comparisons.md` ngày 23/12; luật nộp (số lượt, format, metric, English-only có xếp hạng riêng, system paper) vẫn **chưa xác nhận** vì Codabench chưa đọc được. Số mới trong `midterm.md` dùng CI 10.000 lần của Cương; phần DeBERTa vẫn tạm thời (một seed, chưa có CI).

## 0. Việc tuần 4 còn dở

- [x] Điểm trần và bảng `SD(dự đoán)/SD(gold)`: nằm ở [reports/week4/Khang.md](../week4/Khang.md), không có file `results/analysis/ceiling.md` riêng.
- [ ] Sheet `experiments` đủ run: chưa kiểm (nằm ngoài repo).

## 1. Đã làm

| Sản phẩm | Đường dẫn |
|---|---|
| `task_facts.md` | [plan/task_facts.md](../../plan/task_facts.md) (đã commit lên main; bản 23/12 chưa commit) |
| `midterm.md` | [plan/midterm.md](../../plan/midterm.md) (đã commit lên main; bản cập nhật 23/12 chưa commit) |
| Không chạy GPU | — |

## 3. Phần riêng

- Số oracle, tỉ lệ phương sai, bảng co về trung bình: giữ nguyên như report tuần 4.
- `task_facts.md`: xác nhận được ngày evaluation 10/01–31/01/2027, giờ chốt 23:59 UTC-12, liên hệ BTC, phạm vi task (1.539 expression, 2 subtask, English/German). Trang Google Sites của task không có thêm luật nộp. Chưa xác nhận: số lượt nộp, format, official metric, English-only có xếp hạng riêng (chỉ biết báo cáo task có "dedicated ranking across subtask/language combinations"), system paper, Forum.
- `midterm.md` lấy CI từ [comparisons.md](comparisons.md) của Cương (đã có trên main).

## 4. Hiểu thêm được gì

- Ở pooled 3 seed, chỉ RoBERTa vs BERT ModAvg RMSE và B2 vs B1 PV RMSE có CI95 không chứa 0 theo hướng hệ thống mới tốt hơn; B2 vs B0 ModAvg RMSE chưa phân biệt được ở cả 3 seed. Ngược lại, Delta MAE của B1 tốt hơn B2 ở cả ModAvg và HeadAvg.
- Số DeBERTa (split 505/236) và B1/B2 (504/231) không so trực tiếp được.

## 5. Bug và vướng mắc

- Bị chặn: Codabench 17971 trả nội dung rỗng khi đọc tự động; cần người có tài khoản mở tay và gửi email BTC.
- Chưa review PR của Đạt và Phát (chưa thấy PR trên remote; chưa làm).

## 6. Đề xuất cho tuần 6

Đã qua; xem `midterm.md` mục 3–4.

Giờ làm tay: chưa ghi · Giờ GPU đã dùng: 0
