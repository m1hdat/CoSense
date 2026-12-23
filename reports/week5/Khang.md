# Report tuần 5: Khang · việc: điểm trần, luật thi, báo cáo giữa kỳ

**Kết luận 1 dòng:** `task_facts.md` và `midterm.md` đã viết bù ngày 22/12/2026 (quá hạn 04/12 và 07/12); luật nộp (số lượt, format, metric, English-only, system paper) vẫn **chưa xác nhận** vì Codabench chưa đọc được. Số trong `midterm.md` là tạm thời (đa số một seed).

## 0. Việc tuần 4 còn dở

- [x] Điểm trần và bảng `SD(dự đoán)/SD(gold)`: nằm ở [reports/week4/Khang.md](../week4/Khang.md), không có file `results/analysis/ceiling.md` riêng.
- [ ] Sheet `experiments` đủ run: chưa kiểm (nằm ngoài repo).

## 1. Đã làm

| Sản phẩm | Đường dẫn |
|---|---|
| `task_facts.md` | `plan/task_facts.md` trên nhánh `plans` (chưa commit) |
| `midterm.md` | `plan/midterm.md` trên nhánh `plans` (chưa commit) |
| Không chạy GPU | — |

## 3. Phần riêng

- Số oracle, tỉ lệ phương sai, bảng co về trung bình: giữ nguyên như report tuần 4.
- `task_facts.md`: xác nhận được ngày evaluation 10/01–31/01/2027, giờ chốt 23:59 UTC-12, liên hệ BTC. Chưa xác nhận: số lượt nộp, format, official metric, English-only có xếp hạng riêng, system paper, Forum.
- `midterm.md` lấy CI từ `reports/week5/comparisons.md` trên `origin/cuong-week5` (chưa merge).

## 4. Hiểu thêm được gì

- Chỉ RoBERTa vs BERT ModAvg RMSE và B2 vs B1 PV RMSE có CI95 không chứa 0; mọi so sánh khác "chưa phân biệt được".
- Số DeBERTa (split 505/236) và B1/B2 (504/231) không so trực tiếp được.

## 5. Bug và vướng mắc

- Bị chặn: Codabench 17971 trả nội dung rỗng khi đọc tự động; cần người có tài khoản mở tay và gửi email BTC.
- Chưa review PR của Đạt và Phát (chưa thấy PR trên remote; chưa làm).

## 6. Đề xuất cho tuần 6

Đã qua; xem `midterm.md` mục 3–4.

Giờ làm tay: chưa ghi · Giờ GPU đã dùng: 0
