# Tuần 9 (27/12): file nộp 3 seed, tổng duyệt lần 1, phân tích lỗi, Khang + Cương + Đạt

**Hạn việc, report và mở PR: 20:00 Chủ Nhật 27/12** · Họp G3 bù (nếu tuần 8 chưa họp): ngay sau hạn.

Tuần này chỉ có một ngày làm việc thật (sau hạn tuần 8 tối 26/12), nên mỗi người một việc chính; việc phụ làm khi còn thời gian. Đây là phần dời từ `week7.md` mục 3.3, 3.4 và `week8.md` mục 6.

Điều kiện bắt đầu: tuần 8 đủ 12 run cuối, hoặc đã ghi rõ run nào thiếu ở `reports/week8/`. Thiếu run thì làm với phần đã có và ghi rõ trong report.

## 1. Quy tắc chung

- Giữ quy tắc `week8.md` mục 2: không đổi `recipe_final.md`, không chọn seed theo điểm test, không commit ZIP, model, `predictions.tsv`.
- Phân tích và so sánh để chọn hệ chỉ dùng **dev**. Điểm internal test chỉ báo cáo, không dùng để chọn.
- Chỉ ghi điều đã chạy hoặc kiểm; chưa kiểm thì ghi là chưa.

## 2. Branch và PR

Mỗi người một branch tách từ `main` (sau khi PR tuần 8 đã merge); làm xong mở PR, **Khang merge**.

| Người | Branch |
|---|---|
| Khang | `khang-week9` |
| Cương | `cuong-week9` |
| Đạt | `dat-week9` |

Lệnh: `git checkout main && git pull && git checkout -b <tên branch>`. Chỉ commit report, handoff, notebook/script đã sửa, `scripts/week9/<ten>/`.

## 3. Việc từng người

### 3.1 Đạt: file nộp trung bình 3 seed

1. Trong `PREDICT_kaggle.ipynb`: nạp 3 model ZIP (seed 42, 43, 44) của hệ đã chốt, trung bình điểm, xuất TSV nộp. Vài dòng trong notebook, không làm module riêng. NN dùng DeBERTa, PV dùng BERT. **Hạn 27/12 14:00** (Khang cần để chạy tổng duyệt).
2. So trên **dev**: trung bình 3 seed với từng seed riêng, từng output (Spearman, RMSE), dùng `compare_systems` nếu chạy được. Ghi vào `reports/week9/Dat.md`.
3. Ghi đường dẫn model ZIP (Kaggle Dataset riêng tư) và thời gian chạy vào `docs/RUN_GUIDE.md` mục 5.

Hoàn thành khi:

- [ ] Notebook xuất TSV 3 seed cho NN và PV, số dòng và ID đúng
- [ ] Bảng dev 3 seed so với từng seed
- [ ] `RUN_GUIDE.md` có đường dẫn model ZIP và thời gian

### 3.2 Khang: tổng duyệt lần 1 và chọn bài nộp

1. Tạo "test giả": internal test bỏ gold, đặt tên và định dạng như file test dự kiến.
2. Chạy từ input không gold đến file nộp NN và PV, rồi `validate_submission`. Bắt đầu với PREDICT một seed của tuần 8; thay bằng bản 3 seed của Đạt khi có. Nộp thử Codabench chỉ nếu `task_facts.md` cho phép.
3. Ghi `plan/rehearsal_1.md`: thời gian từng bước, lỗi, người sửa, việc phải sửa trước 05/01.
4. Ghi `plan/candidates.md`: bài nộp chính và dự phòng, thành phần, điểm dev và CI; mặc định theo `week8.md` mục 3.4.
5. Xác nhận khóa code 05/01 và chia việc 28/12–05/01 trong `reports/week9/Khang.md`.

Hoàn thành khi:

- [ ] Tổng duyệt chạy hết từ input đến file nộp NN và PV, `validate_submission` đạt
- [ ] `rehearsal_1.md` và `candidates.md` đã có
- [ ] Cập nhật `task_facts.md` nếu tuần 8 đọc được thêm từ Codabench

### 3.3 Cương: phân tích theo nhóm và bài báo

1. Điểm của hệ đã chốt theo nhóm, **chỉ dev**: fallback, PV tách rời, câu ngắn (<8 từ), annotation Std cao. Mỗi nhóm ghi số dòng. Ghi `reports/week9/Cuong.md`; chỉ ghi liên hệ mô tả, không nói nhân quả.
2. Đoạn tiền xử lý cho bài báo: cách định vị cụm từ, fallback, tỉ lệ từng loại (số từ `reports/week6/Khang.md` mục 3 và alignment hiện có).
3. Nếu còn thời gian: tạo project Overleaf (template ACL/SemEval), nháp Introduction và Background; Overleaf trước đây được hoãn nên không tính là blocker.

Hoàn thành khi:

- [ ] Bảng theo nhóm có số dòng mỗi nhóm, chỉ dev
- [ ] Đoạn tiền xử lý đã viết (trong repo hoặc Overleaf)

## 4. Report

Mỗi người `reports/week9/<Tên>.md` (Khang, Cuong, Dat), tối đa 1 trang theo mẫu `week6.md` mục 4. Handoff ở `handoff/week9/<ten>.md`.

## 5. Còn lại sau tuần này

Khóa code 05/01 và tag `v1.0-final`; tổng duyệt lần 2 (03/01); `test_day_checklist.md`; dự phòng khi thiếu file dự đoán; bản nháp bài báo đủ phần; ngày test 10/01. Chia ở G3 bù và kế hoạch tuần 10.

## 6. Rủi ro

| Rủi ro | Phương án |
|---|---|
| Tuần 8 thiếu run | Làm với run đã có, ghi rõ; không hạ recipe ngoài `week8.md` mục 3.4 |
| PREDICT 3 seed trễ | Khang tổng duyệt bằng một seed trước, thay sau |
| Codabench vẫn chưa đọc được | Ghi "chưa xác nhận"; `validate_submission` theo format giả định trong repo |
| Chỉ một ngày làm việc | Việc phụ (Overleaf, nộp thử) dời sang tuần 10 |
