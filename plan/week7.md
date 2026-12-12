# Tuần 7 (16/12–22/12): run cuối và tổng duyệt lần 1 (G3)

**Hạn việc và report: 20:00 Thứ Ba 22/12 · Họp G3: 21:00 Thứ Ba 22/12**

Điều kiện bắt đầu: `plan/recipe_final.md` đã merge (`week6.md` mục 3.4).

## 1. Tuần này làm gì

1. Chạy **12 run cuối** theo recipe: NN/PV × B1/B2 × seed 42, 43, 44.
2. Đi hết đường nộp bài một lần với backbone đã chốt, chọn bài nộp chính.
3. Bắt đầu bài báo.

## 2. Quy tắc chung

- Giữ quy tắc của `week5.md` mục 2, **trừ** internal test: chỉ 12 run cuối đặt `EVALUATE_LOCAL_TEST=True`.
- Không đổi recipe sau khi đã xem điểm internal test. Không chọn seed theo test.
- Model ZIP DeBERTa khoảng 2,9 GB mỗi run: trên Drive chỉ lưu `best.pt`, tokenizer, config và results ZIP; không lưu `resume.pt`.
- Lỗi phải sửa recipe thì dừng, báo cả nhóm, ghi lý do vào `recipe_final.md`.

## 3. Việc từng người

### 3.1 Đạt: 12 run cuối và PREDICT

1. 12 run cuối, **hạn 19/12**.
2. `PREDICT_kaggle.ipynb` với backbone đã chốt, **hạn 20/12**: dự đoán lại dev khớp `predictions.tsv` đến 4 chữ số thập phân, số dòng fallback bằng lúc train.

Hoàn thành khi:

- [ ] 12 run có results ZIP, `best.pt` và link saved version
- [ ] PREDICT khớp dev cả NN và PV

### 3.2 Cương: bảng kết quả và mở đầu bài báo

1. Bảng mean ± SD qua seed cho B0/B1/B2, NN ModAvg, HeadAvg và PV riêng; hiệu B2 so với B1 có CI (`compare_systems`).
2. Tạo project Overleaf; nháp Introduction và Background.

Hoàn thành khi:

- [ ] Bảng ghi rõ split, số lần bootstrap
- [ ] Overleaf có hai mục, PDF biên dịch được

### 3.3 Phát: phân tích lỗi và tiền xử lý

1. Điểm của hệ đã chốt theo nhóm: fallback, PV tách rời, câu ngắn, annotation Std cao. Chỉ dùng dev.
2. Đoạn tiền xử lý cho bài báo: cách định vị cụm từ, fallback, tỉ lệ từng loại.

Hoàn thành khi:

- [ ] Bảng theo nhóm có số dòng mỗi nhóm
- [ ] Đoạn tiền xử lý đã trên Overleaf

### 3.4 Khang: tổng duyệt lần 1 và G3

1. File nộp trung bình điểm 3 seed (vài dòng trong notebook PREDICT, không làm module riêng); so trên dev với một seed.
2. Tổng duyệt: từ input không gold ra file nộp NN và PV, `validate_submission`, nộp thử trên CodaBench nếu được phép. Ghi `plan/rehearsal_1.md`: thời gian từng bước, lỗi, người sửa.
3. Họp G3: chọn bài nộp chính và dự phòng, xác nhận khóa code 05/01, phân việc tuần sau.

Hoàn thành khi:

- [ ] Tổng duyệt chạy hết từ input đến file nộp
- [ ] `rehearsal_1.md` đã có
- [ ] Biên bản G3 ghi bài nộp chính và dự phòng

## 4. Report

Như `week6.md` mục 4, ở `reports/week7/<Tên>.md`.
