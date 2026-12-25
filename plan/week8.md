# Tuần 8 (23/12–26/12): 12 run cuối và PREDICT, Khang + Cương + Đạt

**Hạn việc và report: 20:00 Thứ Bảy 26/12**

## 1. Tuần này làm gì

1. Chạy **12 run cuối** theo `recipe_final.md` mục 4: NN (DeBERTa-v3) và PV (BERT) × B1/B2 × seed 42, 43, 44. Mỗi người 4 run.
2. `PREDICT_kaggle.ipynb` (Đạt) chạy được với backbone đã chốt, khớp dev đến 4 chữ số thập phân.
3. Chốt luật nộp còn thiếu ở Codabench (việc Khang).

Không làm tuần này: tổng duyệt lần 1 đầy đủ, Overleaf, ý tưởng mới, decision model, ensemble. Dời sang tuần 9 (mục 6).

## 2. Quy tắc chung

- Giữ quy tắc `week5.md` mục 2 và `week7.md` mục 2. Chỉ 12 run này đặt `EVALUATE_LOCAL_TEST=True`; `SMOKE=False`.
- Giữ nguyên `recipe_final.md`: không đổi `lr`, batch, epochs, patience, `max_length`; chọn checkpoint theo dev Spearman; không refit; không chọn seed theo test.
- Run lỗi hoặc hết quota: báo cả nhóm ngay, không tự đổi recipe. Cần đổi recipe thì ghi lý do vào `recipe_final.md` mục 5 trước khi chạy lại.
- Model ZIP DeBERTa khoảng 2,9 GB mỗi run: lên Drive chỉ `best.pt`, tokenizer, config và results ZIP; không `resume.pt`. Không commit ZIP, model, `predictions.tsv` (xem `AGENTS.md`).
- Mỗi run ghi vào Sheet `experiments`: GPU, số phút, link **saved version** (không chỉ link notebook).

## 3. Chia việc

Mỗi người 4 run: 2 DeBERTa (NN, nặng) + 2 BERT (PV, nhẹ), để giờ GPU gần bằng nhau. Seed 44 của cả bốn cấu hình do Đạt chạy. Ba tài khoản Kaggle khác nhau nên GPU/phiên bản thư viện có thể lệch: ghi vào report từng run. Dự kiến, chưa kiểm: BERT B1 NN dev khoảng 10 phút trên T4 (Đạt, tuần 7); DeBERTa chậm hơn, chưa có số.

| Người     | Run                          | Notebook (chỉ đổi `SEED`, `EVALUATE_LOCAL_TEST=True`, `SMOKE=False`)          |
| --------- | ---------------------------- | ----------------------------------------------------------------------------- |
| **Khang** | NN B2 DeBERTa seed 42, 43    | `NN_DeBERTaV3_B2_seed42_kaggle.ipynb`                                         |
|           | PV B1 BERT seed 42, 43       | `PV_B1_kaggle.ipynb`                                                          |
| **Cương** | NN B1 DeBERTa seed 42, 43    | `NN_DeBERTaV3_B1_seed42_kaggle.ipynb` (chưa chạy trên Kaggle, xem 3.1 bước 1) |
|           | PV B2 BERT seed 42, 43       | `PV_B2_kaggle.ipynb`                                                          |
| **Đạt**   | NN B1, NN B2 DeBERTa seed 44 | hai notebook DeBERTa NN trên                                                  |
|           | PV B1, PV B2 BERT seed 44    | `PV_B1_kaggle.ipynb`, `PV_B2_kaggle.ipynb`                                    |

Trước khi chạy, mỗi người đối chiếu cell cấu hình của notebook với `recipe_final.md` (backbone, revision, split 504/231); lệch thì sửa notebook trước.

### 3.1 Khang: run, luật thi

1. **Hạn 25/12 (tối):** chạy lại smoke `NN_DeBERTaV3_B1_seed42_kaggle.ipynb` (bản trong repo, khoảng 2,5 phút), gửi Cương và Đạt link saved version. Hai người chỉ chạy NN B1 sau khi smoke này qua.
2. 4 run của Khang, **hạn 26/12 15:00**. NN B2 chạy trước, PV B1 sau.
3. Mở Codabench 17971 bằng trình duyệt có đăng nhập, cập nhật `plan/task_facts.md`: phase và ngày, số lượt nộp, file mẫu nộp, cách chấm, Terms (system paper, LLM). Gửi email BTC 4 câu ở mục "Việc còn mở" của file đó. **Hạn 26/12.**

Hoàn thành khi:

- [ ] 4 run có results ZIP, `best.pt` và link saved version
- [ ] `task_facts.md` không còn dòng "chưa xác nhận" mà Codabench trả lời được; email đã gửi

### 3.2 Cương: run, bảng test

1. Chờ smoke của Khang, rồi 4 run của Cương, **hạn 26/12 15:00**. PV B2 chạy trước nếu smoke chưa xong.
2. Bảng B0/B1/B2 mean ± SD qua seed và hiệu B2 − B1 có CI (`compare_systems`) bằng **12 run cuối** (internal test), cạnh bảng dev có sẵn (`reports/week7/results.md`). Ghi rõ split, số lần bootstrap; dev và test để riêng. Vào `reports/week8/Cuong.md`. Bắt đầu với số đã có, điền nốt khi đủ run.

Hoàn thành khi:

- [ ] 4 run có results ZIP, `best.pt` và link saved version
- [ ] Bảng test có mean ± SD, CI hiệu B2 − B1, ghi rõ split và số lần bootstrap

### 3.3 Đạt: seed 44 và PREDICT

1. 4 run seed 44 (bảng mục 3), **hạn 26/12 15:00**. NN B1 sau smoke của Khang.
2. `PREDICT_kaggle.ipynb` với backbone đã chốt (NN DeBERTa, PV BERT), **hạn 26/12 18:00**: dự đoán lại dev khớp `predictions.tsv` đến 4 chữ số thập phân, số dòng fallback bằng lúc train, cả NN và PV. Dùng run seed 44 của chính Đạt để không phải chờ người khác.

Hoàn thành khi:

- [ ] 4 run có results ZIP, `best.pt` và link saved version
- [ ] PREDICT khớp dev cả NN và PV

### 3.4 Chung, 26/12 sau 15:00 (cả ba)

- Đủ 12 run: gom results ZIP vào `results/{task}/{Model}_seed{seed}/` và Drive chung; mỗi người mở thử 1 run của người khác bằng web.
- Họp G3 bù (30 phút): xác nhận 12 run đủ; chọn bài nộp chính (mặc định: trung bình 3 seed của hệ tốt nhất theo dev, từng task riêng) và dự phòng (một seed tốt nhất theo dev); chia việc tuần 9.
- Có run thiếu: ghi rõ run nào, lý do, giờ GPU còn lại; đề xuất hạ 3 seed xuống 42/43 cho cấu hình đó (ghi vào `recipe_final.md` mục 5).

## 4. Branch và PR

Mỗi người làm trên **một branch riêng tách từ `main`** (sau khi PR plan tuần 8 đã merge), không commit thẳng vào `main`. Làm xong thì push và mở PR; **Khang merge**, không tự merge.

| Người | Branch |
|---|---|
| Khang | `khang/week8` |
| Cương | `cuong/week8` |
| Đạt | `dat/week8` |

Lệnh: `git checkout main && git pull && git checkout -b <tên branch>`.

Chỉ đưa vào branch: `reports/week8/<Tên>.md`, `handoff/week8/<ten>.md`, notebook/script đã sửa (nếu có), `scripts/week8/<ten>/`. Không commit ZIP kết quả, model, `resume.pt`, `predictions.tsv`, notebook tải về kèm output (xem `AGENTS.md`). Hạn mở PR: cùng hạn report, 20:00 26/12.

## 5. Report

Mỗi người một file `reports/week8/<Tên>.md` (Khang, Cuong, Dat), tối đa 1 trang theo mẫu `week6.md` mục 4: kết luận một dòng; bảng run (task, model, seed, GPU, số phút, link saved version); kết quả; bug và vướng mắc. Handoff ở `handoff/week8/<ten>.md`.

## 6. Dời sang tuần 9 (27/12 trở đi)

Các việc dưới đây giữ nguyên nội dung ở `week7.md` nhưng chưa có hạn; chia lại ở G3 bù:

- File nộp trung bình 3 seed (vài dòng trong notebook PREDICT) và so trên dev với một seed.
- Tổng duyệt lần 1: input không gold → file nộp NN và PV, `validate_submission`, nộp thử Codabench nếu được phép; `plan/rehearsal_1.md`.
- Phân tích theo nhóm (fallback, PV tách rời, câu ngắn, annotation Std cao; chỉ dev), đoạn tiền xử lý cho bài báo.
- Overleaf: Introduction, Background.
- Khóa code 05/01 và tag `v1.0-final`: giữ ngày, nhưng cả ba phải xác nhận lại ở G3 bù.

## 7. Rủi ro

| Rủi ro                                     | Phương án                                                                             |
| ------------------------------------------ | ------------------------------------------------------------------------------------- |
| Quota GPU một người hết giữa chừng         | Báo ngay; người còn lại nhận run đó (notebook độc lập), chạy PV trước NN              |
| `NN_DeBERTaV3_B1` bản repo lỗi trên Kaggle | Dùng bản đã smoke 24/12 (link trong `reports/week6/Khang.md` mục 6), sửa bản repo sau |
| Không đủ 12 run đúng hạn                   | Báo cáo đủ trước 26/12 20:00 với run đã có; không tự hạ recipe ngoài mục 3.3          |
| Codabench vẫn không đọc được               | Ghi "chưa xác nhận", hỏi BTC qua email; không chặn run                                |
