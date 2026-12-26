# Cương, tuần 9: hoàn tất NN B1 seed 42/43 và tích hợp vào PREDICT

Người giao: Khang. Hạn việc, report và mở PR: **20:00 27/12** (như `plan/week9.md`). Việc này làm **trước** mục 3.3 của `week9.md` (phân tích theo nhóm), vì thiếu nó thì NN B1 chưa đủ 3 seed.

## 1. Bối cảnh

- 12 run cuối còn thiếu **NN B1 DeBERTa-v3 seed 42 và 43** (phần của Cương). PV B2 seed 42/43 đã có; NN B1 seed 44 do Đạt chạy xong.
- Khi đủ 3 seed (42, 43, 44) mới tạo được file nộp NN B1 bằng cách trung bình 3 seed và so với từng seed trên dev.

## 2. Việc cần làm (theo thứ tự)

1. **Chạy xong 2 run NN B1.** Dùng bản notebook đã khóa recipe (backbone, revision, split 504/231; `SMOKE=False`, `EVALUATE_LOCAL_TEST=True`). Ghi link saved version, GPU, số phút vào `reports/week9/Cuong.md`. Nếu lỗi: ghi nguyên văn lỗi, giờ GPU còn lại, báo Khang (xem mục 5).
2. **Tích hợp vào PREDICT.** Dùng ô "Trung bình điểm nhiều seed" trong `notebooks/PREDICT_kaggle.ipynb`; **không viết module mới**. Chỉ đổi cấu hình:
   - `TASK = 'nn'`, `ENSEMBLE_MODEL = 'B1'`
   - `SEED_MODEL_PATHS = {42: <model ZIP Cương>, 43: <model ZIP Cương>, 44: <model ZIP Đạt>}` (model ZIP có `best.pt`; seed 44 lấy từ Dataset của Đạt trong `reports/week8/Dat.md`)
   - `SEED_PREFIXES`: tiền tố thư mục trong từng ZIP. Mở ZIP để lấy tên thật (mẫu B2 là `NN_B2_seed43_full/`); đừng đoán.
   - `INPUT_PATH` = `nn_dev_unlabeled.tsv`, `DEV_LABELED_PATH` = `nn_dev_gold.tsv`, cả hai sinh bởi `scripts/week9/khang/REHEARSAL_DATA_kaggle.ipynb` (cell 3).
   - Ô đầu notebook đang cố định B2 seed 43 (`MODEL_PREFIX`, `expected_seed`); sửa cho khớp B1 trên bản copy, hoặc điền ô đó bằng một seed B1.
3. **Kiểm khớp.** Với mỗi seed: dev Spearman/RMSE và số dòng fallback từ PREDICT khớp số lúc train đến **4 chữ số thập phân** (cùng chuẩn Đạt đã dùng; số lúc train nằm trong `metrics.json`/`run_metadata.json`).

## 3. Hoàn thành khi

- [ ] 2 run NN B1 có results ZIP, model ZIP, link saved version
- [ ] `ENSEMBLE_READY` in ra; `en-nn-pred.tsv` qua `validate_submission` (số dòng và ID đúng thứ tự)
- [ ] Bảng dev: seed 42, 43, 44 và mean (Spearman, RMSE, từng output ModAvg/HeadAvg, fallback mỗi seed) trong `reports/week9/Cuong.md`
- [ ] Kết luận đọc theo quy tắc ở `plan/rehearsal_1.md`: mean chỉ "tốt hơn" nếu cao hơn **cả ba** seed hoặc có CI; không kết luận từ chênh lệch nhỏ
- [ ] Ghi rõ tên input/model ZIP và số phút chạy để Khang đưa vào tổng duyệt

## 4. Không làm

- Không đổi recipe, backbone, split, công thức metric hay cột/định dạng file nộp.
- Không chọn seed hoặc hệ theo internal test; test chỉ báo cáo.
- Không commit ZIP, model, `resume.pt`, `predictions.tsv`, notebook tải về kèm output (xem `AGENTS.md`).
- **Đạt sở hữu `PREDICT_kaggle.ipynb` tuần này** (file nộp 3 seed, `week9.md` mục 3.1). Cương chạy trên bản copy trên Kaggle và ghi cấu hình đã đổi vào report; chỉ sửa file trong repo sau khi PR của Đạt merge, tránh xung đột.

## 5. Nếu run lỗi hoặc không kịp

Không tự hạ recipe. Ghi vào report: run nào, lỗi, giờ GPU còn lại. Khang quyết định (theo `week8.md` mục 3.4: có thể hạ cấu hình đó xuống 2 seed và ghi vào `recipe_final.md` mục 5). Khi đó phần tích hợp chỉ làm với số seed đã có và ghi rõ.

## 6. Nộp việc

Branch `cuong-week9` tách từ `main` sau khi pull. Chỉ commit: `reports/week9/Cuong.md` (≤ 1 trang theo mẫu `week6.md` mục 4), `handoff/week9/cuong.md`, `scripts/week9/cuong/` nếu có script, và cập nhật `docs/IMPLEMENTATION_REPORT.tex` (xem `AGENTS.md`). Mở PR, **Khang merge**.
