# Tuần 9, Đạt: file nộp trung bình 3 seed

- **Đã làm:** sửa [PREDICT_kaggle.ipynb](../../notebooks/PREDICT_kaggle.ipynb) để chạy NN (DeBERTa-v3) và PV (BERT), B2, seed 42/43/44, lấy trung bình, xuất `en-nn-pred.tsv`, `en-pv-pred.tsv` và `submission.zip`. Sửa lỗi float16 làm PREDICT dừng với DeBERTa. So trung bình với từng seed trên dev. Cập nhật [RUN_GUIDE mục 5](../../docs/RUN_GUIDE.md).
- **Kaggle:** Đạt đã chạy [PREDICT_3SEED_DEV_kaggle.ipynb](../../scripts/week9/dat/PREDICT_3SEED_DEV_kaggle.ipynb) trên T4, ZIP output đã kiểm đạt; chưa nhận link saved version. Dùng 6 checkpoint từ [nn-b2-output](https://www.kaggle.com/datasets/minhdat27/nn-b2-output) và [pv-b2-output](https://www.kaggle.com/datasets/jamel27/pv-b2-output) (version 1), input dev không gold.
- **Kết luận:** file nộp 3 seed đúng số dòng và ID cho cả hai task; trên dev, trung bình có RMSE thấp hơn mọi seed đơn ([report](../../reports/week9/Dat.md)).
- **Còn dở:**
  - Đạt: thêm link saved version của run T4 vào file này.
  - Khang: tổng duyệt dùng ô `INPUT_PATHS` ở đầu notebook. `SEED_MODEL_PATHS`, `TASK`, `DEV_LABELED_PATH` trong `plan/rehearsal_1.md` nay là `MODEL_PATHS` (tùy chọn), `INPUT_PATHS`, `DEV_LABELED_PATHS`.
  - Không chạy lại `scripts/week7/khang/build_predict_ensemble.py`: script đó ghi đè ô ensemble bằng bản cũ.
  - Chủ Dataset quyết định có chuyển các Dataset output tuần 7 sang riêng tư không (đang công khai, có câu và gold).

## Chạy lại

Kaggle: Add Input hai Dataset model ở trên và Dataset chứa TSV không gold, điền `INPUT_PATHS`, bật GPU, Run All.

Sau khi sửa PREDICT, sinh lại bản chạy ngay: `python -X utf8 scripts/week9/dat/build_notebook.py`

Bảng dev (cần thư mục dự đoán dev tuần 7, không có trong Git):

`python -X utf8 scripts/week9/dat/compare_dev_ensemble.py --results <thư mục output tuần 7>`

Test: `python -X utf8 -m pytest -q tests/test_week9_dat.py tests/test_week7_khang.py tests/test_predict_notebook.py`
