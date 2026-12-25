# Tuần 7, Khang: ô trung bình 3 seed trong PREDICT, khung tổng duyệt

- **Đã làm (25/12):** thêm ô "Trung bình điểm nhiều seed" vào [notebooks/PREDICT_kaggle.ipynb](../../notebooks/PREDICT_kaggle.ipynb): chạy từng seed bằng `run_unlabeled_prediction`, lấy trung bình cột `pred_*`, ghi `en-<task>-pred.tsv` qua `write_submission` (có `validate_submission`), in fallback từng seed và, nếu điền `DEV_LABELED_PATH`, Spearman/RMSE của từng seed so với mean. Nguồn ô: [scripts/week7/khang/](../../scripts/week7/khang/). Viết khung [plan/rehearsal_1.md](../../plan/rehearsal_1.md).
- **Kaggle:** không có run. Ô mới **chưa chạy trên Kaggle**: chỉ test cục bộ bằng model giả (`tests/test_week7_khang.py`: mean đúng, file nộp hợp lệ, từ chối ID lệch thứ tự).
- **Kết luận:** code trung bình sẵn sàng; chưa có số dev nào cho "mean so với một seed", `rehearsal_1.md` chưa có thời gian/lỗi thật, chưa có biên bản G3 (chưa họp). Chưa có report đầy đủ: [report](../../reports/week7/Khang.md) chỉ ghi việc trên.
- **Cần GPU:** không train. Chỉ inference với 3 checkpoint mỗi task; ước lượng chưa đo, DeBERTa nặng hơn BERT. GPU T4 trên Kaggle đủ; CPU chưa thử.
- **Còn dở:** chờ 12 run cuối (week8) có `best.pt`; chạy ô ensemble NN và PV trên dev; điền `rehearsal_1.md`; Codabench/email BTC (week8 3.1); họp G3. Smoke B1 DeBERTa NN bản repo vẫn chưa chạy lại.

## Chạy lại

Rebuild ô: `python -X utf8 scripts/week7/khang/build_predict_ensemble.py`. Test: `PYTHONUTF8=1 python -m pytest -q tests/test_week7_khang.py`. Trên Kaggle: mở `PREDICT_kaggle.ipynb`, điền `MODEL_PATH`/`INPUT_PATH` (ô đầu), rồi `SEED_MODEL_PATHS` ở ô ensemble; `TASK='pv'` cho PV.
