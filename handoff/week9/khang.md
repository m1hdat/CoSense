# Tuần 9, Khang: plan tuần 9 (Khang + Cương + Đạt)

- **Đã làm:** viết [plan/week9.md](../../plan/week9.md): Đạt làm file nộp 3 seed (PREDICT), Khang tổng duyệt lần 1 và chọn bài nộp, Cương phân tích theo nhóm và bài báo; branch `<tên>-week9`, hạn 20:00 Chủ Nhật 27/12. Chưa chạy gì.
- **Kaggle:** không có run.
- **Kết luận:** plan sẵn sàng; chưa có report tuần 9 ([report](../../reports/week9/Khang.md), chưa có).
- **Còn dở:** phụ thuộc tuần 8 đủ 12 run; Cương và Đạt xác nhận phần việc; hạn Đạt 14:00 27/12 là đề xuất.

- **26/12, khung việc Khang:** tạo [plan/candidates.md](../../plan/candidates.md) (số dev 4 run của Khang, chọn chính/dự phòng để trống) và [reports/week9/Khang.md](../../reports/week9/Khang.md) (trạng thái từng việc). Tổng duyệt **chưa chạy**: checkpoint ở Kaggle, data không có trong repo.
- **Kết luận:** chưa chọn được bài nộp, mới có 4/12 run ([report](../../reports/week9/Khang.md)).
- **Còn dở/bước tiếp:** chạy PREDICT dev không gold trên Kaggle, điền `rehearsal_1.md`; điền `candidates.md` khi đủ run; xác nhận khóa code 05/01 ở G3 bù.
- **26/12, script tạo input không gold + chấm:** [scripts/week9/khang/REHEARSAL_DATA_kaggle.ipynb](../../scripts/week9/khang/REHEARSAL_DATA_kaggle.ipynb) (`make` sinh `{nn,pv}_{dev,test}_unlabeled.tsv` và `_gold.tsv` từ bundle + manifest; `score` tính Spearman/RMSE của file dự đoán). Test với dữ liệu giả: `python -m pytest -q tests/test_week9_khang.py` (1 passed). **Chưa chạy trên bundle thật hay trên Kaggle.**
- **Chạy lại:** upload notebook lên Kaggle, Add Input bundle, chạy cell 1–3 (sinh input), sau PREDICT điền đường dẫn vào cell 4 để chấm.
- **27/12, [plan/candidates.md](../../plan/candidates.md):** điền bảng dev B1/B2 seed 42/43/44 từ report tuần 8/9 và đề xuất chọn (NN và PV: B2 mean 3 seed chính, B2 seed 43 dự phòng). Chưa có CI B2 − B1; PV mean không vượt seed 43 về ρ. Đề xuất, chờ G3 bù xác nhận. Chưa chạy lại gì.
- **29/12, PREDICT dev và thử B1+B2:** PREDICT dev chạy được trên Kaggle ([notebook Kaggle](https://www.kaggle.com/code/thaonguyencute/predict), chưa đối chiếu version và output qua link). [compare_b1b2.py](../../scripts/week9/khang/compare_b1b2.py): PV trung bình B1+B2 không hơn B2; NN mới so trên BERT, chưa so trên DeBERTa. Giữ hệ B2 ([report](../../reports/week9/Khang.md) chưa ghi mục này).
- **Chạy lại:** `.venv/Scripts/python -X utf8 scripts/week9/khang/compare_b1b2.py` (cần results ZIP trong `results/`).
- **Còn dở/bước tiếp:** muốn thử NN thì cần dev predictions DeBERTa B1/B2 seed 42/43/44.
