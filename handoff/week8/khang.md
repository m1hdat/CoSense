# Tuần 8, Khang: plan tuần 8 (Khang + Cương + Đạt)

- **Đã làm:** viết [plan/week8.md](../../plan/week8.md): chia 12 run cuối cho Khang, Cương, Đạt (mỗi người 4 run: 2 NN DeBERTa + 2 PV BERT; Đạt chạy seed 44 và PREDICT; Cương làm bảng test), hạn 20:00 26/12. Chưa chạy gì.
- **Kaggle:** không có run.
- **Kết luận:** plan sẵn sàng để ba người nhận việc; chưa có report tuần 8 ([report](../../reports/week8/Khang.md), chưa có).
- **Còn dở:** Cương và Đạt xác nhận phần việc và hạn; thời gian chạy DeBERTa chưa có số, 15:00 ngày 26/12 là ước lượng; tổng duyệt, Overleaf và khóa code dời sang tuần 9 ở mục 6 của plan. Bước tiếp: Khang chạy lại smoke `NN_DeBERTaV3_B1_seed42_kaggle.ipynb` tối 25/12.

- **25/12, notebook 4 run của Khang:** sinh bốn notebook trong [scripts/week8/khang/notebooks/](../../scripts/week8/khang/notebooks/) (NN B2 DeBERTa seed 42, 43; PV B1 BERT seed 42, 43), `SMOKE=False`, `EVALUATE_LOCAL_TEST=True`. Notebook NN B2 DeBERTa gốc có ba guard chặn internal test và cố định `evaluate_test=False`, nên không chạy được 12 run cuối chỉ bằng cách đổi cờ; bản FINAL đã bỏ guard và truyền cờ vào `train`. Chưa chạy trên Kaggle; test chỉ kiểm cấu hình và cú pháp. Notebook gốc `NN_DeBERTaV3_B1_seed42_kaggle.ipynb` thì không có vấn đề này.
- **Chạy lại:** `python -X utf8 scripts/week8/khang/build_final_notebooks.py`; `python -m pytest -q tests/test_week8_khang.py`.

- **26/12, 4 run đã chạy xong trên Kaggle** (bảng link và số dev ở [reports/week8/Khang.md](../../reports/week8/Khang.md)): NN B2 DeBERTa seed 42, 43 ([42](https://www.kaggle.com/code/thaonguyencute/nn-deberta-v3-b2-seed-42), [43](https://www.kaggle.com/code/thaonguyencute/nn-deberta-v3-b2-seed-43)); PV B1 BERT seed 42, 43 ([42](https://www.kaggle.com/code/thaonguyencute/cosense-pv-b1-seed-42), [43](https://www.kaggle.com/code/thaonguyencute/cosense-pv-b1-seed-43)). Số Version, GPU, số phút chưa ghi.
- **Kết luận:** dev NN B2 HeadAvg ρ 0,670/0,677, PV B1 ρ 0,387/0,346 (seed 42/43); chưa có số internal test ([report](../../reports/week8/Khang.md)).
- **Còn dở:** ghi Version/GPU/phút vào report; tải ZIP vào `results/` và Drive chung, điền sheet experiments; đối chiếu số với `metrics.json` và kiểm `evaluate_test=true` trong `run_metadata.json`; Codabench 17971, `task_facts.md`, email BTC (hạn 26/12); mở PR `khang/week8` (hạn 20:00 26/12).

- **28/12, kiểm 4 run và gộp đủ 12 run:** nhận ZIP nhỏ (metrics, metadata, results bundle dev/test) của cả 4 run; config, manifest, ID và ρ/RMSE đều khớp. Kết luận: 12/12 run đã có số dev và test ([report](../../reports/week8/Khang.md)). Thay cho các dòng "còn dở" ngày 26/12 về ZIP, `metrics.json` và `evaluate_test`.
- **Còn dở:** CI B2−B1 (cần results ZIP của Cương và Đạt, raw data); link `scriptVersionId`; Drive và sheet; Codabench, `task_facts.md`, email BTC.
- **Chạy lại:** giải nén ZIP nhỏ rồi `python scripts/week8/khang/summarize_final_runs.py <thư mục>`.
