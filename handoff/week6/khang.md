# Tuần 6, Khang: plan tuần 6 và 7

- **Đã làm:** viết lại `plan/week6.md` và thêm `plan/week7.md` (branch `plans`, commit local, chưa push). Tuần 6: thống nhất split 505/236, so RoBERTa và DeBERTa-v3 với mốc BERT (3 seed), bỏ vòng quét `lr` và các thử nghiệm khác, khóa recipe 15/12. Tuần 7: 12 run cuối, tổng duyệt lần 1 (G3). Không chạy gì mới.
- **Kaggle:** không có run.
- **Kết luận:** backbone chưa chốt. Chưa có report tuần 6.
- **23/12:** viết nháp `plan/recipe_final.md` (Khang đã chọn split 504/231 và duyệt backbone NN DeBERTa, PV BERT).
- **Còn dở:** push branch `plans` và báo Cương, Đạt, Phát; phân việc trong plan là đề xuất, nhóm chưa xác nhận; `compare_systems` chưa có trên origin.
- **23/12:** recipe do Khang duyệt, không cần người khác. Viết [report](../../reports/week6/Khang.md) (review Cương, fallback/truncation) và `handoff/week6/phat.md` hộ Phát; thêm review vào `handoff/week6/cuong.md`. Còn dở: `task_facts.md`, smoke B1 DeBERTa NN.
- **24/12, smoke B1 DeBERTa NN seed 42:** chạy xong trên Kaggle T4, không lỗi, `OUTPUTS_READY`. [Notebook](https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn) ([saved version](https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn?scriptVersionId=387345505), Khang cung cấp 25/12; đối chiếu file đã tải: đây là bản cũ, không phải bản trong repo (bản repo thêm guard dtype và tên file xuất)). 16 dòng train/dev, 1 epoch, 6,41 s train; số Spearman/RMSE của smoke không có ý nghĩa. Chi tiết ở [report mục 6](../../reports/week6/Khang.md). Chưa đối chiếu fallback B1 với B2; chưa chạy PV.
- **Notebook vào repo:** [notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb](../../notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb), sinh bằng [scripts/week6/khang/build_nn_deberta_b1_notebook.py](../../scripts/week6/khang/build_nn_deberta_b1_notebook.py) từ `NN_B1_kaggle.ipynb`. Khác bản đã smoke: thêm guard dtype như B2 DeBERTa và tên file xuất có `DeBERTaV3` (cell kiểm tra khớp cell xuất). **Bản này chưa chạy trên Kaggle**; mặc định `SMOKE=True`.
- **24/12:** Khang quyết định chỉ cần Khang duyệt `recipe_final.md`; đã sửa `plan/week6.md`, `plan/KeHoach_SemEval2027_Task5.md`, `plan/recipe_final.md` cho khớp. `task_facts.md` đủ mục (kiểm ngày 22/12); phần luật Codabench vẫn "chưa xác nhận".
- **Bước tiếp:** chạy lại smoke bằng notebook trong repo (~2,5 phút) để xác nhận, lấy link saved version, rồi báo Đạt chạy 12 run cuối.

## Chạy lại

Rebuild notebook: `python -X utf8 scripts/week6/khang/build_nn_deberta_b1_notebook.py`. Test: `PYTHONUTF8=1 python -m pytest -q tests/test_week6_khang.py`.
