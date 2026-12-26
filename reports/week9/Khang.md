# Report tuần 9: Khang · tổng duyệt lần 1 và chọn bài nộp

**Kết luận 1 dòng:** mới có khung (`plan/candidates.md`, `plan/rehearsal_1.md`); tổng duyệt **chưa chạy** vì checkpoint nằm trên Kaggle và dữ liệu không có trong repo; chưa chọn bài nộp vì mới có 4 trong 12 run.

| Việc (plan/week9.md mục 3.2) | Trạng thái |
|---|---|
| 1. "Test giả" bỏ gold | Chưa làm (cần data trên Kaggle; `run_unlabeled_prediction` từ chối input còn cột gold) |
| 2. Input không gold → file nộp NN, PV, `validate_submission` | Chưa chạy; code có sẵn (`PREDICT_kaggle.ipynb`) |
| 3. `plan/rehearsal_1.md` | Khung, chưa có thời gian/lỗi thật |
| 4. `plan/candidates.md` | Khung + số dev 4 run của Khang; còn thiếu B1 NN, B2 PV, seed 44, CI |
| 5. Khóa code 05/01, chia việc 28/12–05/01 | Chưa xác nhận (chờ G3 bù) |

Bug/vướng: phụ thuộc 8 run của Cương, Đạt; Codabench và format file nộp vẫn "chưa xác nhận" (`task_facts.md`), nên chưa biết có nộp thử được không.

Việc tiếp: trên Kaggle chạy PREDICT với `nn_dev_unlabeled.tsv`/`pv_dev_unlabeled.tsv` (checkpoint seed 42, 43 của Khang), ghi giờ và lỗi vào `rehearsal_1.md`.
