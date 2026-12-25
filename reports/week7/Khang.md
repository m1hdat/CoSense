# Report tuần 7: Khang · trung bình 3 seed, khung tổng duyệt

**Kết luận 1 dòng:** ô trung bình 3 seed đã vào `PREDICT_kaggle.ipynb` và qua test model giả; tổng duyệt và so mean/seed trên dev **chưa chạy** vì chưa có checkpoint 12 run cuối.

| Việc | Trạng thái |
|---|---|
| File nộp = trung bình 3 seed (ô notebook) | Có code; test cục bộ đạt; chưa chạy trên Kaggle |
| So mean với một seed trên dev | Code có (`DEV_LABELED_PATH`); chưa có số |
| `plan/rehearsal_1.md` | Khung, chưa có thời gian/lỗi thật |
| Biên bản G3 | Chưa họp, chưa có |
| Nộp thử CodaBench | Chưa; format và luật nộp vẫn "chưa xác nhận" |

Bug/vướng: `PREDICT_kaggle.ipynb` nhúng bản `predict_io` cũ hơn `scripts/week7/dat/predict_io.py` (thiếu `expected_backbone`, `allow_smoke`); ô mới chỉ dùng tham số cơ bản nên chạy được với cả hai. Test: `pytest tests/test_week7_khang.py tests/test_predict_notebook.py tests/test_notebooks.py` 10 passed.

Giờ GPU đã dùng: 0 · Giờ làm tay: chưa ghi
