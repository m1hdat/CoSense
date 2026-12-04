# Tuần 5, Đạt: test không gold và file nộp NN/PV

- **Đã làm:** chiếu đúng các cột features của historical frozen test thành hai TSV không gold/Std (không đọc/parse cột điểm để suy luận hoặc chấm). Tạo hai notebook đường dẫn trống, kiểm hash input để chặn nhầm dev/bundle; inference thật B2 seed43 trên toàn test NN/PV ở CPU. Hai TSV submission qua validator, không thiếu ID. Các hàm chấm điểm bị vô hiệu hóa trong local runner; không có test metrics.
- **Kaggle:** tuần 5 chưa chạy; dùng lại Dataset checkpoint NN/PV tuần 4, không train lại. Input và output của Kaggle chưa được coi là đã đạt từ bằng chứng CPU.
- **Kết luận:** local rehearsal đạt cho cả hai task; còn hai lượt inference Kaggle để lấy output/thời gian GPU và saved version. ([report](../../reports/week5/Dat.md))
- **Còn dở:** GPU replay, fixed-version links, Sheet và Khang review PR; chưa nộp CodaBench. Hai bundle cũ/mới không trộn. Branch `mdat-week5` đã push và kiểm remote; chưa tạo được draft PR vì GitHub connector trả 403 `Resource not accessible by integration`, máy không có `gh`. [Mở PR từ branch](https://github.com/m1hdat/CoSense/compare/main...mdat-week5?expand=1); giữ draft trong khi chờ output Kaggle/review.

## Chạy trên Kaggle: đúng hai notebook

1. [01 PREDICT NN TEST](../../scripts/week5/dat/01_PREDICT_NN_TEST_B2_seed43.ipynb): Add Input `cosense-outputs-nn` đã có, cùng Dataset input test tuần 5 mới.
2. [02 PREDICT PV TEST](../../scripts/week5/dat/02_PREDICT_PV_TEST_B2_seed43.ipynb): Add Input `cosense-outputs-pv` đã có, cùng Dataset input test tuần 5 mới.

Tạo một Dataset **Private** từ `results/week5_dat/week5_test_inputs.zip` (hai TSV + manifest, không có model/gold). Hoặc upload riêng `results/week5_dat/kaggle_inputs/nn_test_unlabeled.tsv`, `pv_test_unlabeled.tsv`, `INPUT_MANIFEST.json`. Không dùng TSV dev tuần 4. Hai model B2 seed43 cũ vẫn dùng nguyên, không cần upload lại.

Trong mỗi notebook, chỉ điền `MODEL_PATH` và `INPUT_PATH` ở ô code đầu. MODEL_PATH là thư mục `models_seeds43_44` của đúng Dataset NN/PV (hoặc đúng ZIP/thư mục checkpoint); INPUT_PATH là FILE `nn_test_unlabeled.tsv` hoặc `pv_test_unlabeled.tsv`. Task/prefix/seed/output đã chốt. Hash kiểm input phải đạt; không bỏ guard nếu sai file. Bật T4 + Internet rồi Save Version → Save & Run All. Notebook không train và không chấm test.

Xong khi có `WEEK5_TEST_REHEARSAL_READY`. Mỗi notebook xuất sẵn một ZIP nhỏ `week5_predict_{task}_test_b2_seed43.zip`, chứa `en-{task}-pred.tsv`, `predictions.tsv`, `PREDICT_MANIFEST.json`; không gói weights. Tải hai ZIP và giữ hai link saved version để hoàn tất report GPU. Không nộp các file rehearsal lên CodaBench khi chưa yêu cầu.

## Chạy lại local và tái tạo input

Từ worktree này, với reference root chứa frozen legacy data/checkpoint (NN504/PV231 dev, NN507/PV236 test):

```powershell
python -X utf8 scripts/week5/dat/prepare_week5.py --reference-root <legacy-reference> --output results/week5_dat/kaggle_inputs_new
python -X utf8 scripts/week5/dat/verify_week5.py --reference-root <legacy-reference> --inputs results/week5_dat/kaggle_inputs_new --output results/week5_dat/local_recheck
python -X utf8 -m pytest -q
```

Reference cần `data/train/`, `data/splits/` của bundle lịch sử và hai model ZIP gọn `results/week4_dat/kaggle_inputs/{NN,PV}_B2_seed43_model.zip`. Generator không chọn cột gold/Std, không in context/điểm và không sinh metric test; local runner đọc input không gold rồi kiểm ID/order/finite/format. Không dùng bundle main mới NN505/PV236 dev.

Private outputs nằm ở `results/week5_dat/local_rehearsal/`, gồm hai output ZIP theo task và `week5_submission_rehearsal.zip` với hai file TSV ở root. Chỉ metadata tổng hợp và source-only notebooks nằm trong Git. Test: 37 passed, 3 lỗi baseline đã xác minh tuần 4; hai test guard input mới đạt. PDF chưa build vì không có TeX engine.
