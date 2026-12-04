# Tuần 5, Đạt: test không gold và file nộp NN/PV

- **Đã làm:** tạo input historical test không gold/Std và kiểm cả CPU rehearsal lẫn hai ZIP GPU người dùng gửi. CRC, input/output hash, task/model/seed, môi trường, ID/order, số cột và số hữu hạn đều đạt; đã tạo ZIP gộp submission từ hai output GPU. Không chấm điểm test hoặc nộp CodaBench.
- **Kaggle:** [NN TEST](https://www.kaggle.com/code/jamel27/01-predict-nn-test-b2-seed43), [PV TEST](https://www.kaggle.com/code/jamel27/01-predict-pv-test-b2-seed43). Hai ZIP output xác nhận NN507/PV236, Tesla T4, 0 ID thiếu. Link do người dùng cung cấp, chưa có `scriptVersionId`; chưa xác minh web trực tiếp.
- **Kết luận:** đã hoàn tất phần notebook/artifact tuần 5 cho cả hai task; không cần chạy thêm. ([report](../../reports/week5/Dat.md))
- **Còn dở bên ngoài phần chạy:** fixed-version links và Khang review PR; Drive/Sheet do người dùng tự cập nhật, agent không sửa. Hai bundle cũ/mới không trộn. Branch `mdat-week5` push riêng; chưa có PR vì connector đã trả 403 `Resource not accessible by integration`, máy không có `gh`. [Mở PR từ branch](https://github.com/m1hdat/CoSense/compare/main...mdat-week5?expand=1).

## Chạy trên Kaggle: đúng hai notebook

1. [01 PREDICT NN TEST](../../scripts/week5/dat/01_PREDICT_NN_TEST_B2_seed43.ipynb): Add Input `cosense-outputs-nn` đã có, cùng Dataset input test tuần 5 mới.
2. [02 PREDICT PV TEST](../../scripts/week5/dat/02_PREDICT_PV_TEST_B2_seed43.ipynb): Add Input `cosense-outputs-pv` đã có, cùng Dataset input test tuần 5 mới.

Tạo một Dataset **Private** từ `results/week5_dat/week5_test_inputs.zip` (hai TSV + manifest, không có model/gold). Hoặc upload riêng `results/week5_dat/kaggle_inputs/nn_test_unlabeled.tsv`, `pv_test_unlabeled.tsv`, `INPUT_MANIFEST.json`. Không dùng TSV dev tuần 4. Hai model B2 seed43 cũ vẫn dùng nguyên, không cần upload lại.

Trong mỗi notebook, chỉ điền `MODEL_PATH` và `INPUT_PATH` ở ô code đầu. MODEL_PATH là thư mục `models_seeds43_44` của đúng Dataset NN/PV (hoặc đúng ZIP/thư mục checkpoint); INPUT_PATH là FILE `nn_test_unlabeled.tsv` hoặc `pv_test_unlabeled.tsv`. Task/prefix/seed/output đã chốt. Hash kiểm input phải đạt; không bỏ guard nếu sai file. Bật T4 + Internet rồi Save Version → Save & Run All. Notebook không train và không chấm test.

Xong khi có `WEEK5_TEST_REHEARSAL_READY`. Mỗi notebook xuất sẵn một ZIP nhỏ `week5_predict_{task}_test_b2_seed43.zip`, chứa `en-{task}-pred.tsv`, `predictions.tsv`, `PREDICT_MANIFEST.json`; không gói weights. Hai ZIP GPU hiện đã nhận và kiểm đạt; chỉ tái lập khi cần, không chạy thêm để hoàn thiện report. Không nộp các file rehearsal lên CodaBench khi chưa yêu cầu.

## Chạy lại local và tái tạo input

Từ worktree này, với reference root chứa frozen legacy data/checkpoint (NN504/PV231 dev, NN507/PV236 test):

```powershell
python -X utf8 scripts/week5/dat/prepare_week5.py --reference-root <legacy-reference> --output results/week5_dat/kaggle_inputs_new
python -X utf8 scripts/week5/dat/verify_week5.py --reference-root <legacy-reference> --inputs results/week5_dat/kaggle_inputs_new --output results/week5_dat/local_recheck
python -X utf8 -m pytest -q
```

Reference cần `data/train/`, `data/splits/` của bundle lịch sử và hai model ZIP gọn `results/week4_dat/kaggle_inputs/{NN,PV}_B2_seed43_model.zip`. Generator không chọn cột gold/Std, không in context/điểm và không sinh metric test; local runner đọc input không gold rồi kiểm ID/order/finite/format. Không dùng bundle main mới NN505/PV236 dev.

Private outputs CPU nằm ở `results/week5_dat/local_rehearsal/`. Hai ZIP GPU, files đã chia và ZIP gộp `week5_submission_rehearsal.zip` nằm ở `results/week5_dat/received_kaggle/`. Chỉ metadata tổng hợp và source-only notebooks nằm trong Git. Test: 39 passed, 3 lỗi baseline đã xác minh tuần 4; bốn case tuần 5 đều đạt. PDF chưa build vì không có TeX engine.

## Kiểm lại ZIP đã nhận, không chấm test

```powershell
python -X utf8 scripts/week5/dat/check_kaggle_outputs.py --nn-zip <nn-output.zip> --pv-zip <pv-output.zip> --reference-root <legacy-reference> --inputs <folder-input-test-khong-gold> --output results/week5_dat/received_recheck
```

Script không đọc TSV có gold; chỉ lấy ID test từ frozen manifest, input feature-only, metadata checkpoint và output. `KAGGLE_VERIFICATION.json` ghi kết quả tổng hợp/nguồn ZIP; `SAVED_VERSIONS.json` ghi URL do người dùng cung cấp. Drive không được sửa trong task này.
