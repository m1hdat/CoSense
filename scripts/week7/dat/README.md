# Week 7 — preparation, chưa khóa recipe

| Notebook | Số full run khi recipe đã khóa |
|---|---:|
| `01_NN_B1_FINAL_week7.ipynb` | seeds42/43/44 — 3 |
| `02_NN_B2_FINAL_week7.ipynb` | seeds42/43/44 — 3 |
| `03_PV_B1_FINAL_week7.ipynb` | seeds42/43/44 — 3 |
| `04_PV_B2_FINAL_week7.ipynb` | seeds42/43/44 — 3 |
| `05_PREDICT_REPLAY_week7.ipynb` | replay/inference, không train |

## Chuẩn bị và smoke ngay

Import bốn notebook train độc lập; Add Input `minhdat27/cosense-data`, GPU + Internet. `DATA_ROOT=/kaggle/input/datasets/minhdat27/cosense-data` đặt sẵn. Bản preparation mặc định `SMOKE=True`, `PROVISIONAL_FAMILY='BERT'`, chỉ train/dev 16 dòng, không mở internal test. Có thể chọn `RoBERTa` hoặc `DeBERTaV3` để smoke sau khi backbone dự kiến đã rõ. BERT mặc định chỉ là cấu hình chạy thử, không phải quyết định backbone cuối.

DeBERTa dùng các numerical guards của pilot trên main: encoder master weights FP32, pooled representation theo dtype của head, finite-prediction check và sentencepiece. Chưa có GPU runtime cho các template mới, đặc biệt DeBERTa B1; smoke đạt trước khi full.

## Điều kiện full — không tự điền đồng thuận

Kế hoạch tuần 7 yêu cầu `plan/recipe_final.md` đã merge. Hiện chưa có bằng chứng việc này hoàn tất. File `recipe_final.template.json` có `status=pending`, backbone/commit/approvals chưa điền; **đây không phải recipe đã được duyệt**.

Sau khi nhóm khóa recipe và merge, chuyển đúng quyết định sang `recipe_final.json`: commit thực tế, bốn approval thực tế, backbone/revision cho từng task, params, split hash. Upload file đó thành Input private riêng và đặt `RECIPE_PATH` bằng Copy file path thực tế. Gate chỉ kiểm metadata được cung cấp, **không tự xác minh GitHub merge/approval**; người chuẩn bị file phải đối chiếu PR/recipe thật.

Template hash ghi đúng bundle 504/231 người dùng hiện chọn. Nếu nhóm quyết định bundle khác, tạo lại hash từ manifest đúng và attach Dataset tương ứng; không sửa ID hoặc số dòng để vượt guard. Đây là quyết định nhóm chưa xác nhận, không phải mặc định chấp thuận split 504/231.

Sau đó đặt `SMOKE=False`, chọn SEED 42/43/44. Gate dừng nếu recipe thiếu/pending, thiếu approvals/commit, revision/params không hỗ trợ hoặc manifest khác recipe. Full train theo train split, chọn checkpoint theo dev; chỉ full đã qua gate mới đánh giá internal test. Không chọn seed/backbone theo điểm test, không refit. Nếu recipe đổi head/loss/params ngoài template, dừng và sửa/review notebook trước.

Mỗi saved version chạy một seed; tổng 12 full run, không phải 12 notebook. Có thể reuse run cũ chỉ khi toàn bộ recipe/split/artifact thật sự khớp và được nhóm chấp thuận. Lưu best.pt, tokenizer/config, results và link saved version; không cần resume.pt cho inference.

## PREDICT/replay

Chạy notebook 05 một lần cho NN và một lần cho PV. Điền `MODEL_PATH`, `RESULTS_PATH`, TASK/MODEL/SEED. Input checkpoint phải là file của bạn; không load model không rõ nguồn. `MODEL_PREFIX=None` tự tìm một best.pt; combined ZIP có nhiều model thì điền prefix đúng. Đặt `EXPECTED_BACKBONE` theo recipe để kiểm tra rõ backbone.

- `MODE='replay_dev'`: tự tạo feature-only dev từ Dataset, không đưa gold/Std vào input inference; reference phải cùng split/task/model/seed/config. So dự đoán đến 4 chữ số và fallback từng dòng. Dừng nếu khác; không gọi test scorer.
- `MODE='unlabeled'`: điền INPUT_PATH bằng TSV không gold/Std, xuất `en-<task>-pred.tsv` và manifest. Không tự nộp CodaBench.
- Mặc định từ chối smoke checkpoint/reference. Chỉ bật `ALLOW_SMOKE_CHECKPOINT=True` cho smoke replay được ghi nhãn rõ; không tính đó là full dev replay.

Đây là predictor một checkpoint/seed; trung bình ba seed/tổng duyệt là phần Khang theo plan, không tự chọn model hay ensemble ở đây.

## Kiểm tra local

```powershell
python -X utf8 scripts/week7/dat/build_notebooks.py
python -X utf8 -m pytest -q tests/test_week7_dat_notebooks.py
```

Tests kiểm gate recipe, split, template syntax và replay ID/prediction/fallback. Chưa chứng minh training/inference trên GPU; chưa có 12 final run hay điểm test chính thức.
