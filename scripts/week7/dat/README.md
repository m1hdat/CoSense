# Week 7 — Run All, 9 full run mỗi notebook

| Notebook | Run All thực hiện |
|---|---:|
| `01_NN_B1_GRID_week7.ipynb` | BERT/RoBERTa/DeBERTa-v3 × seeds42/43/44 — 9 |
| `02_NN_B2_GRID_week7.ipynb` | Như trên, NN B2 — 9 |
| `03_PV_B1_GRID_week7.ipynb` | Như trên, PV B1 — 9 |
| `04_PV_B2_GRID_week7.ipynb` | Như trên, PV B2 — 9 |
| `05_PREDICT_REPLAY_week7.ipynb` | replay/inference, không train |

## Cách chạy — không sửa seed, không smoke

1. Thêm **`recipe_final.json` mới trong ZIP này** vào Dataset `minhdat27/cosense-data`. Không dùng file `recipe_final.template.json` cũ đang pending. Nếu đã có file cùng tên, cập nhật nội dung thay vì giữ nhiều bản.
2. Import từng notebook vào Kaggle, Add Input Dataset đã cập nhật, bật GPU và Internet. Mỗi notebook dùng một session riêng; không chạy nối cả bốn trong cùng ổ working.
3. Bấm **Save Version → Save & Run All**. Không đổi TASK/MODEL/SEED hoặc cờ smoke. Bốn file đã đặt `SMOKE=False`, test đóng, data path đúng.
4. Chờ `ALL_9_FULL_RUNS_READY`, mở Output của saved version và tải **9 file ZIP**. Nếu session bị dừng giữa chừng, chỉ những ZIP đã kiểm thành công mới là kết quả hoàn tất.

`DATA_ROOT=/kaggle/input/datasets/minhdat27/cosense-data` đã đặt sẵn. Notebook tự tìm `recipe_final.json` kể cả khi nằm trong thư mục con; không cần sửa RECIPE_PATH. Nếu chưa attach JSON, notebook dùng cấu hình embedded giống hệt. Nếu attach JSON sai/pending hoặc khác dataset, notebook dừng thay vì bỏ qua sai lệch. File 05 vẫn là PREDICT một checkpoint và không train.

## Backbone và JSON đã chốt cho thí nghiệm

JSON mới có `status=ready`, `mode=full_backbone_grid`, đủ ba checkpoint/revision và ba seed; không có approval hoặc commit giả. BERT là mốc tham chiếu NN/PV, DeBERTa-v3 là ứng viên nghiên cứu ưu tiên. [Lý do và paper gốc](BACKBONE_DECISION.md). Việc chốt cấu hình chạy không đồng nghĩa tuyên bố một backbone thắng trước khi có số liệu.

Đây là yêu cầu mở rộng thí nghiệm của người dùng: tổng36 full run, không phải12 final run đã chọn backbone trong plan cũ. Vì còn so backbone, **internal test vẫn đóng**. Không cần recipe group-approved để chạy grid dev này; không tự đánh dấu recipe cuối của nhóm đã merge. JSON được pin theo Dataset hiện tại dev504/231 và không thay dữ liệu/split.

DeBERTa dùng master weights FP32, pooled representation theo dtype của head, finite-prediction check và sentencepiece từ pilot đã audit trên main. Head/loss/LR/batch/epoch budget giữ nguyên để so trên cùng protocol. Khác tokenizer và số tham số là một phần của backbone change.

## Output và dung lượng

Ví dụ file01 xuất `NN_BERT_B1_seed42_full.zip`, seed43/44, rồi tương tự `NN_RoBERTa_B1_...` và `NN_DeBERTaV3_B1_...`: đúng9 ZIP. Các notebook khác đổi task/model theo tên file.

Mỗi ZIP có `best.pt`, tokenizer/config, encoder config, metadata/manifest, `dev/results_bundle.zip` và các bảng dev. **Không có resume.pt**: dùng được cho inference/analysis, không phải checkpoint để khôi phục optimizer training. Không cần một results ZIP riêng ngoài archive này.

Exporter ghi tạm → kiểm CRC/checksum/inventory → đổi tên ZIP → mới xóa thư mục scratch thuộc đúng run. Mỗi run kiểm dung lượng working còn ít nhất6GiB; chín ZIP tích lũy vẫn cần nhiều GB. Không giữ chín resume checkpoint cùng lúc. Các ZIP đã thành công luôn được giữ.

Chạy lại trong cùng session sẽ kiểm và bỏ qua archive đã hoàn tất đúng config/split; archive hỏng dừng, không ghi đè. Thư mục run dang dở được giữ và yêu cầu session mới hoặc phục hồi rõ ràng, không tự resume. Bảng `*_QUEUE_STATUS.json` và `*_DEV_SUMMARY.csv` ghi tiến độ/kết quả; các metadata này không tính vào9 ZIP.

## PREDICT/replay

Đã kiểm4 Dataset output version1, đủ36 full dev run. Không cần tải4–5GB mỗi bộ về máy. Trong notebook05 Add Input `minhdat27/cosense-data` và output Dataset cần replay, chọn TASK/MODEL/FAMILY/SEED; model/results folder tự tìm trong `/kaggle/input`. Mặc định NN/B2/DeBERTaV3/seed42; EXPECTED_BACKBONE tự khớp FAMILY.

Kaggle giải nén cả model ZIP và nested results_bundle.zip: file05 mới đọc trực tiếp thư mục này. MODEL_PATH cũng nhận ZIP, RESULTS_PATH nhận ZIP hoặc folder có predictions.tsv/run_metadata.json/split_manifest.json; có thể đặt rõ nếu auto-find thấy nhiều bản. Output dir có FAMILY để không đụng tên khi replay nhiều backbone. Không thay hoặc train lại4 notebook GRID.

- `MODE='replay_dev'`: tự tạo feature-only dev từ Dataset, không đưa gold/Std vào input inference; reference phải cùng split/task/model/seed/config. So dự đoán đến 4 chữ số và fallback từng dòng. Dừng nếu khác; không gọi test scorer.
- `MODE='unlabeled'`: điền INPUT_PATH bằng TSV không gold/Std, xuất `en-<task>-pred.tsv` và manifest. Không tự nộp CodaBench.
- Mặc định từ chối smoke checkpoint/reference. Chỉ bật `ALLOW_SMOKE_CHECKPOINT=True` cho smoke replay được ghi nhãn rõ; không tính đó là full dev replay.

PREDICT vẫn xử lý một checkpoint/seed, không tự chọn model hay ensemble. Grid có đủ dev results để xem số, nhưng JSON mới không bật test hoặc xác nhận mô hình cuối của nhóm.

## Kiểm tra local

```powershell
python -X utf8 scripts/week7/dat/build_notebooks.py
python -X utf8 -m pytest -q tests/test_week7_dat_notebooks.py
python -X utf8 -m pytest -q tests/test_week7_grid.py
```

Tests kiểm full grid9 job, data/config guards, low disk, giữ partial/unowned files, ZIP/checksum, skip completed và corrupt-file handling. Test CPU dùng tiny random BERT train/export/reload qua chín queue identities cho B1/B2; không phải chạy ba pretrained backbone thật hoặc bằng chứng Kaggle GPU. Chưa có kết quả36 full run mới hoặc điểm test chính thức.
