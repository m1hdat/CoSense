# Week 6 — Đạt

## Trạng thái đã xác minh

- Ba cặp smoke results/complete ZIP đã khớp kích thước, SHA do người dùng cung cấp, CRC, inventory, results nhúng, ID/gold/context và metrics tính lại. Mỗi run chỉ dùng 16 train + 16 dev, một epoch; internal test không được load. Không dùng điểm smoke để chọn model.
- Bốn full run BERT B2 NN/PV seed43/44 đã có trước đó được kiểm tra lại: đúng cấu hình, manifest 504/231, toàn bộ dev predictions và checkpoint hashes. Có thể tái sử dụng trên bundle người dùng đã chọn; không phải run mới thực hiện trong task này.
- Ngày 14/12: nhận thêm ba cặp full ZIP BERT NN/PV seed43 và RoBERTa NN seed42. Các cặp đã qua hash/CRC/inventory, reference dữ liệu và metrics; PV bản tải `(1)` trùng hash. Hai BERT seed43 có dự đoán trùng bản đã lưu, không tính là seed độc lập mới.
- Hiện đủ **5/7 cấu hình full** trên bundle người dùng chọn; còn **RoBERTa NN B2 full seed43/44**, link saved version và đồng thuận split trong nhóm. Kế hoạch nhóm đang ghi 505/236; chưa hoàn thành checklist theo split đó.
- Không chạy lại bốn full BERT chỉ để đổi tên output. Không trộn số 504/231 với 505/236.

## Notebook và Input

| Notebook | Full seeds | Việc tiếp theo trên bundle hiện tại |
|---|---|---|
| `01_BERT_B2_NN_week6.ipynb` | 43,44 | Đã có run cũ tái sử dụng được |
| `02_BERT_B2_PV_week6.ipynb` | 43,44 | Đã có run cũ tái sử dụng được |
| `03_RoBERTa_B2_NN_week6.ipynb` | 42,43,44 | Seed42 đã kiểm; còn seed43 và seed44 |

`DATA_ROOT=/kaggle/input/datasets/minhdat27/cosense-data` đã đặt sẵn. Giữ Dataset hiện tại NN3490/dev504, PV1567/dev231 theo yêu cầu người dùng; không sửa hay chia lại manifest.

Ba cấu hình đã qua smoke nên bản notebook giao lần này mặc định **`SMOKE=False`**. Bật GPU + Internet, chọn SEED, Save Version → Save & Run All. Full config khôi phục epochs=8, không giữ smoke_rows=16. `EVALUATE_LOCAL_TEST=False`, `RESUME=None`.

Khi `OUTPUTS_READY`, mở Output của đúng saved version; tải results/model/ARTIFACTS và ghi link version, GPU, packages. Chỉ metadata/source nằm trong Git; ZIP, checkpoint và câu dữ liệu giữ ngoài Git. Smoke checkpoint chưa strict-load/inference trong task audit này.

## Tái kiểm tra

Từ root của worktree, `--reference-root` trỏ tới checkout chứa bundle lịch sử và kết quả đã lưu:

```powershell
python -X utf8 scripts/week6/dat/check_smoke_outputs.py --downloads C:/Users/Dell/Downloads --reference-root <reference-root>
python -X utf8 scripts/week6/dat/check_existing_full_runs.py --reference-root <reference-root>
python -X utf8 scripts/week6/dat/check_full_outputs.py --downloads C:/Users/Dell/Downloads --reference-root <reference-root>
python -X utf8 -m pytest -q
```

`SMOKE_VERIFICATION.json`, `EXISTING_FULL_VERIFICATION.json` và `FULL_VERIFICATION.json` chỉ ghi số, metadata và hash; không chứa câu dữ liệu. Checkpoint full mới đã kiểm archive nhưng chưa strict-load/inference trong task này. Giữ các ZIP gốc ngoài Git; không ghi đè kết quả cũ.
