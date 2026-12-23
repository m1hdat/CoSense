# Week 6 — Đạt

## Trạng thái đã xác minh

- Ba cặp smoke results/complete ZIP đã khớp kích thước, SHA do người dùng cung cấp, CRC, inventory, results nhúng, ID/gold/context và metrics tính lại. Mỗi run chỉ dùng 16 train + 16 dev, một epoch; internal test không được load. Không dùng điểm smoke để chọn model.
- Bốn full run BERT B2 NN/PV seed43/44 đã có trước đó được kiểm tra lại: đúng cấu hình, manifest 504/231, toàn bộ dev predictions và checkpoint hashes. Có thể tái sử dụng trên bundle người dùng đã chọn; không phải run mới thực hiện trong task này.
- Ngày 14/12: nhận thêm ba cặp full ZIP BERT NN/PV seed43 và RoBERTa NN seed42. Các cặp đã qua hash/CRC/inventory, reference dữ liệu và metrics; PV bản tải `(1)` trùng hash. Hai BERT seed43 có dự đoán trùng bản đã lưu, không tính là seed độc lập mới.
- Cập nhật cuối 14/12: RoBERTa NN B2 full seed43/44 đã qua full archive/data/metric audit; hiện **đủ 7/7 cấu hình full trên bundle 504/231 người dùng chọn**, không cần train thêm cho phạm vi này. Người dùng xác nhận bằng chứng đã upload Drive và không cần bổ sung link Kaggle. Agent không truy cập/xác minh upload Drive. Kế hoạch nhóm vẫn ghi 505/236; audit này không đổi protocol của nhóm.
- Không chạy lại bốn full BERT chỉ để đổi tên output. Không trộn số 504/231 với 505/236.

## Notebook và Input

| Notebook | Full seeds | Việc tiếp theo trên bundle hiện tại |
|---|---|---|
| `01_BERT_B2_NN_week6.ipynb` | 43,44 | Đã có run cũ tái sử dụng được |
| `02_BERT_B2_PV_week6.ipynb` | 43,44 | Đã có run cũ tái sử dụng được |
| `03_RoBERTa_B2_NN_week6.ipynb` | 42,43,44 | Đủ ba seed, đã audit |

`DATA_ROOT=/kaggle/input/datasets/minhdat27/cosense-data` đã đặt sẵn. Giữ Dataset hiện tại NN3490/dev504, PV1567/dev231 theo yêu cầu người dùng; không sửa hay chia lại manifest.

Ba cấu hình đã qua smoke nên bản notebook giao lần này mặc định **`SMOKE=False`**. Bật GPU + Internet, chọn SEED, Save Version → Save & Run All. Full config khôi phục epochs=8, không giữ smoke_rows=16. `EVALUATE_LOCAL_TEST=False`, `RESUME=None`.

Khi `OUTPUTS_READY`, mở Output của đúng saved version; tải results/model/ARTIFACTS và ghi link version, GPU, packages. Chỉ metadata/source nằm trong Git; ZIP, checkpoint và câu dữ liệu giữ ngoài Git. Smoke checkpoint chưa strict-load/inference trong task audit này.

## Tái kiểm tra

Từ root của worktree, `--reference-root` trỏ tới checkout chứa bundle lịch sử và kết quả đã lưu:

```powershell
python -X utf8 scripts/week6/dat/check_smoke_outputs.py --downloads C:/Users/Dell/Downloads --reference-root <reference-root>
python -X utf8 scripts/week6/dat/check_existing_full_runs.py --reference-root <reference-root>
python -X utf8 scripts/week6/dat/check_full_outputs.py --downloads C:/Users/Dell/Downloads --reference-root <reference-root>
python -X utf8 scripts/week6/dat/summarize_roberta_nn.py --downloads C:/Users/Dell/Downloads --reference-root <reference-root>
python -X utf8 -m pytest -q
```

`SMOKE_VERIFICATION.json`, `EXISTING_FULL_VERIFICATION.json` và `FULL_VERIFICATION.json` chỉ ghi số, metadata và hash; không chứa câu dữ liệu. Checkpoint full mới đã kiểm archive nhưng chưa strict-load/inference trong task này. Giữ các ZIP gốc ngoài Git; không ghi đè kết quả cũ.

## Kết luận backbone NN

So cùng dev504, ba seed, cấu hình ngoài backbone và môi trường khớp; BERT seed42 dùng bản envmatch của tuần4. RoBERTa modifier mean0,5101 so với BERT0,4676, nhưng head mean0,5492 so với0,5816. Gain modifier âm ở seed42, gain head âm ở43/44: không đạt điều kiện Spearman tăng cả ba seed, nên không có bằng chứng đổi backbone theo rule đang dùng. Không tính CI hoặc dùng test để chọn recipe. Bảng nguồn: `NN_BACKBONE_RUNS.csv`, summary `NN_BACKBONE_SUMMARY.json`.

Bằng chứng Drive do người dùng tự upload và xác nhận. Agent chỉ push source/report/metadata; ZIP/model/predictions chứa context vẫn ngoài Git, không gửi cho người khác trong task này.
