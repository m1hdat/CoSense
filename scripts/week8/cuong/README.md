# Tuần 8 — Cương: bốn final runs và bảng internal test

Theo [plan](../../../plan/week8.md) và [recipe đã duyệt](../../../plan/recipe_final.md). Nhánh `cuong/week8` tách từ `main`; người dùng đã bàn giao PV B2 seeds42/43, agent audit local. Không sửa notebook dùng chung hoặc script của người khác.

## 1. Chạy trên Kaggle

| Notebook trong thư mục này | Dataset | Trạng thái |
|---|---|---|
| `PV_BERT_B2_seed42_week8_kaggle.ipynb` | `minhdat27/cosense-data` | Đã nhận/kiểm dev và test ngày25/12 |
| `PV_BERT_B2_seed43_week8_kaggle.ipynb` | như trên | Đã nhận/kiểm dev và test ngày25/12 |
| `NN_DeBERTaV3_B1_seed42_week8_kaggle.ipynb` | như trên | Chờ Khang xác nhận repo smoke PASS |
| `NN_DeBERTaV3_B1_seed43_week8_kaggle.ipynb` | như trên | Chờ cùng smoke trên |

1. Với run chưa hoàn tất, import notebook riêng lên Kaggle; Add Input Dataset trên, bật **GPU + Internet**. Nếu có nhiều bundle cùng tên, đặt `DATA_ROOT` trỏ vào đúng thư mục Dataset.
2. Với NN B1: chỉ sau khi Khang xác nhận smoke **đúng bản repo** PASS, điền `NN_B1_SMOKE_SAVED_VERSION_URL` trong cell cấu hình bằng link saved version có `?scriptVersionId=...`. Link smoke 24/12 trong report Khang chưa có version ID và dùng bản khác repo, chưa đủ điều kiện của plan tuần 8. PV B2 chạy trước được.
3. Không đổi hyperparameters hoặc split. Notebook đã đặt đúng seed, `SPLIT_SEED=42`, `SMOKE=False`, `EVALUATE_LOCAL_TEST=True`, không refit, checkpoint theo dev Spearman. Guard kiểm toàn config và full manifest trước train. Bản seed43 đã sửa riêng guard seed42 của source NN B1.
4. **Save Version → Save & Run All**. Ghi GPU, tổng phút chạy, link saved version vào Sheet `experiments`. Thời gian trong training metadata không thay thế tổng thời gian notebook.
5. Giữ `best.pt`, `tokenizer/`, `encoder_config/`, `config.json` cùng nhau. Upload Drive các file này và results; **không upload `resume.pt` hoặc complete ZIP chứa nó**. Không commit dữ liệu/model/notebook có output.

Mỗi run tải ba file nhỏ (ngoài checkpoint):

- Dev: `NN_DeBERTaV3_B1_seed{42|43}_full_results.zip` hoặc `PV_B2_seed{42|43}_full_results.zip`.
- Test: cùng prefix, đuôi `_full_test_results.zip`.
- Provenance bổ sung: cùng prefix, đuôi `_full_FINAL_RUN.json`.

Exporter gốc chỉ đặt **dev** vào `_results.zip`. Test gốc ở `cosense_outputs/<run>/test/results_bundle.zip`; cell cuối tạo bản tải nhỏ riêng, không cần tải complete ZIP nhiều GB. Không đổi code train/metrics/exporter dùng chung. `delivery.json` v2 lưu tên/kích thước/fingerprint/source và ghi rõ chỉ sinh source, không có output; trạng thái thực hiện từng run lấy từ `readiness.json`.

## 2. Tổng hợp khi nhận output

Copy template **ra vùng local**, ví dụ:

```bash
mkdir -p results/week8_received
cp scripts/week8/cuong/runs.template.json results/week8_received/runs.json
```

Điền mỗi slot đã có trong `runs.json`: `dev_bundle`, `test_bundle`, `saved_version_url`; nếu đã nhận FINAL_RUN thì điền thêm `final_run_marker` để tool tự kiểm marker. Đường dẫn tính tương đối từ file JSON hoặc là đường dẫn tuyệt đối local. Slot chưa có giữ `null`. Nhận cả 12 slot từ Khang/Cương/Đạt, không chỉ bốn run của Cương. Tool đọc được trực tiếp `dev/results_bundle.zip` và `test/results_bundle.zip` của nhóm; việc notebook NN dùng chung còn guard chặn final được ghi riêng trong [review](../../../reports/week8/Cuong_review.md).

```bash
.runtime/week7-venv/bin/python scripts/week8/cuong/build_test_tables.py \
  --inputs results/week8_received/runs.json \
  --data-zip results/week5_cuong_received/cosense-data.zip \
  --output results/week8_cuong_test_v1
```

Nếu dùng môi trường khác: Python >=3.11, NumPy, pandas và SciPy theo dependencies của repo. `--data-zip` cần bundle có raw `en-nn-train.tsv` và `en-pv-train.tsv` đúng fingerprint source trong manifests. Không dùng nhãn dev/test để fit B0. Mỗi lần dùng output directory mới, không ghi đè lần cũ.

Tool kiểm CRC/layout, recipe/revision, full manifest và train/dev/test IDs, metadata/history chung giữa dev/test, best epoch theo dev Spearman, metric recomputation, ID/gold/text giữa các run và gold/text so raw source. Marker được khai báo phải khớp identity/recipe/manifest/test ZIP bytes/fingerprint. Thiếu nguồn thì ghi rõ slot, không lấy giao ID hoặc coi dev cũ là test. Một seed không có sample SD; chỉ so B2/B1 trên đúng paired seeds và ghi rõ coverage. Chưa đủ ba seed thì trạng thái partial. Link chỉ kiểm định dạng (cả host có/không `www`); xác nhận smoke PASS thực, mở saved version, kiểm checkpoint và cập nhật Drive/Sheet làm riêng. Audit không chứng nhận nghiệm thu tuần8 chỉ từ đủ bảng số.

Output gồm `AUDIT.json`, snapshot `PROTOCOL.json`, `per_seed_metrics.csv`, `dev_summary_metrics.csv`, `test_summary_metrics.csv`, comparison JSON/CSV và `results.md`. Renderer tự sinh bảng từng seed và nguồn run; không cần ghép thủ công bảng số hoặc URLs. Khi chưa có run, chỉ sinh audit/protocol/trạng thái, **không sinh bảng số giả hoặc tính bootstrap**.

CI mặc định: 10.000 paired expression draws, RNG42, percentile95, conditional trên các fitted seeds; exploratory/unadjusted. Markdown trình bày hiệu **B2 − B1** cho mọi metric. JSON/CSV giữ convention của `compare_systems`: gain Spearman = B2 − B1, gain error = B1 − B2, dương là B2 tốt hơn. Không nối predictions của ba seed để tính một metric.

Sau khi kiểm output, copy **chỉ Markdown/aggregate CSV/JSON không có câu hoặc predictions** vào reports/scripts, cập nhật [report](../../../reports/week8/Cuong.md) và [handoff](../../../handoff/week8/cuong.md). Giữ [dev tuần 7](../../../reports/week7/results.md) riêng. Không chọn lại backbone/seed/recipe từ điểm test.

## 3. Kiểm tra local

```bash
python3 scripts/week8/cuong/build_notebooks.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  .runtime/week7-venv/bin/python -m pytest -q -p no:cacheprovider scripts/week8/cuong/test_week8.py
```

Fixtures là dữ liệu giả chỉ ở thư mục test tạm, không đưa vào report thực nghiệm. Builder giữ nguyên source các cell data/model/training/metrics; chỉ thay config, thêm guard và xuất test riêng. Các test không chạy GPU hoặc tải backbone.

`pytest` mặc định của repo chỉ quét `tests/`. Để rà cả repo và tuần8, thêm `tests` vào cuối lệnh trên. [Review trước commit](../../../reports/week8/Cuong_review.md) ghi các phần cần Khang/Đạt xử lý; chưa sửa cấu hình test/pipeline chung.

## 4. Các output đã gửi trước đây

[Inventory metadata](existing_artifacts.json) ghi 10 results ZIP đã nhận trong dump và 12 ZIP dev đã tải từ Đạt. Tất cả có `actual_split_ids` chỉ train/dev; không có evaluated test. Các bộ NN B1 DeBERTa42/43 và PV B2 BERT42/43 **đã có dev**, không bị mất hoặc yêu cầu gửi lại. Tuần 8 còn cần bằng chứng test/final và saved versions theo plan. Notebook full mới là phương án chạy đúng plan; việc tận dụng checkpoint cũ để chỉ chạy test cần Khang thống nhất thay cho final runs, không tự coi dev cũ là hoàn thành tuần 8.

## 5. Bàn giao PV mới ngày25/12

Đã kiểm hai cặp dev/test PV B2 seeds42/43 và hai FINAL_RUN markers. [Nguồn, fixed URLs và kiểm chứng](received_pv_sources.json); [bảng test](../../../reports/week8/results.md). CSV tại thư mục này chỉ chứa aggregate metrics, không có câu hoặc predictions. Hai saved versions được người dùng ánh xạ vào seed; web tool chưa mở được trang, chưa strict-load best.pt hoặc xác minh Drive/Sheet. Bộ22 ZIP ở mục4 là lịch sử trước lần nhận này.

Lượt audit hiện tại:

```bash
.runtime/week7-venv/bin/python scripts/week8/cuong/build_test_tables.py \
  --inputs results/week8_pv_received_20261225/runs.json \
  --data-zip results/week5_cuong_received/cosense-data.zip \
  --output results/week8_cuong_pv_test_rerun
```

Inputs/raw ZIP là file local ngoài Git. Dùng output directory mới. Kết quả hiện tại chỉ hai seed PV B2; còn thiếu B1 test để tính B2−B1 CI và thiếu NN final runs. Giữ nguyên protocol và lựa chọn theo dev.
