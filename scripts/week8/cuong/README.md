# Tuần 8 — Cương

Cả4 run NN B1 DeBERTa-v3/PV B2 BERT seeds42/43 đã có dev/test results đạt audit. [Report và saved versions](../../../reports/week8/Cuong.md), [việc còn dở](../../../handoff/week8/cuong.md). Không cần train lại.

## Các file trong thư mục

- **4 notebooks:** source Kaggle để tái lập, không chứa output.
- **2 scripts:** `build_notebooks.py` sinh source; `build_test_tables.py` kiểm results và tổng hợp bảng/CI.
- **`test_week8.py`:** kiểm recipe, config, pairing, metric và bảo toàn metadata khi sinh lại notebook.
- **`protocol.json`, `runs.template.json`:** quy tắc đã khóa và mẫu registry12 nguồn.
- **`artifacts.json`:** một hồ sơ duy nhất cho delivery, validation basis NN, receipts NN/PV, audit dữ liệu và kết quả kiểm tra. Trạng thái công việc nằm ở report/handoff.
- **3 CSV:** per-seed metrics, dev summary và test summary; không chứa câu/predictions. [Bảng đọc được](../../../reports/week8/results.md).

## Nhận thêm kết quả

Copy `runs.template.json` ra thư mục local, điền dev/test ZIP và saved-version URL có `scriptVersionId`, thêm `final_run_marker` nếu có; slot thiếu giữ `null`. Registry4 nguồn hiện ở `results/week8_cuong_received_20261226/runs.json`, raw Dataset của Đạt ở `results/week5_cuong_received/cosense-data.zip`, ngoài Git.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  .runtime/week7-venv/bin/python scripts/week8/cuong/build_test_tables.py \
  --inputs results/week8_cuong_received_20261226/runs.json \
  --data-zip results/week5_cuong_received/cosense-data.zip \
  --output results/week8_cuong_next
```

Chọn output directory mới mỗi lần. Tool kiểm recipe/revision/full manifest/IDs, dev-selected history, metric/gold/text và train-only B0. Khi tiếp nhận output, cập nhật mục `analysis` của `artifacts.json` từ `AUDIT.json`, bổ sung receipts và copy các aggregate CSV/Markdown đã kiểm. Không copy ZIP, câu hoặc predictions vào Git. Builder chỉ cập nhật delivery trong `artifacts.json`, giữ các bằng chứng khác.

Local mới kiểm4/12 nguồn; chờ8 peer pairs để đủ3 seed và paired B2−B1 CI. Mean/sample SD dùng ddof1; CI10.000 paired expression draws/RNG42, percentile95, exploratory/unadjusted, conditional trên fitted seeds. Không lấy giao IDs hoặc chọn seed/recipe từ test. Chưa có cặp B1/B2 cùng task nên chưa bootstrap.

## Tái lập và kiểm tra

Nếu cần tái lập có chủ đích, import đúng source, Add Input `minhdat27/cosense-data`, GPU T4 + Internet, giữ seed/recipe rồi Save Version → Save & Run All. NN không cần URL smoke riêng: mục `nn_b1_validation` pin full seed44 cùng3 core cells; chưa xác nhận nhóm sửa plan3.1. Giữ best.pt/tokenizer/encoder_config/config và ghi Drive/Sheet/tổng runtime. Cờ best.pt của marker và URL hợp lệ không chứng minh đã load weights hoặc đọc saved page; mapping URL theo người dùng.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  .runtime/week7-venv/bin/python -m pytest -q -p no:cacheprovider \
  scripts/week8/cuong/test_week8.py tests
git diff --check
```

Khi cần sinh lại source, chạy `python3 scripts/week8/cuong/build_notebooks.py`; không chạy GPU. Fixtures test chỉ dùng dữ liệu giả local. PREDICT/ensemble và Overleaf thuộc tuần9.
