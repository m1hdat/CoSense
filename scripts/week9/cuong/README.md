# Tuần9 — Cương

[Report](../../../reports/week9/Cuong.md), [bảng nhóm và đoạn bài báo](../../../reports/week9/Cuong_analysis.md), [handoff](../../../handoff/week9/cuong.md).

- `analyze_dev.py`: kiểm nguồn dev, trung bình3 seed, phân tích nhóm; dùng scorer/validator đã có.
- `build_notebook.py`, `NN_B1_DEV_kaggle.ipynb`: bản cấu hình NN B1 của PREDICT đã merge; giữ nguyên helpers model/inference/ensemble.
- `test_week9.py`: strict pairing, source linkage, nhóm rỗng/thiếu Std và đúng helper nguồn.
- `dev_metrics.csv`, `groups.csv`:20 metric rows và27 nhóm; chỉ aggregate, không câu/predictions.
- `artifacts.json`: provenance, checkpoint inventories, run CPU, kiểm tra và PDF. Không tạo metadata rời cho từng bước.

## Chạy phân tích

Các inputs có sẵn local: grid dev bundles ở `results/week7_cuong_sources/bundles/`; Dataset của Đạt ở `results/week5_cuong_received/cosense-data.zip`; hai final NN dev results trong thư mục output tuần8 bạn đã tải. Điền đường dẫn của bạn vào `--final-nn`:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  .runtime/week7-venv/bin/python scripts/week9/cuong/analyze_dev.py \
  --bundles results/week7_cuong_sources/bundles \
  --data-zip results/week5_cuong_received/cosense-data.zip \
  --final-nn /path/to/week8-final-results \
  --output results/week9_cuong_dev_next
```

Mỗi lần chọn output mới. Kết quả đã kiểm ở `results/week9_cuong_dev_20261227/`. Std cao dùng train-only75th percentile cho từng output; PV separation dùng spans duy nhất; câu ngắn là ít hơn8 whitespace words. B2 mean3 là hệ tham chiếu hiện tại của Đạt, chưa xác minh G3 đã chốt nó làm chính. Không đọc ZIP prediction test/chọn hệ bằng test hoặc đổi recipe.

## PREDICT NN B1

Trên Kaggle: Add Input `minhdat27/cosense-data` và `minhdat27/nn-b1-output` version1, import `NN_B1_DEV_kaggle.ipynb`, T4 hoặc CPU, Internet cho setup, Save Version và Run All. Không train. Output `week9_cuong_results.zip` chỉ chứa ID/prediction, metric và provenance; không có câu/gold/model.

Đã chạy CPU local trên3 checkpoint được kiểm inventory ở `results/week9_cuong_models/NN_DeBERTaV3_B1_seed{42,43,44}_full/`. Seed44 trùng hash model final Đạt. Đã nhận hai complete ZIP final Cương42/43: best.pt/tokenizer/encoder trùng grid; config.json cùng giá trị, khác thứ tự khóa. Hồ sơ đối chiếu nằm trong `artifacts.json.final_checkpoint_verification`; dev bundle cũng trùng results đã nhận. Không giải nén resume hoặc kiểm CRC toàn backup. Input không gold ở `results/week9_cuong_cpu_20261227/input/`, output ở `ensemble/` bên dưới cùng thư mục.

Muốn tái lập local sau khi chuẩn bị lại model folders và giải nén sáu file Dataset:

```bash
COSENSE_WEEK9_DATA=results/week9_cuong_data \
COSENSE_WEEK9_MODELS=results/week9_cuong_models \
COSENSE_WEEK9_WORK=results/week9_cuong_cpu_next \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 \
  .runtime/week7-venv/bin/python scripts/week9/cuong/build_notebook.py --run
```

Builder lấy metric kỳ vọng từ `dev_metrics.csv`; giữ cả3 seed. Cấu hình dùng API mới `INPUT_PATHS`, `MODEL_PATHS`, `DEV_LABELED_PATHS`, `ENSEMBLE_MODEL='B1'`; không chạy builder ensemble cũ của Khang. Gold chỉ vào scorer sau inference. Kiểm metric4 chữ số và fallback; max sai lệch prediction được ghi riêng, không tự đổi thành strict round4 prediction parity.

## Đối chiếu lại model final42/43

Complete ZIP có `best.pt` ở root: ZIP prefix là `''` (hoặc để tự tìm), còn prefix `.` ghi trong run CPU là checkpoint **folder**. Giữ ZIP/model ngoài Git. Sau khi điền đường dẫn chứa hai complete ZIP, lệnh sau kiểm lại các inference member theo receipt và cấu hình frozen; không giải nén resume hoặc đọc test predictions:

```bash
FINAL_OUTPUTS=/path/to/week8-final-results .runtime/week7-venv/bin/python - <<'PYVERIFY'
import hashlib, json, os, zipfile
from pathlib import Path
root = Path(os.environ['FINAL_OUTPUTS'])
a = json.loads(Path('scripts/week9/cuong/artifacts.json').read_text(encoding='utf-8'))
p = json.loads(Path('scripts/week8/cuong/protocol.json').read_text(encoding='utf-8'))
for run in a['final_checkpoint_verification']['runs']:
    with zipfile.ZipFile(root / run['archive']) as z:
        for item in run['files']:
            with z.open(item['name']) as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == item['sha256']
            if item['name'] != 'config.json':
                assert actual == item['grid_sha256']
        expected = dict(p['fixed_config'], seed=run['seed'], **p['backbones']['DeBERTaV3'])
        expected['backbone'] = expected.pop('name')
        assert json.loads(z.read('config.json')) == expected
    print('VERIFIED_FINAL_MODEL', run['seed'])
PYVERIFY
```

## Kiểm tra

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .runtime/week7-venv/bin/python -m pytest -q -p no:cacheprovider \
  scripts/week9/cuong/test_week9.py tests/test_week9_dat.py tests/test_predict_notebook.py
git diff --check
```

ZIP/model/raw data/predictions/PDF giữ ngoài Git. Overleaf tiếp tục hoãn; đoạn tiền xử lý đã có trong repo.
