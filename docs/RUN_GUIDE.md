# Cách chạy: Kaggle → kết quả → web → bài nộp

[Lộ trình](README.md) · [Metrics và lý do chọn](METRICS.md)

## 1. Chỉ cần nhớ các file này

| File/thư mục | Dùng lúc nào? |
|---|---|
| `notebooks/DAT_FINAL_{TRAIN,LLM,PREDICT}_kaggle.ipynb` | Hệ nộp của nhánh `dat-final`, đủ tiếng Anh và tiếng Đức. Hệ gồm gì, vì sao hơn hệ đang khóa, các bước ngày thi: [DAT_FINAL.md](DAT_FINAL.md) |
| `notebooks/B1_kaggle.ipynb`, `B2_kaggle.ipynb` | Sửa code training trực tiếp, import lên Kaggle |
| `notebooks/PV_RoBERTa_B1_B2_seed42_kaggle.ipynb` | Pilot RoBERTa PV seed 42; gate toàn bộ preprocessing rồi chạy B1/B2 tuần tự |
| `notebooks/{NN,PV}_DeBERTaV3_B2_seed42_kaggle.ipynb` | Pilot tuần 5 DeBERTa-v3 B2; mặc định smoke, gate chỉ train/dev |
| `data/cosense-kaggle-data.zip` | Bundle English train + frozen manifests để đưa lên Kaggle |
| `data/bundle/split_manifest_{nn,pv}.json` | Danh sách ID train/dev/internal-test cố định |
| `data/trial/` | Trial English chỉ dùng kiểm tra parser/inference/submission, không train |
| `scripts/prepare_data_bundle.py` | Audit train/trial và tái tạo bundle theo seed 42 |
| `scripts/audit_pv_preprocessing.py` | Audit alignment/fallback/truncation PV trong WSL |
| `scripts/run_pv_smoke_wsl.py` | CPU smoke train PV B1/B2, 16 rows mỗi split |
| `results/nn_B1_B2_seed42/` | Hai results ZIP NN pilot và phân tích đã có |
| `results/baselines/` | Baseline B0 NN/PV đã có |
| `docs/audit/` | Audit cũ; chỉ mở khi cần tìm vấn đề dữ liệu |

Local không chạy full training; WSL chỉ dùng cho audit và smoke test nhỏ. Không cần script build notebook. Khi sửa preprocessing/model/metrics chung, sửa cả hai notebook tương ứng. Không đưa raw data/results chứa context lên Git; quyền phân phối dữ liệu chưa được xác nhận.

Khi dữ liệu nguồn thay đổi hoặc cần kiểm tra lại bundle, chạy:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data_bundle.py
```

Script giữ nguyên bytes của TSV train, kiểm tra số hàng/target/schema/ID, xác nhận train và trial không trùng ID/target, rồi sinh manifests, `dataset_info.json` và ZIP sáu file. Không sửa manifest bằng tay.

Trong WSL, sau khi kích hoạt environment có PyTorch, Transformers, NumPy, pandas và SciPy:

```bash
python scripts/audit_pv_preprocessing.py
python scripts/run_pv_smoke_wsl.py B1
python scripts/run_pv_smoke_wsl.py B2
```

Audit chạy toàn bộ frozen split nhưng không đọc gold để chọn model. Hai smoke run chỉ dùng 16 train + 16 dev rows, một epoch và CPU; kết quả PASS xác minh pipeline chứ không phải score nghiên cứu. Full PV vẫn chạy trên Kaggle với `SMOKE=False` và cấu hình khóa bên dưới.

## 2. Train trên Kaggle

1. Import notebook B1; Add Input Dataset từ data ZIP đã có. ZIP có raw TSV và frozen manifests, không cần Dataset source code hay clone repo.
2. Bật GPU CUDA và Internet để tải pretrained BERT; giữ PyTorch CUDA của image. Notebook tự xử lý dependencies thiếu, không dùng `requirement.txt` local để thay môi trường Kaggle.
3. Chọn cấu hình dưới đây rồi chạy từ trên xuống. B2 dùng session riêng, cùng Dataset/config/seed; không đọc checkpoint B1.

```python
TASK = 'pv'                 # 'nn' cho noun compounds
SEED = 42                   # Ngẫu nhiên của lần train
SPLIT_SEED = 42             # Giữ split đã khóa
SMOKE = False               # True chỉ kiểm tra 16 rows/1 epoch
EVALUATE_LOCAL_TEST = False # Giữ False lúc thử recipe trên dev
```

Đổi `TASK` không đổi `MODEL`: chọn B1/B2 bằng đúng notebook. Khi đổi settings phải chạy lại cell cấu hình và các cell sau đó. Thêm seeds 43/44 thì chỉ đổi training seed, không chia lại dữ liệu. `42` không phải số giúp model tốt hơn; nó giúp kiểm soát ngẫu nhiên.

Default hiện tại: BERT-base-uncased pin revision `86b5e0934494bd15c9632b12f734a8a67f723594`, LR 2e-5, batch 8 × accumulation 2, tối đa 8 epochs, patience 2, max length 128. Checkpoint chọn bằng dev Spearman; early stop không phải crash. Train loss giảm không bảo đảm dev/test tốt hơn.

### Pilot PV RoBERTa seed 42

Import `PV_RoBERTa_B1_B2_seed42_kaggle.ipynb`, gắn cùng frozen Dataset, bật GPU + Internet và dùng `Save & Run All`. Không sửa backbone revision, seed, split hoặc decision rule trong pilot. Notebook phải ghi `PREPROCESSING_GATE_PASS` trước khi train; gate kiểm tra đủ 1.557 rows, B2 fallback đúng 174/32/25 và không truncation. Sau đó notebook khởi tạo mới B1 rồi B2, xuất artifact với prefix `PV_RoBERTa_` và tạo `PV_RoBERTa_seed42_decision.json`.

Không dùng notebook này cho seed 43/44 và không bật internal test. Chỉ mở nhánh multi-seed riêng khi decision của B2 là `better` hoặc `inconclusive`; nếu là `worse`, giữ artifact như negative result và dừng nhánh RoBERTa.

### Pilot tuần 5 DeBERTa-v3 B2

Chạy `NN_DeBERTaV3_B2_seed42_kaggle.ipynb` rồi `PV_DeBERTaV3_B2_seed42_kaggle.ipynb`. Gắn frozen Dataset hiện hành, bật GPU + Internet và giữ nguyên model revision/config. Notebook mặc định `SMOKE=True`; gate tokenize train/dev, yêu cầu fast tokenizer và constituent masks khác rỗng, đồng thời ghi fallback/truncation. Gate không đọc internal test.

Chỉ sau khi cả hai smoke version PASS mới đổi đúng một dòng thành `SMOKE=False` và chạy full NN rồi PV. Artifact có prefix `NN_DeBERTaV3_` hoặc `PV_DeBERTaV3_`, không ghi đè BERT. So với BERT B2 chỉ khi cùng task, seed 42, frozen manifest, dev order và non-backbone config. Kết luận một seed luôn ghi “tạm thời”; không mở seed 43 nếu chưa review hai full run và GPU quota.

Sau khi tải hai complete ZIP và hai results ZIP, chạy verifier offline bằng Python environment có PyTorch/Transformers:

```powershell
python scripts/week5/phat/verify_deberta_complete.py `
  --nn-zip "$HOME/Downloads/NN_DeBERTaV3_B2_seed42_full_complete.zip" `
  --pv-zip "$HOME/Downloads/PV_DeBERTaV3_B2_seed42_full_complete.zip" `
  --nn-results results/deberta_seed42/input/NN_DeBERTaV3_B2_seed42_full_results.zip `
  --pv-results results/deberta_seed42/input/PV_DeBERTaV3_B2_seed42_full_results.zip `
  --work-dir results/deberta_seed42/model `
  --output results/deberta_seed42/analysis/DEBERTA_COMPLETE_SMOKE_TEST.json
```

Verifier kiểm đúng 23 members và CRC toàn ZIP, đối chiếu embedded results bundle, chỉ giải nén best checkpoint/tokenizer/config, strict-load state dict và chạy một CPU forward pass hữu hạn. `resume.pt` được kiểm CRC nhưng không được giải nén hoặc thực thi resume trong bước này.

## 3. Chạy xong phải giữ gì?

Notebook hiện trong repo xuất các file ở gốc `/kaggle/working`, ví dụ NN B1 seed42:

```text
NN_B1_seed42_full_results.zip     Metrics/predictions/history → mở bằng web
NN_B1_seed42_full_model.zip       Best model/tokenizer/config → inference
NN_B1_seed42_full_metrics.csv     Bảng điểm dễ đọc
NN_B1_seed42_full_history.csv     Diễn biến theo epoch
NN_B1_seed42_full_ARTIFACTS.json  Danh sách file và kích thước
```

Đợi `OUTPUTS_READY`, xem bảng metrics/output inventory rồi lưu version kèm files. Mở Output của **đúng saved version** để kiểm tra files thực sự tồn tại; thông báo trong session chưa chứng minh saved version đã giữ files.

`resume.pt` còn ở `cosense_outputs/runs/{task}/{model}_seed{seed}/`, không nằm trong model ZIP; muốn resume phải giữ cả resume checkpoint và siblings best/tokenizer/encoder config, cùng config/schedule. Tăng epochs không phải resume nguyên schedule cũ.

**Hai run NN cũ của bạn dùng exporter trước đó:** results ZIP chỉ khoảng 139/158 KB, không chứa weights. Không cần retrain để xem/đóng gói metrics. Nếu checkpoint còn trên Kaggle, tải về; chỉ cần train lại cho inference khi không còn checkpoint ở đâu. Bản exporter mới trong repo chưa được xác minh trên một saved version GPU của người dùng.

Tải kết quả về các folder riêng để không ghi đè, ví dụ:

```text
results/pv/B1_seed42/   results ZIP + model ZIP + CSVs + ARTIFACTS
results/pv/B2_seed42/   tương tự
```

Ghi cùng mỗi run: task/model/seed, Dataset version/source hash/manifest hash, config, notebook version, best epoch, dev metrics và đường dẫn checkpoint. Kiểm tra identity/config/coverage trước khi so B1/B2.

## 4. Mở web local

PowerShell tại repo, lần đầu:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirement.txt
```

Những lần sau chỉ cần:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Mở http://localhost:8501. Data explorer đọc TSV; Results explorer upload hai **results ZIP**, không upload model ZIP. Web hiện xem metrics và so predictions theo expression; chưa load checkpoint để chấm câu mới. Chạy checks local bằng `.\.venv\Scripts\python.exe -m pytest -q`.

## 5. Chuẩn bị official submission — còn phải làm

### Hệ dat-final (hệ nộp của nhánh này)

Làm theo mục "Ngày thi" trong [DAT_FINAL.md](DAT_FINAL.md). Notebook: [DAT_FINAL_PREDICT_kaggle.ipynb](../notebooks/DAT_FINAL_PREDICT_kaggle.ipynb).

### PREDICT 3 seed (tuần 9, hệ đang khóa, chỉ tiếng Anh)

[PREDICT_kaggle.ipynb](../notebooks/PREDICT_kaggle.ipynb) chạy ba checkpoint seed 42/43/44 của từng task, lấy trung bình điểm và xuất file nộp. NN dùng DeBERTa-v3 B2, PV dùng BERT B2.

| Task | Dataset Kaggle (version 1) | Thư mục model trong Dataset |
|---|---|---|
| NN | [minhdat27/nn-b2-output](https://www.kaggle.com/datasets/minhdat27/nn-b2-output) | `NN_DeBERTaV3_B2_seed{42,43,44}_full/` |
| PV | [jamel27/pv-b2-output](https://www.kaggle.com/datasets/jamel27/pv-b2-output) | `PV_BERT_B2_seed{42,43,44}_full/` |

Kaggle đã giải nén model ZIP thành thư mục. Đây là checkpoint grid tuần 7; seed 44 có `best.pt` trùng hash với final run tuần 8 ([NN](https://www.kaggle.com/datasets/minhdat27/nn-b2-deberta-seed44), [PV](https://www.kaggle.com/datasets/jamel27/pv-b2-bert-seed44)).

1. Add Input hai Dataset trên và Dataset chứa TSV không có cột gold/Std. Bật GPU; Internet cần khi phải cài thêm thư viện.
2. Ngày thi: gắn Dataset có `en-nn-test.tsv`/`en-pv-test.tsv` (tự tìm) hoặc điền `INPUT_PATHS`; task không có file thì không chạy, không có file nào thì notebook dừng. Tổng duyệt: đặt `REHEARSAL = True`, output là `rehearsal.zip`. Notebook tự tìm model; dùng ZIP hoặc checkpoint khác thì điền `MODEL_PATHS`.
3. Run All, chờ `SUBMISSION_VALID` cho từng task và `SUBMISSION_ZIP`. Output ở `/kaggle/working/ensemble/`: `{nn,pv}/en-{nn,pv}-pred.tsv`, `submission.zip`, và file nộp từng seed trong `seed42/`, `seed43/`, `seed44/`.

Muốn kiểm nhanh trên dev mà không điền đường dẫn: chạy [PREDICT_3SEED_DEV_kaggle.ipynb](../scripts/week9/dat/PREDICT_3SEED_DEV_kaggle.ipynb), Add Input thêm `minhdat27/cosense-data`.

| Thời gian 3 seed (nạp model, tokenize, inference) | NN 504 dòng dev | PV 231 dòng dev |
|---|---|---|
| CPU máy cá nhân, 5 luồng, 26/12/2026 | 7,3 phút | 1,9 phút |
| Kaggle T4, 26/12/2026 | 66 giây | 18 giây |

Số T4 bên dưới (khoảng 11 giây mỗi task) là của một seed BERT tuần 4, không dùng thay cho bản 3 seed. So sánh trung bình với từng seed trên dev: [report tuần 9](../reports/week9/Dat.md).

### PREDICT v0 của Đạt: replay frozen dev lịch sử

Bản một seed này nay chỉ còn ở [hai notebook NN/PV riêng](../scripts/week4/dat/). Điền path ở ô code đầu: `MODEL_PATH` là ZIP hoặc thư mục checkpoint/bundle, `INPUT_PATH` là TSV không gold/Std; task mặc định NN, B2 seed43. Output nằm dưới `/kaggle/working`, gồm `en-{task}-pred.tsv`, `predictions.tsv`, `PREDICT_MANIFEST.json`. Chọn đúng checkpoint của task và seed; results ZIP không chứa weights nên không dùng thay model ZIP.

Ngày 04/12/2026 đã kiểm output Kaggle trên Tesla T4: NN504 dev mất 11,04 giây, PV231 dev mất 11,55 giây (trích/load model + tokenize + inference). Cả hai giữ đúng ID/order, fallback NN14/PV43 và khớp chính xác reference predictions, kể cả round 4 số. Hai run NN seed42 envmatch cũng đã hoàn tất; xem [report Đạt](../reports/week4/Dat.md) và [hướng dẫn tái lập](../handoff/week4/dat.md).

Đây là bundle lịch sử NN504/PV231 dev, không phải bundle hiện hành NN505/PV236 bên dưới. Không gộp metric hoặc thay manifest giữa hai bộ. Notebook không chấm internal test; kết quả replay dev chưa xác nhận official-test inference hoặc scorer parity. Saved notebook URLs đã có, fixed `scriptVersionId` còn thiếu.

### Tuần 5: rehearsal trên test không gold

Hai notebook riêng nằm trong [scripts/week5/dat/](../scripts/week5/dat/), hướng dẫn đầy đủ ở [handoff Đạt tuần 5](../handoff/week5/dat.md). Dùng nguyên model B2 seed43 NN/PV tuần 4; tạo Dataset Private từ hai TSV `nn_test_unlabeled.tsv`, `pv_test_unlabeled.tsv` và manifest tại `results/week5_dat/kaggle_inputs/` (hoặc ZIP nhỏ `week5_test_inputs.zip`). Các input này chỉ có features của frozen historical test NN507/PV236, không gold/Std; không dùng TSV dev hoặc bundle main mới.

Add Input Dataset model đúng task + Dataset TSV test mới. Điền hai path ở ô đầu, bật T4/Internet, Save & Run All. Guard hash kiểm đúng TSV trước khi load model; không bỏ guard. Chờ `WEEK5_TEST_REHEARSAL_READY`, tải ZIP output theo task và giữ fixed-version URL. Mỗi ZIP chỉ chứa submission TSV, predictions TSV và manifest, không weights. Notebook không train và không chấm điểm test; không bật `EVALUATE_LOCAL_TEST=True`.

Đã kiểm hai ZIP GPU ngày 04/12: NN507 test mất **16,54 giây T4**, PV236 test mất **9,69 giây T4**, đều 0 ID thiếu và qua validator. Dev T4 tuần 4 tương ứng 11,04/11,55 giây. CPU rehearsal cũ đạt 86,68/40,44 giây; không ghi CPU timing thành GPU. Input/model load, tokenize và inference được tính giờ, TSV read/export không tính. CRC, output/input hash, ID/order và serialization đều đạt; không tính test metric. Hai output GPU và ZIP gộp `week5_submission_rehearsal.zip` nằm trong `results/week5_dat/received_kaggle/`; đây là rehearsal, chưa nộp official platform. Link notebook và mã kiểm ZIP ở [handoff tuần 5](../handoff/week5/dat.md). Phần chạy đã đủ, không cần rerun; fixed version ID/review còn tách riêng, Drive/Sheet do người dùng tự cập nhật.

### Checklist nộp chính thức

| Bước | Điều kiện hoàn thành |
|---|---|
| Xác nhận rules | Đã xác nhận metric, filenames, không header, số cột và ZIP layout; submission quota, Terms và quyền dùng model/data ngoài vẫn cần xác nhận |
| Inference từ checkpoint | Đọc official input không có gold, tokenizer/preprocessing giống train, tạo NN hai điểm/PV một điểm |
| Kiểm tra predictions | Đủ ID, không trùng, đúng thứ tự/cột, toàn số hữu hạn; dùng official sample/checker khi có |
| Nộp CodaBench | Nền tảng chấp nhận đúng version; giữ receipt/score và bản ZIP chính xác |

`src/compartment/artifacts.py` đã được đối chiếu với format CodaBench ngày 12/11/2026: `en-nn-pred.tsv` gồm ID + modifier + head, `en-pv-pred.tsv` gồm ID + một prediction, không header, nằm ở root của một ZIP. Helper vẫn chưa phải pipeline inference hoàn chỉnh. Không nộp `results_bundle.zip` của web thay official submission.

Ngày 12/11/2026, [CodaBench 17971](https://www.codabench.org/competitions/17971/) xác nhận metric chính là Spearman, kèm context-variance Spearman và RMSE; Practice kết thúc 09/01/2027, Evaluation diễn ra 10–31/01/2027 và Post-evaluation bắt đầu 01/02/2027. Leaderboard Practice chưa hoạt động nhưng scorer vẫn tạo `scores.txt`. Terms đang được cập nhật và trang chưa công bố submission quota; không suy đoán các phần này từ task khác. Giữ internal test để đánh giá nghiên cứu; official test không dùng tune.

## 6. Tra cứu dữ liệu khi cần

| Task | Rows / expressions | Train / dev / internal-test rows | Đầu ra |
|---|---|---|---|
| NN train | 3.480 / 444 | 2.483 / 505 / 492 | `ModAvg`, `HeadAvg` |
| PV train | 1.557 / 158 | 1.093 / 236 / 228 | `Avg` |
| NN trial | 10 / 2 | Không chia; không train | `ModAvg`, `HeadAvg` |
| PV trial | 10 / 2 | Không chia; không train | `Avg` |

Split theo expression, gần 70/15/15 số targets, seed42; cùng expression không xuất hiện ở cả train và dev/test. Exact duplicate contexts được giữ cùng partition. Near-duplicate audit không chứng minh không còn paraphrases. Không đổi membership vì đổi training seed.

Data ZIP có sáu file: `en-nn-train.tsv`, `en-pv-train.tsv`, `split_manifest_nn.json`, `split_manifest_pv.json`, `dataset_info.json`, `README.md`. Trial không nằm trong ZIP. Notebook kiểm tra SHA256/ID coverage và dùng nguyên frozen IDs. Raw TSV trong ZIP giữ nguyên bytes so với `data/train/`.

Input features chỉ từ expression/context; không đưa gold, annotation Std hay ContextID vào encoder. ID đọc dạng string. Với PV, verb/particle có thể biến hình hoặc đứng cách nhau. Alignment hiện là heuristic; ambiguous/missing dùng expression fallback và giữ rows, không tự xem đó là context prediction thành công. Báo coverage/fallback/truncation theo split.

Results ZIP chứa `run_metadata.json`, `metrics.json`, `predictions.tsv`, `target_statistics.tsv`, `error_analysis.tsv`, `error_groups.tsv`, `training_history.csv`, `split_manifest.json`. Đó là kết quả đánh giá có gold; model ZIP phục vụ inference có vai trò khác.
