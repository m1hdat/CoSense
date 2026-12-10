# Tuần 6: thử thay đổi, khóa recipe

**Hạn việc và report: 20:00 Thứ Hai 07/12**

## 1. Tuần này làm gì

1. Mỗi người chạy **đúng một thay đổi**, **3 seed**, chấm bằng `compare_systems`, ra quyết định giữ/bỏ theo điều kiện đã viết trước.
2. Khang thử **ensemble v1** trên dự đoán đã có (không tốn GPU) và chạy **tổng duyệt nộp bài lần 0**.
3. Cả nhóm viết và đồng ý **`plan/recipe_final.md`** bằng văn bản (mục 3.4 bước 6), hạn 15/12.

| Người | Thay đổi mặc định                                                          | Sản phẩm cuối tuần                                                      |
| ----- | -------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Đạt   | Chọn backbone: `FacebookAI/roberta-base` vs `microsoft/deberta-v3-base` (mốc BERT), fine-tune `lr` cho backbone thắng | Results 3 seed; PREDICT + file nộp với backbone chốt; notebook run cuối |
| Cương | Lấy vector từ **lớp giữa** của encoder (`layer`) thay vì lớp cuối          | Results 3 seed NN/PV; quyết định giữ/bỏ có CI                           |
| Phát  | Giảm fallback PV ở **bước tokenize** (không sửa `align`)                   | Results 3 seed PV; fallback trước/sau; quyết định giữ/bỏ                |
| Khang | Ensemble trung bình hạng (không GPU); tổng duyệt nộp bài lần 0             | `src/compartment/ensemble.py` + test; `recipe_final.md` có đủ 4 người đồng ý |

## 2. Quy tắc chung

- Giữ mọi quy tắc của `week5.md` mục 2 (bản copy Kaggle, `OUTPUTS_READY`, saved version, Sheet, PR có review, không chép câu, không sửa `align`/`IRREGULAR`/`overrides`).
- **Internal test vẫn đóng** cả tuần (`EVALUATE_LOCAL_TEST=False`).
- **Mỗi người đúng một thay đổi.** Không gộp hai thay đổi vào một run. Thấy ý tưởng mới thì ghi vào mục 6 của report, không chạy.
- **3 seed: 42, 43, 44**, cùng môi trường mới. Một run B2 NN mất khoảng 4–8 phút T4, PV khoảng 2–4 phút, nên 6 run/người vừa quota. Hết quota thì ưu tiên NN 3 seed, PV sau.
- `SMOKE=True` trước mỗi cấu hình mới, rồi mới chạy full.
- Hạn cứng chạy GPU: **20:00 Chủ Nhật 13/12**. Thứ Hai–Thứ Ba để chấm, viết report, sửa `recipe_final.md`.

**Điều kiện giữ/bỏ** (áp dụng cho mọi thay đổi, viết vào report **trước khi chạy run đầu tiên**):

- So với mốc **cùng seed, cùng môi trường** (B2 envmatch, hoặc B2 với backbone tuần 6).
- **Backbone chưa chốt thì Cương và Phát chạy thay đổi của mình trên BERT** (`bert-base-uncased`, revision `86b5e09`), so với B2 BERT envmatch. Không chờ Đạt.
- **Giữ** khi: hiệu Spearman dương ở **cả 3 seed**, CI gộp (`compare_systems`) **không chứa 0** ở ít nhất một output, và không output nào có RMSE kém đi với CI không chứa 0.
- **Bỏ** khi: CI chứa 0 ở mọi output, hoặc có output kém đi rõ.
- Ngoài hai trường hợp trên thì ghi "chưa phân biệt được" và **không đưa vào recipe**. Recipe chỉ nhận thay đổi đã chứng minh có ích.

## 3. Việc từng người

### 3.1 Đạt: hoàn thiện backbone, PREDICT theo recipe mới, chuẩn bị run cuối

**Mục tiêu:** backbone tuần 6 có đủ 3 seed để so công bằng; đường nộp bài chạy được với đúng backbone đó; có sẵn notebook để tuần 7 chạy run cuối ngay.

**Cần làm (theo thứ tự):**

1. **Chọn backbone, ba vòng** (cập nhật 10/12). Hai ứng viên: `FacebookAI/roberta-base` (revision `e2da8e2`, đã dùng trong `notebooks/PV_RoBERTa_*`) và `microsoft/deberta-v3-base` (pin commit hash trước run đầu). Mốc: `bert-base-uncased` (revision `86b5e09`). Chỉ chạy B2, cùng manifest với run RoBERTa của Phát, giữ nguyên recipe, chỉ đổi backbone.
   - **Lý do:** RoBERTa PV B2 3 seed đạt Spearman 0,648 ± 0,027 so với BERT 0,497 ± 0,023 (`reports/week4/Phat.md`, `reports/week3/Dat.md` trên `main`), nhưng hai số khác tập dev (236 so với 231 dòng) và khác fallback (32 so với 43 dòng), nên chưa so trực tiếp được. NN chưa có run RoBERTa; DeBERTa-v3 chưa có run nào.
   - **Vòng 1, seed 42 (≈4 run):** RoBERTa NN; DeBERTa NN và PV; BERT PV trên cùng manifest với RoBERTa. RoBERTa PV seed 42 và BERT NN đã có. DeBERTa: `SMOKE=True` trước, tắt fp16 (chạy fp32) để tránh NaN trên T4, ghi số dòng fallback và truncation so với BERT. Lỗi tokenizer/offset thì ghi lại, **không sửa `align`**. Một seed có SD ≈ 0,025, nên chỉ loại backbone thua backbone kia quá **0,05 Spearman** ở cả NN và PV; còn lại giữ cả hai sang vòng 2.
   - **Vòng 2, fine-tune seed 42 (≈6 run):** chỉ quét `lr` ∈ {1e-5, 2e-5, 3e-5} cho backbone thắng, NN và PV. Không quét thêm trục khác (`layer` là việc của Cương). Chọn `lr` theo dev Spearman, ghi cả ba kết quả.
   - **Vòng 3, 3 seed (≈6 run):** backbone + `lr` đã chọn, B2 NN và PV seed 42, 43, 44. So với B2 BERT cùng seed, cùng manifest bằng `compare_systems`, theo điều kiện mục 2. Chỉ đổi backbone khi đạt điều kiện **Giữ**; cho phép chọn riêng NN và PV.
   - **Hết hạn GPU 13/12 mà chưa xong vòng 3 thì giữ BERT.** Hết quota thì nhờ Phát chạy giúp (báo trước để không trùng).
   - Nếu đổi backbone, nhánh decision model (B2-dist, Decision, Hybrid) phải dùng cùng backbone để so với B2.
2. **PREDICT với backbone mới:** chạy `PREDICT_kaggle.ipynb` trên model ZIP của backbone mới (NN và PV). Dự đoán lại dev phải khớp `predictions.tsv` đến 4 chữ số thập phân, giống tuần 5. Tokenizer mới (sentencepiece) có thể làm offset khác: so số dòng fallback lúc predict với lúc train, phải bằng nhau.
3. **File nộp theo format trong `task_facts.md`:** ra lại file nộp NN/PV, chạy `validate_submission`. Format chưa xác nhận thì giữ format giả định và ghi rõ.
4. **Notebook run cuối:** chuẩn bị bản copy B1 và B2 (NN, PV) chỉ chờ điền recipe: tham số đặt ở **một ô đầu notebook** (backbone, revision, `layer`, `lr`, seed), có guard môi trường như notebook envmatch. Chạy `SMOKE=True` cho cả 4 notebook để chắc không lỗi. Không chạy full trước khi khóa recipe.
5. Góp phần "backbone + tokenization" vào `recipe_final.md` (mục 3.4 bước 3).

**Dùng gì:** results RoBERTa PV 3 seed của Phát và `notebooks/PV_RoBERTa_B1_B2_seed4x_kaggle.ipynb` (copy, đổi backbone), `notebooks/PREDICT_kaggle.ipynb`, `handoff/week3_dat/followup/NN_B1_B2_seed42_envmatch_kaggle.ipynb` (guard môi trường), `compare_systems`, `task_facts.md`.

**Hoàn thành khi:**

- [ ] Vòng 1: bảng RoBERTa / DeBERTa / BERT seed 42 (NN, PV), fallback và truncation từng backbone, backbone nào đi tiếp
- [ ] Vòng 2: bảng `lr` × task cho backbone thắng, `lr` đã chọn
- [ ] Vòng 3: đủ 3 seed NN và PV, link saved version, bảng so với BERT cùng seed có CI, kết luận theo mục 2 (hoặc ghi "giữ BERT" nếu không kịp)
- [ ] PREDICT với backbone chốt khớp `predictions.tsv` ≤ 1e-4 cả NN lẫn PV; số dòng fallback lúc predict bằng lúc train
- [ ] File nộp NN/PV qua `validate_submission`, 0 ID thiếu
- [ ] 4 notebook run cuối chạy `SMOKE=True` không lỗi, tham số nằm ở một ô; link saved version smoke ghi trong report

### 3.2 Cương: vector từ lớp giữa của encoder

**Mục tiêu:** biết lấy vector cụm từ ở lớp giữa có giúp Spearman và Delta MAE không. Đây là thay đổi chỉ một tham số, có cơ sở từ nghiên cứu về cụm từ ghép.

**Viết trước khi chạy (vào report, mục 3):**

- _Vấn đề:_ B2 xếp hạng ModAvg kém (Spearman 0,47), Delta MAE không hơn B1.
- _Giả thuyết:_ lớp giữa giữ nghĩa từ vựng của từng thành phần tốt hơn lớp cuối.
- _Một thay đổi:_ `layer=8` (lớp 8/12) thay cho `layer=-1`. Không đổi gì khác.
- _Chỉ số:_ Spearman và Delta MAE từng output; RMSE để kiểm không kém đi.
- _Giữ/bỏ:_ theo mục 2.

**Cần làm (theo thứ tự):**

1. Kiểm `layer=8` thật sự lấy `hidden_states[8]`: chạy `SMOKE=True`, in shape và chỉ số lớp được dùng, ghi vào report. (`hidden_states[0]` là lớp embedding, nên lớp 8 là `hidden_states[8]`.)
2. B2 NN seed 42, 43, 44 với `layer=8`, backbone tuần 6 (3 run).
3. B2 PV seed 42, 43, 44 với `layer=8` (3 run).
4. Chấm bằng `compare_systems` với B2 cùng backbone, cùng seed, `layer=-1`. Bảng từng seed + gộp.
5. **Không quét nhiều lớp** (6, 7, 9...). Quét rồi chọn lớp tốt nhất trên dev là chọn may rủi. Nếu `layer=8` có ích nhưng chưa rõ, ghi đề xuất vào mục 6 của report, không chạy.
6. Bảo trì `compare_systems`: sửa lỗi người khác báo trong tuần, trong vòng 24 giờ.

**Dùng gì:** bản copy B2 của mình, `CONFIG['layer']`, `compare_systems`, Sheet.

**Hoàn thành khi:**

- [ ] 5 phần giả thuyết + điều kiện giữ/bỏ đã ghi trong report **trước** run đầu (thời điểm commit hoặc tin nhắn gửi Khang làm bằng chứng)
- [ ] Đủ 6 run (NN, PV × 3 seed), mỗi run có link saved version và dòng Sheet
- [ ] Bảng `compare_systems` từng seed + gộp, đủ 4 chỉ số từng output; quyết định giữ / bỏ / chưa phân biệt được kèm số
- [ ] Log smoke chứng minh dùng đúng lớp 8

### 3.3 Phát: giảm fallback PV ở bước tokenize

**Mục tiêu:** cho nhiều dòng PV được đọc câu hơn mà không động vào `align` và split, rồi đo xem có giúp điểm không.

**Viết trước khi chạy (vào report, mục 3):** giả thuyết tốt nhất trong ≥3 giả thuyết tuần 5 liên quan đến fallback, đủ 5 phần. Ví dụ dạng: _vấn đề_ 18,6% dòng dev PV fallback, phần lớn do động từ chia bất quy tắc hoặc tiểu từ tách xa động từ (số liệu từ `pv_errors.tsv`) → _giả thuyết_ đọc được câu ở những dòng này thì dự đoán tốt hơn → _một thay đổi_ khi tạo mask ở bước tokenize, thử thêm các dạng chia của động từ khi `align` không tìm được, chỉ cho dòng đang fallback → _chỉ số_ fallback %, Spearman/RMSE trên toàn dev **và** trên slice dòng trước đây fallback → _giữ/bỏ_ theo mục 2, cộng thêm fallback dev giảm ≥ một nửa.

**Cần làm (theo thứ tự):**

1. Sửa trên bản copy B2 PV, **chỉ ở bước tạo `part1_mask`/`part2_mask`**. Không sửa `align`, `IRREGULAR`, `overrides`, không đổi manifest/split. Guard manifest của notebook phải vẫn đạt.
2. Kiểm trước khi train (CPU được): đếm fallback train/dev trước và sau; với 10 dòng vừa được cứu, in ID + vị trí token được đánh dấu, tự kiểm tay đúng cụm từ (ghi vào `pv_errors.tsv`, cột mới, không chép câu lên Git). **Dòng nào đánh dấu sai cụm thì sửa trước khi train**, vì đánh dấu sai còn tệ hơn fallback.
3. B2 PV seed 42, 43, 44 với thay đổi (3 run), backbone tuần 6.
4. Chấm `compare_systems` với B2 PV cùng backbone, cùng seed. Thêm slice "dòng trước đây fallback" (lọc theo ID, chấm bằng `evaluate`).
5. Nếu giữ: viết thay đổi thành đoạn code nhỏ, ghi rõ đặt vào chỗ nào trong notebook B2 PV, gửi Đạt để đưa vào notebook run cuối. Không mở PR sửa notebook trong repo tuần này.

**Dùng gì:** `pv_errors.tsv`, giả thuyết tuần 5, `alignment_failures.tsv`, `offset_mask`/`encode` trong notebook B2, `evaluate`, `compare_systems`.

**Hoàn thành khi:**

- [ ] Giả thuyết đủ 5 phần ghi trong report trước run đầu
- [ ] Bảng fallback train/dev trước/sau (số dòng và %), guard manifest vẫn đạt; 10 dòng cứu được đã kiểm tay, ghi số dòng đúng/sai
- [ ] Đủ 3 run PV, link saved version, dòng Sheet
- [ ] Bảng `compare_systems` toàn dev + slice dòng từng fallback; quyết định giữ / bỏ / chưa phân biệt được kèm số
- [ ] Nếu giữ: đoạn code + vị trí đã gửi Đạt

### 3.4 Khang: ensemble v1, tổng duyệt lần 0 và `recipe_final.md`

**Mục tiêu:** biết ghép model có đáng không trước khi khóa; phát hiện chỗ gãy của quy trình nộp bài khi còn thời gian sửa; có `recipe_final.md` cả nhóm đồng ý.

**Cần làm (theo thứ tự):**

1. **`src/compartment/ensemble.py`**, càng ngắn càng tốt:
   - Nhận danh sách frame dự đoán (cùng task, cùng tập ID; khác thì báo lỗi) và trọng số (mặc định bằng nhau).
   - Mỗi output: đổi sang hạng, chuẩn hóa [0, 1], lấy trung bình trọng số. Thêm chế độ trung bình **điểm** (giữ thang 0–5) cho trường hợp official metric có RMSE/MAE.
   - Xuất frame cùng dạng `prediction_frame` để `evaluate`, `compare_systems`, `write_submission` dùng được ngay.
   - Test trong `tests/test_pipeline.py`: (a) ensemble một model ra đúng hạng của model đó; (b) hai model giống nhau ra kết quả bằng từng model; (c) khác tập ID thì báo lỗi; (d) chạy được trên file test giả không có gold.
2. **Thử trên dev với dự đoán đã có** (không GPU): B1 + B2 cùng seed; B2 BERT + B2 backbone khác (nếu có); thay đổi tuần 6 được giữ (khi có). Mỗi tổ hợp: tương quan dự đoán giữa các model, `compare_systems` ensemble vs model đơn tốt nhất, từng seed. Ghi `reports/week6/ensemble.md`. Chỉ đề xuất đưa ensemble vào recipe khi đạt điều kiện mục 2.
3. **`plan/recipe_final.md`** (bản nháp gửi nhóm 20:00 Thứ Hai 14/12, chốt 20:00 Thứ Ba 15/12):
   - Backbone + revision; tiền xử lý và fallback (có / không có thay đổi của Phát); `layer`; `lr`, batch, accumulation, epochs, patience, `max_length`; chọn checkpoint theo dev Spearman.
   - Thay đổi nào giữ, thay đổi nào bỏ, kèm số liệu (link report).
   - Hệ thống sẽ chạy run cuối: NN/PV × B1/B2 × seed 42/43/44 = 12 run, và có ensemble hay không.
   - Hệ thống nộp chính và dự phòng (dự kiến).
   - Không refit; internal test mở một lần sau run cuối; các biến thể sẽ báo trong bài báo.
4. **Tổng duyệt nộp bài lần 0** (Thứ Bảy 12/12 hoặc Chủ Nhật 13/12, ≤1 giờ): người **không phải Đạt** (Khang hoặc Phát) làm theo `RUN_GUIDE.md` mục 5, từ model ZIP hiện có ra file nộp NN + PV, `validate_submission`, nộp thử lên CodaBench nếu được phép. Ghi từng bước: thời gian, chỗ phải hỏi người khác, chỗ thiếu file. Lỗi nào thì giao người sửa trước 15/12.
5. **Cập nhật `task_facts.md`** nếu BTC có thông báo mới (ngày phát test, format).
6. **Chốt recipe không cần họp:** mở PR `recipe_final.md`, mỗi người đọc và **approve PR** (hoặc comment chỗ không đồng ý) trước 20:00 Thứ Ba 15/12. Khang kiểm từng mục "Hoàn thành khi" của 4 người qua report, sửa theo comment, đủ 4 approve thì merge. Đó là lúc recipe khóa.

**Dùng gì:** `prediction_frame`, `read_bundle`, `write_submission`, `validate_submission` trong `artifacts.py`; `evaluate`, `compare_systems` trong `metrics.py`; `scipy.stats.rankdata` (đã có trong môi trường) để đổi sang hạng.

**Hoàn thành khi:**

- [ ] `ensemble.py` merge qua PR có review, 4 test đạt, `pytest -q` không lỗi mới
- [ ] `ensemble.md` có bảng tương quan + CI ensemble vs model đơn tốt nhất, từng seed, và kết luận đưa / không đưa vào recipe
- [ ] Biên bản tổng duyệt lần 0: tổng thời gian, danh sách lỗi, người sửa, đã sửa chưa
- [ ] `recipe_final.md` có đủ các mục ở bước 3 và PR có đủ 4 approve, merge trước 20:00 Thứ Ba 15/12

## 4. Report cuối tuần: mẫu để điền

Mỗi người nộp **một file `reports/week6/<Tên>.md`, tối đa 1 trang**, trước 20:00 Thứ Hai 07/12. 

```markdown
# Report tuần 6: <Tên> · thay đổi: <tên thay đổi>

**Kết luận 1 dòng:** GIỮ / BỎ / CHƯA PHÂN BIỆT ĐƯỢC vì ... (3 seed, CI gộp ...)

## 1. Đã chạy / đã làm gì

| Run hoặc sản phẩm | Task | Seed | GPU | Số phút | Link saved version / PR / đường dẫn file |
| ----------------- | ---- | ---- | --- | ------- | ---------------------------------------- |
|                   |      |      |     |         |                                          |

## 2. Kết quả so với mốc (dev)

Mốc = B2 cùng backbone, cùng seed, cùng môi trường, không có thay đổi. Hiệu dương = thay đổi tốt hơn.
| Output · chỉ số | Hiệu seed 42 | Hiệu seed 43 | Hiệu seed 44 | Hiệu gộp | CI95 gộp | Kết luận |
|---|---:|---:|---:|---:|---|---|
| NN ModAvg · Spearman ↑ | | | | | | |
| NN ModAvg · RMSE ↓ | | | | | | |
| NN ModAvg · Delta MAE ↓ | | | | | | |
| NN HeadAvg · Spearman ↑ | | | | | | |
| NN HeadAvg · RMSE ↓ | | | | | | |
| NN HeadAvg · Delta MAE ↓ | | | | | | |
| PV Avg · Spearman ↑ | | | | | | |
| PV Avg · RMSE ↓ | | | | | | |
| PV Avg · Delta MAE ↓ | | | | | | |
(Dòng nào không chạy thì bỏ. Khang ghi ensemble vs model đơn tốt nhất vào đây.)

## 3. Giả thuyết đã ghi TRƯỚC khi chạy (không sửa sau)

Ngày ghi: ... · bằng chứng (commit / tin nhắn): ...

- Vấn đề quan sát:
- Giả thuyết:
- Đúng một thay đổi:
- Chỉ số / slice kiểm tra:
- Điều kiện giữ / bỏ:

## 4. Phần riêng của việc mình

- Đạt: bảng vòng 1 (RoBERTa / DeBERTa / BERT), bảng `lr` vòng 2, backbone 3 seed; PREDICT khớp ≤1e-4 (độ lệch lớn nhất); fallback predict = train?; file nộp + `validate_submission`; link smoke 4 notebook run cuối.
- Cương: log smoke chứng minh lớp 8; nếu có đề xuất lớp khác, ghi lý do nhưng không chạy.
- Phát: fallback train/dev trước/sau; 10 dòng cứu được: số đúng/sai khi kiểm tay; kết quả trên slice dòng từng fallback.
- Khang: tương quan dự đoán giữa các model; tổng duyệt lần 0 (thời gian, lỗi, người sửa); trạng thái `recipe_final.md`.

## 5. Bug và vướng mắc

- Bug đã gặp, đã đi tiếp:
- Đang bị chặn, cần giúp:

## 6. Đề xuất cho recipe và tuần 7

- Đưa thay đổi của mình vào `recipe_final.md`? Có / không, vì sao (1–2 dòng):
- Ý tưởng mới nảy ra (ghi lại, KHÔNG chạy trước khi khóa recipe):

Giờ làm tay: ... · Giờ GPU đã dùng: ...
```
