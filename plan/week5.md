# Tuần 5 (02/12–08/12): đóng tuần 4, đo bằng khoảng tin cậy

**Hạn việc và report: 20:00 Thứ 7 05/12**

## 0. Quy ước và viết tắt

| Từ                          | Nghĩa                                                                                                                                 |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| **NN** (noun compound)      | Danh từ ghép, ví dụ _flea market_. Mỗi câu có **2 điểm** cần đoán: `ModAvg` (từ đứng trước, _flea_) và `HeadAvg` (từ chính, _market_) |
| **PV** (particle verb)      | Động từ + tiểu từ, ví dụ _take off_. Mỗi câu có **1 điểm** cần đoán: `Avg`                                                            |
| **Output**                  | Một cột điểm cần đoán: NN ModAvg, NN HeadAvg, PV Avg. Luôn báo riêng từng output, không gộp                                           |
| Điểm                        | Thang 0–5. Cao = thành phần đó giữ nghĩa gốc rõ trong cụm; thấp = ít giữ nghĩa                                                        |
| **Expression**              | Một cụm từ (ví dụ _flea market_). Mỗi expression có nhiều câu (dòng) khác nhau trong dữ liệu                                          |
| **B0**                      | Mốc ngốc nhất: luôn đoán điểm trung bình của tập train                                                                                |
| **B1**                      | Mô hình **chỉ đọc cụm từ**, không đọc câu                                                                                             |
| **B2**                      | Mô hình **đọc cả câu** chứa cụm từ. **"B2 gốc"** = B2 với BERT, cấu hình mặc định, chưa sửa gì; là mốc phải vượt (bảng cuối mục 3)    |
| **B3**                      | Như B2, thêm vector của cả câu khi đoán (hướng của Khang tuần 3, **âm tính**)                                                         |
| **bias**                    | Hướng của Cương: khởi đầu `head[1].bias` bằng trung bình nhãn train (**âm tính**)                                                     |
| **selector R / S**          | Cách chọn checkpoint tốt nhất: theo RMSE dev (R) hay theo Spearman dev (S, mặc định)                                                  |
| **Backbone**                | Mô hình ngôn ngữ có sẵn bên dưới: BERT (hiện tại), RoBERTa, DeBERTa-v3 (mục 2.7)                                                      |
| **dev**                     | Tập dùng để so các mô hình với nhau (không phải tập thi thật). NN 504 dòng / 67 expression, PV 231 dòng / 24 expression               |
| **seed**                    | Số quyết định phần ngẫu nhiên của một lần train. Đổi seed thì kết quả dao động nhẹ ("nhiễu seed"). Nhóm dùng 42, 43, 44               |
| **SD**, **±**               | Độ lệch chuẩn (standard deviation). "0,4676 ± 0,0364" = trung bình 3 seed ± SD giữa 3 seed                                            |
| **envmatch**                | Chạy lại seed 42 trên cùng image Kaggle với seed 43/44 (mục 2.4)                                                                      |
| **run, smoke**              | Run = một lần chạy notebook trên Kaggle. Smoke (`SMOKE=True`) = chạy thử nhanh, chỉ để chắc không lỗi                                 |
| **saved version**           | Bản lưu của notebook Kaggle sau khi chạy xong; link của nó là bằng chứng của run                                                      |
| **results ZIP / model ZIP** | Results ZIP: `predictions.tsv`, `metrics.json`… để phân tích. Model ZIP: `best.pt`, tokenizer, config để dự đoán lại                  |
| **Spearman** ↑              | Xếp thứ tự đúng không (−1 đến 1, cao = tốt)                                                                                           |
| **RMSE, MAE** ↓             | Đoán lệch trung bình bao nhiêu điểm (thấp = tốt; RMSE phạt lệch lớn nặng hơn)                                                         |
| **Delta MAE** ↓             | Với các câu cùng một cụm từ: đoán đúng mức điểm _thay đổi_ giữa các câu không (thấp = tốt)                                            |
| ↑ / ↓                       | Chỉ số càng cao càng tốt / càng thấp càng tốt                                                                                         |
| **CI95**                    | Khoảng tin cậy 95% (mục 2.1)                                                                                                          |
| **fallback**                | Dòng mà `align` không tìm chắc được vị trí cụm từ trong câu; model dùng expression thay cho span                                      |
| **Oracle**                  | Đoán bằng gold trung bình của expression, chỉ để đo điểm trần (mục 2.6)                                                               |
| **Âm tính**                 | Run không vượt mốc, vẫn ghi lại như kết quả (mục 2.3)                                                                                 |
| **E / L**                   | Hai hướng phụ đang tạm dừng: Embedding (E0/E1) và LLM (L)                                                                             |
| **Sheet `experiments`**     | Google Sheet chung, mỗi run một dòng                                                                                                  |

## 1. Tuần này làm gì

Đến nay các hướng cải tiến đều chưa vượt được B2 gốc: B3 (Khang), khởi đầu bias (Cương), chọn checkpoint theo RMSE (Cương). Kết quả âm như vậy vẫn có giá trị vì nó loại hướng. Cái còn thiếu là **một cách so hai hệ thống mà cả nhóm tin**: quy tắc "chênh trung bình > SD" của tuần 4 chỉ là tạm. Tuần 5 làm ba việc:

1. **Đóng việc tuần 4 còn dở**: mốc seed 42 cùng môi trường, `PREDICT` v0, `ceiling.md`, `pv_errors.tsv`.
2. **Công cụ so sánh có khoảng tin cậy** (Cương), dùng chấm lại mọi so sánh đã có.
3. **Đường nộp bài chạy hết từ đầu đến cuối** trên test không có gold (Đạt).

| Người | Sản phẩm cuối tuần                                                                                              |
| ----- | --------------------------------------------------------------------------------------------------------------- |
| Đạt   | `B1/B2_seed42_envmatch`; `notebooks/PREDICT_kaggle.ipynb` khớp dev; file nộp NN và PV qua `validate_submission` |
| Cương | `compare_systems` trong `metrics.py` + test; bảng chấm lại mọi so sánh đã có (`reports/week5/comparisons.md`)   |
| Khang | `ceiling.md`, bảng co về trung bình; `plan/task_facts.md` cập nhật; `plan/midterm.md`                           |
| Phát  | `pv_errors.tsv` + ≥3 giả thuyết; nhánh tuần 3 merge qua PR; DeBERTa-v3 B2 NN/PV seed 42                         |

## 2. Quy tắc chung

- Chạy trên **bản copy Kaggle của mình**; không sửa notebook trong repo trừ PR đã ghi trong mục của mình. Không sửa `align`, `IRREGULAR`, `overrides`.
- Mỗi run: đợi `OUTPUTS_READY`, mở Output của **đúng saved version**, tải results ZIP + model ZIP về `results/{task}/{Model}_seed{N}/` ngay, ghi một dòng Sheet `experiments` kèm **link saved version**.
- Từ khi công cụ của Cương merge (hạn Thứ Sáu 04/12), mọi kết luận "tốt hơn" dùng **quy tắc CI** ở mục 2.2. Trước đó vẫn dùng quy tắc tuần 4 và ghi "tạm thời".
- Code vào `main` qua PR, có ít nhất **một người khác review**. Người review chạy `pytest -q` và ghi kết quả vào PR.
- Report và Git chỉ ghi số và ID dòng, **không chép câu trong dữ liệu**. Không mở internal test (`EVALUATE_LOCAL_TEST=False`).
- Hết quota GPU: dừng, ghi lại đã làm tới đâu, báo Khang.

**Mốc để so** (B2 gốc, BERT, dev, trung bình 3 seed 42/43/44; seed 42 khác môi trường):

| Output     |      Spearman ↑ | RMSE ↓ |  MAE ↓ | Delta MAE ↓ |
| ---------- | --------------: | -----: | -----: | ----------: |
| NN ModAvg  | 0,4676 ± 0,0364 | 0,9285 | 0,7008 |      0,6182 |
| NN HeadAvg | 0,5816 ± 0,0256 | 0,7564 | 0,5765 |      0,5833 |
| PV Avg     | 0,4972 ± 0,0229 | 0,9156 | 0,7426 |      0,7541 |

## 3. Việc từng người

### 4.1 Đạt: mốc cùng môi trường và đường nộp bài

**Mục tiêu:** (1) ba seed B1/B2 cùng môi trường, để mọi so sánh từ nay công bằng; (2) từ một model ZIP ra được file nộp hợp lệ cho cả NN lẫn PV, không cần gold. Đây là phần còn thiếu lớn nhất để nộp bài.

**Cần làm (theo thứ tự):**

0. **Việc tuần 4 (nếu chưa xong), hạn 20:00 Thứ Sáu 04/12:** chạy `handoff/week3_dat/followup/NN_B1_B2_seed42_envmatch_kaggle.ipynb` (2 run). Guard báo khác môi trường thì dừng và xử lý, không bỏ qua. Lưu `B1_seed42_envmatch`, `B2_seed42_envmatch`, giữ pilot cũ. Điền link saved version còn thiếu vào `reports/week3/Dat.md`.
1. **`PREDICT_kaggle.ipynb` v0** (nếu chưa có): nạp model ZIP, đọc TSV bằng `load_records(labeled=False)`, dùng `predict_checkpoint`, xuất NN hai số / PV một số. Chạy trên **toàn bộ dev** của B2 NN seed 43 và B2 PV seed 43. So với `predictions.tsv` của đúng run đó.
2. **Ra file nộp:** chạy PREDICT trên **TSV test bỏ cột gold** (tự tạo từ split test: xóa cột điểm, không chấm, không nhìn điểm). Gọi `write_submission` rồi `validate_submission` với đúng danh sách ID. Mục tiêu là chứng minh đường đi chạy được, **không** phải để xem điểm test.
3. **Đo thời gian và ghi `docs/RUN_GUIDE.md` mục 5**: số giây cho NN dev/test, PV dev/test, GPU gì; các bước chạy PREDICT viết sao cho người khác làm theo được mà không cần hỏi Đạt.
4. **PR** gồm `notebooks/PREDICT_kaggle.ipynb` + `RUN_GUIDE.md`, nhờ Khang review. Không đưa output, weights hay dữ liệu lên Git.

**Dùng gì:** `handoff/week3_dat/` (README, `verify_pv_checkpoint.py`, `import_model_bundles.py`), `predict_checkpoint` trong notebook B2, `write_submission`/`validate_submission` trong `src/compartment/artifacts.py`, `results/<task>/models_seeds43_44.zip`.

**Hoàn thành khi:**

- [ ] Hai run envmatch qua guard môi trường, đủ 5 file trong Output của đúng saved version; có bảng seed 42 envmatch vs pilot cũ (Spearman, RMSE từng output)
- [ ] PREDICT dự đoán lại toàn dev **khớp `predictions.tsv` đến 4 chữ số thập phân**, cả NN lẫn PV; ghi độ lệch lớn nhất (ví dụ `max |Δ| = 3e-6`)
- [ ] Có file nộp test cho NN và PV, `validate_submission` không báo lỗi; báo số dòng, số ID thiếu (phải là 0)
- [ ] `RUN_GUIDE.md` mục 5 có thời gian chạy và các bước; PR đã mở, có người review

### 4.2 Cương: công cụ so sánh hai hệ thống có khoảng tin cậy

**Mục tiêu:** một hàm ai cũng gọi được, nhận hai bộ dự đoán bất kỳ cùng task/split, trả về hiệu từng chỉ số kèm CI95 bootstrap theo expression. Từ nay mọi quyết định giữ/bỏ dựa vào hàm này. Cương làm vì đã giữ scorer (`metrics.py`, `test_scorer.py`) và đã có kinh nghiệm kiểm chứng ở tuần 4.

**Cần làm (theo thứ tự):**

1. **`compare_systems(a, b, task, replicates=2000, seed=42)`** trong `src/compartment/metrics.py`, cạnh `compare_predictions` (dùng lại cách rút expression ở đó, không viết lại):
   - Đầu vào: hai frame dự đoán (đọc từ results ZIP bằng `read_bundle`). Kiểm tra **cùng tập ID, cùng gold**; khác thì báo lỗi, không tự cắt.
   - Mỗi output (NN: ModAvg, HeadAvg; PV: Avg), mỗi chỉ số Spearman, RMSE, MAE, Delta MAE: giá trị A, giá trị B, hiệu (quy ước **dương = A tốt hơn**), CI95, tỉ lệ lần bootstrap A tốt hơn.
   - Bootstrap theo expression, ghép cặp (mục 2.1–2.2). Seed cố định, chạy lại ra đúng số.
   - Hàm nhỏ gộp nhiều seed: nhận danh sách cặp (A_seed, B_seed), trả bảng từng seed + hiệu trung bình + kết luận theo quy tắc mục 2.2.
2. **Test** trong `tests/test_scorer.py`: (a) A trùng B thì hiệu = 0, CI = [0, 0]; (b) A = gold (dự đoán hoàn hảo) với B nhiễu thì CI không chứa 0, đúng dấu; (c) khác tập ID thì báo lỗi; (d) cùng seed chạy hai lần ra đúng một kết quả.
3. **Script dòng lệnh** `scripts/compare.py a.zip b.zip` in bảng markdown. Không làm giao diện web tuần này.
4. **PR trước 20:00 Thứ Sáu 04/12**, nhờ Đạt review, để cả nhóm dùng được từ cuối tuần.
5. **Chấm lại mọi so sánh đã có**, ghi `reports/week5/comparisons.md` (chỉ số, không câu):
   - B2 vs B1, NN và PV, từng seed 42/43/44 (seed 42 dùng envmatch nếu Đạt đã xong).
   - B2 vs B0, để biết B2 có thật sự hơn "đoán trung bình" không, nhất là RMSE ModAvg.
   - Selector R vs S (NN43, NN44) của chính Cương.
   - B3 vs B2 seed 42 (Khang), RoBERTa vs BERT (Phát) nếu có results ZIP.
   - Mỗi dòng kết luận: tốt hơn / kém hơn / chưa phân biệt được.

**Dùng gì:** `compare_predictions`, `evaluate`, `error_groups` trong `metrics.py`; `read_bundle` trong `artifacts.py`; results ZIP trong `results/`; `handoff/week4_cuong/compare_selectors.py` để đối chiếu.

**Hoàn thành khi:**

- [ ] `compare_systems` và hàm gộp seed đã merge qua PR, 4 test đạt, `pytest -q` không lỗi mới
- [ ] Chạy trên cặp B2 vs B1 PV seed 42 ra CI của hiệu MAE **khớp** `compare_predictions` cũ (cùng seed, cùng số lần rút), trong sai số làm tròn
- [ ] `comparisons.md` có đủ các cặp ở bước 5, mỗi cặp có hiệu + CI95 cho cả 4 chỉ số, từng output, và một kết luận theo quy tắc mục 2.2
- [ ] Một đoạn ≤5 dòng: quy tắc CI có làm thay đổi kết luận nào đã ghi trong `docs/RESULTS.md` không

### 4.3 Khang: điểm trần, luật thi, báo cáo giữa kỳ

**Mục tiêu:** nhóm có đủ số liệu để chốt hướng tuần 6, và nhóm biết chắc luật thi (ngày phát test, format, số lượt nộp) khi chỉ còn khoảng 5 tuần.

**Cần làm (theo thứ tự):**

0. **Việc tuần 4 (nếu chưa xong), hạn Thứ Sáu 04/12:**
   - `results/analysis/ceiling.md` (≤1 trang): oracle type-level cạnh B0/B1/B2; phân rã phương sai cho `ModAvg`, `HeadAvg`, `Avg`; 3–5 câu kết luận (mục 2.6).
   - Bảng `SD(dự đoán) / SD(gold)` cho B1, B2, B3, từng output, các seed có sẵn; 1–2 câu: có co về trung bình không.
   - Sheet `experiments` đủ mọi run tuần 3–5, kể cả run âm tính.
1. **`plan/task_facts.md`**: kiểm lại trang Task 5, Forum, CodaBench 17971, email BTC. Mỗi mục ghi nguồn + ngày kiểm: ngày phát test, hạn nộp, số lượt nộp, format file (cột, tên file, nén), official metric, English-only có đủ không, có bắt buộc system paper không. Chưa có nguồn thì ghi "chưa xác nhận". Gửi Đạt trước Thứ Sáu 04/12 để file nộp ở mục 4.1 theo đúng format.
2. **`plan/midterm.md`** (1–2 trang, không trích câu), gửi cả nhóm **muộn nhất 20:00 Thứ Hai 07/12**:
   - Bảng mọi hệ thống: dev từng output, CI so với B2 (lấy từ `comparisons.md` của Cương), so với B0 và oracle.
   - Hệ thống tốt nhất từng task, 3 điểm yếu lớn nhất (ví dụ: PV fallback 18,6%, RMSE ModAvg sát B0, Delta MAE B2 không hơn B1).
   - Danh sách đề cử ≤4 thay đổi cho tuần 6 (lấy từ giả thuyết của Phát, kết quả DeBERTa, đề xuất trong report tuần 4–5).
   - Đề xuất cho các câu hỏi nhóm cần chốt (chưa chốt tuần này):
     1. **Backbone** đi tiếp: BERT / RoBERTa / DeBERTa-v3, dựa trên CI.
     2. **Hướng E/L**: đề xuất **bỏ hẳn** vì không còn thời gian đồng bộ thêm notebook; chỉ giữ nếu có người đã có kết quả dev.
     3. **English-only** có đủ không (theo `task_facts.md`).
     4. **Refit** sau khóa recipe: đề xuất **không refit** (không train lại trên train+dev).
     5. **Lịch mới**: khóa recipe 15/12; run cuối 16/12–22/12; tổng duyệt nộp bài trước 05/01; test dự kiến 10/01.
   - Rủi ro tiến độ.
3. **Review PR** của Đạt (PREDICT) và Phát (nhánh tuần 3), trong 24 giờ kể từ lúc PR mở.

**Dùng gì:** `evaluate` (chấm oracle), pandas/numpy trong `.venv`, results ZIP dev, `comparisons.md` của Cương, report tuần 4–5 của mọi người.

**Hoàn thành khi:**

- [ ] `ceiling.md` và bảng co về trung bình có số và kết luận
- [ ] `task_facts.md` có đủ các mục ở bước 1, mỗi mục có nguồn + ngày hoặc ghi "chưa xác nhận"
- [ ] `midterm.md` gửi nhóm trước 20:00 Thứ Hai 07/12
- [ ] Sheet `experiments` đủ run, không thiếu cột

### 4.4 Phát: lỗi PV, giả thuyết cho tuần 6 và thử DeBERTa-v3

**Mục tiêu:** nhóm có ≥3 giả thuyết đứng trên lỗi thật, và có số liệu để chọn backbone.

**Cần làm (theo thứ tự):**

0. **Việc tuần 4 (nếu chưa xong), hạn 20:00 Thứ Sáu 04/12:**
   - `results/analysis/pv_errors.tsv` (ngoài Git): 10–20 dòng dev PV từ B1/B2 seed 42, gồm B2 hơn B1, B2 kém B1, và **ưu tiên dòng fallback** (B2 PV fallback 43/231 dòng dev, 18,6%). Cột: ID dòng, gold, dự đoán B1/B2, spans, nhãn lỗi, lý do nghi ngờ. Không sửa gold.
   - ≥3 giả thuyết đủ 5 phần (mục 2.8), mỗi cái dựa trên ≥3 dòng lỗi. Gửi Khang trước Thứ Bảy 05/12 để đưa vào `midterm.md`.
   - Report tuần 4 (`reports/week4/Phat.md`) có kết quả RoBERTa tuần 3–4 theo mẫu tuần 4.
1. **Đưa nhánh `phat/week3-pv-pipeline-report` lên `main`:** rebase lên `main` mới (đã có PR #2 của Cương), giải quyết xung đột, chạy `pytest -q`, mở PR, nhờ Cương review. Nhánh có `src/compartment/bundle.py`, `scripts/verify_saved_artifacts.py`, sửa `RUN_GUIDE.md`. File nào không còn cần thì bỏ khỏi PR, ghi lý do trong mô tả PR. `docs/IMPLEMENTATION_REPORT.tex` không thuộc ba trang docs đã thống nhất: chuyển ra Drive hoặc ghi rõ trong PR vì sao cần giữ.
2. **DeBERTa-v3:** trên bản copy B2 (bản đã dùng thử RoBERTa), chỉ đổi `backbone='microsoft/deberta-v3-base'` + `revision` đã pin. `SMOKE=True` trước, rồi chạy B2 NN seed 42 và B2 PV seed 42 (2 run, môi trường mới). Lỗi tokenizer (DeBERTa-v3 cần `sentencepiece`) hoặc lỗi offset mapping thì ghi lại, báo Đạt, **không sửa `align`**.
3. So DeBERTa với `B2_seed42_envmatch` (NN) và B2 PV seed 42 bằng `compare_systems` (nếu đã merge); nếu không thì dùng quy tắc tuần 4, ghi "tạm thời". Còn quota và kết quả triển vọng thì thêm seed 43.

**Dùng gì:** results ZIP PV của Đạt, web (`streamlit run app/streamlit_app.py`, Results explorer), `results/pv/comparison_seed42/paired_error_analysis.tsv`, `alignment_failures.tsv`, bản copy B2 RoBERTa.

**Hoàn thành khi:**

- [ ] `pv_errors.tsv` đủ trường cho 10–20 dòng, có số dòng fallback theo từng nhãn lỗi
- [ ] ≥3 giả thuyết đủ 5 phần, mỗi cái kiểm được bằng một chỉ số có trong `evaluate`/`error_groups`/`compare_systems`, và đã gửi Khang
- [ ] PR nhánh tuần 3 đã mở (hoặc merge), `pytest -q` đạt, có người review
- [ ] DeBERTa có đủ 2 run (5 file trong Output, link saved version), bảng so với BERT cùng seed; ghi rõ fallback và truncation của DeBERTa so với BERT

## 4. Report cuối tuần: mẫu để điền

Mỗi người nộp **một file `reports/week5/<Tên>.md`, tối đa 1 trang**, trước 20:00 Thứ Ba 08/12. Khang đọc trước "Kết luận 1 dòng", mục 2 và mục 6.

```markdown
# Report tuần 5: <Tên> · việc: <tên việc>

**Kết luận 1 dòng:** ...
(Có so mô hình: ghi "tốt hơn / kém hơn / chưa phân biệt được" theo CI. Dưới 3 seed thì thêm "tạm thời".)

## 0. Việc tuần 4 còn dở

- [x] / [ ] <việc> · ghi chú nếu chưa xong: còn thiếu gì, khi nào xong

## 1. Đã chạy / đã làm gì

| Run hoặc sản phẩm | Task | Seed | GPU | Số phút | Link saved version / PR / đường dẫn file |
| ----------------- | ---- | ---- | --- | ------- | ---------------------------------------- |
|                   |      |      |     |         |                                          |

## 2. Kết quả so sánh (dev)

A = hệ thống của mình, B = mốc. Hiệu dương = A tốt hơn. CI95 bootstrap theo expression.
| Output · chỉ số | B | A | Hiệu | CI95 | Kết luận |
|---|---:|---:|---:|---|---|
| NN ModAvg · Spearman ↑ | | | | | |
| NN ModAvg · RMSE ↓ | | | | | |
| NN HeadAvg · Spearman ↑ | | | | | |
| NN HeadAvg · RMSE ↓ | | | | | |
| PV Avg · Spearman ↑ | | | | | |
| PV Avg · RMSE ↓ | | | | | |
(Dòng nào không chạy thì bỏ. MAE và Delta MAE để trong file chi tiết, chỉ đưa lên đây nếu khác kết luận.)

## 3. Phần riêng của việc mình

- Đạt: bảng envmatch vs pilot cũ; độ lệch lớn nhất PREDICT vs `predictions.tsv` (NN, PV); file nộp: số dòng, kết quả `validate_submission`; thời gian chạy.
- Cương: số test, kết quả đối chiếu với `compare_predictions`; đường dẫn `comparisons.md`; kết luận nào trong `RESULTS.md` bị đổi.
- Khang: số oracle, tỉ lệ phương sai, bảng `SD(dự đoán)/SD(gold)`; các mục `task_facts.md` đã xác nhận / chưa.
- Phát: số dòng `pv_errors.tsv` theo nhãn lỗi (chỉ ID); tên ≥3 giả thuyết; fallback/truncation DeBERTa vs BERT.

## 4. Hiểu thêm được gì, có gì bất ngờ

-

## 5. Bug và vướng mắc

- Bug đã gặp, đã đi tiếp:
- Đang bị chặn, cần giúp:

## 6. Đề xuất cho tuần 6

- Một thay đổi mình muốn thử ở tuần 6, viết đủ 5 phần:
  vấn đề → giả thuyết → một thay đổi → chỉ số/slice → điều kiện giữ/bỏ
- Hướng mình nên giữ / bỏ, vì sao (1–2 dòng):

Giờ làm tay: ... · Giờ GPU đã dùng: ...
```
