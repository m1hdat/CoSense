# Report tuần 6: Khang · việc: `recipe_final.md`, review so backbone, fallback/truncation

**Kết luận 1 dòng:** `plan/recipe_final.md` đã viết và Khang duyệt (split 504/231, NN dùng DeBERTa-v3, PV giữ BERT); đề xuất backbone của Cương hợp lý nhưng chưa phải kết luận chắc (xem mục 2); luật nộp ở `task_facts.md` vẫn **chưa xác nhận**.

## 1. Đã làm

| Sản phẩm | Đường dẫn |
|---|---|
| Recipe | [plan/recipe_final.md](../../plan/recipe_final.md) (Khang duyệt, quyết định của Khang) |
| `task_facts.md` | chưa đủ mục: số lượt nộp, format, official metric còn "chưa xác nhận" |
| Run GPU | không có |

## 2. Review `compare_systems` và `backbone.md` của Cương

Người review: Khang (đọc, chạy lại test; không chạy lại bootstrap).

- **Test:** `pytest -q` báo 7 test lỗi trên Windows (`UnicodeDecodeError: charmap`, đọc file không chỉ định UTF-8). Với `PYTHONUTF8=1`: **159 passed, 4 skipped**. Lỗi nằm ở môi trường, không phải ở tính toán; Cương nên đặt `encoding='utf-8'` khi mở file.
- **Áp dụng rule (đối chiếu `week6.md` mục 2):**
  - NN DeBERTa **đạt**: Spearman dương ở mọi output và seed; CI gộp HeadAvg dương ([0,034; 0,139]); không output nào RMSE kém đi. ModAvg CI gộp còn chứa 0.
  - PV DeBERTa **không đạt**: Spearman dương cả 3 seed nhưng CI gộp [−0,019; 0,271] chứa 0 → giữ BERT.
  - RoBERTa không đạt (Spearman không dương ở mọi seed, cả NN và PV).
- **Lưu ý cho recipe:**
  - PV chỉ có 24 expression nên CI rộng; mean DeBERTa +0,112 là lớn, giữ BERT là lựa chọn thận trọng, chưa phải bằng chứng DeBERTa kém.
  - CI chỉ phản ánh mẫu expression, không phản ánh nhiễu train (Cương đã ghi); phân tích exploratory, không hiệu chỉnh nhiều so sánh.
  - Delta MAE NN của DeBERTa tăng nhẹ ở điểm ước lượng, CI chứa 0.
  - Chưa có link saved notebook version (chỉ có link Dataset v1); thời điểm train chưa chứng minh được.
- **Kết luận review:** đồng ý với cách áp rule và đề xuất NN DeBERTa, PV BERT. Chưa kiểm lại công thức bootstrap ngoài việc chạy test.

## 3. Fallback và truncation theo backbone

Nguồn: [scripts/week6/cuong/audit.json](../../scripts/week6/cuong/audit.json), 18 run B2, split 504/231, `max_length` 128.

| Task | Backbone | Train fallback | Dev fallback | Truncation (train, dev) |
|---|---|---:|---:|---|
| NN | BERT / RoBERTa / DeBERTa-v3 | 68 / 2479 | 14 / 504 | 0, 0 |
| PV | BERT / RoBERTa / DeBERTa-v3 | 161 / 1100 | 43 / 231 | 0, 0 |

Ba backbone cho cùng số fallback và truncation ở mọi seed. PV dev fallback 43/231 (18,6%) khớp số ở tuần 5. Điều này nhất quán với việc fallback do `align` quyết định (không đổi), nhưng đó là suy luận, không kiểm lại bằng cách chạy tokenizer.

## 4. Bug và vướng mắc

- 7 test lỗi encoding trên Windows (mục 2).
- Chưa có handoff/report tuần 6 của Phát; handoff Phát viết hộ ([handoff/week6/phat.md](../../handoff/week6/phat.md)) chỉ dựa trên audit của Cương.
- 4 smoke B1 (DeBERTa/RoBERTa × NN/PV) chưa thấy bằng chứng. Với recipe hiện tại chỉ cần smoke B1 DeBERTa NN.

## 5. Đề xuất cho tuần 7

Chạy smoke B1 DeBERTa NN trước 12 run cuối. Vấn đề → có thể B1 DeBERTa lỗi tokenizer/offset khi bỏ cột câu → chạy `SMOKE=True` 16 dòng → chỉ số: không lỗi, fallback bằng B2 → bỏ nếu lỗi và báo nhóm trước khi đổi recipe.

## 6. Smoke B1 DeBERTa-v3 NN (24/12)

Nguồn: log và notebook tải về từ [Kaggle](https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn) (saved version: https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn?scriptVersionId=387345505, Khang cung cấp 25/12; đối chiếu notebook tải về 25/12: là bản cũ, khác bản repo ở guard dtype và tên file xuất). NN, B1, seed 42, `SMOKE=True`, `microsoft/deberta-v3-base`, `EVALUATE_LOCAL_TEST=False`. Môi trường: Tesla T4, torch 2.11.0+cu130, transformers 5.20.2.

| Mục | Kết quả |
|---|---|
| Dữ liệu | split 2479/504/507; alignment exact 2478, inflection 914, ambiguous 98 (toàn bộ train+dev+test) |
| Smoke | 16 dòng train, 16 dòng dev, 1 epoch, 2 batch, 1 optimizer step |
| Train loss | 19,763 (batch 1), 19,465 (trung bình epoch) |
| Dev ModAvg | Spearman -0,052, RMSE 3,761, Delta MAE 0,469 |
| Dev HeadAvg | Spearman -0,377, RMSE 3,437, Delta MAE 0,281 |
| Thời gian | train 6,41 s; cả notebook 149 s (papermill) |
| Output | `OUTPUTS_READY`; complete ZIP 2807,3 MiB, results ZIP 0,0 MiB (làm tròn) |

**Kết luận:** smoke chạy hết từ đọc split đến xuất ZIP, không lỗi tokenizer/offset với B1 DeBERTa. Đủ để mở cổng cho 12 run cuối về mặt "chạy được". Metric của smoke (16 dòng, 1 epoch, loss ~19) không nói gì về chất lượng; không so với BERT.

**Chưa kiểm:**
- Tiêu chí "fallback bằng B2" ở mục 5: log không in số fallback (nằm trong `run_metadata.json` của ZIP, chưa mở). B1 luôn dùng expression nên không có fallback theo định nghĩa trong `encode`, đây là suy luận từ code.
- PV với DeBERTa (recipe chốt PV dùng BERT nên không cần).
- Notebook Kaggle đã smoke không giống hệt bản đưa vào repo (`notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb`, sinh bằng `scripts/week6/khang/build_nn_deberta_b1_notebook.py`): bản repo thêm guard dtype giống B2 DeBERTa (ép forward về dtype của head, kiểm dự đoán hữu hạn) và đổi tên file xuất. Các guard không đổi số khi encoder đã FP32, nhưng bản repo chưa chạy trên Kaggle; test chỉ kiểm hợp đồng chuỗi và biên dịch code, không train.

**Lưu ý nhỏ:** cell 9 tìm `NN_DeBERTaV3_B1_seed42_smoke_ARTIFACTS.json` nhưng cell 7 xuất tên `NN_B1_seed42_smoke_ARTIFACTS.json`, nên log thấy export chạy hai lần (thêm ~35 s, ZIP 2,8 GB ghi lại). Không gây lỗi, nhưng bản trong repo đã sửa: tên `tag` ở cell kiểm tra khớp cell xuất.

Giờ GPU dùng thêm: khoảng 2,5 phút (149 s) trên T4.

Giờ làm tay: chưa ghi · Giờ GPU đã dùng: ~2,5 phút (smoke 24/12)
