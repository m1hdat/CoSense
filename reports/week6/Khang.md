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

Giờ làm tay: chưa ghi · Giờ GPU đã dùng: 0
