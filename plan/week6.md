# Tuần 6 (09/12–15/12): chốt split và backbone, khóa recipe

**Hạn chạy GPU: 20:00 Chủ Nhật 13/12 · Report: 20:00 Thứ Ba 15/12 · Khóa recipe: 15/12**

Bản viết lại ngày 12/12, thay bản trước: phần còn lại của tuần không đủ cho mọi thử nghiệm đã định.

## 1. Tuần này làm gì

1. Dùng **một split duy nhất**: bundle trên `main`, dev **505 NN / 236 PV**. Số trên split cũ 504/231 chỉ để tham khảo, không đưa vào bảng so sánh.
2. So **hai backbone ứng viên** `FacebookAI/roberta-base` và `microsoft/deberta-v3-base`, mốc `bert-base-uncased`. Chỉ B2, seed 42, 43, 44.
3. Làm `compare_systems`, rồi ghi **`plan/recipe_final.md`**.

**Không làm trước khi khóa recipe:** quét `lr` (giữ 2e-5), `layer=8`, sửa fallback ở bước tokenize, `ensemble.py`, decision model.

| Backbone | Revision |
| --- | --- |
| `bert-base-uncased` (mốc) | `86b5e09` |
| `FacebookAI/roberta-base` | `e2da8e2` |
| `microsoft/deberta-v3-base` | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` |

| Cần có | NN seed 42 | NN 43, 44 | PV seed 42 | PV 43, 44 |
| --- | --- | --- | --- | --- |
| BERT B2 | đã có | **Đạt** | đã có | **Đạt** |
| RoBERTa B2 | **Đạt** | **Đạt** | đã có (Phát) | đã có (Phát) |
| DeBERTa B2 | đã có (Phát) | **Phát** | đã có (Phát) | **Phát** |

## 2. Quy tắc chung

- Giữ mọi quy tắc của `week5.md` mục 2.
- **Internal test vẫn đóng** (`EVALUATE_LOCAL_TEST=False`).
- Chỉ đổi backbone và tokenizer đi kèm. Giữ nguyên head, loss, `lr`, batch, epochs, patience, `max_length`, fallback.
- `SMOKE=True` trước mỗi cấu hình mới.
- Ghi loại GPU và phiên bản thư viện của từng run. Run đã có chạy khác thời điểm, khác môi trường thì ghi rõ trong report.

**Điều kiện đổi backbone** (xét riêng NN và PV, ghi vào report trước khi chấm):

- Một ứng viên **đạt** khi so với BERT cùng seed: hiệu Spearman dương ở cả 3 seed, CI gộp không chứa 0 ở ít nhất một output, và không output nào có RMSE kém đi với CI không chứa 0.
- Cả hai cùng đạt: chọn backbone có Spearman dev trung bình cao hơn.
- Không ứng viên nào đạt, hoặc không đủ 3 seed trước hạn GPU: **giữ BERT**.

## 3. Việc từng người

### 3.1 Đạt: mốc BERT và RoBERTa NN (7 run)

1. BERT B2 seed 43, 44, NN và PV, trên bundle 505/236 (4 run).
2. RoBERTa B2 NN seed 42, 43, 44 (3 run). Tạo notebook từ B2 NN, lấy cách đổi backbone ở `notebooks/PV_RoBERTa_*`.
3. Mở PR cho branch `mdat-week5` (PREDICT, `RUN_GUIDE.md`), nhờ Khang review.

Hoàn thành khi:

- [ ] Đủ 7 run, mỗi run có results ZIP và link saved version
- [ ] Results ZIP đã gửi Cương (Drive), dev đúng 505/236 dòng
- [ ] PR đã mở

### 3.2 Phát: DeBERTa 3 seed (4 run)

1. DeBERTa B2 seed 43, 44, NN và PV, từ notebook seed 42 (chỉ đổi seed).
2. `SMOKE=True` cho B1 NN và PV với DeBERTa và RoBERTa, để tuần 7 chạy được ngay dù chọn backbone nào.
3. Gửi Cương results ZIP các run DeBERTa và RoBERTa PV đã có.

Hoàn thành khi:

- [ ] Đủ 4 run, có results ZIP và link saved version
- [ ] 4 smoke B1 không lỗi
- [ ] Ghi số dòng fallback và truncation của từng backbone

### 3.3 Cương: `compare_systems` (hạn 14/12)

1. `compare_systems` và hàm gộp nhiều seed theo đặc tả `week5.md` mục 4.2 bước 1–2.
2. Bảng RoBERTa và DeBERTa so với BERT cùng seed, từng output, ghi `reports/week6/backbone.md`.

Hoàn thành khi:

- [ ] Test đạt, `pytest -q` không lỗi mới, PR có người review
- [ ] Bảng có từng seed, gộp, CI95 và kết luận theo mục 2

### 3.4 Khang: luật thi và `recipe_final.md`

1. `plan/task_facts.md`: format nộp, official metric, ngày phát test, số lượt nộp; mỗi mục có nguồn và ngày, chưa có thì ghi "chưa xác nhận".
2. `plan/recipe_final.md`: split, backbone và revision cho NN và PV, tiền xử lý, `lr`, batch, epochs, patience, `max_length`, chọn checkpoint theo dev Spearman, không refit, danh sách 12 run cuối.
3. Mở PR; Khang duyệt là đủ (quyết định 24/12), không cần 3 người còn lại approve.

Hoàn thành khi:

- [x] `task_facts.md` đủ mục (mục chưa có nguồn ghi "chưa xác nhận"; Codabench chưa đọc được)
- [x] `recipe_final.md` Khang duyệt
- [ ] `recipe_final.md` đã merge vào `main`

## 4. Report

Mỗi người một file `reports/week6/<Tên>.md`, tối đa 1 trang: kết luận một dòng; bảng run (task, seed, GPU, số phút, link saved version); kết quả hoặc sản phẩm; bug và vướng mắc.
