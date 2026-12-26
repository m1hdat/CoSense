# Report tuần 9: Đạt · file nộp trung bình 3 seed

**Kết luận:** `PREDICT_kaggle.ipynb` xuất được TSV trung bình 3 seed cho NN (DeBERTa-v3 B2) và PV (BERT B2), đã chạy với checkpoint thật trên Kaggle T4 và CPU, input dev không gold. Trên dev, trung bình 3 seed có RMSE thấp hơn cả ba seed ở mọi output; Spearman cao hơn cả ba seed ở NN, riêng PV thấp hơn seed 43 một chút.

## 1. So trên dev (Spearman / RMSE)

| Output | Trung bình 3 seed | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|---|
| NN ModAvg | **0,5596 / 0,7371** | 0,5279 / 0,7421 | 0,5379 / 0,7876 | 0,5328 / 0,7574 |
| NN HeadAvg | **0,6893 / 0,6285** | 0,6698 / 0,6629 | 0,6767 / 0,6376 | 0,6565 / 0,6661 |
| PV Avg | 0,5211 / **0,8884** | 0,4842 / 0,9182 | **0,5237** / 0,9118 | 0,4838 / 0,9168 |

NN 504 dòng/67 expression, PV 231 dòng/24 expression. `compare_systems`, bootstrap theo expression, 10.000 lần, RNG 42, CI 95% chưa hiệu chỉnh cho nhiều phép so.

- CI nằm hẳn về phía trung bình 3 seed ở 6/18 phép so, tất cả thuộc NN: ModAvg Spearman so với seed 42; ModAvg RMSE so với seed 43, 44; HeadAvg Spearman so với seed 44; HeadAvg RMSE so với seed 42, 44. Chi tiết: [CSV](../../scripts/week9/dat/DEV_ENSEMBLE_COMPARISON.csv).
- PV: cả 6 CI đều chứa 0, nên chưa phân biệt được trung bình với từng seed. Không phép so nào có CI nghiêng hẳn về seed đơn.
- Trung bình 3 seed của B2 cũng tốt hơn của B1 trên dev (điểm số, chưa tính CI): NN ModAvg 0,5596 so với 0,5555; HeadAvg 0,6893 so với 0,6184; PV 0,5211 so với 0,3734.

## 2. Nguồn số liệu

Dự đoán dev và checkpoint lấy từ grid tuần 7 (cùng recipe, split 504/231, seed 42/43/44). Với seed 44, `best.pt` có hash trong inventory trùng final run tuần 8 và dự đoán dev giống hệt. Seed 42/43: số dev khớp số Khang (NN B2) và mean ± SD của Cương (PV B2) đã ghi; chưa đối chiếu hash với checkpoint final của hai bạn. Không đọc internal test.

## 3. Chạy notebook với checkpoint thật

| Task | Dòng/ID | Fallback mỗi seed | Lệch tối đa so với lúc train: T4 / CPU | Thời gian 3 seed: T4 / CPU |
|---|---|---|---|---|
| NN | 504, đúng ID và thứ tự | 14 | 0 / 0,000005 | 66 giây / 7,3 phút |
| PV | 231, đúng ID và thứ tự | 43 | 0 / 0,000004 | 18 giây / 1,9 phút |

- Thời gian gồm nạp model, tokenize và inference; T4 là Tesla T4, torch 2.11.0+cu130, transformers 5.20.2.
- ZIP output Kaggle đã kiểm: CRC, hash file, ID, thứ tự, giá trị hữu hạn; điểm trung bình tính lại từ 3 seed khớp file nộp.
- Cả hai file qua `validate_submission`. Đã kiểm SHA-256 của 6 checkpoint tải về so với inventory.
- **Lỗi đã sửa:** PREDICT dừng với DeBERTa (`Half and Float`) vì encoder nạp ở float16; thêm `self.encoder.float()` như notebook train.
- Test: 184 passed khi chạy toàn bộ theo 5 nhóm; test thêm sau đó cho notebook chạy ngay cũng qua.

## 4. Vướng mắc

- Run Kaggle dùng [PREDICT_3SEED_DEV_kaggle.ipynb](../../scripts/week9/dat/PREDICT_3SEED_DEV_kaggle.ipynb); chưa nhận link saved version.
- Bốn Dataset output tuần 7 đang ở chế độ **công khai**, có `predictions.tsv` chứa câu và gold; plan ghi là Dataset riêng tư. Chủ Dataset cần quyết định chuyển sang riêng tư.
