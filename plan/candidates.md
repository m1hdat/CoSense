# Bài nộp ứng viên (chọn chỉ theo dev)

**Trạng thái (30/12/2026): đủ số dev của 12 run và mean 3 seed, chưa chọn bài nộp (chờ G3).** Không chọn theo internal test.

**Quy tắc mặc định** (`week8.md` mục 3.4): chính = trung bình 3 seed của hệ tốt nhất theo dev, từng task riêng; dự phòng = một seed tốt nhất theo dev.

## Số dev (split 504 NN / 231 PV; mỗi ô là Spearman ρ / RMSE)

| Task | Hệ | Seed 42 | Seed 43 | Seed 44 | Mean 3 seed |
|---|---|---|---|---|---|
| NN HeadAvg | B2 DeBERTa-v3 | 0,6698 / 0,6629 | 0,6767 / 0,6376 | 0,6565 / 0,6661 | 0,6893 / 0,6285 |
| NN ModAvg | B2 DeBERTa-v3 | 0,5279 / 0,7421 | 0,5379 / 0,7876 | 0,5328 / 0,7574 | 0,5596 / 0,7371 |
| NN HeadAvg | B1 DeBERTa-v3 | 0,6172 / 0,6930 | 0,6016 / 0,7298 | 0,5939 / 0,7838 | 0,6184 / 0,7203 |
| NN ModAvg | B1 DeBERTa-v3 | 0,5458 / 0,7760 | 0,5660 / 0,7501 | 0,5236 / 0,8786 | 0,5555 / 0,7829 |
| PV Avg | B1 BERT | 0,3870 / 1,0234 | 0,3463 / 1,0295 | 0,3563 / 1,0368 | 0,3734 / 1,0148 |
| PV Avg | B2 BERT | 0,4842 / 0,9182 | 0,5237 / 0,9118 | 0,4838 / 0,9168 | 0,5211 / 0,8884 |

Nguồn: seed đơn ở [reports/week8](../reports/week8/Khang.md); mean3 ở [dev_metrics.csv](../scripts/week9/cuong/dev_metrics.csv) (checkpoint grid tuần 7, không phải final run).

## CI: mean 3 seed B2 so với từng seed B2 (bootstrap theo expression, 10.000 lần, CI95 chưa hiệu chỉnh)

- NN: CI nghiêng hẳn về mean ở 6/12 phép so (ModAvg ρ vs seed 42; ModAvg RMSE vs 43, 44; HeadAvg ρ vs 44; HeadAvg RMSE vs 42, 44).
- PV: cả 6 CI chứa 0, chưa phân biệt được mean với từng seed. Chi tiết: [CSV](../scripts/week9/dat/DEV_ENSEMBLE_COMPARISON.csv).
- **B2 so với B1** (gộp 3 seed, tuần 7, [results.md](../reports/week7/results.md)): HeadAvg ρ +0,063 [0,003; 0,135], B2 hơn; ModAvg ρ −0,012 [−0,060; 0,039], chưa phân biệt được; PV ρ +0,134 [−0,027; 0,301], CI còn chứa 0. Đây là hiệu của điểm từng seed gộp lại, không phải CI cho mean 3 seed.

## Đề xuất chọn (theo dev)

| Task | Chính | Dự phòng | Lý do (dev) |
|---|---|---|---|
| NN | B2 DeBERTa-v3, trung bình 3 seed | B2 seed 43 | Mean B2 cao hơn **cả ba seed B2** ở ModAvg ρ và HeadAvg ρ, và có RMSE thấp nhất. HeadAvg ρ hơn B1 mean rõ (0,6893 so với 0,6184). Seed 43 là seed B2 tốt nhất ở cả ModAvg ρ (0,5379) và HeadAvg ρ (0,6767). |
| PV | B2 BERT, trung bình 3 seed | B2 seed 43 | Mean B2 hơn B1 (ρ 0,5211 so với 0,3734; RMSE 0,8884 so với ≥ 1,02 của mọi seed B1). Seed 43 là seed B2 tốt nhất theo ρ (0,5237). |

## Ứng viên khác: hệ `dat-final`

Ghép model cặp (cụm từ, câu) với LLM mở, làm cả tiếng Anh và tiếng Đức. Hệ này được chấm bằng 5 fold chứ không phải trên dev 504/231, nên đừng so số của nó với bảng ở trên. So trên cùng fold với hệ đang khóa: [docs/DAT_FINAL.md](../docs/DAT_FINAL.md).

## Điều cần nói rõ khi chốt

- **PV: mean không "tốt hơn" từng seed** theo quy tắc `rehearsal_1.md`: ρ mean 0,5211 thấp hơn seed 43 (0,5237) và cả 6 CI chứa 0. Chọn mean 3 seed vì RMSE thấp nhất và theo quy tắc mặc định, không vì ρ; ghi vậy ở G3.
- **NN ModAvg: B2 hơn B1 rất ít** (0,5596 so với 0,5555), CI gộp 3 seed chứa 0, không kết luận từ chênh lệch này. Lý do chọn B2 cho NN chủ yếu là HeadAvg.
- Cần chốt mỗi output NN (ModAvg, HeadAvg) có dùng chung một hệ không; ở đây cả hai đều ra B2.
- Dự phòng "một seed tốt nhất" chọn theo dev; PV có 24 expression nên thứ hạng seed không ổn định.
- Số seed 42/43 chưa đối chiếu hash checkpoint với final run tuần 8 (`reports/week9/Dat.md` mục 2).

Biên bản G3 (xác nhận bài nộp chính/dự phòng): ghi sau khi họp, không điền trước.
