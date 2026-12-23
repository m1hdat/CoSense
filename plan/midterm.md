# Midterm: tổng kết hệ thống và đề xuất (viết bù 22/12/2026)

Hạn gốc là 07/12; bản này viết sau khi đã có thêm số liệu tuần 5–7. Chỉ dev, không dùng internal/official test. Không trích câu dữ liệu. CI là bootstrap theo expression, 10.000 lần, **exploratory**, từ [reports/week5/comparisons.md](../reports/week5/comparisons.md) của Cương (đã có trên main, cập nhật 16/12). Chưa hiệu chỉnh so sánh bội; CI pooled chỉ đo lấy mẫu expression, không đo biến thiên huấn luyện trong tương lai. "Hiệu" dương = A tốt hơn. Cập nhật lần 2: 23/12/2026.

## 1. Bảng hệ thống

Split cũ NN 504 / PV 231, trung bình 3 seed 42/43/44 (B3 một seed). CI so với B2 là hiệu của hệ thống đó trừ B2 theo chiều "tốt hơn".

| Output | B0 RMSE | B1 Spearman / RMSE | B2 Spearman / RMSE | Oracle Spearman / RMSE | Hệ thống so với B2 (CI95 hiệu RMSE) |
|---|---:|---:|---:|---:|---|
| NN ModAvg | 0,938 | 0,446 / 0,925 | 0,468 / 0,928 | 0,768 / 0,507 | RoBERTa: hiệu RMSE +0,100 [0,035; 0,176] → **tốt hơn**; B3 (1 seed): +0,164 [0,094; 0,230] nhưng Spearman không khác |
| NN HeadAvg | 0,934 | 0,557 / 0,783 | 0,582 / 0,756 | 0,810 / 0,480 | RoBERTa: +0,038 [−0,044; 0,149] → chưa phân biệt được |
| PV Avg | 1,085 | 0,363 / 1,030 | 0,497 / 0,916 | 0,720 / 0,720 | RoBERTa: −0,031 [−0,095; 0,030] → chưa phân biệt được |

So B2 với mốc đơn giản hơn (hiệu RMSE, dương = B2 tốt hơn; ND = chưa phân biệt được):

| So sánh | NN ModAvg | NN HeadAvg | PV Avg |
|---|---|---|---|
| B2 vs B0, seed 42 / 43 / 44 | −0,037 ND / +0,004 ND / +0,060 ND | +0,126 tốt hơn / +0,204 tốt hơn / +0,202 tốt hơn | +0,167 tốt hơn / +0,173 tốt hơn / +0,168 ND |
| B2 vs B1, pooled 3 seed | −0,003 [−0,048; 0,039] ND | +0,027 [−0,029; 0,088] ND | +0,114 [0,003; 0,227] tốt hơn |
| Selector R vs S, seed 43+44 (R = chọn theo RMSE) | +0,036 [0,005; 0,064] R tốt hơn | −0,022 [−0,045; 0,004] ND (Spearman: S tốt hơn) | không có (PV chỉ seed 43, R trùng S) |
| Bias vs B2, seed 42 | +0,113 [0,064; 0,167] tốt hơn | +0,008 ND (Spearman: B2 tốt hơn) | không có |

Split mới NN 505 / PV 236, seed 42, một seed (tạm thời), DeBERTa-v3 so với BERT B2 theo `reports/week5/Phat.md`:

| Output | Spearman BERT → DeBERTa | RMSE BERT → DeBERTa | Nhãn theo luật của Phát |
|---|---|---|---|
| NN ModAvg | 0,535 → 0,595 | 0,836 → 0,724 | better (chưa có CI) |
| NN HeadAvg | 0,492 → 0,627 | 0,797 → 0,737 | better (chưa có CI) |
| PV Avg | 0,534 → 0,730 | 0,939 → 0,794 | better (chưa có CI) |

Không đặt hai bảng cạnh nhau như cùng một thang: split khác (504/231 và 505/236), nên số DeBERTa không so trực tiếp với B1/B2 ở bảng trên. Grid 36 run cùng split 504/231 do Đạt báo (nhánh `mdat/week6`) nói DeBERTa-v3 B2 dẫn đầu trung bình ba output trong nhóm B2; chưa có CI cho grid đó trong tài liệu này.

## 2. Hệ thống tốt nhất và 3 điểm yếu

- **Tốt nhất hiện tại (tạm thời):** DeBERTa-v3 B2 cho cả NN và PV, theo dev một seed. Chưa có CI, chưa có seed 43/44 trên split 505/236.
- **Yếu 1:** B2 BERT còn cách oracle xa (Spearman 0,47 / 0,58 / 0,50 so với 0,77 / 0,81 / 0,72). RMSE ModAvg của B2 (0,928) gần bằng B0 (0,938), và ở cả 3 seed B2 chưa phân biệt được với B0 trên chỉ số này.
- **Yếu 2:** trong từng expression, B2 NN không hơn B1 và kém đáp án "mọi câu cùng điểm": Delta MAE của B1 tốt hơn B2 có ý nghĩa ở pooled 3 seed cho cả ModAvg (hiệu −0,033) và HeadAvg (−0,037), CI không chứa 0. Context chưa giúp phân biệt các câu. B2 hơn B1 trên RMSE chỉ ở PV pooled.
- **Yếu 3:** PV fallback 43/231 dòng dev BERT (18,6%); DeBERTa trên split mới 32/236 dòng dev PV và 21/505 dòng NN. Dự đoán đều trên mức gold (lệch trung bình dương ở cả 20 cặp run × output).

## 3. Đề cử thay đổi cho tuần 6 (đã qua; ghi để đối chiếu)

Lưu ý: chưa có `pv_errors.tsv` và giả thuyết của Phát trong repo, nên các đề cử dưới đây rút từ report tuần 4–5 và `comparisons.md`, không từ giả thuyết của Phát.

1. Chốt backbone bằng CI trên **cùng split**, 3 seed (đã được đưa vào kế hoạch tuần 6–7).
2. Giảm fallback PV bằng cách khác `align` (cấm sửa `align`; chỉ nếu BTC hoặc nhóm đồng ý đổi quy tắc).
3. Hiệu chỉnh lệch trung bình dương (tối đa khoảng 4,5% MSE nếu chỉnh độ trải; phần lệch² chiếm 13–34% MSE ModAvg của B2), ghi như biến thể riêng.
4. Chỉ làm tiếp khi có CI: không giữ thay đổi nào chỉ vì một seed hơn.

## 4. Đề xuất cho 5 câu hỏi cần chốt

| Câu | Đề xuất | Căn cứ |
|---|---|---|
| Backbone | Đi tiếp với DeBERTa-v3, giữ BERT làm mốc; chốt sau khi có CI 3 seed cùng split | DeBERTa dẫn ở một seed; RoBERTa chỉ hơn BERT ở RMSE ModAvg |
| Hướng E/L | Bỏ | không còn thời gian đồng bộ; không ai báo kết quả dev |
| English-only | Chưa trả lời được | `task_facts.md`: chưa xác nhận có ranking riêng; cần email BTC |
| Refit | Không refit (giữ internal test sạch) | quyết định kế hoạch |
| Lịch | Test 10/01/2027 (đã xác nhận từ trang Task 5); chốt giờ theo 23:59 UTC-12 | `task_facts.md` |

## 5. Rủi ro tiến độ

- Format nộp, số lượt, official metric chưa xác nhận (Codabench chưa đọc được); ngày test chỉ còn khoảng 19 ngày kể từ 22/12.
- `compare_systems` và `comparisons.md` đã có trên main, nhưng handoff của Cương ghi chưa có PR hay review của Đạt; PREDICT notebook và grid 36 run vẫn nằm trên nhánh chưa merge (`mdat-week5`, `mdat/week6`).
- Hai split (504/231 và 505/236) chưa thống nhất trên main; mọi so sánh chéo split không hợp lệ.
- Phần lớn kết luận mới một seed; CI của Cương không đo biến thiên huấn luyện trong tương lai.
