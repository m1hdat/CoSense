# Tuần9 — Cương: dev ensemble, nhóm lỗi và tiền xử lý

Phân tích chỉ dùng dev NN504/67 expressions và PV231/24 expressions; không chấm internal test. B2 mean3 là hệ tham chiếu hiện hành từ phần Đạt, chưa xác minh G3 đã chốt bài nộp chính/dự phòng. Backbone/recipe giữ nguyên.

## NN B1: ba seed và trung bình điểm

| Hệ | ModAvg ρ / RMSE | HeadAvg ρ / RMSE | Fallback |
|---|---|---|---:|
| 42 | 0.5458 / 0.7760 | 0.6172 / 0.6930 | 0 |
| 43 | 0.5660 / 0.7501 | 0.6016 / 0.7298 | 0 |
| 44 | 0.5236 / 0.8786 | 0.5939 / 0.7838 | 0 |
| mean3 | 0.5555 / 0.7829 | 0.6184 / 0.7203 | 0 |

Mean3 là trung bình prediction trên cùng ID, không phải trung bình metric. HeadAvg có Spearman cao hơn cả ba seed nhưng chênh lệch nhỏ, RMSE kém seed42; ModAvg Spearman và RMSE đều kém seed43. Không tuyên bố thắng toàn hệ; chưa tính CI riêng cho B1. Giữ quy tắc đọc tại `plan/rehearsal_1.md`.

Đã chạy PREDICT thật trên CPU, input không gold/Std, ba checkpoint grid pin version1 và xác minh inventory. Seed44 trùng hash checkpoint final Đạt. Hai complete ZIP final mới tải đã được đối chiếu: best.pt/tokenizer/encoder42/43 trùng byte với grid, config.json cùng giá trị nhưng khác thứ tự khóa; source identity đã xác nhận. Core model/inference/ensemble giữ nguyên `notebooks/PREDICT_kaggle.ipynb` đã merge.

| Seed | Giây nạp/tokenize/infer | Lệch prediction tối đa | Metric khớp 4 chữ số | Fallback |
|---|---:|---:|---|---:|
| 42 | 44.62 | 3.34e-06 | đạt | 0 |
| 43 | 35.28 | 7.99e-06 | đạt | 0 |
| 44 | 28.36 | 4.05e-06 | đạt | 0 |

Tổng ba lời gọi 108.26s; không phải toàn bộ notebook/runtime tải weights. Đủ504 IDs/thứ tự, file nộp qua validator repo; chưa nộp Codabench. Một số prediction sát ranh giới làm tròn4 nên khác chuỗi làm tròn dù sai số dưới8e-6; tiêu chí metric4 chữ số và fallback theo plan đều đạt. Không ghi strict prediction-round4 parity là PASS.

## Quy ước nhóm

- Fallback: `fallback_reason` không rỗng; B2 mean3 yêu cầu các seed cùng flags. B1 expression-only có0 fallback, không so nhóm ngữ cảnh từ B1.
- Câu ngắn: `len(context.split()) < 8`. Dev cả hai task có0 dòng; giữ nhóm0/NA, không đổi định nghĩa để tạo số.
- Std cao: ≥ tứ phân vị75% tính chỉ từ train, riêng từng output; NN ModAvg1,88562, HeadAvg1,82878; PV Avg1,80278. Đây là quy ước mô tả của báo cáo, chưa phải ngưỡng nhóm đã duyệt. Missing Std tách riêng.
- PV tách rời: có ký tự từ giữa hai spans duy nhất mà align định vị; adjacent nếu không có, ambiguous/missing là unresolved. Đây là nhãn heuristic, không là annotation ngữ nghĩa.
- Các mức trong mỗi trục là phân hoạch đầy đủ; các trục khác nhau có thể chồng lấp. Không CI hay suy luận nhân quả cho các lát cắt nhỏ.

## Bảng nhóm: B2 mean3

| Task/output | Trục | Mức | Dòng | Expression | ρ | RMSE | MAE |
|---|---|---|---:|---:|---:|---:|---:|
| nn/ModAvg | overall | all | 504 | 67 | 0.5596 | 0.7371 | 0.5600 |
| nn/ModAvg | fallback | yes | 14 | 12 | 0.7478 | 0.6063 | 0.4322 |
| nn/ModAvg | fallback | no | 490 | 67 | 0.5550 | 0.7405 | 0.5637 |
| nn/ModAvg | words_lt8 | yes | 0 | 0 | NA | NA | NA |
| nn/ModAvg | words_lt8 | no | 504 | 67 | 0.5596 | 0.7371 | 0.5600 |
| nn/ModAvg | annotation_std | high | 127 | 55 | 0.6258 | 0.9231 | 0.7819 |
| nn/ModAvg | annotation_std | below | 377 | 66 | 0.5503 | 0.6628 | 0.4853 |
| nn/ModAvg | annotation_std | missing | 0 | 0 | NA | NA | NA |
| nn/HeadAvg | overall | all | 504 | 67 | 0.6893 | 0.6285 | 0.4781 |
| nn/HeadAvg | fallback | yes | 14 | 12 | 0.5927 | 0.8743 | 0.7168 |
| nn/HeadAvg | fallback | no | 490 | 67 | 0.6922 | 0.6200 | 0.4713 |
| nn/HeadAvg | words_lt8 | yes | 0 | 0 | NA | NA | NA |
| nn/HeadAvg | words_lt8 | no | 504 | 67 | 0.6893 | 0.6285 | 0.4781 |
| nn/HeadAvg | annotation_std | high | 118 | 46 | 0.5260 | 0.8022 | 0.6368 |
| nn/HeadAvg | annotation_std | below | 386 | 65 | 0.5974 | 0.5648 | 0.4296 |
| nn/HeadAvg | annotation_std | missing | 0 | 0 | NA | NA | NA |
| pv/Avg | overall | all | 231 | 24 | 0.5211 | 0.8884 | 0.7202 |
| pv/Avg | fallback | yes | 43 | 18 | 0.4943 | 0.9448 | 0.7521 |
| pv/Avg | fallback | no | 188 | 24 | 0.5236 | 0.8750 | 0.7129 |
| pv/Avg | words_lt8 | yes | 0 | 0 | NA | NA | NA |
| pv/Avg | words_lt8 | no | 231 | 24 | 0.5211 | 0.8884 | 0.7202 |
| pv/Avg | annotation_std | high | 57 | 21 | 0.3747 | 0.6766 | 0.5346 |
| pv/Avg | annotation_std | below | 174 | 24 | 0.5614 | 0.9476 | 0.7811 |
| pv/Avg | annotation_std | missing | 0 | 0 | NA | NA | NA |
| pv/Avg | pv_separation | separated | 27 | 17 | 0.1567 | 0.9329 | 0.7901 |
| pv/Avg | pv_separation | adjacent | 161 | 23 | 0.5633 | 0.8649 | 0.7000 |
| pv/Avg | pv_separation | unresolved | 43 | 18 | 0.4943 | 0.9448 | 0.7521 |

NN: fallback ModAvg có MAE0,4322 so0,5637 ở non-fallback, nhưng HeadAvg0,7168 so0,4713. NN Std cao có MAE cao hơn ở cả hai output. PV: separated27 dòng có MAE0,7901 so adjacent161 dòng0,7000; unresolved43 dòng0,7521. Std cao PV57 dòng có MAE0,5346 so174 dòng dưới ngưỡng0,7811. Đây chỉ là liên hệ mô tả; nhóm khác expression/phân phối nhãn và độ lớn, không suy ra fallback hoặc Std gây ra thay đổi lỗi.

## Đoạn tiền xử lý cho bài báo (English draft)

We preserve the original text and string-valued context identifiers. Constituents are aligned using case-insensitive word boundaries and a conservative list of morphological variants. For noun compounds, the modifier precedes the head and the intervening span is restricted to whitespace or hyphens. For particle verbs, the verb precedes the uninflected particle and intervening words are allowed. A unique candidate pair is required; ambiguous or missing alignments are retained and encoded using the canonical constituent expression in the context-sensitive B2 system. B1 always encodes this expression independently of the context. Tokenization uses a maximum length of 128 and target-preserving windows; no truncation was recorded in the referenced frozen train/dev runs. ContextID, gold scores and annotation standard deviations are excluded from model features. Model selection and the present error analysis use the frozen development split; no internal-test metric is used to choose a system.

On the frozen NN split, fallback occurs in 68/2,479 training instances (2.74%) and 14/504 development instances (2.78%). For PV, the corresponding counts are 161/1,100 (14.64%) and 43/231 (18.61%). The development PV fallback cases comprise 11 ambiguous and 32 missing alignments; all 14 NN development fallback cases are ambiguous. These are heuristic coverage statistics, not evidence that alignment categories cause differences in prediction error.

## Nguồn và giới hạn

- [Artifacts và kiểm chứng](../../scripts/week9/cuong/artifacts.json), [metric dev](../../scripts/week9/cuong/dev_metrics.csv), [nhóm](../../scripts/week9/cuong/groups.csv). Không có câu hoặc prediction theo ID trong các file commit.
- Nguồn grid: [NN B1 v1](https://www.kaggle.com/datasets/minhdat27/nn-b1-output/versions/1), [NN B2 v1](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1), [PV B2 v1](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1). Cùng approved recipe, raw source và full manifest; không đổi chúng thành bằng chứng final12 run.
- [Final seed44](https://www.kaggle.com/datasets/minhdat27/nn-b1-deberta-seed44-output/versions/1) dùng để đối chiếu inventory checkpoint. Hai final NN42/43 đã nhận complete ZIP và xác minh best.pt/tokenizer/encoder trùng grid, config.json tương đương. Dev bundle trong complete cũng trùng results ZIP đã nhận. Không giải nén resume.pt hoặc kiểm CRC toàn backup.
- `plan/cuong_week9.md` còn ghi NN42/43 chưa chạy và tên biến PREDICT cũ. Hai run đã xong tuần8; bản copy hiện dùng API đã merge của Đạt (`INPUT_PATHS`, `MODEL_PATHS`, `DEV_LABELED_PATHS`). Không train lại hoặc chạy builder ensemble cũ của Khang.
- Overleaf tạm hoãn theo yêu cầu trước; đoạn bài báo đã có trong repo. G3/luật Codabench/primary-backup thuộc nhóm và chưa được xác nhận ở đây.
