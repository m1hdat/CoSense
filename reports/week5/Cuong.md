# Report tuần5: Cương — hoàn thiện số liệu ngày16/12/2026

**Kết luận:** phần công cụ, bảng so sánh và parity PV42 thật đã đủ cho phạm vi số liệu tuần5. Bảng có **29 bộ kết quả/230 dòng metric**, cùng10.000 draws/RNG42. Còn PR, peer review của Đạt và merge công cụ vào main; chưa coi là hoàn tất toàn bộ checklist bàn giao. Không chạy GPU mới, không mở internal test hoặc chỉnh tay notebook.

## 0. Phạm vi và thời điểm bằng chứng

Giữ nguyên số liệu/recipe tuần3–4. Ngày16/12 tìm được bốn Dataset version1 từ handoff tuần7 trên nhánh `mdat/week6`; nguồn này bổ sung dữ liệu cho các phép so sánh tuần5. Đây là nơi tìm thấy artifacts, không phải yêu cầu tuần5 phải đợi thực hiện tuần7. Chưa xác nhận các archive là bản gốc tuần3 hay bản đóng gói/run sau; không suy ngược thời điểm hoàn thành.
Toàn bộ so sánh ở đây dùng **split lịch sử NN504/PV231**, cùng full manifest, ID/gold/context. Không trộn hoặc cắt giao với split505/236 trên main. Năm nguồn BERT có bản cũ để đối chiếu khớp từng giá trị predictions; đây không phải bằng chứng tất cả archive/training dates giống nhau.
Giữ12 JSON kết quả trước nguyên từng byte; thêm17 bộ kết quả. Các bản pilot/envmatch/nguồn lặp không được tính thành training seeds độc lập. Không chạy lại training để lấp đầu vào.

## 1. Những phương án đã thực hiện

| Mục đã chọn | Cách triển khai |
|---|---|
| CI và kết luận | Percentile95%, hiệu dương=A tốt hơn. CI hoàn toàn dương/âm cho nhãn riêng metric/output; chứa hoặc chạm0 là chưa phân biệt được, không phải tương đương |
| MAE | `mae` cân theo rows như `evaluate`; `mae_macro` cân đều expression, báo phụ và kiểm parity với comparator cũ |
| Dữ liệu/undefined | Lệch ID/gold/target/task/split hoặc nonfinite → lỗi; không tự cắt giao. Correlation hằng giữ null. Chỉ gán nhãn thắng/thua khi 100% draws xác định |
| Nhiều seed | Cùng expression draw cho tất cả cặp seed, chấm trong từng seed rồi lấy mean gain. Báo từng seed, mean/sample SD và pooled CI |
| Đơn vị resampling | Rút expression và giữ toàn bộ contexts; row metrics vẫn cân theo rows. Delta MAE macro, không tạo cặp giữa bản sao cluster |
| Artifacts | Ưu tiên thu hồi đúng ZIP/cùng manifest; không tạo B0 từ gold dev, không dùng bảng trung bình thay predictions. Các cặp chưa có đủ input được ghi riêng |
| Review và Git | Chỉ local library/CLI/tests/docs; notebook lấy nguyên bản main, comparator cũ giữ nguyên. Không commit/push hoặc nhắn người khác khi chưa được yêu cầu |

Giữ default API 2.000 draws để tương thích; CLI/bảng cuối dùng mặc định10.000. Các JSON2.000 trước đây giữ ở `results/week5_cuong/`; các bản chốt giữ ở `results/week5_cuong_10k/`, `results/week5_cuong_completion/` và `results/week5_cuong_final/`, không chọn số draws theo kết quả thuận lợi.

**Protocol:** `cosense-expression-percentile-v1`. Đây là phân tích exploratory, chưa hiệu chỉnh multiple comparisons. Tần suất A thắng trong bootstrap không phải p-value hay xác suất hậu nghiệm. Quy tắc trên không tự phê duyệt hệ thống hoặc sửa tiêu chí giữ/bỏ toàn model; đánh giá confirmatory cần chốt trước các phép so sánh chính và xác nhận trên đánh giá độc lập.


## 2. Đối chiếu sản phẩm tuần5

| Hạng mục | Trạng thái đã kiểm |
|---|---|
| API, helper nhiều seed, CLI và tests | Đạt |
| B2–B1 NN/PV seed42/43/44 | Đủ từng seed và CI gộp3 fitted seeds; NN42 có envmatch |
| B2–B0 NN/PV | Đủ seed42/43/44, B0 chỉ fit train của đúng manifest |
| Selector R–S NN43/44 | Đủ từng seed và gộp2 seeds; giữ thêm PV43 làm đối chiếu |
| B3–B2 NN42 | Đã có CI từng output/metric |
| RoBERTa–BERT B2 NN/PV | Đủ từng seed và CI gộp3 fitted seeds |
| Parity comparator cũ trên PV42 thật | PASS với `mae_macro`; không đồng nhất với row MAE |
| Nhận xét ảnh hưởng `docs/RESULTS.md` | Đã ghi tại mục7; giữ số liệu cũ |
| PR/review/công cụ vào main | Chưa; main đã được merge vào cuong-week5 bằng commit local, không còn merge pending. Đây không phải merge công cụ theo chiều ngược lại vào main |

[comparisons.md](comparisons.md) có đủ A/B/gain/CI95/win fraction/valid draws/nhãn, cả4 metrics và macro MAE phụ. JSON có nguồn và config; không đưa câu dữ liệu lên Git.

## 3. CI gộp B2–B1 và RoBERTa–BERT

Hiệu dương=A tốt hơn. CI sau có điều kiện trên3 fitted seeds42/43/44; không ước lượng training-seed tương lai. Các nhãn chỉ áp dụng cho output/metric tương ứng.

| Cặp A–B | Output | Metric | Mean gain | CI95 | Nhãn exploratory |
|---|---|---|---:|---|---|
| NN B2–B1 | ModAvg | spearman | +0.02161 | [-0.04725; +0.09695] | Chưa phân biệt được |
| NN B2–B1 | ModAvg | rmse | -0.00338 | [-0.04836; +0.03864] | Chưa phân biệt được |
| NN B2–B1 | ModAvg | mae | -0.00724 | [-0.04273; +0.02844] | Chưa phân biệt được |
| NN B2–B1 | ModAvg | delta_mae | -0.03296 | [-0.06016; -0.00479] | B tốt hơn |
| NN B2–B1 | HeadAvg | spearman | +0.02445 | [-0.05957; +0.13539] | Chưa phân biệt được |
| NN B2–B1 | HeadAvg | rmse | +0.02669 | [-0.02889; +0.08830] | Chưa phân biệt được |
| NN B2–B1 | HeadAvg | mae | -0.00569 | [-0.04043; +0.03377] | Chưa phân biệt được |
| NN B2–B1 | HeadAvg | delta_mae | -0.03720 | [-0.06570; -0.00922] | B tốt hơn |
| NN RoBERTa–BERT | ModAvg | spearman | +0.04253 | [-0.01320; +0.09447] | Chưa phân biệt được |
| NN RoBERTa–BERT | ModAvg | rmse | +0.10030 | [+0.03500; +0.17636] | A tốt hơn |
| NN RoBERTa–BERT | ModAvg | mae | +0.07334 | [+0.02106; +0.13365] | A tốt hơn |
| NN RoBERTa–BERT | ModAvg | delta_mae | -0.02109 | [-0.04924; +0.00727] | Chưa phân biệt được |
| NN RoBERTa–BERT | HeadAvg | spearman | -0.03235 | [-0.10564; +0.03499] | Chưa phân biệt được |
| NN RoBERTa–BERT | HeadAvg | rmse | +0.03789 | [-0.04436; +0.14910] | Chưa phân biệt được |
| NN RoBERTa–BERT | HeadAvg | mae | +0.02639 | [-0.02107; +0.08725] | Chưa phân biệt được |
| NN RoBERTa–BERT | HeadAvg | delta_mae | -0.01928 | [-0.04931; +0.01039] | Chưa phân biệt được |
| PV B2–B1 | Avg | spearman | +0.13402 | [-0.02697; +0.30082] | Chưa phân biệt được |
| PV B2–B1 | Avg | rmse | +0.11432 | [+0.00268; +0.22723] | A tốt hơn |
| PV B2–B1 | Avg | mae | +0.09212 | [-0.00895; +0.20079] | Chưa phân biệt được |
| PV B2–B1 | Avg | delta_mae | +0.03376 | [-0.04631; +0.12736] | Chưa phân biệt được |
| PV RoBERTa–BERT | Avg | spearman | +0.02998 | [-0.04660; +0.12559] | Chưa phân biệt được |
| PV RoBERTa–BERT | Avg | rmse | -0.03120 | [-0.09495; +0.02986] | Chưa phân biệt được |
| PV RoBERTa–BERT | Avg | mae | -0.01413 | [-0.06445; +0.03946] | Chưa phân biệt được |
| PV RoBERTa–BERT | Avg | delta_mae | -0.03657 | [-0.09614; +0.01846] | Chưa phân biệt được |

- **B2–B1 NN:** CI Spearman/RMSE/MAE gộp đều chứa0. Delta MAE của B2 kém B1 ở cả hai output. Không suy point-estimate Spearman tăng thành bằng chứng context luôn giúp.
- **B2–B1 PV:** RMSE gộp tốt hơn, gain0.11432 với CI[0.00268;0.22723]; Spearman/MAE/Delta MAE gộp còn chứa0 dù point estimates thuận lợi.
- **RoBERTa–BERT NN:** giảm RMSE/MAE modifier; chưa phân biệt được Spearman ở cả hai output hoặc các metric head. **PV:** cả4 CI gộp chứa0. Chưa đủ để đổi recipe toàn hệ thống.

## 4. B0, selector và B3

### CI gộp NN selector R–S, fixed fitted seeds43/44

| Output | Metric | Mean gain R tốt hơn S | Sample SD gain giữa seed | CI95 fixed-seed | Nhãn exploratory |
|---|---|---:|---:|---|---|
| ModAvg | spearman | -0.00915 | 0.03220 | [-0.04483; +0.02616] | Chưa phân biệt được |
| ModAvg | rmse | +0.03572 | 0.00511 | [+0.00528; +0.06446] | R tốt hơn trên metric |
| ModAvg | mae | +0.03036 | 0.01568 | [+0.00445; +0.05521] | R tốt hơn trên metric |
| ModAvg | delta_mae | +0.00970 | 0.00938 | [-0.00024; +0.01968] | Chưa phân biệt được |
| HeadAvg | spearman | -0.03194 | 0.01928 | [-0.06428; -0.00427] | S tốt hơn trên metric |
| HeadAvg | rmse | -0.02182 | 0.01079 | [-0.04546; +0.00389] | Chưa phân biệt được |
| HeadAvg | mae | -0.02190 | 0.02938 | [-0.03872; -0.00462] | S tốt hơn trên metric |
| HeadAvg | delta_mae | -0.02232 | 0.03688 | [-0.03345; -0.01178] | S tốt hơn trên metric |

R giảm RMSE/MAE modifier nhưng kém Spearman/MAE/Delta MAE head. RMSE head có CI chứa0; không kết luận hai selector bằng nhau. PV43 vẫn cùng checkpoint và predictions, gain0/CI[0;0] cho mọi metric. Giữ selector S làm mốc trong recipe hiện tại.

**Giới hạn CI gộp:** mean được lấy trên **các model đã train cố định**; CI phản ánh việc lấy mẫu expression khác, không phản ánh training seed mới. Hai seed không trở thành ba seed; không concatenate predictions của các seed hoặc chấm prediction trung bình như ensemble. Để ước lượng training uncertainty cần thiết kế và nhiều lần train phù hợp hơn, không thay bằng CI hiện tại.


### B2–B0: RMSE từng seed

| Task/output | Seed | RMSE B2 | RMSE B0 | Gain | CI95 gain |
|---|---:|---:|---:|---:|---|
| NN ModAvg | 42 | 0.9743 | 0.9376 | -0.0367 | [-0.11736; +0.04223] |
| NN HeadAvg | 42 | 0.8079 | 0.9336 | +0.1257 | [+0.04211; +0.21513] |
| NN ModAvg | 43 | 0.9338 | 0.9376 | +0.0038 | [-0.08279; +0.08224] |
| NN HeadAvg | 43 | 0.7292 | 0.9336 | +0.2043 | [+0.13089; +0.27978] |
| NN ModAvg | 44 | 0.8773 | 0.9376 | +0.0603 | [-0.01512; +0.12704] |
| NN HeadAvg | 44 | 0.7320 | 0.9336 | +0.2016 | [+0.10825; +0.29865] |
| PV Avg | 42 | 0.9182 | 1.0849 | +0.1667 | [+0.00673; +0.35765] |
| PV Avg | 43 | 0.9118 | 1.0849 | +0.1731 | [+0.02834; +0.33994] |
| PV Avg | 44 | 0.9168 | 1.0849 | +0.1680 | [-0.02265; +0.36838] |

NN modifier chưa phân biệt được B2 với B0 về RMSE/MAE ở cả ba seed; head có RMSE/MAE tốt hơn B0 nhưng Delta MAE kém hơn ở42/44. PV42/43 giảm rõ RMSE/MAE; PV44 hai CI này còn chứa0. Không kết luận tương đương khi CI chứa0.
B0 dùng2.479 train rows NN (means ModAvg3.6867307664, HeadAvg3.8949329875),1.100 train rows PV (mean Avg2.4709274773). Raw source khớp manifest; chỉ lấy nhãn train. Spearman B0 hằng giữ undefined, không đổi thành0.

### B3–B2 NN42

| Output | Gain Spearman | CI95 | Gain RMSE | CI95 |
|---|---:|---|---:|---|
| ModAvg | -0.02604 | [-0.06785; +0.01635] | +0.16371 | [+0.09368; +0.22961] |
| HeadAvg | -0.00155 | [-0.05078; +0.04464] | +0.02795 | [-0.00018; +0.05290] |

B3 cải thiện RMSE/MAE modifier ở seed42; CI Spearman chứa0 ở cả hai output. RMSE head CI cũng chứa0. Kết quả bổ sung này không đủ đổi recipe theo tiêu chí cũ. NN42 envmatch cho scores/gains/CIs khớp pilot trong sai số1e-12; môi trường khác không làm đổi dự đoán ở hai run đã quan sát.


## 5. Parity PV42 thật

Đã chạy cặp BERT B2/B1 PV42 từ Dataset v1, cùng10.000 draws/RNG42. `mae_macro` gain=0.073612237085; CI95=[-0.041770169652; +0.193046100740]. Comparator cũ trả gain=0.073612237085; hai đầu CI và gain khớp trong1e-12.
Đây là macro MAE cân đều expression của comparator cũ; metric `mae` trong API mới vẫn cân rows. Không sửa metric để làm hai cách cân trọng số bằng nhau.
Row MAE PV42 có gain=0.080650994178, CI95=[-0.032359927678; +0.198683163589]; được báo riêng.

## 6. Nguồn, kiểm chứng và tái tạo

| Dataset, version1 | Các run đã lấy |
|---|---|
| [minhdat27/nn-b1-output](https://www.kaggle.com/datasets/minhdat27/nn-b1-output) | BERT B1 NN42/43/44 |
| [minhdat27/nn-b2-output](https://www.kaggle.com/datasets/minhdat27/nn-b2-output) | BERT/RoBERTa B2 NN42/43/44 |
| [jamel27/pv-b1-output](https://www.kaggle.com/datasets/jamel27/pv-b1-output) | BERT B1 PV42/43/44 |
| [jamel27/pv-b2-output](https://www.kaggle.com/datasets/jamel27/pv-b2-output) | BERT/RoBERTa B2 PV42/43/44 |

- **18 run**,8 members dev/run mỗi run; tổng5.623.602 bytes members. Từng member khớp size/digest trong CONTENTS inventory. Local ZIP chỉ đóng lại nguyên bytes của dev members để dùng `read_bundle`; không phải model ZIP gốc.
- Full manifest, metadata train/dev IDs, dev ID/gold/context khớp reference lịch sử. Metrics tái tính khớp trong1e-12; cùng một bộ environment metadata cho18 run, config ngoài training seed không đổi ở mỗi phía.
- Provenance: [GRID_SOURCES.json](../../scripts/week5/cuong/GRID_SOURCES.json); nguồn envmatch/B3/train ban đầu: [SOURCES.json](../../scripts/week5/cuong/SOURCES.json). Không lưu signed URLs. Các endpoint notebook PV từng trả403; nguồn Dataset mới đã giải quyết thiếu dữ liệu, không còn dùng403 làm blocker số liệu.
- **90 passed,2 skipped**; scorer38, completion6 và dataset14 tests đạt. Hai checkpoint tests cần torch/transformers chưa chạy. Chưa strict-load/replay weights, không khẳng định đã kiểm original model ZIP.
- Diff/parse/link checks đạt. Implementation Report v0.12.9 chưa build PDF vì không có TeX engine. Không đổi project dependencies; venv phân tích nằm ngoài repo.

### Chạy lại

1. Chuẩn bị thư mục nguồn Bx/Bx_bias/week4 và các kết quả giai đoạn trước. Nếu cần thu hồi envmatch/B3/train, dùng [fetch_public_artifacts.py](../../scripts/week5/cuong/fetch_public_artifacts.py) với optional SDK nêu trong file; [complete_comparisons.py](../../scripts/week5/cuong/complete_comparisons.py) tái tạo12 kết quả trước.
2. `python scripts/week5/cuong/fetch_grid_results.py --output results/week5_cuong_grid`: chỉ tải file nhỏ Dataset version1 và kiểm inventory, không tải weights. Có cache để tiếp tục khi mạng gián đoạn.
3. `python scripts/week5/cuong/complete_from_datasets.py --input <folder_Bx_Bx_bias_week4> --grid results/week5_cuong_grid --previous results/week5_cuong_completion --output results/week5_cuong_final_new --workers 3`. Folder output phải mới. Entry `build_comparisons.py` gọi cùng quy trình cuối. Các nhóm độc lập dùng process workers; trong môi trường chặn multiprocessing socket cần chạy ngoài sandbox.
4. Batch kiểm nguồn/cấu hình rồi mới chấm. Pooled calculation xuất luôn từng seed, không tính các bản nguồn lặp thành seed mới. Gate không được đánh complete nếu thiếu cặp bắt buộc hoặc parity thật chưa passed.

## 7. Ảnh hưởng tới kết luận cũ — không đổi số liệu tuần3/4

Giữ recipe và bảng điểm cũ, thêm liên kết CI vào `docs/RESULTS.md`. CI Spearman B2–B1 gộp còn chứa0; NN Delta MAE kém B1, còn PV chỉ RMSE gộp tốt hơn rõ. B3/RoBERTa giảm một số lỗi modifier nhưng chưa có bằng chứng cải thiện Spearman toàn diện. Selector R vẫn đánh đổi head; các kết quả exploratory này chưa tự phê duyệt model hoặc thay recipe.

## 8. Bàn giao

- JSON cuối: `results/week5_cuong_final/` (29 comparison JSON và3 file status/source/parity; ngoài Git). Bảng đầy đủ: [comparisons.md](comparisons.md).
- [Handoff](../../handoff/week5/cuong.md). Đã gỡ các blocker số liệu; chưa PR/peer review/merge vào main. Bàn giao bằng commit và push nhánh cuong-week5 theo yêu cầu người dùng.
- Giữ nguyên notebook của chủ notebook trên main; không merge nhánh Đạt vào workspace. Giờ GPU mới0; giờ làm tay chưa ghi nhận.

### Rà soát cuối trước commit — 16/12/2026

- Thêm guard tự đối chiếu đầy đủ metadata train/dev IDs với manifest, từ chối train thiếu, dev trùng hoặc có partition test. Audit lại18 nguồn thực tế đã đạt.
- Khi đối chiếu kết quả cũ, chỉ dung sai số thực tối đa1e-12; identity, counts và nhãn kết luận vẫn phải giống hệt. Tránh lỗi giả do roundoff giữa môi trường, vẫn từ chối thay đổi hiệu hoặc nhãn. Không đổi công thức metric/bootstrap, bảng số và29 JSON kết quả.
- Kiểm độc lập690 fields A/B/gain bằng `evaluate` và macro group-MAE, cùng CI sign/coverage; tất cả đạt.12 JSON cũ giữ nguyên bytes, ma trận29 kết quả và parity thật PV42 qua gate.
- Full suite90 passed,2 skipped; diff/link/AST và artifact scan đạt. Notebook và phần upstream của Phát khớp nguyên main. Commit bàn giao đã hoàn tất merge main; nhánh cuong-week5 được push theo yêu cầu.

## 9. Đối chiếu các mâu thuẫn người dùng gửi — 16/12/2026

Phạm vi task này là tài liệu và mô tả công cụ Cương. Không sửa dữ liệu, manifest, notebook, thuật toán, app hoặc inference pipeline; không merge nhánh Đạt, các chỉnh sửa tài liệu được bàn giao bằng commit/push theo yêu cầu sau lượt rà soát. Điểm chuẩn đối chiếu là commit bàn giao local đã có; source code và artifact đang hiện diện trong workspace.

| Nhận xét | Kết quả xác minh | Xử lý trong task này |
|---|---|---|
| Có hai split504/231 và505/236 | Đúng: metadata archive lịch sử có3490/1567 rows và partitions2479/504/507,1100/231/236; source specs builder hiện hành là3480/1557 train rows, các report canonical ghi505/236 dev | Ghi nhãn legacy rõ trong METRICS, RESULTS, design note và docstrings công cụ tái lập.29 CI đã cùng split lịch sử, không phát hiện trộn/cắt giao; không migrate hoặc tính lại |
| Archive lịch sử chắc chắn là train cộng trial | Chênh đúng10 rows/2 targets mỗi task, phù hợp giả thuyết; chưa có official train/trial TSV riêng tại workspace để đối chiếu từng ID. Chỉ số đếm chưa đủ chứng minh thành phần archive | Làm mềm phát biểu quá chắc trong TeX; không chứng nhận legacy là official train-only và không xóa dòng/đổi split |
| RESULTS cập nhật16/12 nhưng thiếu điểm canonical | Đúng là trang chỉ tổng hợp lịch sử; đây là thiếu nhãn phạm vi, không phải điểm tính sai | Đổi tiêu đề/phạm vi; dẫn tới report canonical của Phát, không chép/gộp bảng khác protocol |
| METRICS/design dùng mốc504/231 như mốc hiện tại | Có chỗ diễn đạt dễ gây hiểu nhầm | Đổi thành ví dụ/mốc lịch sử; ghi không dùng làm đối chứng505/236 |
| Danh sách metric đã xác nhận nhưng scorer parity chưa xác nhận | Hai mệnh đề có thể cùng đúng. Repo ghi nhận danh sách ngày12/11; chưa chứng minh parity số học với official scorer. Parity PV42 tuần5 chỉ so comparator nội bộ | Làm rõ ba phạm vi này trong METRICS, không tuyên bố đã chạy official scorer |
| Changelog TeX trùng phiên bản | Đúng: bốn số phiên bản xuất hiện ở hai nhánh cục bộ Cương/Phát | Giữ nội dung/ngày/số phiên bản gốc; dùng mã `cuong/v...`, `phat/v...` và sắp theo ngày. Không suy thứ tự giờ trong cùng ngày |
| Merge đang pending dù đã có commit | Có lỗi current-state trong TeX. Các câu trong log trước commit là ảnh chụp lịch sử; dòng40 của report nói công cụ chưa vào main, không nói merge pending | Sửa current-state và giải thích log. Main đã merge vào cuong-week5; công cụ vẫn chưa merge về main |
| PDF v0.12.7 chưa build | Đúng, là giới hạn kiểm chứng chứ không phải mâu thuẫn logic | Bản v0.12.8 cũng ghi rõ chưa có PDF vì không có engine; không cài toolchain hoặc giả báo build thành công |
| docs/README cũ và broken link | Đúng: còn trạng thái “PV chưa có”; đích `results/nn_B1_B2_seed42/README.md` không tồn tại.13 notebook và generator scripts cũng làm một số mô tả root README lỗi thời | Chưa sửa hướng dẫn/lộ trình chung; để người phụ trách cập nhật cùng pipeline |
| Exporter5 file và3 file khác nhau | Đúng theo source notebook và inventory đã nhận; khác loại ZIP/resume contract, không thể dùng một mô tả chung | Không sửa RUN_GUIDE/exporter/notebook trong task Cương này; ghi để chủ pipeline xử lý |
| English-only chưa rõ nhưng TeX nói được subset | Văn bản repo diễn đạt khác nhau; quyền dự thi cụ thể cần nguồn/điều kiện/ngày xác minh. Không xác nhận lại luật thi trong lượt này | Để người phụ trách task facts/rules review, không suy kết luận hiện hành từ hai câu trong docs |
| Web không kiểm backbone khi ghép B1/B2 | Đúng qua static inspection: điều kiện chỉ kiểm model/task/seed, comparator kiểm split nhưng không nhận config backbone | Ngoài scope; giữ nguyên Streamlit và `compare_predictions` |
| Project chưa có inference pipeline | Nói vậy quá rộng: nhánh này chưa có CLI chung dưới src, nhưng nhánh Đạt có PREDICT/replay/test-rehearsal code và report | Không triển khai hoặc merge pipeline người khác; chưa coi rehearsal là official-test completion |
| Dev nhỏ, nhiều thử nghiệm dễ selection optimism | Là giới hạn phương pháp có thật, không phải mâu thuẫn hoặc bằng chứng code metric sai | Giữ CI exploratory/unadjusted, chưa đổi recipe hoặc mở test; không tự thiết kế thêm run |
| System Python không có pytest nên kết quả90 tests không đúng | System Python không có pytest là đúng; venv phân tích tồn tại và full suite vừa đạt90 passed,2 skipped | Phân biệt interpreter/môi trường; không tạo data/, không cài deps vào system hoặc commit venv |

**Kiểm chứng/số liệu giữ nguyên:** lần đối chiếu này full suite90 passed,2 skipped; các sửa `.py` chỉ là docstrings. Không chạy GPU, không tính lại CI;29 JSON kết quả/230 dòng metric giữ nguyên. Những điểm ngoài phạm vi được ghi lại để review, không bị coi là đã khắc phục.
