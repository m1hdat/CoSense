# Report tuần 5: Cương — protocol CI đã áp dụng

**Kết luận:** đã áp dụng các phương án người dùng chọn: paired expression-bootstrap percentile95%, MAE row/macro tách riêng, kiểm dữ liệu nghiêm ngặt và CI gộp fixed fitted seeds. Đã chạy lại 5 cặp riêng lẻ và một nhóm NN43/44 với **10.000 draws, RNG seed42**. Không train mới, không mở test, không sửa notebook và chưa commit. Cập nhật 05/12/2026.

## 0. Phạm vi kế thừa

Tuần 4 đã chốt bias và selector RMSE chưa đạt điều kiện giữ. Giữ nguyên số liệu và tiêu chí trước đây; CI tuần5 bổ sung mức độ bất định, không thay hồi tố recipe. CI mới chỉ dựa trên predictions đã có, không thay inference/reload checkpoint.

## 1. Những phương án đã thực hiện

| Mục đã chọn | Cách triển khai |
|---|---|
| CI và kết luận | Percentile95%, hiệu dương=A tốt hơn. CI hoàn toàn dương/âm cho nhãn riêng metric/output; chứa hoặc chạm0 là chưa phân biệt được, không phải tương đương |
| MAE | `mae` cân theo rows như `evaluate`; `mae_macro` cân đều expression, báo phụ và kiểm parity với comparator cũ |
| Dữ liệu/undefined | Lệch ID/gold/target/task/split hoặc nonfinite → lỗi; không tự cắt giao. Correlation hằng giữ null. Chỉ gán nhãn thắng/thua khi 100% draws xác định |
| Nhiều seed | Cùng expression draw cho tất cả cặp seed, chấm trong từng seed rồi lấy mean gain. Báo từng seed, mean/sample SD và pooled CI |
| Đơn vị resampling | Rút expression và giữ toàn bộ contexts; row metrics vẫn cân theo rows. Delta MAE macro, không tạo cặp giữa bản sao cluster |
| Artifacts | Ưu tiên thu hồi đúng ZIP/cùng manifest; không tạo B0 từ gold dev, không dùng bảng trung bình thay predictions. Các cặp chưa có đủ input được ghi riêng |
| Review và Git | Chỉ local library/CLI/tests/docs; notebook và comparator cũ khớp HEAD. Không commit/push hoặc nhắn người khác khi chưa được yêu cầu |

Giữ default API 2.000 draws để tương thích; CLI/bảng cuối dùng mặc định10.000. Các JSON2.000 trước đây giữ ở `results/week5_cuong/`; bản mới tách ở `results/week5_cuong_10k/`, không chọn số draws theo kết quả thuận lợi.

**Protocol:** `cosense-expression-percentile-v1`. Đây là phân tích exploratory, chưa hiệu chỉnh multiple comparisons. Tần suất A thắng trong bootstrap không phải p-value hay xác suất hậu nghiệm. Quy tắc trên không tự phê duyệt hệ thống hoặc sửa tiêu chí giữ/bỏ toàn model; đánh giá confirmatory cần chốt trước các phép so sánh chính và xác nhận trên đánh giá độc lập.

## 2. Kết quả đã chạy

- NN42 B2–B1; NN42 bias B2–baseline B2.
- Selector R–S NN43, NN44 và PV43.
- CI gộp selector R–S cho **hai cặp seed NN43/44**.

[comparisons.md](comparisons.md) có điểm A/B, hiệu, CI95, tỷ lệ thắng, số draws hợp lệ và nhãn cho mọi output/metric. Năm cặp riêng có9 outputs; nhóm NN có2 outputs: tổng55 dòng metric nếu tính thêm macro MAE.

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

## 3. API và kiểm chứng

- `compare_systems`: một cặp frames, cùng task/split/ID/target/gold, random seed tái lập.
- `compare_systems_multiseed`: thêm validation training seed duy nhất, data/gold/text khớp; cùng draw giữa seed. Một seed undefined làm pooled draw đó invalid, không lấy trung bình phần seed thuận lợi.
- CLI: `python scripts/compare.py a43.zip b43.zip --seed-pair a44.zip b44.zip --json results/pooled.json`.
- Tests scorer: **26 passed**; có test hiệu đối nhau triệt tiêu với shared draws, thứ tự seed không làm đổi kết quả, dữ liệu lệch phải lỗi, invalid draws không gán nhãn thắng và CLI gộp export đúng CI.
- Full suite: **54 passed, 2 skipped, 1 failed**. Lỗi shared-scorer test của RoBERTa evaluate thiếu MAE đã xác nhận tồn tại ở baseline `d9878e8`; không sửa notebook/test notebook theo yêu cầu. Hai skip cần torch/transformers.
- Legacy macro-MAE/RNG parity đạt trên dữ liệu test tổng hợp. Chưa có PV42 thật để hoàn thành parity trên artifacts.
- Diff/compile check đạt; không có TeX engine để build PDF. Notebook và comparator cũ giữ nguyên; chưa inference từ weights.

## 4. Phần thiếu do nguồn dữ liệu và review bên ngoài

Đã rà ZIP/TSV local: chỉ có baseline NN42, bias NN42 và các selector tuần4 đã dùng. Không có tool kết nối Kaggle trong phiên; chưa thu hồi được artifacts từ người giữ/saved versions. Danh sách cần bổ sung:

| Cặp | Còn thiếu / cách giải quyết |
|---|---|
| B2–B1 NN43/44 | ZIP B1 tương ứng; không suy CI từ bảng điểm tổng hợp |
| B2–B1 PV42/43/44 | Đủ ZIP B1/B2 theo cùng split; PV43 hiện chỉ có B2 |
| B2–B0 | ZIP B0; nếu tái tạo phải dùng đúng nhãn train và manifest, không dùng gold dev |
| B3–B2 NN42 | ZIP B3 |
| RoBERTa–BERT | Thu hồi ZIP, kiểm manifests; BERT cũ231/504 và bundle mới236/505 không ghép bằng cắt giao ID. Cần run cùng bundle khi thật sự thiếu đối chứng |
| Seed42 envmatch | Report/verification đã có ở `origin/mdat-week4` (`1db86b3`); thiếu ZIP local để kiểm CI |

CI per-metric đã chọn không đồng nghĩa nhóm đã review code. Cần Đạt review trước khi phổ biến như công cụ chung; chưa tạo PR hoặc nhắn thay người dùng. Deadline05/12 và08/12 trong kế hoạch vẫn cần Khang xác nhận, không tự sửa lịch. Lỗi notebook có sẵn để chủ notebook xử lý.

### Đồng bộ GitHub và rà soát lần hai — 05/12

`git pull --ff-only origin main`: main vẫn `d9878e8`, không có commit mới; plans vẫn `62e7532`. Fetch phát hiện hai nhánh chưa merge: `origin/mdat-week4` (`1db86b3`) và `origin/mdat-week5` (`3ff11e9`). Đọc report trên Git cho thấy Đạt đã hoàn tất envmatch/dev replay và test-inference không gold. Không còn diễn giải thiếu ZIP local thành chưa hoàn thành công việc. Đây là trạng thái theo report/verification trên nhánh, chưa tái kiểm raw artifacts của Đạt tại workspace và chưa tự merge nhánh người khác.

Đã siết CLI kiểm model/seed giữa metadata, config và predictions, kiểm optional text columns đối xứng và sắp source provenance theo training seed. Thêm test CI gộp đối chiếu độc lập bằng resample frames rồi gọi `evaluate`; không chỉ dựa trên chính hàm bootstrap mới. Đổi tiêu đề bảng thành **Bootstrap win fraction** để tránh hiểu nhầm xác suất hậu nghiệm. Các thay đổi kiểm tra/hiển thị không đổi số CI10.000 đã lưu.

Đã xóa5 cache `.pyc` do task tạo; giữ các file nguồn/tái lập/tests,6 JSON10.000 và5 JSON2.000 làm provenance. Không có source dư cần xóa; giữ nguyên ZIP/weights/dữ liệu và notebook người khác. Bàn giao trên nhánh `cuong-week5` theo yêu cầu người dùng; chưa push hoặc peer review.

## 5. Ảnh hưởng tới kết luận cũ

NN42: CI Spearman B2–B1 chứa0 ở hai output; RMSE modifier nghiêng về B1. Bias B2 giảm RMSE modifier nhưng Spearman head kém baseline. Selector R cải thiện một số lỗi modifier nhưng gây đánh đổi head. Các kết quả này bổ sung bằng chứng, chưa thay quyết định recipe cũ. Thiếu PV/B0/multi-seed đầy đủ nên chưa sửa `docs/RESULTS.md` hoặc kết luận ba seed của nhóm.

## 6. Bàn giao và bước tiếp theo

- Bảng đầy đủ: [comparisons.md](comparisons.md). JSON nguồn/cấu hình/coverage: `results/week5_cuong_10k/` (ngoài Git).
- Tái tạo: `python scripts/week5/cuong/build_comparisons.py --input <folder_Bx_Bx_bias_week4> --output results/week5_cuong_10k_new --replicates 10000`.
- Handoff: [week5/cuong.md](../../handoff/week5/cuong.md); định nghĩa API: [METRICS](../../docs/METRICS.md).
- Ưu tiên thu hồi artifacts theo bảng trên rồi chấm lại; giữ split cũ/mới riêng. Không tự train lại toàn bộ hoặc mở thêm hướng model.

Giờ GPU mới:0. Giờ làm tay: chưa ghi nhận. Bàn giao trên nhánh `cuong-week5` theo yêu cầu người dùng; chưa push hoặc peer review.
