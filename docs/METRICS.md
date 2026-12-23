# Đọc điểm và chọn metric

**Đọc nhanh:** Spearman xem đúng thứ tự không; MAE/RMSE xem lệch mấy điểm; delta MAE xem model có hiểu sự thay đổi giữa các context không. `variance_correlation` là chẩn đoán bổ sung. Không có một con số thay thế được tất cả.

[Lộ trình](README.md) · [Cách chạy](RUN_GUIDE.md)

## 1. Điểm model phải dự đoán

| Tên | Ý nghĩa |
|---|---|
| `ModAvg` | Trung bình điểm người chấm cho modifier của noun compound |
| `HeadAvg` | Trung bình điểm cho head của noun compound |
| `Avg` | Trung bình điểm cho cả particle verb, dùng ở PV |
| `ModStd`, `HeadStd`, `Std` | Độ phân tán đánh giá của người chấm; không phải đầu ra model hiện tại |

Trong `flea market`, modifier là `flea`, head là `market`. Ví dụ của ban tổ chức có điểm 0,0 / 4,7: ít giữ nghĩa flea, vẫn giữ nghĩa market. Thang 0–5, cao là compositional hơn. Đây là điểm về nghĩa, không phải xác suất/độ tự tin. [Nguồn ban tổ chức](https://list.elra.info/mailman3/hyperkitty/list/corpora%40list.elra.info/thread/7D6T2BHZF3ZT7CJFQKSYE2B5TBXF27XZ/)

Các công thức dưới tính **riêng từng output**. Gọi gold là $y_i$, prediction là $\hat y_i$, số mẫu hợp lệ là $n$.

## 2. Bảng chọn metric — vì sao dùng cả năm?

| Metric | Muốn biết điều gì? | Miền / chiều tốt | Vai trò trong nghiên cứu này |
|---|---|---|---|
| Spearman | Model xếp cao/thấp giống người không? | −1 đến 1; cao tốt | Metric chính hiện chọn checkpoint, phù hợp mục tiêu thứ hạng |
| MAE | Trung bình lệch mấy điểm? | 0 đến ∞; thấp tốt | Dễ diễn giải, bổ sung phần sai số mà thứ hạng bỏ qua |
| RMSE | Có những lần đoán lệch lớn không? | 0 đến ∞; thấp tốt | Phạt lỗi lớn mạnh hơn MAE |
| delta MAE | Mức đổi điểm giữa context của cùng expression có đúng không? | 0 đến ∞; thấp tốt | Kiểm tra context benefit ở bên trong expression |
| variance correlation | Expression nào biến động theo context nhiều/ít, model có nhận ra không? | −1 đến 1; cao tốt, có thể NA | Diagnostic; không dùng một mình để chọn model |

Spearman dùng chọn checkpoint **nội bộ**. Theo ghi nhận ngày12/11/2026 trong [RUN_GUIDE](RUN_GUIDE.md), danh sách metric CodaBench gồm Spearman, context-variance Spearman và RMSE. Xác nhận danh sách không đồng nghĩa đã kiểm **parity số học với official scorer**; parity này vẫn chưa được xác minh. MAE/Delta MAE là diagnostics của nghiên cứu. Không cộng năm metric thành một điểm tùy ý hoặc gọi parity với comparator nội bộ là official-scorer parity.

## 3. MAE và RMSE — sát gold đến đâu?

$$
\mathrm{MAE}=\frac{1}{n}\sum_i |y_i-\hat y_i|
$$

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}
$$

| Mẫu minh họa | Gold | Prediction | Sai số tuyệt đối |
|---|---:|---:|---:|
| A | 1 | 2 | 1 |
| B | 3 | 3 | 0 |
| C | 5 | 3 | 2 |

MAE = (1+0+2)/3 = **1 điểm**. RMSE = √((1+0+4)/3) ≈ **1,29 điểm**. Bình phương làm RMSE nhạy hơn với các lỗi lớn. Cùng tập/mức trọng số, RMSE ≥ MAE. [Công thức MAE](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html), [RMSE](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html).

**RMSE = 0,9 chưa đủ để gọi tốt hay tệ.** Nó có đơn vị điểm nhãn; không có nghĩa chính xác 82% hoặc mọi mẫu lệch 0,9. So với B0 trên cùng output/split mới có ý nghĩa. Ví dụ pilot lịch sử NN504 dev, seed42: modifier có B0 = 0,938; B1 = 0,899; B2 = 0,974. B1 cải thiện nhẹ so với đoán trung bình, B2 chưa cải thiện RMSE này. Đây không phải mốc của bundle505/236.

Nếu cả gold/prediction nằm trong 0–5 thì MAE/RMSE tối đa 5. Model hiện dùng đầu ra tuyến tính không clipping, nên miền tổng quát không có trần. Không thêm clipping sau khi nhìn test chỉ để tăng điểm.

## 4. Spearman — đúng thứ tự đến đâu?

Đổi gold/prediction thành thứ hạng $r_i,s_i$, rồi tính tương quan Pearson của hai dãy hạng:

$$
\rho=\frac{\sum_i(r_i-\bar r)(s_i-\bar s)}
{\sqrt{\sum_i(r_i-\bar r)^2\sum_i(s_i-\bar s)^2}}
$$

Điểm trùng nhau dùng hạng trung bình. $1$ là cùng thứ tự hoàn toàn, $-1$ đảo ngược hoàn toàn, gần $0$ là ít liên hệ thứ hạng. Một dãy không đổi thì correlation không xác định → NA. [SciPy spearmanr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).

Ví dụ gold `[1, 2, 3]`, prediction `[3, 4, 5]`: Spearman = **1**, nhưng MAE = RMSE = **2**. Vì vậy cần cả ranking lẫn error. Spearman 0,5 không phải “đúng 50%”, và không có ngưỡng 0,5 là đạt cho mọi dataset.

Trong notebook: checkpoint chọn theo trung bình Spearman của các output hợp lệ trên dev; nếu không có correlation hợp lệ thì fallback dev RMSE. Với NN vẫn phải báo modifier/head riêng, không chỉ trung bình.

## 5. delta MAE — đổi điểm theo context có đúng không?

Gold của cùng expression ở hai context là `[1, 4]`: tăng 3. Model dự đoán `[2, 3.5]`: tăng 1,5. Sai số mức thay đổi là **|3−1,5| = 1,5 điểm**.

Với expression $t$ có $n_t$ context hợp lệ, code lấy mọi cặp:

$$
D_t=\frac{1}{\binom{n_t}{2}}\sum_{i<j}
\left|(y_{ti}-y_{tj})-(\hat y_{ti}-\hat y_{tj})\right|
$$

$$
\mathrm{delta\ MAE}=\frac{1}{T}\sum_t D_t
$$

Mỗi expression có trọng số bằng nhau ở bước cuối (macro); $T$ chỉ đếm expression có ít nhất hai context hợp lệ. Tốt nhất là 0. Nếu mọi điểm nằm trong 0–5 thì metric này tối đa 10; tổng quát không có trần.

Vì sao cần? Spearman toàn tập có thể tốt chỉ vì model phân biệt được expression thường cao/thấp; delta MAE kiểm tra nó có theo đúng khác biệt **giữa context của cùng expression** không. B1 đoán không đổi nên prediction delta luôn bằng 0. B2 cần thắng mốc này mới có bằng chứng giảm lỗi biến thiên context.

Gold `[1,4]`, prediction `[2,5]` thì delta MAE = 0 dù MAE = 1: mức thay đổi đúng nhưng điểm bị lệch đều. Vì vậy delta MAE cũng không thay MAE/RMSE.

## 6. variance correlation — độ biến động có hợp lý không?

Với mỗi expression, tính độ lệch chuẩn qua các context, dùng mẫu số $n_t$ (`ddof=0`):

$$
\sigma_t^{\mathrm{gold}}=\sqrt{\frac{1}{n_t}\sum_i(y_{ti}-\bar y_t)^2}
$$

$$
\mathrm{variance\ correlation}=\mathrm{Spearman}
\left(\{\sigma_t^{\mathrm{gold}}\},\{\sigma_t^{\mathrm{pred}}\}\right)
$$

Code dùng **SD qua context** rồi Spearman giữa các expression, dù tên cột là `variance_correlation`. Không dùng `ModStd`/`HeadStd` của người chấm.

Nếu gold của expression A biến động nhiều hơn B, model có nhận ra thứ tự biến động đó không? Metric này không kiểm tra context cụ thể nào cao/thấp, cũng không bảo đảm độ lớn SD dự đoán chính xác. Vì vậy chỉ là diagnostic.

B1 cho cùng expression cùng prediction nên tất cả predicted SD = 0 → correlation NA, không phải code hỏng. B2 hiện ≈0,225 modifier / 0,181 head: liên hệ dương nhưng chưa đủ kết luận hiểu context tốt. Cần đọc cùng delta MAE và error.

## 7. Ví dụ pilot lịch sử — NN504 dev, seed42

Bảng dưới minh họa trên protocol lịch sử504/231. Không ghép với kết quả505/236; xem [hồ sơ lịch sử](RESULTS.md) và các report được liên kết ở đó để chọn đúng nguồn đối chứng.

| Output/model | Spearman ↑ | MAE ↓ | RMSE ↓ | Var. corr. ↑ | Delta MAE ↓ |
|---|---:|---:|---:|---:|---:|
| Modifier B1 | 0,446 | 0,676 | 0,899 | NA | 0,585 |
| Modifier B2 | 0,503 | 0,721 | 0,974 | 0,225 | 0,602 |
| Head B1 | 0,549 | 0,582 | 0,794 | NA | 0,546 |
| Head B2 | 0,552 | 0,602 | 0,808 | 0,181 | 0,601 |

Kết luận được phép: **một seed trên dev, B2 xếp thứ tự tốt hơn nhưng absolute error và delta error chưa tốt hơn B1**. Chưa được nói B2 luôn tốt hơn hoặc context vô ích. Xem tiếp lỗi dev và nhiều seeds theo [lộ trình](README.md).

## 8. Những chi tiết cần ghi trong paper

- Code tham chiếu: [metrics.py](../src/compartment/metrics.py). Trong JSON, `context_variance.value` tương ứng cột `variance_correlation`; `delta_mae_macro` tương ứng `delta_mae`.
- `evaluate()` trả field `mae` cho từng output, tính trên cùng các cặp gold/pred hữu hạn như RMSE; trả `null` nếu không có cặp hợp lệ. Không nhầm MAE theo từng nhóm với MAE toàn tập. Bundle cũ có thể chưa có field này; muốn bổ sung cần tính lại từ predictions, không thay NA bằng 0.
- Tính theo từng output, bỏ cặp gold/pred không hữu hạn và báo số mẫu hợp lệ; không âm thầm thay NA bằng 0. SD/delta bỏ expression chỉ có một context hợp lệ.
- Overall MAE/RMSE/Spearman tính trên rows; delta MAE macro tính đều theo expression. Khi báo macro target MAE hay CI phải ghi rõ cách gộp, không coi chúng là cùng một chỉ số.
- Mean ± SD qua training seeds đo độ dao động giữa lần train. Target-cluster bootstrap CI mô tả bất định khi lấy mẫu expression. Hai loại này không thay nhau.
- Công thức/coverage ở đây là implementation nội bộ. Danh sách metric đã được repo ghi nhận ngày12/11/2026; parity số học với official scorer vẫn chưa xác nhận. Parity macro MAE PV42 tuần5 chỉ đối chiếu `compare_predictions` nội bộ.

Ví dụ đọc MAE và Spearman (frame có `target` và các cột gold/pred của NN):

```python
from compartment.metrics import evaluate
metrics, stats = evaluate(frame, "nn")
modifier = metrics["outputs"]["ModAvg"]
print(modifier["mae"], modifier["spearman"]["value"])
```

## 9. So sánh hệ thống — protocol exploratory đã chọn tuần 5

`compare_systems(a, b, task, replicates=2000, seed=42)` nhận hai prediction frames cùng task/split/ID/target/gold. Khác coverage thì lỗi, không lấy giao; nonfinite gold/pred bị từ chối. Correlation hằng giữ `null`, không thay bằng 0.

Đơn vị bootstrap là expression: mỗi draw giữ toàn bộ context, ghép cặp A/B. Spearman/RMSE/MAE vẫn tính trên rows. Delta MAE cân đều expression có ít nhất hai context; bản sao cluster không tạo thêm cặp delta giữa chúng. `mae_macro` cân đều expression, chỉ báo phụ và đối chiếu comparator cũ.

Hiệu dương là A tốt hơn (`A−B` cho Spearman, `B−A` cho errors). CI95 percentile lấy quantile 2,5/97,5. CI hoàn toàn dương → A tốt hơn trên metric/output đó; hoàn toàn âm → B tốt hơn; chứa/chạm0 → chưa phân biệt được. Không suy ra tương đương hoặc hệ thống tốt hơn toàn diện. Nhãn chỉ có khi **100% draws xác định**; trường hợp thiếu được ghi `incomplete_bootstrap`, CI có điều kiện trên draws hợp lệ chỉ để tham khảo. Tần suất gain>0 không phải p-value hoặc xác suất hậu nghiệm.

`compare_systems_multiseed` dùng **fixed-fitted-seed cluster CI**: cùng danh sách expression được rút cho mọi cặp training seed; mỗi draw tính hiệu trong từng seed rồi lấy trung bình. Ngoài từng seed/mean gain/sample SD còn có pooled CI95. Không concatenate seed rows, không lấy trung bình predictions trước khi chấm, không bootstrap seeds. CI chỉ mô tả bất định expression **có điều kiện trên các model đã train**, không đo training tương lai; dưới ba seed ghi rõ bằng chứng hạn chế. Một seed undefined làm pooled draw đó invalid, không lấy mean của phần seed còn lại.

Giữ default API 2.000 để tương thích; **CLI và bảng báo cáo cuối mặc định 10.000 draws**, RNG seed42. Năm cặp 2.000 draws trước đó được giữ làm phiên bản cũ, không chọn số lần rút theo CI thuận lợi. Protocol `cosense-expression-percentile-v1` là exploratory, chưa hiệu chỉnh multiple comparisons, không thay tiêu chí giữ/bỏ recipe trước đây. Phép so sánh confirmatory cần chốt metric/family và protocol trước, rồi xác nhận trên đánh giá độc lập.

CLI một cặp:

```bash
python scripts/compare.py a.zip b.zip --json results/comparison.json
```

CI gộp hai cặp seed:

```bash
python scripts/compare.py a43.zip b43.zip --seed-pair a44.zip b44.zip --json results/pooled.json
```

JSON không ghi đè; CLI kiểm model/seed giữa metadata và frame cùng config seed. CLI gộp yêu cầu **model identity và recipe mỗi phía A/B không đổi ngoài seed**, kể cả khi frame không có cột `model`; A và B có thể là hai model khác nhau. API yêu cầu data/gold/text khớp, optional text columns có mặt đối xứng và seed không trùng. Cột `model` nếu có phải đơn trị, không null/rỗng và nhất quán qua seed ở mỗi phía, kể cả sự có mặt của cột; API vẫn chấp nhận frames không có cột này nhất quán. Source provenance của CI gộp được xếp theo training seed. Hàm `compare_predictions` cũ giữ nguyên; bản sửa notebook từ chủ notebook được tiếp nhận qua `main`. Xem [report tuần5](../reports/week5/Cuong.md) để biết các cặp đã chạy và artifacts còn thiếu.

Batch [hoàn thiện tuần5](../scripts/week5/cuong/complete_from_datasets.py) kiểm CRC, full manifest và toàn bộ dev IDs trước khi so sánh nguồn mới. B0 lấy mean từ **train IDs của đúng run**, yêu cầu raw TSV khớp nguồn manifest; không fit trên dev/test. B0 hằng nên Spearman/gain/CI Spearman giữ undefined. Gate parity trên PV42 thật đối chiếu `mae_macro` với comparator cũ cùng RNG/draws, không ép row MAE thành macro MAE; thiếu ZIP thì gate vẫn blocked. Cache kết quả cũ chỉ dùng lại khi exact source bytes và bootstrap settings khớp.

Ngày16/12, batch Dataset v1 đã hoàn thiện29 bộ kết quả và parity macro MAE PV42 thật (10.000 draws/RNG42). Nguồn mới được ghi là bằng chứng bổ sung, không suy ngày train hoặc archive gốc từ việc predictions khớp. [Provenance](../scripts/week5/cuong/GRID_SOURCES.json); [bảng CI](../reports/week5/comparisons.md). Các gate thiếu cặp bắt buộc hoặc parity chưa đạt phải dừng trước khi đánh dấu số liệu complete.
