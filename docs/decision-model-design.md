# Decision model chấm compositionality: thiết kế và cách làm từng bước

Viết ngày 03/12/2026. Chưa có code, chưa có run. Mọi lịch và tên file mới dưới đây là đề xuất.

[Lộ trình](README.md) · [Metrics](METRICS.md) · [Kết quả](RESULTS.md) · [Cách chạy](RUN_GUIDE.md)

## 1. Mục tiêu

Làm hai kiểu model chấm điểm, tự code toàn bộ phần chấm trên BERT pretrained, không gọi API:

- **BERT regression:** đọc câu, trả thẳng một số. Đây là B2 hiện có.
- **Decision model:** đọc câu **và câu hỏi**, trả xác suất cho 6 mức điểm 0–5, điểm là kỳ vọng.

Sau đó so sánh, phân tích model nào tốt ở đâu, và thử **hybrid** hai model.

| Câu hỏi nghiên cứu | So sánh |
|---|---|
| DQ1: dự đoán phân phối có tốt hơn dự đoán một số không? | B2-dist so với B2 |
| DQ2: đưa câu hỏi vào input có giúp thêm không? | Decision so với B2-dist |
| DQ3: ghép regression và decision có lợi không? | Hybrid so với model đơn tốt nhất |

Không làm: train BERT từ đầu, gọi API, đổi frozen split, sửa `align`, nhận đây là kiến trúc mới.

## 2. Gồm những model nào

| Tên | Input | Vector đưa vào head | Head | Loss | Cần train |
|---|---|---|---|---|---|
| B2 (mốc) | câu | span 1 + span 2 | 1 số mỗi output | MSE | đã có 3 seed |
| B2-dist | câu | span 1 + span 2 | 6 logit mỗi output | cross-entropy nhãn mềm | có |
| Decision | câu + câu hỏi | span 1 + span 2 trong câu | 6 logit cho output được hỏi | cross-entropy nhãn mềm | có |
| Hybrid | | | trung bình điểm B2 và Decision | | không |

Mỗi bước chỉ đổi một thứ, nên khi điểm đổi ta biết do đâu.

**Vì sao mốc là B2, không phải B3:** B3 đã chạy tuần 3 (NN seed 42) và [không được giữ](../reports/week3/Khang.md). B2 đã có 3 seed.

## 3. Luồng xử lý

```text
TSV + split manifest (giữ nguyên)
   → load_records, align (giữ nguyên)
   → tạo nhãn mềm 6 mức từ điểm trung bình + Std        [mới]
   → tokenize: câu [+ câu hỏi]                          [mới cho Decision]
   → BERT → pool span 1, span 2
   → Linear → 6 logit                                   [mới]
   → softmax → điểm = Σ k·p_k                           [mới]
   → evaluate, export results ZIP (giữ nguyên)
   → hybrid + so sánh                                   [mới]
```

## 4. Làm từng bước

### Bước 1: nhãn mềm

Dữ liệu chỉ có điểm trung bình `m` và độ lệch chuẩn `Std`, không có từng phiếu. Ta dựng phân phối xấp xỉ trên k = 0..5:

- `p_k ∝ exp(−(k − c)² / 2s²)`
- `s = max(Std, 0.5)`; thiếu `Std` thì `s = 0.5`
- tìm tâm `c` bằng chia đôi sao cho `Σ k·p_k = m`

Phải tìm `c` vì nếu đặt thẳng `c = m` thì ở gần 0 và 5 phân phối bị cắt một phía, kỳ vọng lệch vào giữa.

```python
import numpy as np

LEVELS = np.arange(6.0)

def soft_label(mean, std, min_std=0.5):
    if not 0 <= mean <= 5:
        raise ValueError(f'Score outside 0..5: {mean}')
    s = max(std if std is not None else min_std, min_std)
    low, high = -100.0, 105.0
    for _ in range(60):
        c = (low + high) / 2
        logits = -((LEVELS - c) ** 2) / (2 * s * s)
        p = np.exp(logits - logits.max()); p /= p.sum()
        if p @ LEVELS < mean: low = c
        else: high = c
    return p
```

- Output thiếu điểm: nhãn là `NaN`, loss bỏ qua, giống `masked_mse`.
- Điểm ngoài 0–5: dừng và kiểm tra dữ liệu, không tự cắt.
- `min_std = 0.5` chốt trước khi train, không dò trên dev.
- `s` là tham số của đường cong, độ lệch chuẩn của phân phối kết quả có thể khác `Std`, nhất là gần 0 và 5.

**Test:** tổng bằng 1; kỳ vọng khớp `m` trong 1e-3 với `m` = 0, 0.2, 2.5, 4.8, 5 và `Std` = 0, 1, 2.

### Bước 2: B2-dist

Giữ encoder, pooling và tokenize của B2. Đổi head và loss:

```python
# head: 768*2 -> outputs*6
self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(width, outputs * 6))
logits = self.head(torch.cat(pooled, -1)).view(-1, outputs, 6)

def soft_cross_entropy(logits, targets):      # targets: (batch, outputs, 6)
    losses = []
    for i in range(targets.shape[1]):
        mask = torch.isfinite(targets[:, i]).all(-1)
        if mask.any():
            logp = logits[mask, i].float().log_softmax(-1)
            losses.append(-(targets[mask, i] * logp).sum(-1).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0

# khi predict
score = (logits.float().softmax(-1) * torch.arange(6, device=logits.device)).sum(-1)
```

Mỗi output có trọng số bằng nhau, giống loss hiện tại.

### Bước 3: Decision model

**Câu hỏi** (cố định trước khi train, không thử nhiều mẫu rồi chọn trên dev):

| Output | Câu hỏi |
|---|---|
| NN ModAvg | `How much does "{mod}" keep its meaning in "{compound}"?` |
| NN HeadAvg | `How much does "{head}" keep its meaning in "{compound}"?` |
| PV Avg | `How much does "{verb_particle}" keep the literal meaning of its parts?` |

**Input:** `[CLS] câu [SEP] câu hỏi [SEP]`.

Cách làm ít sửa code nhất:

1. Tokenize câu hỏi trước, không thêm token đặc biệt, được `q` token.
2. Gọi `encode(record, tokenizer, 'B2', max_length - q - 1)` như cũ.
3. Bỏ phần padding, nối câu hỏi và `[SEP]`, rồi pad lại đến `max_length`.
4. `part1_mask`, `part2_mask` bằng 0 ở mọi token câu hỏi, kể cả khi câu hỏi lặp lại cụm từ.
5. Truyền `token_type_ids`: 0 cho câu, 1 cho câu hỏi và `[SEP]` cuối.

Dòng fallback: phần "câu" là expression, câu hỏi nối y như trên.

**Batch:** vẫn mỗi dòng là một mẫu. Với NN, mỗi mẫu chứa 2 chuỗi (hỏi mod, hỏi head), tensor có dạng `(batch, 2, 128)`; gộp thành `(batch*2, 128)` khi qua BERT rồi tách lại thành `(batch, 2, 6)`. Nhờ vậy thứ tự shuffle, số optimizer step và loss giống B2-dist. PV chỉ có 1 chuỗi.

**Head:** một `Linear(768*2, 6)` dùng chung cho cả hai câu hỏi.

**Rủi ro cần kiểm:** vector span không chứa token câu hỏi, nên model chỉ biết đang bị hỏi thành phần nào qua attention. Sau smoke và run đầu, so dự đoán mod và head của cùng dòng. Nếu gần như trùng nhau mọi dòng thì câu hỏi không có tác dụng; ghi lại, rồi mới thử biến thể pool `[CLS]` dưới tên riêng.

### Bước 4: test trước khi lên GPU

| Test | Đạt khi |
|---|---|
| Nhãn mềm | như bước 1 |
| Mask | token được pool đều nằm trong câu và đúng cụm từ |
| Độ dài | mọi chuỗi đúng 128, câu hỏi không bị cắt |
| Fallback | vẫn tạo được input và mask |
| Thiếu nhãn | loss hữu hạn |
| Điểm dự đoán | nằm trong 0–5 |

Sau đó chạy `SMOKE=True` trên Kaggle cho từng model, NN và PV.

### Bước 5: notebook

Một notebook mới `notebooks/DEC_kaggle.ipynb`, copy từ B2, ô đầu chọn `MODEL` = `B2`, `B2D` (B2-dist) hoặc `DEC`. Những chỗ phải sửa:

| Chỗ | Sửa |
|---|---|
| `Regressor` | thêm head 6 mức, `token_type_ids` |
| `encode`, `EncodedDataset` | câu hỏi, nhãn mềm |
| `masked_mse` | dùng `soft_cross_entropy` cho `B2D`, `DEC` |
| `predict` | đổi logit thành kỳ vọng; lưu thêm `p_0..p_5` mỗi output |
| `train`, `predict_checkpoint`, `publish_run_artifacts` | nhận thêm tên model `B2D`, `DEC` |

Không đổi `evaluate` và định dạng results ZIP. Nhánh `B2` trong notebook mới phải giữ đúng cách tính cũ.

## 5. Phương pháp train

### 5.1 Recipe gốc (dùng cho cả ba model)

| Mục | Giá trị (giống B2) |
|---|---|
| Backbone | `bert-base-uncased`, revision `86b5e0934494bd15c9632b12f734a8a67f723594` |
| Fine-tune | toàn bộ encoder |
| Optimizer | AdamW, lr 2e-5, weight decay mặc định 0.01 |
| Lịch lr | giảm tuyến tính về 0, không warmup |
| Batch | 8, accumulation 2 |
| Epoch | tối đa 8, early stop patience 2 |
| Checkpoint | dev Spearman trung bình cao nhất |
| Khác | dropout 0.1 ở head, clip grad 1.0, mixed precision, `max_length` 128 |

Giữ nguyên recipe là cách để so sánh công bằng. Nếu nhóm đổi backbone ở `recipe_final.md` thì đổi cho **cả ba** model và chạy lại mốc.

### 5.2 Cách chạy

1. B2, B2-dist, Decision × NN, PV × seed 42, 43, 44 = **18 run**, cùng một môi trường Kaggle.
2. Chạy lại B2 vì seed 42 cũ khác môi trường. Nếu đã có B2 cùng image và cùng code thì dùng lại, còn 12 run.
3. Ước tính từ thời gian B2 trên T4 (NN 4–8 phút, PV 2–4 phút), Decision NN tốn khoảng gấp đôi: cả 18 run khoảng 1,5–2 giờ GPU. Đây là ước tính, chưa đo.
4. `EVALUATE_LOCAL_TEST=False` cho đến khi khóa recipe.
5. Mỗi run lưu results ZIP, model ZIP, link saved version.

### 5.3 Cải thiện nếu chưa tốt

Chỉ thử sau khi có đủ kết quả gốc. Mỗi lần đổi **một** thứ, ghi giả thuyết và điều kiện giữ/bỏ trước khi chạy. Không có cái nào được bảo đảm sẽ giúp.

| Thấy gì | Thử | Kiểm bằng |
|---|---|---|
| Dự đoán dồn về giữa: SD(dự đoán)/SD(gold) thấp | thêm `0.5 × MSE(kỳ vọng, m)` vào loss | tỉ lệ SD, RMSE |
| Spearman kém B2 dù RMSE ổn | thêm loss xếp hạng giữa các cặp trong batch | Spearman |
| Delta MAE không giảm | batch gom nhiều câu cùng expression, loss trên hiệu điểm | Delta MAE |
| Câu hỏi không có tác dụng | pool `[CLS]` thay span | chênh mod/head, Spearman |
| Overfit sớm | giảm lr encoder, giữ lr head | dev theo epoch |

Không quét nhiều giá trị rồi chọn cái đẹp nhất trên dev.

## 6. Hybrid

Mỗi dòng, mỗi output: `hybrid = 0.5 × điểm_B2 + 0.5 × điểm_Decision`, ghép cùng seed.

- Trọng số cố định 0.5. Dev đã dùng để chọn checkpoint, dò thêm trọng số trên dev sẽ cho kết quả lạc quan quá mức.
- Báo thêm bản trung bình hạng nếu dùng chung `ensemble.py` của tuần 6.
- Xem trước tương quan lỗi giữa hai model. Lỗi gần như trùng nhau thì hybrid khó giúp.
- Hybrid hơn Decision nhưng cũng cần so với trung bình hai seed B2: nếu hai seed B2 ghép lại cũng tăng y vậy thì lợi ích đến từ ensemble nói chung, không phải từ việc kết hợp hai kiểu chấm.

Hybrid kiểu khác (một encoder, hai head MSE và phân phối, train chung) để sau, chỉ làm khi bản trung bình cho thấy hai kiểu bổ sung nhau.

## 7. Đánh giá và quyết định

- Metric: Spearman, RMSE, MAE, Delta MAE, báo riêng NN ModAvg, NN HeadAvg, PV Avg; mean ± SD qua 3 seed.
- CI95: bootstrap ghép cặp theo expression, bằng `compare_systems` (đã triển khai tuần 5; đã chọn protocol exploratory và fixed-fitted-seed cluster CI, không đo training tương lai; xem `reports/week5/Cuong.md`).
- Giữ/bỏ: theo quy tắc chung của tuần 6. Giữ khi hiệu Spearman dương ở cả 3 seed, CI gộp không chứa 0 ở ít nhất một output, và không output nào có RMSE kém đi rõ.

**Mốc B2 lịch sử — NN504/PV231** (dev,3 seed, seed42 khác môi trường; chỉ để tham khảo):

| Output | Spearman | RMSE | MAE | Delta MAE |
|---|---:|---:|---:|---:|
| NN ModAvg | 0,4676 ± 0,0364 | 0,9285 | 0,7008 | 0,6182 |
| NN HeadAvg | 0,5816 ± 0,0256 | 0,7564 | 0,5765 | 0,5833 |
| PV Avg | 0,4972 ± 0,0229 | 0,9156 | 0,7426 | 0,7541 |

Bảng này không phải đối chứng cho bundle505/236 trong kế hoạch mới. Khi triển khai thiết kế phải lấy artifacts cùng full manifest với ứng viên; không cắt giao ID hoặc chuyển kết luận giữa hai split. Xem [phạm vi kết quả lịch sử](RESULTS.md) và [báo cáo CI tuần5](../reports/week5/Cuong.md).

## 8. Phân tích cho paper

1. Bảng chính: B0, B1, B2, B2-dist, Decision, Hybrid.
2. Theo nhóm: `Std` cao/thấp; điểm gần 0, giữa, gần 5; fallback hay không; expression thắng/thua.
3. Tương quan lỗi B2 và Decision.
4. Phần chỉ model phân phối làm được: độ rộng phân phối dự đoán có tương quan với `Std` của người chấm không.
5. 10–20 ví dụ dev, ghi bằng ID; không chép câu dữ liệu lên Git.

Khung bài: Introduction → Related work → Data và setup → Ba model và hybrid → Results → Analysis → Limitations.

**Giới hạn phải ghi:** nhãn mềm là xấp xỉ; dev ít expression (NN 67, PV 24); chỉ English; một backbone; dev đã dùng nhiều lần.

**Chưa làm, cần trước khi viết:** tìm related work về dự đoán compositionality, label distribution learning, ordinal regression, và decision model; xác nhận luật CodaBench về model pretrained và official metric.

## 9. Lịch và phân công

Tài liệu này chỉ là đề xuất kỹ thuật. Việc theo tuần nằm trong plan tổng `plan/KeHoach_SemEval2027_Task5.md` trên branch `plans`.
