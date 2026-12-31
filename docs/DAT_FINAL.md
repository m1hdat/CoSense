# Hệ dat-final: vì sao hơn hệ đang khóa

"Hệ đang khóa" là bản trong [recipe_final.md](../plan/recipe_final.md), ở nhánh `khang/week9-predict`: NN dùng DeBERTa-v3-base, PV dùng BERT-base, trung bình 3 seed, chỉ làm tiếng Anh. Nhánh đó giữ nguyên. `dat-final` là một hệ khác, làm cả tiếng Anh lẫn tiếng Đức.

## Kết quả

| Điểm cần dự đoán | ρ hệ đang khóa | ρ dat-final | Hơn (CI95) | RMSE cũ → mới | ρ biến thiên cũ → mới |
|---|---|---|---|---|---|
| EN NN, từ phụ (ModAvg) | 0,592 | **0,698** | +0,106 [+0,086; +0,128] | 0,758 → 0,616 | 0,248 → 0,311 |
| EN NN, từ chính (HeadAvg) | 0,629 | **0,722** | +0,093 [+0,072; +0,118] | 0,702 → 0,580 | 0,365 → 0,376 |
| EN PV | 0,538 | **0,813** | +0,274 [+0,219; +0,337] | 0,912 → 0,635 | 0,393 → 0,681 |
| DE NN, từ phụ (ModAvg) | không có | **0,667** | | 0,472 | 0,355 |
| DE NN, từ chính (HeadAvg) | không có | **0,874** | | 0,530 | 0,403 |
| DE PV | không có | **0,795** | | 0,647 | 0,656 |

- ρ là Spearman, metric chính của BTC, càng cao càng tốt. RMSE càng thấp càng tốt.
- "ρ biến thiên" là metric phụ của BTC: hệ có biết cụm nào đổi nghĩa nhiều theo câu không. Càng cao càng tốt.
- Hai hệ được chấm trên cùng 5 fold, chia theo cụm từ. Cụm nào cũng được chấm bằng model chưa từng học cụm đó.
- Phần tiếng Anh ở bảng này không tính các cụm thuộc internal test.
- CI95 lấy từ 2.000 lần bốc lại theo cụm. Cả ba khoảng đều nằm trên 0.

## Đã đổi gì, ở file nào, tốt hơn chỗ nào

Phần model, tất cả là file mới:

| Thay đổi | File | Tốt hơn chỗ nào |
|---|---|---|
| PV bỏ BERT, dùng DeBERTa-v3 | [final_system.json](../scripts/final/dat/final_system.json) | PV +0,124 ρ |
| Model đọc cặp (cụm, câu), học chung NN và PV, thêm model lớn | [pair_model.py](../scripts/final/dat/pair_model.py) | Từ phụ +0,052, từ chính +0,033, PV +0,077 ρ. Không còn bỏ mất câu khi không tìm thấy cụm |
| Thêm LLM mở | [llm_model.py](../scripts/final/dat/llm_model.py) | Từ phụ +0,054, từ chính +0,060, PV +0,074 ρ |
| Làm thêm tiếng Đức | `pair_model.py`, `llm_model.py` | Nộp được cả 4 bộ, trước chỉ có 2 |

Phần chạy và kiểm:

| Thay đổi | File | Tốt hơn chỗ nào |
|---|---|---|
| Ba notebook Kaggle mới: huấn luyện, trích LLM, dự đoán | [notebooks/DAT_FINAL_*](../notebooks/), sinh từ [build_notebooks.py](../scripts/final/dat/build_notebooks.py) | Notebook dự đoán tự dừng khi thiếu model hoặc file sai, có chế độ tổng duyệt |
| Mỗi LLM chạy riêng, dùng xong thì xóa bản tải về | [llm_model.py](../scripts/final/dat/llm_model.py) | Bốn LLM cộng lại 108 GB. Xóa từng model nên đĩa lúc nhiều nhất chỉ chứa 47 GB |
| Script chấm lại và bảng số | [evaluate_oof.py](../scripts/final/dat/evaluate_oof.py), [explain_oof.py](../scripts/final/dat/explain_oof.py), các file `.csv` cùng thư mục | So hai hệ trên cùng câu, cùng fold, có CI |
| Test cho hệ mới | [test_dat_final.py](../tests/test_dat_final.py) | Bắt lỗi lệch cột, lộ nhãn, thiếu fold |
| Notebook PREDICT của hệ khóa: thêm công tắc `REHEARSAL` | [PREDICT_kaggle.ipynb](../notebooks/PREDICT_kaggle.ipynb), [test_week9_dat.py](../tests/test_week9_dat.py) | Thiếu file test thì dừng. Trước đây nó tự chạy trên dev rồi ghi ra `submission.zip`, dễ nộp nhầm |
| Cho phép file nộp tiếng Đức | [artifacts.py](../src/compartment/artifacts.py), [test_pipeline.py](../tests/test_pipeline.py) | Trước đây `de-*.tsv` bị từ chối |
| Tài liệu | [RUN_GUIDE.md](RUN_GUIDE.md), [candidates.md](../plan/candidates.md), [task_facts.md](../plan/task_facts.md), [IMPLEMENTATION_REPORT.tex](IMPLEMENTATION_REPORT.tex) | Cập nhật luật thi, xóa dấu merge còn sót |

Không đổi: nhánh `khang/week9-predict`, [recipe_final.md](../plan/recipe_final.md), dữ liệu và cách chia split.

Đã thử nhưng không lấy, vì trung bình sáu điểm tăng chưa tới 0,003: học trọng số ghép thay cho trọng số cố định; hồi quy với kernel RBF; một hồi quy chung cho mọi đầu ra; tinh chỉnh Mistral-Nemo 12B bằng LoRA (thử trên 2 fold, thêm 0,0027 khi hệ đã có Gemma).

## Vì sao hơn

Bảng này đi từ hệ đang khóa tới dat-final, mỗi hàng thêm một thay đổi. Số là ρ, trong ngoặc là mức tăng so với hàng trên. Dấu * nghĩa là CI95 của mức tăng còn chứa 0.

| | EN NN, từ phụ | EN NN, từ chính | EN PV |
|---|---|---|---|
| Hệ đang khóa | 0,592 | 0,629 | 0,538 |
| 1. PV đổi BERT sang DeBERTa-v3-base, thiết kế cũ | (như trên) | (như trên) | 0,662 (+0,124) |
| 2. Thiết kế mới, vẫn DeBERTa-v3-base | 0,621 (+0,028) | 0,645 (+0,016*) | 0,725 (+0,062) |
| 3. Thêm DeBERTa-v3-large và XLM-R-large | 0,644 (+0,024) | 0,662 (+0,017) | 0,739 (+0,014*) |
| 4. Thêm LLM mở | 0,698 (+0,054) | 0,722 (+0,060) | 0,813 (+0,074) |

### 1. PV đổi từ BERT sang DeBERTa-v3-base

Chỉ đổi model nền, giữ nguyên thiết kế cũ, PV đã tăng +0,124. Recipe giữ BERT vì trên 231 câu dev, CI của chênh lệch giữa hai model còn chứa 0. Chấm trên cả 5 fold (1.331 câu) thì khoảng này nằm hẳn trên 0: +0,124 [+0,082; +0,168]. Thay đổi này dùng được ngay cho hệ đang khóa.

### 2. Model luôn được đọc câu, và học được nhiều dữ liệu hơn

Model cũ đọc câu rồi lấy biểu diễn ở đúng chỗ cụm xuất hiện. Nếu không tìm thấy cụm, hoặc thấy nhiều chỗ khớp, nó bỏ luôn câu và chỉ đọc cụm. Với PV, chuyện này xảy ra ở 204 câu, tức 15%.

Model mới đọc cụm và câu thành một cặp. Không xác định được vị trí thì vẫn còn nguyên câu để đọc.

| Câu PV | Hệ đang khóa | dat-final |
|---|---|---|
| Xác định được vị trí cụm | 0,573 | 0,809 |
| Không xác định được | 0,332 | 0,833 |

Model mới còn học chung NN và PV, chạy đủ 5 epoch và không chọn checkpoint. Vì vậy phần dữ liệu trước đây để dành cho việc chọn checkpoint nay cũng được dùng để học. Chưa tách được từng thay đổi nhỏ này góp bao nhiêu.

### 3. Thêm model cặp lớn

DeBERTa-v3-large và XLM-R-large học cùng cách, rồi lấy trung bình với DeBERTa-v3-base.

### 4. Thêm LLM mở

Bốn LLM mở (8, 12, 24 và 31 tỷ tham số) lần lượt được hỏi: "nghĩa đen của từ này đóng góp bao nhiêu vào nghĩa của cụm, từ 0 đến 5?". LLM giữ nguyên trọng số. Hệ lấy hidden state của chúng rồi học một hồi quy ridge trên nhãn train, chung cho tiếng Anh và tiếng Đức. Mỗi LLM góp bao nhiêu do cross-validation bên trong tập train tự chọn.

So với chỉ dùng các model cặp, thêm LLM làm ρ tăng:

- EN NN: từ phụ +0,054 [+0,038; +0,072], từ chính +0,060 [+0,042; +0,081]
- EN PV: +0,074 [+0,054; +0,098]
- DE NN: từ phụ +0,107 [+0,082; +0,136], từ chính +0,045 [+0,028; +0,067]
- DE PV: +0,158 [+0,117; +0,203]

Cả sáu khoảng đều nằm trên 0.

Cách hiểu hợp lý: LLM đã đọc nhiều văn bản hơn nên biết nghĩa của nhiều cụm không có trong tập train.

### 5. Hơn cả ở mức cụm lẫn mức câu

| Tương quan với nhãn | EN NN, từ phụ | EN NN, từ chính | EN PV |
|---|---|---|---|
| Giữa các cụm: cụm nào trong nghĩa, cụm nào mờ nghĩa | 0,733 → 0,849 | 0,801 → 0,886 | 0,648 → 0,920 |
| Trong cùng một cụm: câu nào dùng nghĩa đen hơn | 0,278 → 0,363 | 0,271 → 0,339 | 0,425 → 0,690 |

Hàng thứ hai chính là phần ngữ cảnh. Hệ mới hơn ở cả 5 fold, cả ba điểm tiếng Anh.

### 6. Làm được tiếng Đức

Hệ đang khóa chỉ có tiếng Anh. BTC khuyến khích làm đủ bốn bộ và có báo điểm trung bình các bộ ([task_facts.md](../plan/task_facts.md)).

## Số liệu cho báo cáo: ngữ cảnh giúp bao nhiêu

Phép đo này dùng riêng thành viên LLM. Hai bản học y hệt nhau, chỉ khác là bản đầu không được xem câu:

| | Chỉ có cụm từ → thêm câu | Chênh (CI95) |
|---|---|---|
| EN NN, từ phụ | 0,668 → 0,686 | +0,017 [+0,000; +0,035] |
| EN NN, từ chính | 0,671 → 0,713 | +0,042 [+0,027; +0,058] |
| EN PV | 0,586 → 0,807 | +0,221 [+0,168; +0,280] |
| DE NN, từ phụ | 0,628 → 0,661 | +0,033 [+0,016; +0,052] |
| DE NN, từ chính | 0,846 → 0,866 | +0,019 [+0,010; +0,029] |
| DE PV | 0,643 → 0,796 | +0,153 [+0,110; +0,200] |

Ngữ cảnh giúp PV nhiều hơn hẳn NN, ở cả hai thứ tiếng. Riêng từ phụ tiếng Anh, khoảng này gần như chạm 0 nên chưa nên kết luận chắc.

## Lưu ý khi dùng các số trên

- Đây là điểm ước lượng bằng 5 fold trên tập train. Điểm thật chỉ biết khi nộp.
- Hệ được ghép và chấm trên cùng 5 fold nên số có thể hơi lạc quan. Để hạn chế, trọng số không được dò theo điểm: mỗi model cặp một phần, hồi quy LLM được tính số phần bằng số LLM.
- Kiểm lại một lần trên các cụm internal test, sau khi đã chốt hệ và không dùng để chọn:

| Điểm cần dự đoán | ρ hệ đang khóa | ρ dat-final | Hơn (CI95) | RMSE cũ → mới | ρ biến thiên cũ → mới |
|---|---|---|---|---|---|
| EN NN, từ phụ (ModAvg) | 0,581 | **0,747** | +0,166 [+0,093; +0,247] | 0,888 → 0,626 | 0,084 → 0,156 |
| EN NN, từ chính (HeadAvg) | 0,576 | **0,641** | +0,066 [+0,013; +0,119] | 0,691 → 0,578 | 0,022 → 0,139 |
| EN PV | 0,555 | **0,855** | +0,300 [+0,181; +0,446] | 0,934 → 0,604 | 0,650 → 0,796 |

- Nhánh này làm khác mục 5 của recipe (không đổi sau khi đã xem điểm internal test). Đạt chọn đi hướng riêng; hệ mới được chọn trên phần ngoài internal test.
- Hệ không dùng điểm compositionality đã công bố và không gọi API trả phí. Mọi model pretrained ở bảng dưới phải khai trong bài mô tả hệ thống.
- Chưa chạy evaluation script chính thức của BTC và chưa nộp Codabench.

## Hệ gồm những gì

| Thành viên | Model gốc | Dùng cho | Seed | Notebook Kaggle (riêng tư) |
|---|---|---|---|---|
| `debL_en` | `microsoft/deberta-v3-large` | EN | 42, 43, 44 | `cosense-max-en`, `cosense-max-en-s4344` |
| `debB_en` | `microsoft/deberta-v3-base` | EN | 42, 43, 44 | `cosense-max-en`, `cosense-max-en-s4344` |
| `xlmrL_all` | `FacebookAI/xlm-roberta-large` | EN, DE | 42, 43 | `cosense-max-multi`, `cosense-max-multi-s43` |
| `gbertL_de` | `deepset/gbert-large` | DE | 42, 43 | `cosense-max-multi`, `cosense-max-multi-s43` |
| `llm`: qwen3-8b | `Qwen/Qwen3-8B` | EN, DE | – | `cosense-llm-probe` |
| `llm`: nemo-12b | `mistralai/Mistral-Nemo-Instruct-2407` | EN, DE | – | `cosense-llm-probe` |
| `llm`: small-24b | `mistralai/Mistral-Small-24B-Instruct-2501` | EN, DE | – | `cosense-llm-24b` |
| `llm`: gemma4-31b | `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` | EN, DE | – | `cosense-llm-gemma31` |

Đặc trưng câu train của Gemma nằm ở Dataset riêng tư `cosense-gemma31-features`, lấy từ notebook `cosense-llm-gemma31`. Notebook này báo lỗi ở bước hồi quy sau khi đã trích xong, nên Kaggle không cho gắn thẳng output của nó.

Mỗi model cặp có 5 bản cho một seed, mỗi bản học trên 4 fold; lấy trung bình các bản. Các LLM vào chung một hồi quy. Điểm nộp là trung bình có trọng số: mỗi model cặp một phần, hồi quy LLM 4 phần.

## Ngày thi (từ 10/01/2027)

1. Tạo một Dataset Kaggle **riêng tư** chứa file test của BTC, tên `en-nn-test.tsv`, `en-pv-test.tsv`, `de-nn-test.tsv`, `de-pv-test.tsv`. Thiếu file nào thì hệ bỏ qua bộ đó.
2. Mở notebook `minhdat27/cosense-dat-final-predict` (đã gắn sẵn model và dữ liệu train). Add Input Dataset vừa tạo, rồi đổi `REHEARSAL = True` thành `REHEARSAL = False`.
3. Bật **GPU T4 x2** và **Internet**, bấm **Save & Run All**.
4. Chờ dòng `SUBMISSION_READY`, tải `submission.zip` và nộp Codabench. Mỗi đội có 5 lượt nộp.

Nếu Hugging Face lỗi và không tải được LLM: đặt `PAIRS_ONLY = True` rồi chạy lại. Hệ chỉ còn model cặp, điểm ở khoảng hàng 3 của bảng "Vì sao hơn", và vẫn có file nộp.

Notebook tự dừng nếu thiếu model, nếu file test còn cột nhãn, hoặc nếu model không cho lại đúng dự đoán lúc huấn luyện.

**Tổng duyệt 31/12/2026** trên GPU T4 x2, với 1.335 câu train đã bỏ nhãn của cả bốn bộ:

- Chạy hết luồng với đủ bốn LLM trong 108 phút, ghi đủ 4 file đúng định dạng. File test thật có 2.555 câu, ước chừng 2 đến 2,5 giờ.
- Dự đoán khớp đúng cột nhãn: tương quan 0,79 đến 0,94, còn với cột kia của NN thì không quá 0,16. Đây là câu train nên không phải điểm của hệ.
- Lượt tổng duyệt trước đó bị Kaggle ngắt giữa chừng, không để lại log. Nguyên nhân nhiều khả năng là đầy đĩa: code xóa LLM sau khi dùng nhưng thực tế không xóa được gì, vì bản mới của `huggingface_hub` để file ở chỗ khác. Nay mỗi LLM tải vào thư mục riêng và được xóa hẳn.

## Chạy lại từ đầu

| Bước | Notebook | Kết quả |
|---|---|---|
| 1. Huấn luyện model cặp | [DAT_FINAL_TRAIN](../notebooks/DAT_FINAL_TRAIN_kaggle.ipynb), chạy lần lượt với `RUN` = `'en'`, `'multi'`, `'en_more'`, `'multi_43'` | `models/`, `oof_*.tsv` |
| 2. Trích đặc trưng LLM | [DAT_FINAL_LLM](../notebooks/DAT_FINAL_LLM_kaggle.ipynb), `RUN` = `'8b_12b'`, `'24b'`, `'31b'` | `feat_*.npz` |
| 3. Chấm ngoài fold cho LLM | Notebook trên, Add Input output của bước 2, `RUN = 'ridge'` | `oof_llm*.tsv` |
| 4. Dự đoán | [DAT_FINAL_PREDICT](../notebooks/DAT_FINAL_PREDICT_kaggle.ipynb) | `submission.zip` |

Ba notebook sinh từ [scripts/final/dat/](../scripts/final/dat/). Sửa code ở đó rồi chạy `build_notebooks.py`, không sửa tay trong notebook.

Chấm lại các bảng ở trên, sau khi tải các file `*oof*.tsv` về (chỉ có mã câu và điểm, không có câu):

```powershell
python -X utf8 scripts/final/dat/evaluate_oof.py --old <thư mục hệ khóa> --new <thư mục hệ mới> --out scripts/final/dat
python -X utf8 scripts/final/dat/explain_oof.py  --old <thư mục hệ khóa> --new <thư mục hệ mới> --out scripts/final/dat
```

Dự đoán của hệ khóa nằm ở output của `cosense-cv5-nn`, `cosense-cv5-pv` và `cosense-cv5-seeds`.
