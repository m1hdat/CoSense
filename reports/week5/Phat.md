# Tuần 5, Phát: DeBERTa-v3 B2 pilot

**Kết luận hiện tại:** Hai full run và results ZIP DeBERTa-v3 B2 seed 42 đã qua hậu kiểm. Theo decision rule đã khóa, ModAvg, HeadAvg và PV Avg đều là `better` so với BERT B2: Spearman tăng và RMSE giảm trên cùng frozen manifest/dev order/config ngoài backbone. Đây vẫn là kết luận tạm thời của một training seed; Delta MAE của NN ModAvg xấu hơn nhẹ nên không được mô tả là cải thiện trên mọi metric.

## Thiết kế đã khóa

- Candidate: `microsoft/deberta-v3-base`, B2, training seed 42, frozen split seed 42.
- Đối chứng: BERT B2 cùng task/seed/split. Chỉ backbone và tokenizer bắt buộc theo backbone được đổi; head, loss, optimizer, LR, effective batch, epoch budget, patience, max length và fallback policy giữ nguyên.
- Thứ tự: NN smoke → PV smoke → NN full → PV full. Internal test luôn tắt.
- Metric chính: mean valid-output dev Spearman. Safety metrics: per-output RMSE/MAE, Delta MAE, fallback và truncation.
- Mọi kết luận một seed chỉ là tạm thời; seed 43 chưa nằm trong run budget hiện tại.

## Measured

Đã tạo hai notebook standalone `NN_DeBERTaV3_B2_seed42_kaggle.ipynb` và `PV_DeBERTaV3_B2_seed42_kaggle.ipynb`. Cả hai mặc định `SMOKE=True`, pin model revision, cài `sentencepiece`, ghi artifact với prefix riêng và chạy preprocessing gate chỉ trên train/dev. Gate từ chối slow tokenizer, thiếu row hoặc constituent mask rỗng; fallback và truncation được ghi lại thay vì giả định bằng BERT.

Trước GPU run, full Linux test suite đạt **32 passed, 3 skipped**. Sau sửa lỗi Kaggle, nhóm contract/syntax liên quan đạt **6 passed**. Hậu kiểm cuối ngày 11/12 chạy toàn bộ suite trên Windows với UTF-8 và đạt **37 passed** trong 82,42 giây. Test tuần 3 của Cường được sửa tính di động bằng cách chèn đường dẫn POSIX vào code cell; thay đổi này chỉ sửa fixture Windows, không đổi recipe hoặc notebook training.

## Kaggle smoke audit

- [NN notebook](https://www.kaggle.com/code/hnphat/nn-debertav3-b2-seed42-kaggle): Version #2 fail ở dev inference vì encoder trả FP16 còn head FP32. Version #3 vượt lỗi dtype và preprocessing gate nhưng prediction sau optimizer step không hữu hạn, khiến metric không có finite gold/pred pair.
- [PV notebook](https://www.kaggle.com/code/hnphat/pv-debertav3-b2-seed42-kaggle): Version #2 và #3 có cùng hai failure modes như NN.
- Bản sửa Version #4 ép encoder master weights về FP32 trước optimizer; AMP vẫn dùng cho forward. Inference ép pooled representation về dtype của head và fail-fast nếu prediction không hữu hạn.
- NN Version #4 hoàn tất trong 2 phút 36 giây wall-clock. Best epoch 1; training invocation 7.73 giây; mean dev Spearman 0.282542 trên 16 rows. ModAvg: Spearman 0.402359, RMSE 3.915894; HeadAvg: Spearman 0.162725, RMSE 3.632200. Mean dev RMSE dùng cho checkpoint là 3.774047. Export tạo complete ZIP khoảng 2.94 GB và results ZIP khoảng 22 KB.
- PV Version #4 hoàn tất trong 2 phút 10 giây wall-clock. Best epoch 1; training invocation 6.13 giây; dev Spearman -0.200446, RMSE 0.848507 trên 16 rows. Export tạo complete ZIP khoảng 2.94 GB và results ZIP khoảng 12.6 KB.
- Cả hai run đều ghi checkpoint mới, dev export và trạng thái `complete`; không tái xuất hiện dtype mismatch, non-finite prediction hoặc `No valid dev labels`. Smoke gate được ghi PASS. Kích thước trên là số làm tròn từ giao diện Kaggle; exact bytes, CRC và manifest contents chưa được kiểm tra sau khi tải về.

## Decision rule

Sau mỗi full run, chỉ so với BERT B2 nếu task, frozen manifest, dev ID order, training seed và non-backbone config khớp. Ghi `better` khi Spearman tăng và RMSE không xấu đi; ghi `worse` khi cả Spearman và RMSE đều xấu; trường hợp còn lại là `inconclusive`. Báo riêng từng output NN, không gộp NN với PV hoặc split cũ 504/231.

## Kaggle full-run audit

- [NN Version #10](https://www.kaggle.com/code/hnphat/nn-debertav3-b2-seed42-kaggle?scriptVersionId=378751395) hoàn tất trong 11 phút 43 giây wall-clock. Run chọn best epoch 3 và báo training elapsed 558.39 giây. Epoch 5 là epoch cuối trước early stopping, không phải checkpoint được chọn: mean valid-output Spearman 0.601915 và mean RMSE 0.747814 trên 505 rows; ModAvg đạt Spearman 0.589818/RMSE 0.801315, HeadAvg đạt 0.614013/0.694312. Epoch 5 train loss là 0.197180. Complete ZIP khoảng 2.94 GB và results ZIP khoảng 156.48 KB.
- [PV Version #5](https://www.kaggle.com/code/hnphat/pv-debertav3-b2-seed42-kaggle/output) hoàn tất trong 5 phút 17 giây wall-clock. Run chọn best epoch 2 và báo training elapsed 199.11 giây. Epoch 4 là epoch cuối trước early stopping, không phải checkpoint được chọn: Spearman 0.714693, RMSE 0.835620, variance correlation 0.404348 trên 236 rows; train loss là 0.270123. Complete ZIP khoảng 2.94 GB và results ZIP khoảng 61.9 KB.
- Cả hai full run có trạng thái `complete`, ghi checkpoint, export và dừng sớm đúng patience 2. Metric best checkpoint được xác nhận từ results ZIP thay vì log epoch cuối.

## Results ZIP audit

- NN ZIP có 156,479 bytes và PV ZIP có 61,900 bytes; cả hai có đúng tám members chuẩn và qua CRC test. Bản sao được lưu dưới `results/deberta_seed42/input/`; audit machine-readable nằm tại `results/deberta_seed42/analysis/deberta_vs_bert_seed42_audit.json`.
- Candidate và BERT B2 có split manifest giống nhau theo byte, cùng dev ID order, không trùng ID, đủ 505 NN/236 PV rows và không load internal test. Non-backbone config giống nhau; candidate chỉ đổi backbone/revision sang DeBERTa-v3.
- Spearman, RMSE và MAE được tái tính độc lập từ `predictions.tsv` và khớp `metrics.json`. Metadata lưu best epoch theo zero-based index 2/1, tương ứng training epoch 3/2 trong log người dùng.

| Task/output | BERT B2 Spearman | DeBERTa Spearman | Gain | BERT RMSE | DeBERTa RMSE | RMSE giảm | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| NN ModAvg | 0.535258 | 0.594994 | +0.059736 | 0.836082 | 0.723600 | 0.112481 | `better` |
| NN HeadAvg | 0.491610 | 0.627211 | +0.135601 | 0.797171 | 0.737214 | 0.059956 | `better` |
| PV Avg | 0.534020 | 0.730476 | +0.196456 | 0.938626 | 0.794065 | 0.144561 | `better` |

Safety metric Delta MAE thay đổi lần lượt: ModAvg xấu hơn 0.010320, HeadAvg tốt hơn 0.001501 và PV tốt hơn 0.118349. Preprocessing không truncate row nào; fallback là 62/2,483 train và 21/505 dev cho NN, 174/1,093 train và 32/236 dev cho PV.

## Inference hiện tại

Best-checkpoint results thỏa điều kiện `better` cho cả ba output. Kết luận chỉ áp dụng cho frozen dev, seed 42 và recipe đã khóa; chưa có uncertainty theo training seed, official-test evidence hoặc independent confirmation. Không suy rộng thành DeBERTa luôn tốt hơn BERT.

## Complete ZIP và checkpoint audit

- NN complete ZIP có 2,943,899,971 bytes và PV có 2,943,630,913 bytes. Mỗi archive có đúng 23 members và qua full CRC test; embedded `dev/results_bundle.zip` khớp byte với results ZIP đã hậu kiểm.
- Verifier chỉ giải nén `best.pt`, tokenizer/config, metadata và manifest; không nhân bản `resume.pt` 2.21 GB. Hai checkpoint strict-load thành công bằng PyTorch 2.15.0+cpu và Transformers 5.22.2, dùng state dict strict.
- NN checkpoint epoch index 2 (training epoch 3) sinh prediction hữu hạn `[2.9590833, 4.8911524]`. PV checkpoint index 1 (training epoch 2) sinh prediction hữu hạn `[1.6751646]`. Identity task/model/seed và epoch đều khớp metadata.
- Machine-readable result nằm tại `results/deberta_seed42/analysis/DEBERTA_COMPLETE_SMOKE_TEST.json`; model files đã chọn nằm dưới `results/deberta_seed42/model/`. Verifier tái lập nằm tại `scripts/week5/phat/verify_deberta_complete.py`.

## Limitations và việc còn lại

Results và complete ZIP đều đã hậu kiểm; best checkpoints strict-load và forward pass offline thành công. Full test suite đạt 37/37. `resume.pt` đã qua CRC nhưng chưa thử khôi phục optimizer/scheduler/RNG để tiếp tục training. Internal test chưa được dùng, official-test inference chưa có và một seed không cho biết độ ổn định. Bước kế tiếp là review ngân sách rồi mới quyết định seeds 43/44; nếu mở seed bổ sung, phải giữ nguyên plan/config và báo toàn bộ runs, không chỉ seed tốt nhất.
