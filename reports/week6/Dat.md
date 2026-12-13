# Tuần 6 — Đạt: smoke audit và tái sử dụng baseline

**Kết luận:** ba cấu hình đã qua smoke/artifact audit; bốn full BERT cũ có thể tái sử dụng trên split 504/231 người dùng chọn. **Tuần 6 chưa hoàn tất**: còn ba full RoBERTa NN, saved-version URLs và thống nhất split nhóm.

| Run smoke | Train/dev | GPU | Training invocation (giây) | Dev fallback/truncation |
|---|---:|---|---:|---:|
| BERT B2 NN seed43 | 16/16 | Tesla T4 | 3,87 | 1/0 |
| BERT B2 PV seed43 | 16/16 | Tesla T4 | 4,23 | 2/0 |
| RoBERTa B2 NN seed42 | 16/16 | Tesla T4 | 4,30 | 1/0 |

Thời gian từ run metadata, không phải wall-clock notebook. Cả ba dùng một epoch; không dùng Spearman smoke làm kết quả nghiên cứu. Saved-version links chưa được cung cấp.

## Bằng chứng

- Sáu ZIP khớp kích thước/hash do người dùng gửi, full CRC/member inventory và results nhúng; ID/order, gold/context khớp reference; metrics tính lại khớp. Không load internal test. Không giải nén/exécute `resume.pt`, chưa kiểm inference từ smoke checkpoint.
- Bốn full BERT B2 NN/PV seed43/44: cấu hình full khớp notebook, split và toàn bộ dev prediction khớp reference; metrics tính lại khớp các field lịch sử, MAE được tính bổ sung vì export cũ chưa có field này. Model bundle và best.pt hashes khớp; không replay inference lại trong task này.
- Evidence: [smoke](../../scripts/week6/dat/SMOKE_VERIFICATION.json), [full reuse](../../scripts/week6/dat/EXISTING_FULL_VERIFICATION.json). Không đưa ZIP/weights/context lên Git.

## Còn thiếu và bước tiếp theo

Chạy RoBERTa NN B2 full seeds42/43/44 bằng [notebook](../../scripts/week6/dat/03_RoBERTa_B2_NN_week6.ipynb), lưu đúng saved version; không cần train lại bốn BERT đã xác minh nếu giữ cùng recipe/split. Split người dùng chọn 504/231 khác plan nhóm 505/236: các run này chưa đáp ứng checklist trên split kia, cần thống nhất trước bảng so backbone. PR/review PREDICT tuần 5 chưa được chứng minh hoàn tất; không tuyên bố recipe tuần 7 đã khóa.

Kiểm tra notebook và toàn bộ test suite được ghi trong `scripts/week6/dat/DELIVERY_STATUS.json`. Chưa chạy full GPU mới hoặc có điểm official test.
