# Tuần 6 — Đạt: full-run audit ngày 14/12

**Kết luận:** ba cặp ZIP full mới đã kiểm đạt; kết hợp baseline cũ có **5/7 cấu hình full** trên split người dùng chọn NN504/PV231. **Chưa hoàn tất tuần 6:** thiếu RoBERTa NN seeds43/44, saved-version links và thống nhất split nhóm.

| Full run vừa nhận | Dev | Spearman modifier / head / PV | GPU | Phút train invocation | Best epoch |
|---|---:|---|---|---:|---:|
| BERT B2 NN seed43 | 504 | 0,4299 / 0,5960 / — | Tesla T4 | 4,26 | 1 |
| BERT B2 PV seed43 | 231 | — / — / 0,5237 | Tesla T4 | 1,87 | 1 |
| RoBERTa B2 NN seed42 | 504 | 0,4989 / 0,5624 / — | Tesla T4 | 11,68 | 7 |

Thời gian từ metadata, không phải wall-clock Kaggle; epoch trình bày theo 1-based. Full budget 8 epochs, early stopping theo dev. Hai BERT seed43 có toàn bộ dự đoán trùng bản cũ, không phải hai seed độc lập mới. BERT NN/PV seed44 đã được xác minh ở lần audit trước. Chưa có đủ ba seed RoBERTa để kết luận đổi backbone; không dùng official/internal test để chọn model.

## Bằng chứng

- ZIP mới khớp kích thước/hash manifest người dùng, CRC toàn bộ members, inventory và results nhúng; config full đúng, không còn smoke row limit. ID/order/gold/context khớp reference, metrics tính lại khớp. PV bản `(1)` cùng hash, không tính thêm run.
- Train/dev đầy đủ NN2479/504, PV1100/231; không load test. Dev fallback NN14, PV43; truncation 0. Chưa strict-load hoặc inference từ full checkpoint mới; không thực thi resume.pt.
- Evidence: [full mới](../../scripts/week6/dat/FULL_VERIFICATION.json), [baseline reuse](../../scripts/week6/dat/EXISTING_FULL_VERIFICATION.json), [smoke lịch sử](../../scripts/week6/dat/SMOKE_VERIFICATION.json). ZIP/weights/context giữ ngoài Git.
- Saved-version URLs chưa được cung cấp. Checklist nhóm hiện yêu cầu 505/236; chưa xác nhận nhóm chấp thuận bundle504/231. Không gộp kết quả hai split hoặc dùng so backbone trực tiếp.

## Còn thiếu

Chạy [RoBERTa NN B2](../../scripts/week6/dat/03_RoBERTa_B2_NN_week6.ipynb) full với SEED=43 và44, mỗi seed một version, SMOKE=False, test đóng; gửi ZIP và link saved version. Kế hoạch ghi quá hạn GPU mà chưa đủ ba seed thì giữ BERT: hiện chưa có đủ bằng chứng đổi backbone; khóa recipe là quyết định nhóm. PR/review PREDICT tuần5 chưa mở được qua connector403 ở lần thử13/12; chưa có bằng chứng mới về PR.

Kết quả test và delivery: `scripts/week6/dat/DELIVERY_STATUS.json`. Week7 vẫn là preparation, chưa có recipe đã merge hoặc final-run evidence.
