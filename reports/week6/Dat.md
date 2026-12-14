# Tuần 6 — Đạt: full-run audit ngày 14/12

**Kết luận:** đã hoàn thành phần chạy, audit và report tuần 6 của Đạt trên bundle người dùng chọn NN504/PV231: **đủ 7/7 cấu hình full**. Người dùng xác nhận đã đưa bằng chứng lên Drive, không yêu cầu thêm link Kaggle; agent chưa xác minh Drive trực tiếp.

| Full run vừa nhận | Dev | Spearman modifier / head / PV | GPU | Phút train invocation | Best epoch |
|---|---:|---|---|---:|---:|
| BERT B2 NN seed43 | 504 | 0,4299 / 0,5960 / — | Tesla T4 | 4,26 | 1 |
| BERT B2 NN seed44 (reuse) | 504 | 0,4704 / 0,5967 / — | Tesla T4 | 7,12 | 3 |
| BERT B2 PV seed43 | 231 | — / — / 0,5237 | Tesla T4 | 1,87 | 1 |
| BERT B2 PV seed44 (reuse) | 231 | — / — / 0,4838 | Tesla T4 | 4,83 | 5 |
| RoBERTa B2 NN seed42 | 504 | 0,4989 / 0,5624 / — | Tesla T4 | 11,68 | 7 |
| RoBERTa B2 NN seed43 | 504 | 0,5007 / 0,5205 / — | Tesla T4 | 8,68 | 4 |
| RoBERTa B2 NN seed44 | 504 | 0,5308 / 0,5648 / — | Tesla T4 | 8,40 | 4 |

Thời gian từ metadata, không phải wall-clock Kaggle; epoch 1-based. Full budget 8 epochs, early stopping theo dev. BERT seed43 tái lập dự đoán cũ, không tính thêm seed độc lập; BERT seed44 đã kiểm lại model hashes và full dev metrics. Không dùng test để chọn model.

| NN, mean ± sample SD của ba seed | BERT B2 | RoBERTa B2 |
|---|---:|---:|
| Modifier Spearman | 0,4676 ± 0,0364 | 0,5101 ± 0,0179 |
| Head Spearman | 0,5816 ± 0,0256 | 0,5492 ± 0,0249 |

So cùng manifest/dev IDs/gold, config ngoài backbone và môi trường; BERT seed42 dùng bản envmatch tuần 4. Gain modifier âm ở seed42; head âm ở43/44. RoBERTa không đạt điều kiện Spearman tăng ở cả ba seed, nên chưa có bằng chứng đổi BERT sang RoBERTa NN theo rule. Không tính CI; không tuyên bố khác biệt có ý nghĩa thống kê hoặc khóa recipe thay nhóm.

## Bằng chứng

- ZIP mới khớp kích thước/hash manifest người dùng, CRC toàn bộ members, inventory và results nhúng; config full đúng, không còn smoke row limit. ID/order/gold/context khớp reference, metrics tính lại khớp. PV bản `(1)` cùng hash, không tính thêm run.
- Train/dev đầy đủ NN2479/504, PV1100/231; không load test. Dev fallback NN14, PV43; truncation 0. Chưa strict-load hoặc inference từ full checkpoint mới; không thực thi resume.pt.
- Evidence: [full mới](../../scripts/week6/dat/FULL_VERIFICATION.json), [baseline reuse](../../scripts/week6/dat/EXISTING_FULL_VERIFICATION.json), [smoke lịch sử](../../scripts/week6/dat/SMOKE_VERIFICATION.json). ZIP/weights/context giữ ngoài Git.
- Fingerprints seed43/44 do agent tính từ file nhận được, không giả là hash manifest Kaggle chưa được cung cấp. Bằng chứng Drive theo xác nhận của người dùng; không cần thêm URLs cho report cá nhân.
- Kế hoạch nhóm hiện ghi 505/236, khác bundle người dùng chọn. Kết luận ở đây chỉ áp dụng504/231, không gộp hoặc so trực tiếp với kết quả505/236.

## Bàn giao

Không còn run thiếu cho phạm vi bảy cấu hình đã chọn. [Bảng từng seed](../../scripts/week6/dat/NN_BACKBONE_RUNS.csv), [tổng hợp](../../scripts/week6/dat/NN_BACKBONE_SUMMARY.json). PR/review tuần 5 và recipe tuần 7 là trạng thái riêng; audit này không xác nhận chúng đã hoàn tất.

Kết quả test và delivery: `scripts/week6/dat/DELIVERY_STATUS.json`. Week7 vẫn là preparation, chưa có recipe đã merge hoặc final-run evidence.
