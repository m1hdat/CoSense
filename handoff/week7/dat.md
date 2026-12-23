# Tuần 7, Đạt: audit36 full dev run, còn pretrained replay

- **Đã làm:** kiểm4 Dataset version1, đủ36 run, metrics tính lại khớp trên source504/231; cùng environment, không load test. Chỉ tải8,51MB file nhỏ, không tải weights.
- **Kaggle:** [NN B1](https://www.kaggle.com/datasets/minhdat27/nn-b1-output), [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-output), [PV B1](https://www.kaggle.com/datasets/jamel27/pv-b1-output), [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-output). Dataset version evidence, không suy đoán notebook IDs.
- **Kết luận:** grid dev đã có kết quả; DeBERTa-v3 B2 dẫn đầu ba mean output trong nhóm B2. B1 DeBERTa tốt hơn B2 ở NN modifier. Không suy ra context luôn giúp hoặc khác biệt có ý nghĩa thống kê. [Report](../../reports/week7/Dat.md).
- **File05:** hỗ trợ Kaggle-expanded results folder, auto-find model theo TASK/MODEL/FAMILY/SEED. Bốn train notebook giữ nguyên byte, không train lại.
- **Còn dở:** pretrained checkpoint replay/inference, uncertainty analysis và quyết định final trước khi mở test. Không báo model ZIP hash/CRC là đã kiểm độc lập; không tự xác nhận approval/merge nhóm.

## Chạy lại

Đọc [README](../../scripts/week7/dat/README.md). Audit: `python -X utf8 scripts/week7/dat/audit_kaggle_results.py --reference-root <local-reference>`; file có context cache ngoài Git. File05: Add Input raw Dataset và output cần dùng, chọn TASK/MODEL/FAMILY/SEED rồi RunAll; mặc định NN B2 DeBERTa-v3 seed42. Expected DEV_REPLAY_PASS, không train.
