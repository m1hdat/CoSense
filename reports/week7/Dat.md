# Tuần 7 — Đạt: audit 36 full run từ Kaggle, 15/12

**Kết luận:** bốn Dataset version1 có đủ36 full run,9 mỗi NN/PV × B1/B2. Agent tải8,51MB file nhỏ, đối chiếu inventory/source và tính lại dev metrics cho36/36 run; không tải hoặc kiểm độc lập weights. DeBERTa-v3 dẫn đầu ba output khi xét B2 mean dev; chưa có CI/test evidence để gọi là hệ cuối.

| B2, mean ± SD ba seed | NN modifier | NN head | PV |
|---|---:|---:|---:|
| BERT | 0,4676 ± 0,0364 | 0,5816 ± 0,0256 | 0,4972 ± 0,0229 |
| RoBERTa | 0,5101 ± 0,0179 | 0,5492 ± 0,0249 | 0,5272 ± 0,0101 |
| DeBERTa-v3 | **0,5329 ± 0,0050** | **0,6676 ± 0,0103** | **0,6093 ± 0,0420** |

DeBERTa B1 NN modifier0,5451 cao hơn B2 0,5329; NN head B1 0,6042 thấp hơn B2 0,6676; PV B1 0,4237 thấp hơn B2 0,6093. Không kết luận context luôn có ích hoặc chênh lệch có ý nghĩa thống kê. RMSE mean DeBERTa B2 lần lượt0,7624/0,6555/0,8588; bảng đầy đủ ở CSV.

- Cùng Dataset/frozen split NN504/PV231, đầy đủ train/dev, cùng environment; smoke=false,8-epoch budget, dev-Spearman checkpoint, không refit/test. Source ID/order/gold/context khớp local reference; hashes file nhỏ khớp CONTENTS inventory, metrics tính lại khớp metadata/queue.
- Nguồn version1: `minhdat27/nn-b1-output`, `minhdat27/nn-b2-output`, `jamel27/pv-b1-output`, `jamel27/pv-b2-output`. Ban đầu API403, kiểm lại đã đọc được; không suy diễn từ lần lỗi trước.
- Kaggle giải nén model ZIP và nested results_bundle.zip thành thư mục. File05 sửa auto-find model theo TASK/MODEL/FAMILY/SEED và nhận reference ZIP/folder; output dir thêm FAMILY. Bốn train notebook giữ nguyên byte, không cần train lại.
- Chưa kiểm toàn bộ weights/archive CRC sau chuyển Dataset hoặc replay pretrained checkpoint. Hash ZIP trong queue chỉ là exporter-reported, không báo đã kiểm độc lập. Bước kế tiếp là file05 replay trực tiếp Dataset.

[Audit](../../scripts/week7/dat/GRID_RESULTS_AUDIT.json), [từng run](../../scripts/week7/dat/GRID_RUN_METRICS.csv), [mean±SD](../../scripts/week7/dat/GRID_SUMMARY.csv). Chưa khóa recipe/test hoặc gộp split505/236 của plan nhóm.

[Hướng dẫn](../../scripts/week7/dat/README.md). Không cần tải20GB weights về máy hoặc train lại. Kiểm tra code/file05 ghi ở `scripts/week6/dat/DELIVERY_STATUS.json`.
