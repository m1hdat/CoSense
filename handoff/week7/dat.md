# Tuần 7, Đạt: 4 notebook full grid, mỗi file9 ZIP

- **Đã làm:** theo yêu cầu mới, bốn notebook tự full3backbones ×3seeds;9 ZIP mỗi file, JSON ready/embedded fallback, internal test đóng. Exporter giữ checkpoint+dev results, bỏ resume, kiểm archive rồi cleanup run-owned scratch; skip ZIP đã hoàn tất.
- **Kaggle:** chưa chạy full grid pretrained trên GPU; chưa có saved version. Kiểm CPU tiny-model training/export/reload không phải research run.
- **Kết luận:** source và JSON chạy grid đã chuẩn bị/xác minh local, chưa có kết quả36 run hoặc winner cuối. [Report](../../reports/week7/Dat.md).
- **Backbone:** BERT reference, DeBERTa-v3 research candidate ưu tiên (paper ICLR2023/A*), thêm RoBERTa comparator; không gọi paper RoBERTa gốc là A*. Không suy ra model thắng chỉ từ venue.
- **Còn dở:** chạy36 full run theo grid người dùng chọn, phân tích dev và chọn hệ cuối trước khi mở test; không tự xác nhận approval/merge của nhóm.

## Chạy lại

Đọc [README](../../scripts/week7/dat/README.md). Thêm recipe_final.json mới vào Dataset hiện tại, import4 file GRID riêng, GPU+Internet, Save&RunAll; không sửa seed/smoke. Mỗi ZIP có dev/results_bundle.zip để phân tích và làm reference cho file05 PREDICT.
