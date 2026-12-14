# Tuần 6, Đạt: full audit — 5/7 cấu hình trên bundle đã chọn

- **Đã làm:** ngày14/12 kiểm ba cặp full ZIP NN/PV BERT seed43 và NN RoBERTa seed42, thêm PV duplicate. Hash/CRC/inventory, results nhúng, config, source/reference và metrics đạt. Hai BERT seed43 tái lập dự đoán cũ; BERT seed44 đã kiểm trước đó.
- **Kaggle:** metadata xác nhận Tesla T4; chưa có link saved version. Không suy đoán URL.
- **Kết luận:** đủ5/7 cấu hình full trên bundle504/231; chưa xong Week6. [Report](../../reports/week6/Dat.md).
- **Còn dở:** RoBERTa NN full seed43/44, version links, đồng thuận split và PR/review tuần5. Kế hoạch nhóm đang yêu cầu505/236; không gộp khác split hoặc tự đánh dấu recipe đã khóa.

## Chạy lại

Xem [audit/full instructions](../../scripts/week6/dat/README.md). Với notebook03, đổi SEED=43 rồi44, giữ SMOKE=False và EVALUATE_LOCAL_TEST=False; Save & Run All riêng từng seed trong session mới. Trước khi dùng quota sau hạn GPU, nhóm cần quyết định còn mở run hay giữ fallback BERT theo plan. [Week7 preparation](../week7/dat.md) chưa phải final runs.
