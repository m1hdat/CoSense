# Tuần 7 — Đạt: full backbone grid theo yêu cầu người dùng

**Kết luận:** đã viết lại bốn notebook Run All: mỗi file full BERT/RoBERTa/DeBERTa-v3 × seeds42/43/44, tự xuất9 ZIP backbone–seed; tổng36 run. Có JSON ready, không yêu cầu smoke hay approval giả. Chưa thực hiện36 pretrained GPU run.

- Input là Dataset504/231 hiện tại. JSON tự tìm trong Dataset, có embedded fallback giống hệt; manifest/source hashes giữ nguyên. Bản pending cũ không được dùng.
- Đây là mở rộng model selection theo yêu cầu người dùng, không phải12 final run theo plan cũ. Internal test vẫn đóng; full budget8epochs, patience2, LR2e-5, chọn checkpoint bằng dev Spearman, không refit.
- Mỗi ZIP có best.pt, tokenizer/encoder config, metadata, dev/results_bundle.zip và bảng dev; không có resume.pt. Run tạm chỉ được xóa sau khi archive qua CRC/checksum. Có guard dung lượng và verified-output skip; partial run giữ nguyên, không tự ghi đè/resume.
- BERT là reference theo kết quả cùng split hiện có; DeBERTa-v3 là research candidate ưu tiên dựa paper ICLR2023 (A* theo CORE2023). RoBERTa original là arXiv, không gọi là A*. Paper benchmark không thay thế bằng chứng compositionality.
- Test CPU dùng tiny random BERT thực hiện train/export/reload qua9 queue identities cho B1/B2; không phải benchmark ba backbone pretrained. Kiểm tra low disk, corrupt archive, split, completed skip và bảo vệ partial files đạt. Full suite ghi ở `scripts/week6/dat/DELIVERY_STATUS.json`.
- PREDICT file05 giữ vai trò replay/inference một checkpoint; model và dev results đều lấy từ cùng ZIP grid. Chưa có GPU grid runtime, điểm36 run, winner cuối hoặc test score. Chưa tự xác nhận recipe nhóm đã merge.

[Hướng dẫn](../../scripts/week7/dat/README.md), [backbone/paper decision](../../scripts/week7/dat/BACKBONE_DECISION.md), [JSON ready](../../scripts/week7/dat/recipe_final.json). Việc tiếp theo là chạy4 notebook trong các session riêng, giữ9 ZIP của mỗi file, tổng hợp dev trước khi chọn hệ cuối.
