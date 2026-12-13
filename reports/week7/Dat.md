# Tuần 7 — Đạt: chuẩn bị notebook final và replay

**Kết luận:** đã chuẩn bị bốn mẫu train × ba seed và một PREDICT/replay; chưa chạy final, chưa có recipe đã merge.

- Input mặc định là Dataset hiện tại 504/231 theo yêu cầu người dùng. Full run bắt buộc có file recipe khóa đúng manifest; không xác nhận thay nhóm việc chọn split/backbone.
- Smoke mặc định bật, provisional BERT, internal test đóng. Full sau gate mới mở internal test; train/dev/checkpoint policy giữ nguyên, không refit.
- Hỗ trợ BERT/RoBERTa/DeBERTa-v3 đã pin revision. DeBERTa có dtype/finite guards từ pilot; B1 và các template này vẫn cần smoke GPU riêng.
- PREDICT nhận model một seed và replay dev với reference cùng split/config: phải khớp đến 4 chữ số, fallback từng dòng; input inference không chứa gold/Std. Có chế độ TSV không nhãn để xuất submission, không tự chấm test/nộp bài.
- Kiểm tra offline ghi ở `scripts/week6/dat/DELIVERY_STATUS.json`; chưa có saved-version link, runtime hay metric Week 7.
- Còn dở: đồng thuận split, khóa/merge recipe, điền đúng recipe JSON, smoke GPU, 12 full run (hoặc reuse hợp lệ được nhóm chấp thuận), dev replay thật và tổng duyệt.

[Hướng dẫn](../../scripts/week7/dat/README.md). Không coi file template hoặc test fixture là recipe được duyệt.
