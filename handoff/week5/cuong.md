# Tuần 5, Cương: protocol CI exploratory đã chọn

- **Đã làm:** API một cặp, pooled fixed-fitted-seed CI, CLI Markdown/JSON và tests. Chạy5 cặp riêng và nhóm NN43/44, đồng loạt10.000 expression-bootstrap draws, RNG42. Row/macro MAE tách riêng, kiểm dữ liệu nghiêm ngặt, invalid draws không gán nhãn thắng.
- **Kaggle:** Không có run mới; tái sử dụng [tuần4](../week4/cuong.md). Notebook, test notebook và comparator cũ giữ nguyên HEAD.
- **Kết luận:** Giữ selector Spearman làm mốc; R giảm lỗi modifier nhưng đánh đổi head. CI gộp có điều kiện trên các model đã train, không đo training tương lai. [Report](../../reports/week5/Cuong.md), [bảng CI](../../reports/week5/comparisons.md).
- **Còn dở:** Thiếu ZIP local B0/B1/PV/B3/RoBERTa cùng split và PV42 parity thực tế. Đã có report envmatch ở origin/mdat-week4, chưa có ZIP local. Cần peer review của Đạt và Khang xác nhận deadline; chưa gửi tin/PR, bàn giao trên nhánh `cuong-week5`, chưa push/peer review. Lỗi đồng bộ MAE RoBERTa có trong HEAD để chủ notebook xử lý.
- **Chạy lại:** `python scripts/compare.py a43.zip b43.zip --seed-pair a44.zip b44.zip --json results/pooled.json`; hoặc `python scripts/week5/cuong/build_comparisons.py --input <folder> --output results/week5_cuong_10k_new --replicates 10000`. Output phải mới; folder chứa Bx, Bx_bias, week4.
- **Kiểm chứng:** scorer26 passed; full suite54 passed,2 skipped,1 failed có sẵn ở notebook shared-code test. Compile/diff check đạt. Implementation Report v0.12.1; chưa build PDF vì thiếu TeX engine.

- **Rà soát/pull05/12:** thêm validation metadata/config/frame và test pooled CI độc lập; đổi header win fraction. Đã xóa5 file cache, không xóa artifacts. Main pull đã up-to-date ở d9878e8; mới có nhánh mdat-week4 (1db86b3) và mdat-week5 (3ff11e9) của Đạt, chưa merge. Các tiến độ envmatch/PREDICT/test-inference được ghi theo report remote, không coi là raw artifacts đã kiểm local.

- **Git:** tạo nhánh `cuong-week5` từ main `d9878e8` và commit theo yêu cầu người dùng; không push trong task này.
