# Tuần 6, Cương: so backbone B2 trên dataset Đạt

- **Đã làm:** Theo yêu cầu ngày17/12, dùng dataset Đạt504/231 thay scope canonical505/236. Thu hồi đủ nguồn B2 ba backbone/ba seed từ Dataset version1, kiểm inventory và contract, chạy paired expression CI từng seed và pooled. Cập nhật protocol, CLI/retriever, CSV số liệu, report và tests; giữ kết quả tuần5 và notebook người khác.
- **Kaggle:** Không có GPU/saved notebook run mới. Nguồn Dataset version1: [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1), [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1). Đây không phải saved notebook URLs; các link đó chưa đầy đủ, không suy đoán.
- **Kết luận:** Phần số liệu hoàn tất; đề xuất DeBERTa-v3 cho NN, giữ BERT cho PV theo rule, chờ peer review và recipe nhóm ([report](../../reports/week6/Cuong.md), [bảng](../../reports/week6/backbone.md)).
- **Còn dở:** Review diễn giải NN theo từng output; saved versions/thời điểm train trước hạn; PR/reviewer khi được yêu cầu; Khang quyết định recipe nhóm. Kế hoạch trên plans chưa đổi và không tự gia hạn deadline. Bàn giao bằng commit trên nhánh `week6+7` theo yêu cầu; chưa push, merge branch Đạt hoặc mở internal test.

## Chạy lại

Theo [hướng dẫn](../../scripts/week6/cuong/README.md): fetch Dataset v1, dùng INPUTS được sinh, chạy CLI với output directory mới. Nguồn local `results/week6_dat_sources/`, kết quả local `results/week6_cuong_dat/`; các ZIP/context nằm ngoài Git. [Protocol](../../scripts/week6/cuong/protocol.json), [audit metadata](../../scripts/week6/cuong/audit.json), [CSV](../../scripts/week6/cuong/comparison_metrics.csv) là tài liệu tái lập nhỏ, không chứa câu dữ liệu. Lượt canonical bị chặn ngày16/12 chỉ còn là lịch sử local, không phải blocker của scope mới.

## Kiểm chứng

Full suite114 passed,2 skipped;24 tests tuần6 gồm cache DeBERTa/inventory corruption, pinned-reference mismatch, split/config/checkpoint/metric guards và rule. Hai checkpoint tests skip do thiếu PyTorch/Transformers. CSV đủ120 dòng, mọi CI có10,000 valid draws;420 numeric fields RoBERTa khớp tuần5 trong1e-12, categorical fields exact. Không đổi API/formula metric. Không có TeX engine nên chưa build PDF.

Hậu kiểm trước commit ngày17/12: bổ sung guard export/history và byte-exact protocol snapshot;18 nguồn đạt,360 point fields cùng các CI endpoints khớp CSV/JSON. Sửa cách ghi phạm vi canonical trong danh sách bước tiếp theo; không thay120 dòng số liệu, kết luận hoặc notebook. Phiên bản thư viện phân tích nằm trong audit metadata.

## Review của Khang (23/12)

Đồng ý áp rule và đề xuất NN DeBERTa, PV BERT; `pytest -q` lỗi 7 test trên Windows do mở file không chỉ định UTF-8, đạt 159 passed, 4 skipped khi `PYTHONUTF8=1`. Chi tiết ở [reports/week6/Khang.md](../../reports/week6/Khang.md).
