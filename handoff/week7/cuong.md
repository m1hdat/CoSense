# Tuần 7, Cương: hoàn thiện local ngày23/12/2026

- **Đã làm:** Pull `origin/main` ff-only báo Already up to date; main/plans local và remote không lệch, các thay đổi local được giữ. Hoàn thiện caption/nhãn theo metadata, chặn trộn phạm vi và bổ sung regression tests. Giữ bảng B0/B1/B2/paired CI trên dev và build lại manuscript ngày23/12.
- **Kaggle:** Không có GPU/saved version mới.12 Dataset dev bundles đã kiểm lại; không mở internal test hoặc xác nhận chúng là12 final runs.
- **Kết luận:** Phần Cương local đã hoàn thiện với số liệu và PDF; Overleaf tạm hoãn theo yêu cầu23/12 ([report](../../reports/week7/Cuong.md), [bảng](../../reports/week7/results.md)).
- **Còn dở:** Recipe chung và final-run/PREDICT parity là phụ thuộc nhóm trước khi nghiệm thu final/test. Chưa có recipe_final.md trên origin/main/plans. Overleaf là phần tạm hoãn, không tính là blocker local. Bàn giao Git trên nhánh `week6+7` theo yêu cầu; commit tuần6 giữ riêng.

## Chạy lại

Theo [README](../../scripts/week7/cuong/README.md), [protocol](../../scripts/week7/cuong/protocol.json), [audit](../../scripts/week7/cuong/dev_audit.json) và [registry](../../scripts/week7/cuong/readiness.json). Nguồn/phép tính giữ trong `results/week7_cuong_sources/`, `results/week7_cuong_dev/`; PDF mới ở `results/week7_paper_20261223/`. Venv `.runtime/week7-venv`, compiler `.runtime/tex/tectonic`, cache `.runtime/tex-cache` đều ngoài Git.

Không thay numerical code của metric hoặc notebooks. Bản dựng23/12 tái sinh nhãn từ dữ liệu đã kiểm; các CSV/CI17/12 giữ nguyên, không chạy bootstrap mới chỉ để đổi trình bày. Khi recipe thay đổi, review cả manuscript narrative và nguồn trước khi render.

## Kiểm chứng

Full suite132 passed,2 skipped;18 tests tuần7, gồm regression nhãn cho task/backbone/số rows khác và từ chối metadata/cohort mâu thuẫn. Hai checkpoint tests còn skip do thiếu PyTorch/Transformers. Kiểm lại12 source fingerprints,90 mean/SD fields và B0 provenance/means; khớp số gốc. PDF local3 trang37,495 bytes có đủ sections/citations; đã xem trang bảng. Mốc report trong plan22/12, lượt hoàn thiện này ghi23/12.

Báo cáo triển khai v0.14.3 build PASS ngày23/12 bằng Tectonic; không missing glyphs, còn cảnh báo layout trong log local.
