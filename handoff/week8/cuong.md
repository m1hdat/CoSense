# Tuần 8, Cương: bốn final runs và bảng internal test

- **Đã làm:** kiểm6 file PV B2 và bảng test tạm; ngày26/12 tải source có output của run388314365, xác nhận NN B1 seed42 fail cell4 vì guard URL smoke cũ, chưa train. Sửa builder/hai NN notebooks: bỏ riêng guard URL, pin full seed44 Đạt đã audit/cùng core làm validation thay thế. Guard recipe/split/seed và source data/model/train/metrics giữ nguyên. [Failure](../../scripts/week8/cuong/failure_388314365.json), [validation basis](../../scripts/week8/cuong/nn_b1_validation.json), [README](../../scripts/week8/cuong/README.md).
- **Kaggle:** người dùng cung cấp [PV B2 seed42, version388007743](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388007743) và [seed43, version388013354](https://www.kaggle.com/code/azoncx/pv-b2/notebook?scriptVersionId=388013354). Web tool chưa mở được hai trang; mapping version theo người dùng, artifacts đã kiểm độc lập.
- **Run NN lỗi:** [388314365](https://www.kaggle.com/code/azoncx/nn-b2/log?scriptVersionId=388314365), slug `nn-b2` nhưng MODEL=B1, seed42. Source tải qua endpoint scriptcontent đúng ID; chỉ ENV/config được chạy. Không phải một full NN result và không có metric NN mới.
- **Kết luận:** PV B2 hai seed đã kiểm, 2/4 run Cương và2/12 group slots có artifacts tại đây; tuần8 còn dở ([report](../../reports/week8/Cuong.md)).
- **Kiểm chứng:**195 passed/4 skipped; thêm5 cases xác nhận bỏ URL smoke vẫn chặn đổi seed/split/test/smoke/lr. Core ba cells khớp full NN B1 seed44 Đạt trên main; builder kiểm fingerprint trước sinh. PV source và ba CSV số liệu giữ nguyên. PDF v0.16.10 build PASS; xem [validation](../../scripts/week8/cuong/validation.json). Chưa chạy GPU bằng bản sửa.
- **Còn dở:** Cương sẽ nhờ thành viên khác chạy hai NN full42/43; chưa xác nhận người chạy hoặc saved versions mới. Bàn giao source đã sửa trên nhánh `cuong/week8` theo yêu cầu commit/push26/12, không cần URL smoke. Nhận artifacts để audit/tính bảng/CI; model/runtime/Drive/Sheet chưa xác minh. Ngoại lệ bỏ smoke riêng đã ghi rõ, không tuyên bố Khang repo smoke PASS hoặc nhóm sửa plan3.1.

## Chạy lại

Theo README mục6: import lại hai file NN B1 trong scripts/week8/cuong, Dataset `minhdat27/cosense-data`, GPU + Internet, full/test-enabled giữ nguyên. Cả hai bỏ guard URL smoke và ghi validation basis thật; không điền URL giả. Saved version lỗi cũ không tự nhận sửa đổi local. PV seeds42/43 đã kiểm, giữ nguyên.

Người chạy hộ xem [README mục7](../../scripts/week8/cuong/README.md): tải đúng hai NN source từ nhánh `cuong/week8`, GPU T4 ×2 + Internet, Save Version → Save & Run All; gửi lại dev/test ZIP, FINAL_RUN.json, fixed saved URL, GPU/người chạy/tổng runtime. Giữ best.pt/tokenizer/encoder_config/config để bàn giao Drive. Không ghi đã xong trước khi nhận/kiểm outputs.

Audit PV mới dùng input/raw bundle cũ và output `results/week8_cuong_nn_guard_fix_20261226/`; số liệu không đổi. Notebook lỗi tải kèm output chỉ lưu dưới `results/week8_failure_388314365/`, không commit. Chỉ source/aggregate vào Git; ZIP/model/predictions để ngoài Git. Overleaf/tổng duyệt thuộc tuần9.
