# Tuần 8, Đạt: bộ 4 notebook final seed44

- **Đã làm:** tạo riêng 4 standalone notebook NN B1/B2 DeBERTa-v3 và PV B1/B2 BERT, seed44,
  full/internal-test theo recipe đã duyệt. Khóa manifest 504/231; giữ data/neural code main;
  bỏ cấu hình NN B2 chặn test và guard seed42 bằng cell cấu hình final riêng.
  Tích hợp reload best.pt/replay dev không gold, inventory export không resume.pt.
  Input của cả bốn: `minhdat27/cosense-data`; [hướng dẫn](../../scripts/week8/dat/README.md).
- **Kaggle:** đã nhận bốn output Dataset; audit xác minh đủ NN B1/B2 và PV B1/B2 version1.
  PV B2 ban đầu HTTP403, kiểm lại đã đọc được và đạt.
  [NN B1](https://www.kaggle.com/datasets/minhdat27/nn-b1-deberta-seed44-output),
  [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-deberta-seed44),
  [PV B1](https://www.kaggle.com/datasets/jamel27/pv-b1-bert-seed44),
  [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-bert-seed44).
  Theo xác nhận 25/12, Đạt tự thêm link notebook saved version có scriptVersionId vào Sheet.
  Không suy diễn Dataset URL là notebook saved version. Smoke cũ Khang cung cấp:
  <https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn?scriptVersionId=387345505>;
  không dùng nó làm bằng chứng GPU cho bộ notebook mới.
- **Kết luận:** 4/4 run qua small-file audit, tính lại dev/test metrics khớp và replay proof nhất quán;
  phần chạy/replay và hồ sơ repo hoàn tất ([report](../../reports/week8/Dat.md)). Không tải weights hoặc tự chạy inference trong audit.
- **Bàn giao repo:** branch `dat-week8` theo yêu cầu người dùng, tách từ main; Khang review/merge.
- **Theo dõi ngoài repo:** Đạt quản lý saved-version links/Sheet; Drive và mở thử run người khác bằng web
  chưa được agent xác nhận. Results test và đường dẫn Dataset đủ để Cương tiếp nhận. Model export không optimizer nhưng Dataset có
  working copy/resume.pt; chỉ bàn giao bộ final.

## Chạy lại

`python -X utf8 scripts/week8/dat/build_notebooks.py`

`python -X utf8 -m pytest -q tests/test_week8_dat.py`

Kiểm 10/10 test mới bằng fixture tổng hợp/model CPU nhỏ; dữ liệu thật NN2479/504/507 và PV1100/231/236
đạt manifest gate. Kết quả pretrained là người dùng chạy trên Kaggle; agent kiểm file nhỏ và tính lại metric.

`python -X utf8 scripts/week8/dat/audit_outputs.py --reference-root <unpacked-frozen-input-folder>`

Source context/gold tải để đối chiếu chỉ nằm trong `.cache/week8_output_audit/`, không đưa vào Git.
Kết quả: `scripts/week8/dat/OUTPUT_AUDIT.json` và `FINAL_RUN_METRICS.csv`.

Kiểm tra trước bàn giao: full suite173 passed,1 skipped,3 failed. Cả10 test mới đạt;
ba lỗi builder/ensemble tuần6/7 tái hiện trên main sạch. `git diff --check` đạt;
không có TeX engine trong Windows PATH nên chưa build PDF.
