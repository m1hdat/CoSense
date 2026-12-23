# Tuần 7 — Cương: chốt phần local ngày23/12/2026

**Kết luận:** Đã hoàn thiện phần Cương trên dev: bảng B0/B1/B2, CI và PDF có Introduction/Background. **Overleaf tạm hoãn theo yêu cầu23/12.** Chưa xác nhận recipe chung đã merge hoặc12 final runs.

Đã pull `origin/main`: **Already up to date**; local main/plans cùng remote. Scope dữ liệu giữ504 NN/231 PV của Đạt, NN DeBERTa-v3/PV BERT, seeds42/43/44. B0 chỉ fit manifest-train2479 NN/1100 PV; Spearman NA, error SD không áp dụng. Không mở test hoặc train GPU.

| Output | B1 Spearman mean±SD | B2 Spearman mean±SD | CI95 gain B2−B1 |
|---|---|---|---|
| NN ModAvg |0.545119±0.021210|0.532881±0.004962|[−0.059820;0.038890]|
| NN HeadAvg |0.604241±0.011860|0.667638±0.010278|[0.003430;0.135411]|
| PV Avg |0.363203±0.021228|0.497219±0.022906|[−0.026968;0.300821]|

NN HeadAvg tăng Spearman theo CI exploratory; ModAvg chưa rõ. Delta MAE NN của B2 xấu hơn ở hai output với CI gain âm. PV RMSE gain0.114320, CI[0.002681;0.227231], còn CI Spearman chứa0. Không suy ra context luôn tốt hơn.

**Hoàn thiện23/12:** bỏ caption/nhãn ghi cứng, lấy scope từ metadata và kiểm khớp protocol; chặn trộn cohort giữa seed. Tests **132 passed,2 skipped** (18 tests tuần7). Kiểm lại12 nguồn và90 mean/SD fields; CSV/CI gốc17/12 giữ nguyên. Bootstrap10,000 paired expression draws/RNG42, sample SD `ddof=1`, CI conditional trên fitted seeds.

**Sản phẩm:** [bảng đầy đủ](results.md), [summary CSV](../../scripts/week7/cuong/summary_metrics.csv), [audit](../../scripts/week7/cuong/dev_audit.json), [paper source](../../scripts/week7/cuong/paper/main.tex). PDF local cập nhật23/12: `results/week7_paper_20261223/main.pdf`,3 trang,37,495 bytes; Tectonic0.17.0 build và kiểm trang bảng/citation đạt.

**Phụ thuộc nhóm:** `recipe_final.md` chưa có trên main/plans; Đạt cần bàn giao12 final runs và PREDICT parity để nghiệm thu final/test. Đây là phạm vi khác với12 bộ dev đã kiểm; saved notebook URLs chưa đầy đủ. Mốc report trong plan là22/12, bản chốt này ghi ngày23/12, không hồi tố nghiệm thu.

Không có Kaggle/saved version mới. Bàn giao tuần7 qua Git trên nhánh `week6+7` theo yêu cầu; tuần6 giữ commit riêng. [Chạy lại](../../scripts/week7/cuong/README.md).
