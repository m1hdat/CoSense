# Tuần 7 — Cương: bảng dev và bản thảo

Đã hoàn tất bảng **development** B0/B1/B2 trên dataset Đạt504 NN/231 PV,
NN DeBERTa-v3 và PV BERT theo đề xuất tuần6. Có12 nguồn B1/B2 qua ba seed,
9 dòng mean/sample-SD,21 dòng point metrics và60 dòng CI metric.
Không có training/GPU hoặc internal-test evaluation mới.

Chốt phần local ngày23/12/2026 sau `git pull --ff-only origin main` (Already up to date).
Overleaf tạm hoãn theo yêu cầu người dùng ngày23/12; trạng thái này không chặn phần local.

[Kế hoạch tuần7](https://github.com/m1hdat/CoSense/blob/plans/plan/week7.md)
đã có trên `plans`; `plan/recipe_final.md` chưa có trên `origin/main` hoặc
`origin/plans` tại lượt fetch/pull23/12. Registry/draft không khóa recipe thay nhóm.
Grid của Đạt ghi `final_model_selected=false`, test tắt, nên chưa xác nhận12 final runs.
Nếu recipe nhóm khác, cập nhật reference/backbone/split trước bảng final.

## Chạy lại số liệu

Dùng Python có dependencies trong `requirement.txt`, chạy từ repository root:

```bash
python scripts/week7/cuong/fetch_dev_sources.py \
  --output results/week7_sources_new \
  --reuse-members results/week5_cuong_grid/members results/week6_dat_sources/members
python scripts/week7/cuong/build_dev_tables.py \
  --inputs results/week7_sources_new/INPUTS.json \
  --data-zip results/week5_cuong_received/cosense-data.zip \
  --output results/week7_analysis_new --workers 2
```

Có thể bỏ cache để tải member dev từ nguồn. Raw bundle Đạt `cosense-data.zip` không nằm
trong Git; người tái chạy cần đúng file có train TSV, và helper kiểm source fingerprint
khớp manifest trước khi fit B0. Mỗi lần dùng output directory mới.
`--workers 1` chạy khi môi trường chặn multiprocessing. `--report` và
`--paper-table` cho phép lưu bản riêng; mặc định cập nhật report tuần7 và bảng LaTeX.
Retriever pin Dataset version1 và kiểm8 members mỗi nguồn theo CONTENTS inventory;
ZIP local là bản đóng lại, không xác nhận model ZIP gốc hoặc weights.

CLI kiểm full manifest, train/dev IDs, gold/text, backbone/revision/config,
checkpoint-history linkage và metrics trước khi tính. Helper tuần6 vẫn mặc định
chỉ nhận B2; tuần7 yêu cầu B1 tường minh, không đổi metric API hoặc notebook.
CLI tuần7 hiện chỉ hỗ trợ dev và từ chối scope test trước khi đọc inputs.
Caption và nhãn Markdown được sinh từ split/backbone/row counts đã kiểm; từ chối
metadata khác protocol hoặc trộn split/backbone/số rows/targets giữa các seed.
Khi recipe thay đổi, cần review cả các đoạn diễn giải viết tay trong manuscript.

B0 fit từ **train IDs** trong raw bundle có source fingerprint khớp manifest.
B0 không có fitted training seeds: Spearman undefined/NA và error SD không áp dụng.
B1/B2 dùng42/43/44, sample SD (`ddof=1`); không lấy metric trên dữ liệu gộp ba seed.
CI B2−B1 paired theo expression,10,000 draws/RNG42, percentile95, cùng draws qua
fitted seeds. CI exploratory/unadjusted và conditional trên các model này.
`mae` cân đều rows; `mae_macro` và delta MAE cân đều expression.

Kết quả local hiện tại: `results/week7_cuong_dev/`. Các CSV nhỏ bàn giao nằm cùng
script, [audit](dev_audit.json) ghi nguồn/B0/môi trường/kiểm chứng;
[registry](readiness.json) ghi trạng thái dev/final. ZIP/context/weights nằm ngoài Git.
Muốn cập nhật bản CSV nhỏ sau rerun, copy ba file `*metrics.csv` từ output đã kiểm
sang thư mục script; không copy predictions hoặc ZIP.

## Kết luận dev

- NN HeadAvg: B2 tăng Spearman, pooled gain CI95[0.003430;0.135411].
- NN ModAvg: chưa có cải thiện Spearman rõ; mean của B1 cao hơn B2.
- NN delta MAE: B2 xấu hơn ở cả hai output, CI gain hoàn toàn âm.
- PV: B2 giảm RMSE, CI95[0.002681;0.227231]; CI Spearman vẫn chứa0.

Đây là B2−B1 cùng backbone, khác câu hỏi so backbone B2 ở tuần6.
Không diễn giải thành context cải thiện mọi output/metric hoặc official-test evidence.
Bảng đầy đủ: [results.md](../../../reports/week7/results.md).

## Paper và PDF local

`paper/main.tex` có Introduction, Background và development analysis với bảng tự sinh;
`paper/references.bib` có4 nguồn gốc. Đã build bằng **Tectonic0.17.0**, đọc lại PDF3 trang
và kiểm trang bảng/citation. Bản cập nhật23/12 nằm ở `results/week7_paper_20261223/main.pdf`.
Compiler và cache giữ trong `.runtime/` ngoài Git; venv kiểm thử ở `.runtime/week7-venv/`.
Từ root:

```bash
COSENSE_ROOT="$(pwd)"
mkdir -p results/week7_paper_20261223
cd scripts/week7/cuong/paper
XDG_CACHE_HOME="$COSENSE_ROOT/.runtime/tex-cache" \
  "$COSENSE_ROOT/.runtime/tex/tectonic" \
  --outdir "$COSENSE_ROOT/results/week7_paper_20261223" --keep-logs main.tex
```

Compiler cache có thể cần tải khi môi trường mới. Gói nguồn/PDF17/12 được giữ local
như lịch sử. Overleaf tạm hoãn theo yêu cầu; không tạo project hoặc tiếp tục tích hợp
dịch vụ trong lượt23/12. Source LaTeX và bibliography vẫn được bàn giao trong repo.

Nguồn đã đối chiếu17/12:
[BERT](https://aclanthology.org/N19-1423/),
[RoBERTa](https://arxiv.org/abs/1907.11692),
[DeBERTaV3](https://arxiv.org/abs/2111.09543),
[trang task](https://sites.google.com/view/semeval-compartment/home).

## Trạng thái chốt23/12 và phụ thuộc nhóm

Khang khóa/merge recipe; Đạt bàn giao12 final runs và PREDICT parity. Khi có nguồn
đã xác nhận, tách bảng final/test khỏi dev và giữ recipe trước khi xem test.
Không chọn seed theo test, không refit, không sửa notebook của người khác trong task này.
Đã kiểm lại12 nguồn,90 mean/SD fields và B0 provenance; không chạy lại bootstrap
khi chỉ sửa nhãn trình bày. Tests132 passed,2 skipped;18 tests tuần7. Phần Cương
local đã hoàn thiện; các bảng final/test chờ recipe và artifacts hợp lệ.
Bàn giao tuần7 qua Git trên nhánh `week6+7` theo yêu cầu; commit tuần6 giữ riêng.
