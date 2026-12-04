# Tuần 4, Đạt: envmatch và PREDICT không gold

- **Đã làm:** kiểm ZIP người dùng tải về; chia hai run envmatch vào `results/week4_dat/received_kaggle/envmatch/`, PREDICT vào `predict/`, notebook/log gốc vào `execution/`. CRC/hash, config, môi trường, frozen IDs và metrics tính lại đều đạt. Không thực thi code trong notebook tải về.
- **Kaggle:** [01 NN seed42 envmatch](https://www.kaggle.com/code/jamel27/01-nn-b1-b2-seed42-envmatch), [02 PREDICT NN](https://www.kaggle.com/code/minhdat27/02-predict-nn-b2-seed43), [03 PREDICT PV](https://www.kaggle.com/code/minhdat27/03-predict-pv-b2-seed43). URL do người dùng cung cấp, chưa có `scriptVersionId`, chưa xác minh web trực tiếp; notebook output trong ZIP có marker hoàn tất và metadata thực thi.
- **Kết luận:** hai run envmatch đạt guard; PREDICT toàn dev NN/PV khớp chính xác dự đoán gốc, gồm round 4 số. ([report](../../reports/week4/Dat.md))
- **Còn dở:** bổ sung fixed-version URL cho run tuần 3/4 và Sheet. Không cần chạy lại để viết report. Strict-load weights envmatch, official input/scorer parity và CodaBench chưa thực hiện; internal test vẫn đóng.

## Chạy lại kiểm chứng

Code và source-only notebooks ở [scripts/week4/dat/](../../scripts/week4/dat/). `VERIFICATION.json` và `envmatch_vs_pilot.csv` chỉ chứa số liệu tổng hợp; ZIP, TSV có context/gold và notebook có output không nằm trong Git.

```powershell
python scripts/week4/dat/check_week4_outputs.py --archive <week4_all_outputs.zip> --reference-root <checkout-hoac-folder-tham-chieu-legacy> --output results/week4_dat/recheck
python -X utf8 -m pytest -q
```

`--reference-root` cần `data/train/en-{nn,pv}-train.tsv`, `data/splits/{nn,pv}/split_manifest.json`, `results/{task}/{model}_seed{seed}/` của bộ lịch sử (NN504/PV231 dev), cùng `results/week4_dat/kaggle_inputs/{task}_dev_unlabeled.tsv`. Không thay bằng data bundle main mới (NN505/PV236); script cố ý dừng khi lệch manifest/IDs. Output phải là thư mục trống để giữ bằng chứng cũ.

## Notebook để tái lập trên Kaggle

- [01 envmatch](../../scripts/week4/dat/01_NN_B1_B2_seed42_envmatch.ipynb): Add Input frozen bundle lịch sử, điền `DATA_PATH` tới thư mục Dataset; GPU T4 + Internet. Guard Python/packages/GPU phải đạt, không bỏ qua guard. Giữ `EVALUATE_LOCAL_TEST=False`.
- [02 NN](../../scripts/week4/dat/02_PREDICT_NN_B2_seed43.ipynb) và [03 PV](../../scripts/week4/dat/03_PREDICT_PV_B2_seed43.ipynb): Add Input checkpoint B2 seed43 đúng task và TSV dev không gold của đúng frozen split; điền `MODEL_PATH` (ZIP/thư mục) và `INPUT_PATH` (file TSV). Model/seed/prefix đặt sẵn, output mới dưới `/kaggle/working`. Không đưa raw data lên Git.
- [PREDICT generic](../../notebooks/PREDICT_kaggle.ipynb): mặc định NN, đổi `TASK` sang PV nếu cần. Ô đầu để trống path; tự kiểm model B2 seed43, ID/order và giá trị hữu hạn, không train.

Môi trường các run đã nhận: Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, tokenizers 0.23.3, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, Tesla T4. Đây là snapshot tái lập run cũ, không phải yêu cầu thay dependency chung của main.

## Kiểm tra branch

Full suite Windows với UTF-8: 35 passed, 3 failed; bốn test PREDICT mới đều đạt. Ba lỗi có sẵn được tái hiện trên checkout main sạch: hai test sinh config của Cương đưa backslash Windows vào Python string không escape, một test AST phát hiện thiếu overall MAE trong notebook RoBERTa hiện có. Không sửa các file của đồng đội trong gói bàn giao này. Native Windows và WSL đều không có lualatex/xelatex/tectonic, nên chưa build PDF. Chi tiết machine-readable trong `scripts/week4/dat/TEST_RESULTS.json`.
