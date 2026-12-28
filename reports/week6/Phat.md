# Tuần 6, Phát

**4/4 smoke B1 đạt** trên bundle 505 NN / 236 PV, split seed 42 và training seed 42.

| Task | Backbone | Saved version | Gate và artifact | GPU | Phút theo log |
| --- | --- | --- | --- | --- | --- |
| NN | RoBERTa | [Version 1](https://www.kaggle.com/code/hnphat/cosense-week-6-nn-roberta-b1-seed-42-smoke/output) | COMPLETE · PASS / PASS | Tesla T4 | 1.98 |
| NN | DeBERTaV3 | [Version 1](https://www.kaggle.com/code/hnphat/cosense-week-6-nn-debertav3-b1-seed-42-smoke/output) | COMPLETE · PASS / PASS | Tesla T4 | 2.10 |
| PV | RoBERTa | [Version 1](https://www.kaggle.com/code/hnphat/cosense-week-6-pv-roberta-b1-seed-42-smoke/output) | COMPLETE · PASS / PASS | Tesla T4 | 1.77 |
| PV | DeBERTaV3 | [Version 1](https://www.kaggle.com/code/hnphat/cosense-week-6-pv-debertav3-b1-seed-42-smoke/output) | COMPLETE · PASS / PASS | Tesla T4 | 2.10 |

Fallback và truncation theo toàn bộ partition trước khi lấy mẫu smoke.

| Task | Backbone | Train fallback | Train truncation | Dev fallback | Dev truncation |
| --- | --- | ---: | ---: | ---: | ---: |
| NN | RoBERTa | 0/2483 | 0/2483 | 0/505 | 0/505 |
| NN | DeBERTaV3 | 0/2483 | 0/2483 | 0/505 | 0/505 |
| PV | RoBERTa | 0/1093 | 0/1093 | 0/236 | 0/236 |
| PV | DeBERTaV3 | 0/1093 | 0/1093 | 0/236 | 0/236 |

Kích thước ZIP theo inventory tải từ saved version.

| Task | Backbone | Results bytes | Complete bytes |
| --- | --- | ---: | ---: |
| NN | RoBERTa | 20949 | 1990776362 |
| NN | DeBERTaV3 | 20954 | 2943620797 |
| PV | RoBERTa | 12118 | 1990683334 |
| PV | DeBERTaV3 | 12133 | 2943527783 |

Môi trường (NN RoBERTa, NN DeBERTaV3, PV RoBERTa, PV DeBERTaV3) – torch 2.11.0+cu130, transformers 5.20.2, tokenizers 0.23.3, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, sentencepiece 0.2.2.

Thời lượng lấy tới mốc cuối của log Kaggle. Notebook huấn luyện một epoch, tối đa 16 dòng mỗi partition và giữ internal test đóng.
Các ZIP đã được notebook kiểm tra; bản này đối chiếu inventory khi tải được.
Ngày 24/12, Phát ghi nhận đã đưa 9 results ZIP B2 lên Drive và sheet nội bộ, đồng thời xác nhận Cương có quyền xem. Chưa xác nhận Cương đã tải. Bảng backbone chính thức dùng split 504 NN / 231 PV và có nguồn Dataset v1 riêng. [Bảng backbone](backbone.md)

**Notebook tái lập** gồm [NN RoBERTa](../../scripts/week6/phat/NN_RoBERTa_B1_seed42_smoke_kaggle.ipynb), [NN DeBERTaV3](../../scripts/week6/phat/NN_DeBERTaV3_B1_seed42_smoke_kaggle.ipynb), [PV RoBERTa](../../scripts/week6/phat/PV_RoBERTa_B1_seed42_smoke_kaggle.ipynb), [PV DeBERTaV3](../../scripts/week6/phat/PV_DeBERTaV3_B1_seed42_smoke_kaggle.ipynb). Gắn dataset hnphat/cosense-semeval-2027-data và chạy ở chế độ smoke.
