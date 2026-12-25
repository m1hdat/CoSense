# Đạt — 4 notebook final tuần 8, seed 44

Đây là **4 notebook riêng**, mỗi file chạy đúng một full run. Các file tự chứa code;
không cần clone repository hoặc thêm code Dataset. Nguồn là `main` đã fetch ngày 25/12/2026.

| File | Nhiệm vụ | Input cần Add trên Kaggle |
|---|---|---|
| [01_NN_B1_DeBERTa_seed44_FINAL.ipynb](01_NN_B1_DeBERTa_seed44_FINAL.ipynb) | NN B1 · DeBERTa-v3 · seed44 | `minhdat27/cosense-data` |
| [02_NN_B2_DeBERTa_seed44_FINAL.ipynb](02_NN_B2_DeBERTa_seed44_FINAL.ipynb) | NN B2 · DeBERTa-v3 · seed44 | `minhdat27/cosense-data` |
| [03_PV_B1_BERT_seed44_FINAL.ipynb](03_PV_B1_BERT_seed44_FINAL.ipynb) | PV B1 · BERT · seed44 | `minhdat27/cosense-data` |
| [04_PV_B2_BERT_seed44_FINAL.ipynb](04_PV_B2_BERT_seed44_FINAL.ipynb) | PV B2 · BERT · seed44 | `minhdat27/cosense-data` |

Dataset: <https://www.kaggle.com/datasets/minhdat27/cosense-data>.
Không thêm `nn-b1-output`, `nn-b2-output`, `pv-b1-output`, `pv-b2-output` hoặc checkpoint của Khang:
đây là training từ backbone, không tiếp tục weights tuần 7. Backbone được tải từ Hugging Face nên cần Internet.

## Cách chạy

1. Tạo Kaggle notebook bằng **Import Notebook**, upload đúng một file ở bảng.
2. Add Input `minhdat27/cosense-data`; bật **GPU** và **Internet**.
3. Giữ nguyên `SEED=44`, `SMOKE=False`, `EVALUATE_LOCAL_TEST=True`. Không đổi lr/batch/epochs/patience/max_length.
4. Chọn **Save Version → Save & Run All**. Lặp lại với ba file còn lại, mỗi file một notebook riêng.
5. Nếu quota ít, chạy PV trước. Lỗi/quota/OOM: giữ output và báo nhóm, không tự đổi recipe.

Mặc định đọc `/kaggle/input/datasets/minhdat27/cosense-data`; cũng nhận layout cũ
`/kaggle/input/cosense-data`. Nếu Dataset được gắn ở nơi khác, chỉnh duy nhất `DATA_ROOT`.
Notebook kiểm tra nội dung và manifest, không chỉ tin tên Dataset.

## Luồng và dấu hiệu thành công

- `DATA_GATE_PASS`: cùng frozen manifest tuần 7, NN train/dev/test **2479/504/507**, PV **1100/231/236**.
- `TRAIN_COMPLETE`: đúng một full run. Checkpoint chọn theo **dev Spearman**, không refit và không chọn seed theo test.
- `INTERNAL_TEST_VERIFIED`: kiểm metadata và ID coverage trong results ZIP, không chỉ kiểm cờ `True`.
- `DEV_REPLAY_PASS`: giải phóng model train, **nạp lại best.pt**, dùng dev đã bỏ labels/Std,
  khớp `predictions.tsv` đến **4 chữ số thập phân** và khớp từng cờ fallback.
- `FINAL_RUN_READY`: ZIP qua inventory/integrity và đủ dev/test/replay evidence.

Replay được tích hợp trong cả 4 notebook, nên không cần notebook thứ năm để kiểm ngay sau train.
Nó dùng `predict_checkpoint` và hàm đối chiếu dev đã có trong workflow PREDICT của nhóm.
Đây là replay checkpoint trên đĩa trong phiên train. Kiểm lại sau khi chuyển artifact sang Dataset là bước riêng;
bộ notebook chưa tuyên bố đã kiểm đường chuyển đó hoặc format nộp Codabench.

## Tải file nào

Trong Output của **saved version Completed**, mỗi run có:

| File | Mục đích |
|---|---|
| `*_FINAL_model.zip` | `best.pt`, tokenizer, encoder config, run config/metadata, dev/test results và replay evidence; **không resume.pt** |
| `*_FINAL_dev_results.zip` | Kết quả dev để web và đối chiếu PREDICT |
| `*_FINAL_test_results.zip` | Internal test để Cương làm bảng; không dùng chọn model |
| `*_FINAL_READY.json` | GPU, package versions, thời gian, inventory; điền link saved version vào báo cáo/Sheet |

Giữ model ZIP trong Drive/Dataset riêng tư. Nếu chia sẻ file rời: `best.pt`, `tokenizer/`,
`encoder_config/`, `config.json`, `run_metadata.json` phải đi cùng nhau; giữ results ZIP tương ứng.
Không lấy `resume.pt` trong thư mục làm việc lên Drive. Không commit ZIP, model hoặc predictions vào Git.

Ghi Sheet `experiments`: task/model/seed, GPU, số phút từ log, **link saved version có `scriptVersionId`**.
READY JSON cố ý để `saved_version_url=null`: URL chỉ biết sau khi Kaggle lưu xong, không tạo URL giả.
Thời gian READY là toàn bộ lời gọi train (gồm tải/tokenize/train/export nội bộ), không gồm replay và đóng gói cuối.

Không Run All lần hai trong cùng thư mục đã có run: notebook từ chối ghi đè.
Nếu chỉ export lỗi và state phiên vẫn còn, chạy lại phần **6–7**, không chạy lại phần train.
Không có tự động resume; file optimizer tại working run được giữ để phục hồi có kiểm soát nếu cần.

## Smoke và giới hạn bằng chứng

Khang cung cấp smoke cũ:
<https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn?scriptVersionId=387345505>.
Smoke đó khác bản repo ở dtype guard/tên file. Bộ này dùng neural/data code của main đã fetch,
giữ dtype guard và dùng cấu hình seed44 riêng để tránh guard seed42 cũ. Không tự thêm smoke hoặc đổi recipe.

Đã kiểm cục bộ: 10 tests mới đạt; tiny random CPU checkpoints cho cả bốn task/model kiểm được reload,
feature-only replay, test coverage, model ZIP sau restore, loại optimizer và từ chối archive hỏng.
Đối chiếu dữ liệu thật: cả NN/PV vượt pin manifest và coverage. Không in context/gold.
Người dùng đã gửi bốn output Dataset sau khi chạy. Audit 25/12 xác minh NN B1/B2 và PV B1/B2
version1: config/manifest/source/full dev-test coverage và metric recomputation đạt; replay proof khớp.
PV B2 ban đầu bị HTTP403; kiểm lại đã truy cập và đạt, tổng **4/4**. [Audit](OUTPUT_AUDIT.json), [metrics](FINAL_RUN_METRICS.csv),
[report hiện hành](../../../reports/week8/Dat.md). Đạt tự bổ sung notebook saved-version URLs vào Sheet theo xác nhận 25/12;
không tải weights hoặc chạy lại pretrained inference sau chuyển Dataset trong audit.

Tái kiểm output: `python -X utf8 scripts/week8/dat/audit_outputs.py --reference-root <unpacked-frozen-input-folder>`.

Tái tạo: `python -X utf8 scripts/week8/dat/build_notebooks.py`.
Kiểm thử: `python -X utf8 -m pytest -q tests/test_week8_dat.py`.
