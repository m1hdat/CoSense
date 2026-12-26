# Tuần 8 — rà soát trước commit của Cương (25/12)

**Cập nhật26/12:** đây là snapshot trước commit25/12. Main đã có bản final Khang/Đạt và audit NN B1 seed44. Sau run388314365 dừng ở guard smoke, hai NN notebooks Cương đã bỏ guard URL, dùng peer full cùng core làm validation thay smoke riêng. [Trạng thái mới](Cuong.md), [failure metadata](../../scripts/week8/cuong/failure_388314365.json). Không coi các blockers dưới đây là trạng thái mới của bản FINAL trên main.

**Kết luận:** phần Cương có thể bàn giao bằng commit tiến độ sau các kiểm tra local; **không ghi tuần 8 đã hoàn thành**. PV B2 seed42/43 đã kiểm results, còn NN B1 và các group slots. Không sửa notebook dùng chung, recipe hoặc pipeline người khác trong lượt rà soát này.

## Nội bộ đã kiểm và sửa

| Mục | Kết quả / xử lý |
|---|---|
| Recipe/split | NN DeBERTa-v3, PV BERT; train/dev/test NN2479/504/507, PV1100/231/236; seed split42, không refit, checkpoint theo dev Spearman. |
| Số liệu PV | Tạo lại audit từ bốn ZIP thật và raw source; ba CSV số liệu giữ **nguyên byte**. Đúng hai seed, sample SD ddof1; B0 chỉ fit1.100 train IDs. Chưa CI B2−B1 vì thiếu B1 test. |
| Metadata bàn giao | Bỏ nhãn `execution=not_run` dễ nhầm với tiến độ PV; delivery v2 ghi `builder_execution=generation_only`, không chứa output. Readiness ghi tiến độ runs riêng. |
| Tạo lại report | Renderer tự sinh bảng từng seed, nguồn saved versions, GPU/phút train và best epoch. Không cần ghép thủ công chi tiết run vào bảng được tạo lại. |
| URL smoke/run | Chấp nhận cả `kaggle.com` và `www.kaggle.com`; thiếu slug/version hoặc sai host bị từ chối. Guard chỉ kiểm định dạng URL; xác nhận smoke PASS thực vẫn do Khang. |
| FINAL_RUN marker | Input có trường tùy chọn `final_run_marker`. Khi có, tool kiểm identity/recipe/manifest/test ZIP bytes/fingerprint. Không biến cờ `best_checkpoint_present` thành kiểm chứng weights độc lập. |
| Nghiệm thu | Audit phân biệt cặp results hợp lệ với bàn giao model/Drive/Sheet và nghiệm thu cả tuần. Hai saved-version URLs do người dùng ánh xạ, web tool chưa mở được. |
| Files Git | Chỉ source notebook không output, script/test, aggregate CSV/JSON và Markdown/TeX. ZIP/model/predictions/raw data/PDF nằm ngoài Git. Chi tiết validation trong [metadata](../../scripts/week8/cuong/validation.json). |

## Cần Khang / nhóm xử lý hoặc xác nhận

| Việc | Bằng chứng và phương án đề xuất | Phụ trách / ảnh hưởng |
|---|---|---|
| **NN B2 bản dùng chung không chạy final như plan** | [Notebook](../../notebooks/NN_DeBERTaV3_B2_seed42_kaggle.ipynb): cell4 khóa seed42 và chặn test; cell12 và14 tiếp tục chặn test; lời gọi train ở cell14 dùng **`evaluate_test=False` cố định**. Đã chạy probe cell cấu hình, xác nhận raise trước train. Đề xuất tạo bản tuần8 riêng từ source này: cho đúng seed được giao, gỡ các guard của giai đoạn chọn recipe sau khi khóa recipe, nối `evaluate_test=EVALUATE_LOCAL_TEST`; giữ train/model/preprocessing và recipe. Chỉ đổi ba biến ở bảng plan chưa đủ. | **Khang:** NN B2 seeds42/43; **Đạt:** NN B2 seed44. Chặn các run đó, **không chặn commit phần Cương/PV**. Không tự sửa file của họ. |
| **NN B1 seed44 của Đạt** | [Source NN B1](../../notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb) cell4 cũng khóa seed42. Probe đổi seed44 bị từ chối. Cương đã sửa riêng guard cho bản seed43 của mình. Đề xuất Đạt sửa guard trong bản tuần8 seed44, giữ `SPLIT_SEED=42`. | Đạt; chặn run NN B1 seed44, không ảnh hưởng PV đã chạy. |
| **Smoke NN B1 và phương án dự phòng** | Plan3.1 yêu cầu Khang smoke đúng bản repo PASS trước full; plan7 có phương án dùng bản đã smoke24/12 nếu repo lỗi. Ưu tiên Khang chạy repo smoke, cung cấp fixed saved version và xác nhận source. Nếu phải dùng bản24/12, Khang chốt source/version và cách bàn giao; ghi thay đổi vào recipe mục5 nếu tác động recipe. Không tự bypass guard hoặc coi một URL hợp lệ là smoke PASS. | Khang; chặn hai NN B1 của Cương. |
| **best.pt / Drive / Sheet** | FINAL_RUN báo `best_checkpoint_present=true`; agent chưa nhận/strict-load weights, chưa kiểm upload. Đề xuất người chạy giữ best.pt + tokenizer + encoder_config + config và results ở Drive, cập nhật Sheet. Không dùng complete ZIP chứa resume.pt làm gói bàn giao. | Người chạy từng run; cần để nghiệm thu, không cần chạy lại PV để sửa report. |
| **Tổng runtime** | Hiện chỉ có153,51s và114,74s training invocation, chưa có toàn bộ notebook/quota. Report đã ghi đúng nhãn. Bổ sung runtime từ saved-version log khi truy cập được. | Cương; hoàn thiện report/Sheet, không thay số test. |
| **Đủ12 run / ba seed** | Đã nhận2/12 cặp tại đây; còn hai NN B1 Cương và8 run Khang/Đạt. Giữ ba seed theo recipe. Nếu thiếu quota, Khang/nhóm chốt ngoại lệ và ghi recipe mục5 trước khi báo bảng hai seed là phạm vi chính thức; không chọn bỏ seed theo test. | Cả nhóm; chặn bảng đầy đủ/CI và chốt tuần8, không chặn commit tiến độ. |

Không cần thống nhất lại split, backbone, hyperparameters hoặc chọn seed từ kết quả PV test. Không cần chạy lại hai PV đã kiểm. Overleaf và tổng duyệt giữ ở tuần9.

Phát hiện về NN áp dụng cho **source được plan trỏ tới trên nhánh đang kiểm**. Chưa kiểm draft Kaggle hoặc các nhánh khác của Khang/Đạt trong task này. Nếu họ đã có bản final riêng, cần nhận source/saved version để đối chiếu; không suy ra run bên ngoài chưa thực hiện chỉ từ guard của source cũ.

## Kiểm tra trước commit

Kết quả lượt rà soát: **190 passed,4 skipped;29 cases tuần8 đạt**. Audit PV thật2/12 và hai markers PASS; ba CSV số liệu giữ nguyên byte. PDF triển khai v0.16.7 build PASS, còn cảnh báo layout trong log. Phần người khác được giữ nguyên và ghi ở bảng trên.

Tests tuần8 ở `scripts/week8/cuong/`, không thuộc `testpaths=tests` mặc định. Dùng lệnh sau để kiểm cả repo và tuần8; chưa sửa cấu hình test chung:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  .runtime/week7-venv/bin/python -m pytest -q -p no:cacheprovider \
  scripts/week8/cuong/test_week8.py tests
git diff --check
```

[Report Cương](Cuong.md), [bảng kết quả](results.md), [handoff](../../handoff/week8/cuong.md). Review là ảnh chụp trước bước bàn giao Git; trạng thái commit/push tra từ Git refs.
