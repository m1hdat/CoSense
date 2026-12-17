# So backbone tuần 6 của Cương

`compare_backbones.py` dùng API CI hiện có, không sửa công thức metric hay notebook.
`protocol.json` v2 dùng B2, NN504/PV231, seeds42/43/44 theo lựa chọn của người dùng ngày17/12.
Kế hoạch nhóm vẫn ghi505/236; thay đổi này áp dụng cho phân tích trên nhánh Cương.
Đã đọc báo cáo các tuần trước; đây không phải đăng ký thiết kế trước mọi kết quả.

Đầu vào là **results ZIP**, không cần model/complete ZIP. Cần 18 bộ:
NN/PV × BERT/RoBERTa/DeBERTaV3 × seeds42/43/44, cùng frozen manifest của `minhdat27/cosense-data`.
Hai `reference_bundles` phải là BERT B2 seed42 trên Dataset của Đạt;
manifest fingerprint đã pin trong protocol từ nguồn lịch sử đã kiểm.
Đủ số dòng không tự chứng minh danh tính split. Công cụ so full manifest và
gold/text của từng bundle với reference này; không lấy giao ID.

## Chạy lại

Dùng Python có dependencies trong `requirement.txt`; chạy từ repository root.
Tải file dev nhỏ từ Dataset version1 (có thể tái sử dụng cache tuần5):

```bash
python scripts/week6/cuong/fetch_dat_results.py \
  --output results/week6_dat_sources_new \
  --reuse-members results/week5_cuong_grid/members
python scripts/week6/cuong/compare_backbones.py \
  --inputs results/week6_dat_sources_new/INPUTS.json \
  --output results/week6_backbone_new --workers 3
```

Có thể bỏ `--reuse-members` để tải mọi member từ nguồn. Retriever chỉ hỗ trợ
Dataset version1 được pin trong protocol; CRC/download wrapper và từng member
được kiểm theo CONTENTS inventory. ZIP local được đóng gói lại từ member gốc;
không coi hash ZIP này là hash archive/model ZIP gốc. Nguồn:
[NN B2 v1](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1),
[PV B2 v1](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1).
Dataset version URL không thay saved notebook version URL; không suy đoán link còn thiếu.

Lệnh tạo `reports/week6/backbone.md`, snapshot protocol, STATUS và bốn comparison
JSON local (per-seed cùng pooled), cùng `comparison_metrics.csv` chứa120 dòng số liệu
khi đủ18 nguồn. Bản CSV nhỏ được bàn giao ở thư mục script; không có context/labels. Mỗi lần dùng output directory mới; JSON kết quả
không bị ghi đè. Có thể dùng `--workers 1` khi môi trường chặn multiprocessing,
và `--report results/week6_backbone_new/backbone.md` để giữ bản report riêng.
Đầu vào tự điền theo `inputs.example.json` cũng được; đường dẫn tương đối tính từ
thư mục chứa JSON. File có đường dẫn riêng tư phải nằm trong `results/` ngoài Git.

Lượt ngày17/12 dùng `results/week6_dat_sources/INPUTS.json`, output
`results/week6_cuong_dat/`. Lượt ngày16/12 trên protocol505/236 giữ local tại
`results/week6_cuong_canonical/`, là lịch sử bị chặn chứ không phải kết quả hiện hành.

`--workers 3` tính các cặp task/backbone song song nếu môi trường cho phép
multiprocessing. `--scan DIRECTORY ...` dò thêm results ZIP; nhiều archive
khác byte cho cùng một slot bị coi là mơ hồ và loại cả slot. Chỉ cung cấp
saved run đã chọn, tránh quét cả lịch sử có nhiều bản của cùng một run.

## Diễn giải

- Gain dương: ứng viên tốt hơn BERT. RMSE gain = BERT−ứng viên.
- Bootstrap paired theo expression, chung draws qua các fitted seeds;
  10,000 draws/RNG42, percentile CI95, exploratory, chưa điều chỉnh đa kiểm định.
- Không đủ ba paired seeds: vẫn có thể xem CI của phần đã có, nhưng không đủ
  bằng chứng đổi backbone. BERT là fallback theo kế hoạch, không phải thắng số liệu.
- NN kiểm Spearman dương ở **mỗi output của mỗi seed**; đây là diễn giải bảo thủ
  cần nhóm review. Cả hai ứng viên đạt thì chọn mean Spearman cao hơn;
  hòa thì chờ nhóm. CI undefined/thiếu draw không được dùng để đổi backbone.
- Chưa xác minh run hoàn tất trước hạn GPU, không tự gia hạn deadline;
  công cụ không ghi `plan/recipe_final.md`, không tạo PR, không mở internal test.

Đầu vào lỗi split/config/checkpoint/metric hoặc thiếu reference bị ghi vào
STATUS, không thành bảng số. Metadata thiếu MAE/delta MAE được tái tính và
ghi rõ; Spearman/RMSE gốc phải hiện diện và khớp tái tính.
Bước kiểm tra còn đối chiếu Spearman/RMSE của predictions với đúng epoch được chọn
trong history, để từ chối export cũ dù metrics.json của export đó vẫn khớp.
Snapshot protocol giữ nguyên byte đầu vào và checksum; phiên bản Python/NumPy/
Pandas/SciPy dùng phân tích được ghi trong STATUS, và trong `audit.json` của lượt bàn giao.
Các ZIP, predictions và JSON kết quả chi tiết nằm local, không commit.
