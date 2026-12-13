# Tuần 7, Đạt: preparation cho final và PREDICT

- **Đã làm:** bốn notebook train NN/PV × B1/B2 và một PREDICT/replay; recipe/split gates, smoke default, pinned backbones và DeBERTa dtype guards.
- **Kaggle:** chưa chạy các notebook tuần 7; chưa có saved version.
- **Kết luận:** preparation có thể review, chưa có final run hoặc recipe lock. [Report](../../reports/week7/Dat.md).
- **Còn dở:** recipe thật đã merge, thống nhất split, smoke GPU, final runs và dev replay thật. Không tự điền approvals/commit.

## Chạy lại

Đọc [README](../../scripts/week7/dat/README.md). Import từng notebook, attach Dataset, smoke trước; chỉ chạy full sau recipe gate. Chạy PREDICT riêng NN/PV với model/results tương ứng; không sử dụng điểm test để đổi recipe.
