# Tuần 7, Phát — Phân tích lỗi và tiền xử lý

- **Đã làm:** Tính lại MAE theo nhóm cho NN DeBERTa-v3 và PV BERT, B1/B2 qua seeds 42/43/44 trên dev 504/231. Đã đối chiếu inventory, recipe, cohort dev và MAE toàn tập. Đối chiếu slice với Cương và đưa đoạn tiền xử lý vào bản thảo LaTeX trong repo.
- **Kaggle:** Dùng Dataset Version 1 đã có: [NN B1](https://www.kaggle.com/datasets/minhdat27/nn-b1-output/versions/1), [NN B2](https://www.kaggle.com/datasets/minhdat27/nn-b2-output/versions/1), [PV B1](https://www.kaggle.com/datasets/jamel27/pv-b1-output/versions/1), [PV B2](https://www.kaggle.com/datasets/jamel27/pv-b2-output/versions/1).
- **Kết luận:** B2 giảm MAE toàn dev ở ba output; MAE tăng ở nhóm 27 PV tách rời đã căn chỉnh. [Báo cáo Tuần 7](../../reports/week7/Phat.md)
- **Còn dở:** Overleaf được hoãn theo plan tuần 9. Bản thảo trong repo đã có [đoạn tiền xử lý](../../scripts/week7/cuong/paper/preprocessing.tex).
- **Chạy lại:** `python scripts/week7/phat/summarize_recipe_dev.py` với NumPy, pandas và mạng truy cập Kaggle.
