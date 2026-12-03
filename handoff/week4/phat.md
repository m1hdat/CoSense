# Tuần 4, Phát: PV RoBERTa multi-seed

- **Đã làm:** Hoàn tất B1/B2 cho seeds 42/43/44; kiểm tra sáu results ZIP trên cùng frozen manifest, config và 236 dev IDs; tổng hợp mean, sample SD và paired gain. Full test suite đạt 18 passed, 2 skipped do Linux venv nhẹ không cài PyTorch.
- **Kaggle:** [Notebook và saved versions](https://www.kaggle.com/code/hnphat/notebooka195ad2d79): seed 42 Version 3, seed 43 Version 4, seed 44 Version 5; cả ba đã thành công.
- **Kết luận:** B2 cải thiện nhất quán qua ba seed: Spearman tăng 0.3897; RMSE, Delta MAE và prediction MAE lần lượt giảm 0.2647, 0.0698 và 0.2244. ([report](../../reports/week4/Phat.md))
- **Còn dở:** Chưa strict-load model ZIP RoBERTa; internal test vẫn đóng; chưa kiểm official scorer parity và official-test inference.
- **Chạy lại:** Đặt sáu ZIP vào `results/roberta_multiseed/input/`, rồi chạy `python scripts/aggregate_pv_roberta_multiseed.py --input-dir results/roberta_multiseed/input --output-dir results/roberta_multiseed/analysis --seeds 42 43 44`.
