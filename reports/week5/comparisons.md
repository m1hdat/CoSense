# So sánh tuần 5 — protocol exploratory đã chọn

Bootstrap ghép cặp theo expression, 10000 lần, RNG seed42. Hiệu dương = A tốt hơn.
CI percentile 95% theo expression; nhãn áp dụng riêng metric/output, không tự quyết định recipe. CI gộp bên dưới có điều kiện trên các model đã train, không đo nhiễu training tương lai.

## Các cặp có artifacts

### nn_b2_vs_b1_seed42

A = `Bx/NN_B2_seed42_full_results.zip`; B = `Bx/NN_B1_seed42_full_results.zip`.

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.502527 | 0.446392 | 0.056136 | [-0.015715, 0.137542] | 0.933500 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.974336 | 0.899296 | -0.075040 | [-0.119645, -0.029139] | 0.000500 | 10000/10000 | b_better |
| ModAvg | mae | 0.721061 | 0.675941 | -0.045121 | [-0.089993, 0.000595] | 0.026200 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.601555 | 0.585234 | -0.016321 | [-0.044708, 0.012723] | 0.132600 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.731072 | 0.685315 | -0.045756 | [-0.094302, 0.002415] | 0.032900 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.551984 | 0.548784 | 0.003200 | [-0.092991, 0.116811] | 0.508100 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.807888 | 0.794336 | -0.013552 | [-0.078051, 0.050777] | 0.351000 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.601977 | 0.582310 | -0.019667 | [-0.061216, 0.020164] | 0.171700 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.600628 | 0.546115 | -0.054513 | [-0.091537, -0.018632] | 0.001400 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.600053 | 0.582312 | -0.017741 | [-0.060194, 0.024171] | 0.203000 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_bias_vs_baseline_b2_seed42

A = `Bx_bias/NN_B2_seed42_full_results.zip`; B = `Bx/NN_B2_seed42_full_results.zip`.

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.484698 | 0.502527 | -0.017829 | [-0.064488, 0.029806] | 0.245000 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.861525 | 0.974336 | 0.112810 | [0.063794, 0.167123] | 1.000000 | 10000/10000 | a_better |
| ModAvg | mae | 0.658316 | 0.721061 | 0.062745 | [0.020926, 0.106234] | 0.998400 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.605133 | 0.601555 | -0.003578 | [-0.033806, 0.028337] | 0.406600 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.670389 | 0.731072 | 0.060683 | [0.013731, 0.112986] | 0.994600 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.485745 | 0.551984 | -0.066238 | [-0.127733, -0.005985] | 0.013000 | 10000/10000 | b_better |
| HeadAvg | rmse | 0.799421 | 0.807888 | 0.008466 | [-0.038819, 0.051172] | 0.635300 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.607564 | 0.601977 | -0.005587 | [-0.046711, 0.035875] | 0.406700 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.592616 | 0.600628 | 0.008012 | [-0.016817, 0.032389] | 0.736900 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.597658 | 0.600053 | 0.002395 | [-0.039730, 0.045653] | 0.548100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_selector_r_vs_s_seed43

A = `week4/NN_B2_seed43_full_RMSE_results.zip`; B = `week4/NN_B2_seed43_full_results.zip`.

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.443498 | 0.429876 | 0.013622 | [-0.040933, 0.068624] | 0.684800 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.894510 | 0.933840 | 0.039330 | [0.004927, 0.075548] | 0.988900 | 10000/10000 | a_better |
| ModAvg | mae | 0.676538 | 0.717989 | 0.041451 | [0.008445, 0.074629] | 0.993500 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.619806 | 0.622873 | 0.003067 | [-0.015093, 0.021636] | 0.636700 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.694716 | 0.729848 | 0.035132 | [0.004514, 0.066115] | 0.988300 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.577719 | 0.596022 | -0.018304 | [-0.060282, 0.018235] | 0.165600 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.743420 | 0.729224 | -0.014196 | [-0.058260, 0.030783] | 0.263000 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.566522 | 0.565391 | -0.001132 | [-0.041801, 0.039318] | 0.469700 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.612602 | 0.564201 | -0.048402 | [-0.072921, -0.025076] | 0.000000 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.559994 | 0.565017 | 0.005024 | [-0.036117, 0.046563] | 0.592700 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_selector_r_vs_s_seed44

A = `week4/NN_B2_seed44_full_RMSE_results.zip`; B = `week4/NN_B2_seed44_full_results.zip`.

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.438442 | 0.470364 | -0.031922 | [-0.078491, 0.015063] | 0.096900 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.845202 | 0.877305 | 0.032103 | [-0.003088, 0.065911] | 0.963400 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.644117 | 0.663386 | 0.019269 | [-0.012251, 0.049435] | 0.886900 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.613830 | 0.630161 | 0.016330 | [-0.001825, 0.034679] | 0.960400 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.661326 | 0.676088 | 0.014761 | [-0.016467, 0.044455] | 0.825600 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.551126 | 0.596699 | -0.045573 | [-0.101688, 0.006294] | 0.043200 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.761432 | 0.731982 | -0.029451 | [-0.080189, 0.020200] | 0.116400 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.604920 | 0.562244 | -0.042676 | [-0.080241, -0.005715] | 0.011100 | 10000/10000 | b_better |
| HeadAvg | delta_mae | 0.581348 | 0.585105 | 0.003757 | [-0.012314, 0.019520] | 0.681200 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.605966 | 0.558098 | -0.047868 | [-0.087922, -0.010057] | 0.006400 | 10000/10000 | b_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_selector_r_vs_s_seed43

A = `week4/PV_B2_seed43_full_RMSE_results.zip`; B = `week4/PV_B2_seed43_full_results.zip`.

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.523668 | 0.523668 | 0.000000 | [0.000000, 0.000000] | 0.000000 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.911808 | 0.911808 | 0.000000 | [0.000000, 0.000000] | 0.000000 | 10000/10000 | not_distinguished |
| Avg | mae | 0.742831 | 0.742831 | 0.000000 | [0.000000, 0.000000] | 0.000000 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.769529 | 0.769529 | 0.000000 | [0.000000, 0.000000] | 0.000000 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.751569 | 0.751569 | 0.000000 | [0.000000, 0.000000] | 0.000000 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

## Selector NN — CI gộp fixed fitted seeds43/44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.440970 | 0.450120 | -0.009150 | [-0.044825, 0.026161] | 0.315900 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.869856 | 0.905573 | 0.035717 | [0.005282, 0.064461] | 0.989700 | 10000/10000 | a_better |
| ModAvg | mae | 0.660327 | 0.690688 | 0.030360 | [0.004450, 0.055209] | 0.989800 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.616818 | 0.626517 | 0.009699 | [-0.000241, 0.019683] | 0.972800 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.678021 | 0.702968 | 0.024947 | [0.000681, 0.048830] | 0.977900 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.564422 | 0.596361 | -0.031938 | [-0.064282, -0.004269] | 0.010600 | 10000/10000 | b_better |
| HeadAvg | rmse | 0.752426 | 0.730603 | -0.021823 | [-0.045458, 0.003895] | 0.047200 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.585721 | 0.563817 | -0.021904 | [-0.038725, -0.004620] | 0.006700 | 10000/10000 | b_better |
| HeadAvg | delta_mae | 0.596975 | 0.574653 | -0.022322 | [-0.033451, -0.011778] | 0.000000 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.582980 | 0.561558 | -0.021422 | [-0.036865, -0.005997] | 0.003800 | 10000/10000 | b_better |

Fixed fitted seeds: [43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

## Chưa thể chấm từ artifacts hiện có

| Cặp được giao | Trạng thái |
|---|---|
| B2–B1 NN43/44 | Thiếu results ZIP B1 đúng run; bảng tổng hợp không đủ bootstrap |
| B2–B1 PV42/43/44 | Thiếu B1/B2 ZIP tương ứng; PV43 hiện chỉ có B2 hai selector |
| B2–B0 NN/PV | Thiếu baseline B0; không dùng gold dev để tự tạo B0 |
| B3–B2 NN42 | Thiếu B3 ZIP |
| RoBERTa–BERT | Không có ZIP RoBERTa local; split mới PV236 khác BERT cũ PV231, không tự cắt giao ID |
| NN seed42 envmatch | Đã có report/verification ở origin/mdat-week4 (1db86b3), chưa merge main; còn thiếu ZIP local để chấm CI |

Fetch ngày05/12: origin/mdat-week5 tại3ff11e9 đã có report test-inference không gold; hai nhánh Dat chưa merge main. Đây là bằng chứng báo cáo từ Git, không phải ZIP predictions mới trong workspace.

Các cặp thiếu phải để trống, không thay bằng số trung bình trong báo cáo cũ. MAE parity với công cụ cũ hiện kiểm bằng test tổng hợp; chưa có PV42 thật để đối chiếu.

## Ảnh hưởng đến kết luận cũ

Chưa tự sửa `docs/RESULTS.md`: bộ ZIP hiện có chỉ hỗ trợ NN42 và selector tuần4.
Chưa có CI cho B2–B1 PV hoặc B2–B0; không dùng kết quả NN42 thay kết luận ba seed.
Đã chọn protocol exploratory và fixed-fitted-seed CI; giữ kết luận recipe cũ, không diễn giải CI như bằng chứng confirmatory hoặc nhiễu training-seed.

Định nghĩa, lựa chọn protocol và giới hạn: [report Cương](Cuong.md).
