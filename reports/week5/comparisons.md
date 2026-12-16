# So sánh tuần5 — hoàn thiện số liệu ngày16/12/2026

Paired expression bootstrap: 10000 draws, RNG42. Hiệu dương=A tốt hơn.
CI exploratory, chưa hiệu chỉnh multiple comparisons; pooled CI conditional on fixed fitted seeds, không đo training tương lai.
Nguồn bổ sung: bốn Kaggle Dataset version1, được phát hiện qua handoff tuần7 trên nhánh mdat/week6. Không chạy lại GPU hoặc sửa notebook.
Full manifest, ID/gold/context, metrics và non-seed config đã kiểm; tất cả dùng split lịch sử504 NN/231 PV, không trộn505/236.
Chưa chứng minh các Dataset chứa đúng archive gốc của tuần3; ghi đây là bằng chứng bổ sung16/12, không xác nhận hồi tố thời điểm hoàn thành.
NN42 pilot/envmatch giữ nguồn cũ; CI pooled B2–B1 sử dụng bộ Dataset nhất quán cả ba seed. Không coi các bản nguồn lặp là training seeds độc lập.

## Kết quả đã có — giữ số liệu và provenance

### nn_b2_vs_b0_seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.502527 | NA | NA | NA | NA | 0/10000 | undefined |
| ModAvg | rmse | 0.974336 | 0.937647 | -0.036689 | [-0.117363, 0.042230] | 0.180200 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.721061 | 0.717815 | -0.003246 | [-0.081968, 0.073813] | 0.474200 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.601555 | 0.585234 | -0.016321 | [-0.044708, 0.012723] | 0.132600 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.731072 | 0.732201 | 0.001129 | [-0.081416, 0.083409] | 0.510700 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.551984 | NA | NA | NA | NA | 0/10000 | undefined |
| HeadAvg | rmse | 0.807888 | 0.933554 | 0.125666 | [0.042106, 0.215134] | 0.997500 | 10000/10000 | a_better |
| HeadAvg | mae | 0.601977 | 0.735519 | 0.133542 | [0.062541, 0.207074] | 0.999500 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.600628 | 0.546115 | -0.054513 | [-0.091537, -0.018632] | 0.001400 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.600053 | 0.735044 | 0.134991 | [0.058267, 0.217121] | 0.999600 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_b2_vs_b0_seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.429876 | NA | NA | NA | NA | 0/10000 | undefined |
| ModAvg | rmse | 0.933840 | 0.937647 | 0.003807 | [-0.082790, 0.082240] | 0.528600 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.717989 | 0.717815 | -0.000174 | [-0.078101, 0.077422] | 0.499300 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.622873 | 0.585234 | -0.037640 | [-0.067052, -0.008866] | 0.004900 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.729848 | 0.732201 | 0.002353 | [-0.076619, 0.080038] | 0.529800 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.596022 | NA | NA | NA | NA | 0/10000 | undefined |
| HeadAvg | rmse | 0.729224 | 0.933554 | 0.204330 | [0.130895, 0.279775] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | mae | 0.565391 | 0.735519 | 0.170129 | [0.117384, 0.228114] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.564201 | 0.546115 | -0.018086 | [-0.044478, 0.007917] | 0.089800 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.565017 | 0.735044 | 0.170026 | [0.111616, 0.234944] | 1.000000 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_b2_vs_b0_seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.470364 | NA | NA | NA | NA | 0/10000 | undefined |
| ModAvg | rmse | 0.877305 | 0.937647 | 0.060342 | [-0.015117, 0.127043] | 0.942200 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.663386 | 0.717815 | 0.054429 | [-0.014354, 0.122497] | 0.939600 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.630161 | 0.585234 | -0.044927 | [-0.080436, -0.009224] | 0.006400 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.676088 | 0.732201 | 0.056113 | [-0.017997, 0.127790] | 0.935300 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.596699 | NA | NA | NA | NA | 0/10000 | undefined |
| HeadAvg | rmse | 0.731982 | 0.933554 | 0.201572 | [0.108249, 0.298649] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | mae | 0.562244 | 0.735519 | 0.173275 | [0.102196, 0.249810] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.585105 | 0.546115 | -0.038990 | [-0.071418, -0.005992] | 0.010800 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.558098 | 0.735044 | 0.176946 | [0.097335, 0.265923] | 1.000000 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_b2_vs_b1_seed42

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

### nn_b2_vs_b1_seed42_envmatch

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

### nn_b3_vs_b2_seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.476488 | 0.502527 | -0.026040 | [-0.067849, 0.016351] | 0.110900 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.810630 | 0.974336 | 0.163705 | [0.093677, 0.229612] | 1.000000 | 10000/10000 | a_better |
| ModAvg | mae | 0.619084 | 0.721061 | 0.101977 | [0.042287, 0.161061] | 0.999800 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.608402 | 0.601555 | -0.006847 | [-0.029622, 0.016392] | 0.275200 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.637725 | 0.731072 | 0.093346 | [0.026659, 0.160314] | 0.996600 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.550437 | 0.551984 | -0.001547 | [-0.050776, 0.044635] | 0.485500 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.779936 | 0.807888 | 0.027951 | [-0.000179, 0.052899] | 0.974300 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.579018 | 0.601977 | 0.022959 | [-0.001892, 0.048004] | 0.964600 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.603176 | 0.600628 | -0.002548 | [-0.030356, 0.024716] | 0.430500 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.577480 | 0.600053 | 0.022573 | [-0.005568, 0.051610] | 0.939200 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_bias_vs_baseline_b2_seed42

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

### nn_selector_r_vs_s_fixed_seeds43_44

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

### nn_selector_r_vs_s_seed43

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

### pv_b2_vs_b0_seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.523668 | NA | NA | NA | NA | 0/10000 | undefined |
| Avg | rmse | 0.911808 | 1.084861 | 0.173053 | [0.028342, 0.339938] | 0.994800 | 10000/10000 | a_better |
| Avg | mae | 0.742831 | 0.903942 | 0.161111 | [0.038268, 0.307142] | 0.997900 | 10000/10000 | a_better |
| Avg | delta_mae | 0.769529 | 0.787848 | 0.018318 | [-0.056665, 0.101335] | 0.664000 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.751569 | 0.917110 | 0.165541 | [0.042377, 0.310582] | 0.998500 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_selector_r_vs_s_seed43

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

## Bổ sung từ Dataset v1

### nn_b2_vs_b1_fixed_seeds42_43_44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.467589 | 0.445983 | 0.021606 | [-0.047252, 0.096950] | 0.730000 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.928494 | 0.925114 | -0.003380 | [-0.048358, 0.038639] | 0.423800 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.700812 | 0.693571 | -0.007241 | [-0.042732, 0.028444] | 0.337300 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.618196 | 0.585234 | -0.032963 | [-0.060164, -0.004793] | 0.010600 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.712336 | 0.701816 | -0.010519 | [-0.049108, 0.027781] | 0.298200 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.581568 | 0.557118 | 0.024450 | [-0.059567, 0.135391] | 0.672700 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.756364 | 0.783054 | 0.026690 | [-0.028892, 0.088300] | 0.794200 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.576537 | 0.570844 | -0.005694 | [-0.040434, 0.033766] | 0.375500 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.583311 | 0.546115 | -0.037196 | [-0.065702, -0.009224] | 0.005700 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.574389 | 0.573661 | -0.000729 | [-0.036273, 0.039250] | 0.474300 | 10000/10000 | not_distinguished |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_b2_vs_b1_seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.429876 | 0.460356 | -0.030480 | [-0.138580, 0.078424] | 0.301700 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.933840 | 0.989064 | 0.055225 | [-0.009316, 0.116641] | 0.952300 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.717989 | 0.744368 | 0.026378 | [-0.022696, 0.075832] | 0.853800 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.622873 | 0.585234 | -0.037640 | [-0.067052, -0.008866] | 0.004900 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.729848 | 0.747311 | 0.017463 | [-0.035069, 0.069004] | 0.745700 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.596022 | 0.550286 | 0.045736 | [-0.065649, 0.177775] | 0.775600 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.729224 | 0.774864 | 0.045640 | [-0.021913, 0.112067] | 0.903800 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.565391 | 0.566027 | 0.000636 | [-0.042360, 0.048444] | 0.511000 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.564201 | 0.546115 | -0.018086 | [-0.044478, 0.007917] | 0.089800 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.565017 | 0.564004 | -0.001013 | [-0.045872, 0.046623] | 0.480100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_b2_vs_b1_seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.470364 | 0.431202 | 0.039162 | [-0.038004, 0.123621] | 0.839400 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.877305 | 0.886981 | 0.009676 | [-0.042000, 0.057193] | 0.636200 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.663386 | 0.660405 | -0.002981 | [-0.044626, 0.037060] | 0.440300 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.630161 | 0.585234 | -0.044927 | [-0.080436, -0.009224] | 0.006400 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.676088 | 0.672823 | -0.003265 | [-0.049356, 0.040739] | 0.445300 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.596699 | 0.572284 | 0.024416 | [-0.066328, 0.139528] | 0.672300 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.731982 | 0.779963 | 0.047981 | [-0.027542, 0.128877] | 0.891400 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.562244 | 0.564194 | 0.001950 | [-0.049448, 0.060041] | 0.517600 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.585105 | 0.546115 | -0.038990 | [-0.071418, -0.005992] | 0.010800 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.558098 | 0.574665 | 0.016567 | [-0.040260, 0.081815] | 0.696800 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_roberta_vs_bert_fixed_seeds42_43_44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.510119 | 0.467589 | 0.042530 | [-0.013200, 0.094475] | 0.934700 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.828197 | 0.928494 | 0.100297 | [0.034999, 0.176358] | 0.999700 | 10000/10000 | a_better |
| ModAvg | mae | 0.627467 | 0.700812 | 0.073345 | [0.021061, 0.133646] | 0.998700 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.639289 | 0.618196 | -0.021093 | [-0.049237, 0.007266] | 0.074200 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.650441 | 0.712336 | 0.061895 | [0.012534, 0.118043] | 0.994800 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.549221 | 0.581568 | -0.032347 | [-0.105639, 0.034985] | 0.195700 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.718473 | 0.756364 | 0.037892 | [-0.044361, 0.149098] | 0.733300 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.550148 | 0.576537 | 0.026389 | [-0.021073, 0.087245] | 0.838800 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.602588 | 0.583311 | -0.019277 | [-0.049307, 0.010394] | 0.100300 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.557974 | 0.574389 | 0.016415 | [-0.025307, 0.066202] | 0.757900 | 10000/10000 | not_distinguished |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_roberta_vs_bert_seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.498858 | 0.502527 | -0.003670 | [-0.072957, 0.061890] | 0.444900 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.839042 | 0.974336 | 0.135294 | [0.050964, 0.221460] | 0.999400 | 10000/10000 | a_better |
| ModAvg | mae | 0.627668 | 0.721061 | 0.093394 | [0.025763, 0.166358] | 0.996900 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.661454 | 0.601555 | -0.059899 | [-0.095511, -0.023106] | 0.000700 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.650570 | 0.731072 | 0.080502 | [0.012632, 0.152886] | 0.990800 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.562419 | 0.551984 | 0.010435 | [-0.078500, 0.099234] | 0.607900 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.719449 | 0.807888 | 0.088438 | [-0.020968, 0.236132] | 0.913300 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.552504 | 0.601977 | 0.049474 | [-0.013458, 0.131980] | 0.923200 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.617053 | 0.600628 | -0.016425 | [-0.053829, 0.021005] | 0.192000 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.566977 | 0.600053 | 0.033076 | [-0.023834, 0.102208] | 0.855100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_roberta_vs_bert_seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.500706 | 0.429876 | 0.070829 | [-0.020250, 0.161298] | 0.935500 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.868297 | 0.933840 | 0.065543 | [-0.008011, 0.145514] | 0.958500 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.652397 | 0.717989 | 0.065592 | [0.006776, 0.129743] | 0.986200 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.625909 | 0.622873 | -0.003036 | [-0.039570, 0.032256] | 0.445500 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.677623 | 0.729848 | 0.052224 | [-0.000907, 0.108706] | 0.972400 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.520456 | 0.596022 | -0.075566 | [-0.180823, 0.016894] | 0.059300 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.710399 | 0.729224 | 0.018825 | [-0.069874, 0.117631] | 0.631800 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.552735 | 0.565391 | 0.012655 | [-0.041507, 0.070774] | 0.666700 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.584236 | 0.564201 | -0.020035 | [-0.053990, 0.014872] | 0.125400 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.556712 | 0.565017 | 0.008305 | [-0.045077, 0.062570] | 0.622700 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### nn_roberta_vs_bert_seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.530793 | 0.470364 | 0.060429 | [-0.004466, 0.120028] | 0.966500 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.777253 | 0.877305 | 0.100053 | [0.026902, 0.180953] | 0.997100 | 10000/10000 | a_better |
| ModAvg | mae | 0.602338 | 0.663386 | 0.061048 | [0.005538, 0.127031] | 0.985200 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.630504 | 0.630161 | -0.000343 | [-0.035186, 0.034965] | 0.488400 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.623129 | 0.676088 | 0.052959 | [-0.001396, 0.114783] | 0.970700 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.564788 | 0.596699 | -0.031911 | [-0.130380, 0.055422] | 0.264000 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.725570 | 0.731982 | 0.006412 | [-0.092444, 0.116099] | 0.525300 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.545206 | 0.562244 | 0.017038 | [-0.043434, 0.081450] | 0.702600 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.606476 | 0.585105 | -0.021370 | [-0.055855, 0.012068] | 0.108600 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.550233 | 0.558098 | 0.007865 | [-0.047600, 0.065752] | 0.608800 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_b2_vs_b0_seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.484156 | NA | NA | NA | NA | 0/10000 | undefined |
| Avg | rmse | 0.918190 | 1.084861 | 0.166671 | [0.006730, 0.357654] | 0.979600 | 10000/10000 | a_better |
| Avg | mae | 0.745761 | 0.903942 | 0.158181 | [0.011289, 0.331673] | 0.984600 | 10000/10000 | a_better |
| Avg | delta_mae | 0.734305 | 0.787848 | 0.053542 | [-0.032141, 0.154581] | 0.873700 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.762649 | 0.917110 | 0.154460 | [0.011380, 0.322728] | 0.984400 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_b2_vs_b0_seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.483833 | NA | NA | NA | NA | 0/10000 | undefined |
| Avg | rmse | 0.916846 | 1.084861 | 0.168015 | [-0.022654, 0.368378] | 0.955000 | 10000/10000 | not_distinguished |
| Avg | mae | 0.739349 | 0.903942 | 0.164593 | [-0.000039, 0.340353] | 0.974900 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.758433 | 0.787848 | 0.029415 | [-0.067511, 0.136278] | 0.706000 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.747138 | 0.917110 | 0.169972 | [0.004630, 0.346458] | 0.977800 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_b2_vs_b1_fixed_seeds42_43_44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.497219 | 0.363203 | 0.134016 | [-0.026968, 0.300821] | 0.951900 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.915615 | 1.029935 | 0.114320 | [0.002681, 0.227231] | 0.977900 | 10000/10000 | a_better |
| Avg | mae | 0.742647 | 0.834764 | 0.092117 | [-0.008950, 0.200794] | 0.963700 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.754089 | 0.787848 | 0.033758 | [-0.046313, 0.127360] | 0.775200 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.753785 | 0.850460 | 0.096674 | [-0.002191, 0.201959] | 0.972900 | 10000/10000 | not_distinguished |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_b2_vs_b1_seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.484156 | 0.387013 | 0.097143 | [-0.089340, 0.317795] | 0.833900 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.918190 | 1.023435 | 0.105244 | [-0.018332, 0.229489] | 0.952100 | 10000/10000 | not_distinguished |
| Avg | mae | 0.745761 | 0.826412 | 0.080651 | [-0.032360, 0.198683] | 0.915200 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.734305 | 0.787848 | 0.053542 | [-0.032141, 0.154581] | 0.873700 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.762649 | 0.836262 | 0.073612 | [-0.041770, 0.193046] | 0.891100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_b2_vs_b1_seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.523668 | 0.346256 | 0.177412 | [-0.024913, 0.377289] | 0.958700 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.911808 | 1.029545 | 0.117736 | [0.010516, 0.224381] | 0.984600 | 10000/10000 | a_better |
| Avg | mae | 0.742831 | 0.833610 | 0.090779 | [-0.002419, 0.198412] | 0.970600 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.769529 | 0.787848 | 0.018318 | [-0.056665, 0.101335] | 0.664000 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.751569 | 0.853073 | 0.101504 | [0.005441, 0.207309] | 0.982400 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_b2_vs_b1_seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.483833 | 0.356340 | 0.127493 | [-0.046089, 0.290859] | 0.934100 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.916846 | 1.036826 | 0.119980 | [-0.010381, 0.252752] | 0.964200 | 10000/10000 | not_distinguished |
| Avg | mae | 0.739349 | 0.844270 | 0.104921 | [-0.012724, 0.224785] | 0.960600 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.758433 | 0.787848 | 0.029415 | [-0.067511, 0.136278] | 0.706000 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.747138 | 0.862045 | 0.114907 | [-0.000833, 0.232200] | 0.974100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_roberta_vs_bert_fixed_seeds42_43_44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.527201 | 0.497219 | 0.029982 | [-0.046600, 0.125592] | 0.728900 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.946818 | 0.915615 | -0.031203 | [-0.094950, 0.029858] | 0.167400 | 10000/10000 | not_distinguished |
| Avg | mae | 0.756772 | 0.742647 | -0.014125 | [-0.064449, 0.039461] | 0.303600 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.790656 | 0.754089 | -0.036567 | [-0.096143, 0.018461] | 0.105300 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.764099 | 0.753785 | -0.010314 | [-0.060420, 0.041768] | 0.352000 | 10000/10000 | not_distinguished |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_roberta_vs_bert_seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.533322 | 0.484156 | 0.049166 | [-0.081943, 0.199493] | 0.750600 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.966377 | 0.918190 | -0.048187 | [-0.164753, 0.062357] | 0.212200 | 10000/10000 | not_distinguished |
| Avg | mae | 0.752506 | 0.745761 | -0.006745 | [-0.096433, 0.082284] | 0.449700 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.805826 | 0.734305 | -0.071521 | [-0.172480, 0.016307] | 0.058900 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.765169 | 0.762649 | -0.002519 | [-0.093399, 0.086877] | 0.484600 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_roberta_vs_bert_seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.515602 | 0.523668 | -0.008066 | [-0.106949, 0.103457] | 0.421500 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.977506 | 0.911808 | -0.065698 | [-0.145915, 0.017343] | 0.062100 | 10000/10000 | not_distinguished |
| Avg | mae | 0.788401 | 0.742831 | -0.045570 | [-0.119774, 0.023972] | 0.107000 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.769511 | 0.769529 | 0.000018 | [-0.070280, 0.070119] | 0.498600 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.792917 | 0.751569 | -0.041348 | [-0.114691, 0.025898] | 0.123300 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### pv_roberta_vs_bert_seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.532678 | 0.483833 | 0.048845 | [-0.048522, 0.160647] | 0.801300 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.896571 | 0.916846 | 0.020275 | [-0.051797, 0.093906] | 0.696900 | 10000/10000 | not_distinguished |
| Avg | mae | 0.729411 | 0.739349 | 0.009939 | [-0.057352, 0.080936] | 0.605100 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.796631 | 0.758433 | -0.038198 | [-0.094533, 0.019486] | 0.099800 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.734213 | 0.747138 | 0.012925 | [-0.058872, 0.089620] | 0.627200 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

## Parity PV42 thật

`mae_macro` gain=0.073612237085; CI95=[-0.04177016965193754, 0.19304610073964198]. Khớp comparator cũ trong1e-12, cùng10.000 draws/RNG42.
Comparator cũ cân đều expression. Row MAE là metric khác, không ép hai CI thành một.

## Trạng thái bàn giao

Đủ số liệu B2–B1 NN/PV từng seed và pooled, B2–B0 các seed, selector NN43/44, B3 NN42, RoBERTa–BERT NN/PV từng seed và pooled.
Chưa PR, peer review của Đạt hoặc merge công cụ vào main. Không thay recipe sau phân tích exploratory.
Nguồn và nhận xét: [report Cương](Cuong.md).
