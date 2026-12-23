# Tuần 7 — bảng development B0/B1/B2

**Phạm vi:** NN dev504 (DeBERTa-v3); PV dev231 (BERT); nguồn `minhdat27/cosense-data`. Đây là phân tích dev; bảng không xác nhận final runs hoặc điểm internal test.

B1/B2: mean ± sample SD (`ddof=1`) qua seeds42/43/44. B0 fit duy nhất từ train IDs; error là point estimate, SD không áp dụng; Spearman undefined ghi NA.

| Task/output | Model | Rows / expressions | Spearman | RMSE | MAE | Delta MAE |
|---|---|---|---:|---:|---:|---:|
| NN/HeadAvg | B0 | 504 / 67 | NA | 0.9336 | 0.7355 | 0.5461 |
| NN/ModAvg | B0 | 504 / 67 | NA | 0.9376 | 0.7178 | 0.5852 |
| NN/HeadAvg | B1 | 504 / 67 | 0.604241 ± 0.011860 | 0.735541 ± 0.045643 | 0.549205 ± 0.023431 | 0.546115 ± 0.000000 |
| NN/ModAvg | B1 | 504 / 67 | 0.545119 ± 0.021210 | 0.801596 ± 0.067962 | 0.611437 ± 0.050638 | 0.585234 ± 0.000000 |
| NN/HeadAvg | B2 | 504 / 67 | 0.667638 ± 0.010278 | 0.655528 ± 0.015634 | 0.497049 ± 0.011604 | 0.610694 ± 0.004486 |
| NN/ModAvg | B2 | 504 / 67 | 0.532881 ± 0.004962 | 0.762353 ± 0.023167 | 0.582691 ± 0.021055 | 0.625380 ± 0.014472 |
| PV/Avg | B0 | 231 / 24 | NA | 1.0849 | 0.9039 | 0.7878 |
| PV/Avg | B1 | 231 / 24 | 0.363203 ± 0.021228 | 1.029935 ± 0.006704 | 0.834764 ± 0.008985 | 0.787848 ± 0.000000 |
| PV/Avg | B2 | 231 / 24 | 0.497219 ± 0.022906 | 0.915615 ± 0.003364 | 0.742647 ± 0.003210 | 0.754089 ± 0.018009 |

CI: paired expression bootstrap10,000 draws/RNG42; percentile95, exploratory/unadjusted, conditional trên fitted seeds. Hiệu dương=B2 tốt hơn. Delta MAE cân đều expression; row MAE và macro-MAE là hai metric riêng.

## B2 so với B1

### NN seed42

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.527943 | 0.545822 | -0.017880 | [-0.074820, 0.043091] | 0.292400 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.742090 | 0.776020 | 0.033930 | [-0.021276, 0.091678] | 0.873700 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.565337 | 0.589519 | 0.024183 | [-0.018333, 0.068883] | 0.862100 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.623364 | 0.585234 | -0.038130 | [-0.073401, -0.003369] | 0.015800 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.582797 | 0.603472 | 0.020675 | [-0.030288, 0.076667] | 0.773100 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.669792 | 0.617209 | 0.052583 | [-0.022688, 0.139449] | 0.906300 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.662870 | 0.693023 | 0.030153 | [-0.026044, 0.084637] | 0.849300 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.496487 | 0.526278 | 0.029791 | [-0.017382, 0.076646] | 0.886300 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.614637 | 0.546115 | -0.068522 | [-0.114813, -0.025706] | 0.000800 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.501228 | 0.518282 | 0.017054 | [-0.029119, 0.061905] | 0.768100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### NN seed43

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.537867 | 0.565968 | -0.028101 | [-0.094656, 0.040590] | 0.217600 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.787609 | 0.750133 | -0.037476 | [-0.088046, 0.012971] | 0.074200 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.606114 | 0.575451 | -0.030663 | [-0.070910, 0.009141] | 0.063600 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.640755 | 0.585234 | -0.055521 | [-0.092857, -0.019876] | 0.001000 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.622446 | 0.578962 | -0.043484 | [-0.083571, -0.003696] | 0.014200 | 10000/10000 | b_better |
| HeadAvg | spearman | 0.676669 | 0.601565 | 0.075104 | [0.002639, 0.165468] | 0.980000 | 10000/10000 | a_better |
| HeadAvg | rmse | 0.637575 | 0.729829 | 0.092254 | [0.017753, 0.165336] | 0.993400 | 10000/10000 | a_better |
| HeadAvg | mae | 0.485737 | 0.548229 | 0.062492 | [0.008246, 0.121679] | 0.989300 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.605813 | 0.546115 | -0.059698 | [-0.107319, -0.014251] | 0.003500 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.489722 | 0.535766 | 0.046044 | [-0.004430, 0.098752] | 0.961900 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### NN seed44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.532832 | 0.523566 | 0.009266 | [-0.055584, 0.076481] | 0.631700 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.757361 | 0.878635 | 0.121274 | [0.064107, 0.179006] | 1.000000 | 10000/10000 | a_better |
| ModAvg | mae | 0.576623 | 0.669342 | 0.092719 | [0.037113, 0.147683] | 0.999300 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.612022 | 0.585234 | -0.026788 | [-0.061642, 0.008959] | 0.065800 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.595219 | 0.672054 | 0.076836 | [0.013138, 0.139876] | 0.990300 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.656454 | 0.593947 | 0.062507 | [-0.005735, 0.142473] | 0.963600 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.666140 | 0.783771 | 0.117631 | [0.033056, 0.203495] | 0.998300 | 10000/10000 | a_better |
| HeadAvg | mae | 0.508924 | 0.573109 | 0.064185 | [0.010188, 0.126732] | 0.991300 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.611631 | 0.546115 | -0.065516 | [-0.109067, -0.022808] | 0.001000 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.509934 | 0.572927 | 0.062994 | [0.007507, 0.128308] | 0.989500 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### NN pooled42/43/44

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.532881 | 0.545119 | -0.012238 | [-0.059820, 0.038890] | 0.329400 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.762353 | 0.801596 | 0.039242 | [-0.003821, 0.083712] | 0.961400 | 10000/10000 | not_distinguished |
| ModAvg | mae | 0.582691 | 0.611437 | 0.028746 | [-0.007344, 0.065802] | 0.941300 | 10000/10000 | not_distinguished |
| ModAvg | delta_mae | 0.625380 | 0.585234 | -0.040147 | [-0.071577, -0.009379] | 0.004300 | 10000/10000 | b_better |
| ModAvg | mae_macro | 0.600154 | 0.618163 | 0.018009 | [-0.024553, 0.062041] | 0.799300 | 10000/10000 | not_distinguished |
| HeadAvg | spearman | 0.667638 | 0.604241 | 0.063398 | [0.003430, 0.135411] | 0.982100 | 10000/10000 | a_better |
| HeadAvg | rmse | 0.655528 | 0.735541 | 0.080013 | [0.019304, 0.139679] | 0.996800 | 10000/10000 | a_better |
| HeadAvg | mae | 0.497049 | 0.549205 | 0.052156 | [0.007819, 0.099829] | 0.991000 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.610694 | 0.546115 | -0.064578 | [-0.106417, -0.024735] | 0.000600 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.500295 | 0.542325 | 0.042031 | [-0.000112, 0.087975] | 0.974500 | 10000/10000 | not_distinguished |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### PV seed42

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

### PV seed43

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

### PV seed44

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

### PV pooled42/43/44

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

## Nguồn và giới hạn

12 results-only ZIP từ Dataset version1, cùng full manifest, gold/text/config; checkpoint-history linkage và metric recomputation đạt. B0 không fit dev/test.
Thiết kế đã dùng dev để chọn backbone; CI là exploratory. Không chọn lại seed/recipe bằng test.
Recipe/final-run status được ghi riêng trong readiness.json; không suy đoán final-run completion.

Tóm tắt: [Cuong.md](Cuong.md).
