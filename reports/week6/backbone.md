# Week6 — so backbone B2

Protocol: `week6-cuong-backbone-v2-dat-split`; chỉ dùng split đã khóa trong protocol, không lấy giao ID.
Scope: User-authorized Dat bundle NN504/PV231; canonical main NN505/PV236 excluded. Team plan still specifies NN505/PV236; user selected NN504/PV231 for this branch analysis. No claim that group recipe or plan has been approved/changed.
Người dùng chọn dataset Đạt ngày17/12/2026; không trộn số liệu canonical505/236 vào bảng này.
Quy tắc ghi trước phép tính CI mới: Spearman dương mọi output/mọi seed; pooled CI dương ít nhất một output; không có RMSE CI hoàn toàn âm.
Diễn giải NN bảo thủ theo từng output cần nhóm review. Đây không phải preregistration trước mọi kết quả: reports tuần5 đã được đọc.
Bootstrap 10,000 draws/RNG42, conditional on fixed fitted seeds; exploratory/unadjusted.
Không ghi recipe_final.md hoặc xác nhận thời điểm chạy trước hạn GPU. Giữ internal test đóng.

## Đầu vào

| Task | Backbone | Seed | Trạng thái |
|---|---|---:|---|
| NN | BERT | 42 | validated |
| NN | BERT | 43 | validated |
| NN | BERT | 44 | validated |
| NN | RoBERTa | 42 | validated |
| NN | RoBERTa | 43 | validated |
| NN | RoBERTa | 44 | validated |
| NN | DeBERTaV3 | 42 | validated |
| NN | DeBERTaV3 | 43 | validated |
| NN | DeBERTaV3 | 44 | validated |
| PV | BERT | 42 | validated |
| PV | BERT | 43 | validated |
| PV | BERT | 44 | validated |
| PV | RoBERTa | 42 | validated |
| PV | RoBERTa | 43 | validated |
| PV | RoBERTa | 44 | validated |
| PV | DeBERTaV3 | 42 | validated |
| PV | DeBERTaV3 | 43 | validated |
| PV | DeBERTaV3 | 44 | validated |

## Mean dev Spearman và sample SD qua training seeds

| Task | Backbone | Output | Mean | Sample SD | Seeds |
|---|---|---|---:|---:|---|
| NN | BERT | ModAvg | 0.467589 | 0.036405 | 42,43,44 |
| NN | BERT | HeadAvg | 0.581568 | 0.025623 | 42,43,44 |
| NN | RoBERTa | ModAvg | 0.510119 | 0.017929 | 42,43,44 |
| NN | RoBERTa | HeadAvg | 0.549221 | 0.024939 | 42,43,44 |
| NN | DeBERTaV3 | ModAvg | 0.532881 | 0.004962 | 42,43,44 |
| NN | DeBERTaV3 | HeadAvg | 0.667638 | 0.010278 | 42,43,44 |
| PV | BERT | Avg | 0.497219 | 0.022906 | 42,43,44 |
| PV | RoBERTa | Avg | 0.527201 | 0.010050 | 42,43,44 |
| PV | DeBERTaV3 | Avg | 0.609294 | 0.042007 | 42,43,44 |

## Đề xuất theo dữ liệu đã xác minh

| Task | Candidate | Dương mọi output/seed | CI Spearman dương | Bootstrap đầy đủ | RMSE harm | Đạt |
|---|---|---|---|---|---|---|
| NN | RoBERTa | False | False | True | False | False |
| NN | DeBERTaV3 | True | True | True | False | True |
| PV | RoBERTa | False | False | True | False | False |
| PV | DeBERTaV3 | True | False | True | False | False |

- NN: **DeBERTaV3** — `candidate_passes_and_has_highest_mean_spearman`. Đây là đề xuất, chưa phải recipe được nhóm phê duyệt.
- PV: **BERT** — `no_eligible_candidate_or_insufficient_evidence`. Đây là đề xuất, chưa phải recipe được nhóm phê duyệt.

## Bảng từng seed và CI gộp

### NN RoBERTa–BERT

Seed42:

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

Seed43:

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

Seed44:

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

Pooled (chỉ các seeds đã có; thiếu3 seed không đủ điều kiện đổi backbone):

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

### NN DeBERTaV3–BERT

Seed42:

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.527943 | 0.502527 | 0.025415 | [-0.064646, 0.109006] | 0.705100 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.742090 | 0.974336 | 0.232246 | [0.127768, 0.339881] | 1.000000 | 10000/10000 | a_better |
| ModAvg | mae | 0.565337 | 0.721061 | 0.155725 | [0.074845, 0.247903] | 1.000000 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.623364 | 0.601555 | -0.021809 | [-0.057800, 0.014716] | 0.119700 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.582797 | 0.731072 | 0.148275 | [0.067021, 0.238075] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.669792 | 0.551984 | 0.117808 | [0.045850, 0.194301] | 0.999700 | 10000/10000 | a_better |
| HeadAvg | rmse | 0.662870 | 0.807888 | 0.145018 | [0.030836, 0.289775] | 0.997200 | 10000/10000 | a_better |
| HeadAvg | mae | 0.496487 | 0.601977 | 0.105490 | [0.039745, 0.190543] | 0.999500 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.614637 | 0.600628 | -0.014009 | [-0.051233, 0.021388] | 0.224600 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.501228 | 0.600053 | 0.098825 | [0.039970, 0.170285] | 0.999900 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

Seed43:

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.537867 | 0.429876 | 0.107991 | [0.016669, 0.211451] | 0.990000 | 10000/10000 | a_better |
| ModAvg | rmse | 0.787609 | 0.933840 | 0.146231 | [0.081426, 0.217495] | 1.000000 | 10000/10000 | a_better |
| ModAvg | mae | 0.606114 | 0.717989 | 0.111875 | [0.056266, 0.174418] | 1.000000 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.640755 | 0.622873 | -0.017882 | [-0.055080, 0.019255] | 0.173500 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.622446 | 0.729848 | 0.107402 | [0.048535, 0.170899] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.676669 | 0.596022 | 0.080647 | [0.014295, 0.155487] | 0.993300 | 10000/10000 | a_better |
| HeadAvg | rmse | 0.637575 | 0.729224 | 0.091649 | [0.004181, 0.193121] | 0.982200 | 10000/10000 | a_better |
| HeadAvg | mae | 0.485737 | 0.565391 | 0.079654 | [0.021411, 0.146682] | 0.997300 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.605813 | 0.564201 | -0.041612 | [-0.084582, -0.000067] | 0.024700 | 10000/10000 | b_better |
| HeadAvg | mae_macro | 0.489722 | 0.565017 | 0.075295 | [0.015043, 0.143039] | 0.992400 | 10000/10000 | a_better |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

Seed44:

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.532832 | 0.470364 | 0.062467 | [-0.032446, 0.147629] | 0.908600 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.757361 | 0.877305 | 0.119944 | [0.032063, 0.214270] | 0.997900 | 10000/10000 | a_better |
| ModAvg | mae | 0.576623 | 0.663386 | 0.086763 | [0.021129, 0.161520] | 0.996500 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.612022 | 0.630161 | 0.018139 | [-0.025578, 0.062169] | 0.794800 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.595219 | 0.676088 | 0.080869 | [0.015935, 0.153983] | 0.992200 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.656454 | 0.596699 | 0.059755 | [-0.004515, 0.123964] | 0.965500 | 10000/10000 | not_distinguished |
| HeadAvg | rmse | 0.666140 | 0.731982 | 0.065842 | [-0.013967, 0.157230] | 0.934200 | 10000/10000 | not_distinguished |
| HeadAvg | mae | 0.508924 | 0.562244 | 0.053320 | [-0.002177, 0.114919] | 0.970300 | 10000/10000 | not_distinguished |
| HeadAvg | delta_mae | 0.611631 | 0.585105 | -0.026526 | [-0.062812, 0.011944] | 0.083500 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.509934 | 0.558098 | 0.048164 | [-0.008791, 0.108268] | 0.951200 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

Pooled (chỉ các seeds đã có; thiếu3 seed không đủ điều kiện đổi backbone):

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| ModAvg | spearman | 0.532881 | 0.467589 | 0.065291 | [-0.004857, 0.129926] | 0.966900 | 10000/10000 | not_distinguished |
| ModAvg | rmse | 0.762353 | 0.928494 | 0.166140 | [0.091010, 0.248137] | 1.000000 | 10000/10000 | a_better |
| ModAvg | mae | 0.582691 | 0.700812 | 0.118121 | [0.059615, 0.187052] | 1.000000 | 10000/10000 | a_better |
| ModAvg | delta_mae | 0.625380 | 0.618196 | -0.007184 | [-0.039151, 0.024736] | 0.332000 | 10000/10000 | not_distinguished |
| ModAvg | mae_macro | 0.600154 | 0.712336 | 0.112182 | [0.052086, 0.180736] | 1.000000 | 10000/10000 | a_better |
| HeadAvg | spearman | 0.667638 | 0.581568 | 0.086070 | [0.033592, 0.138773] | 0.999700 | 10000/10000 | a_better |
| HeadAvg | rmse | 0.655528 | 0.756364 | 0.100836 | [0.015082, 0.208606] | 0.993700 | 10000/10000 | a_better |
| HeadAvg | mae | 0.497049 | 0.576537 | 0.079488 | [0.028294, 0.144788] | 0.999400 | 10000/10000 | a_better |
| HeadAvg | delta_mae | 0.610694 | 0.583311 | -0.027382 | [-0.059770, 0.004460] | 0.049900 | 10000/10000 | not_distinguished |
| HeadAvg | mae_macro | 0.500295 | 0.574389 | 0.074095 | [0.024430, 0.131573] | 0.999100 | 10000/10000 | a_better |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

### PV RoBERTa–BERT

Seed42:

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

Seed43:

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

Seed44:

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

Pooled (chỉ các seeds đã có; thiếu3 seed không đủ điều kiện đổi backbone):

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

### PV DeBERTaV3–BERT

Seed42:

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.609558 | 0.484156 | 0.125402 | [-0.045351, 0.341220] | 0.918500 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.848784 | 0.918190 | 0.069407 | [-0.047243, 0.185213] | 0.876200 | 10000/10000 | not_distinguished |
| Avg | mae | 0.678409 | 0.745761 | 0.067352 | [-0.029891, 0.165348] | 0.913000 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.712355 | 0.734305 | 0.021951 | [-0.048149, 0.092650] | 0.729400 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.680761 | 0.762649 | 0.081888 | [-0.018180, 0.183998] | 0.945100 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

Seed43:

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.567157 | 0.523668 | 0.043488 | [-0.054589, 0.160422] | 0.828500 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.889577 | 0.911808 | 0.022231 | [-0.063564, 0.100132] | 0.704800 | 10000/10000 | not_distinguished |
| Avg | mae | 0.716269 | 0.742831 | 0.026561 | [-0.058243, 0.104852] | 0.745800 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.728619 | 0.769529 | 0.040910 | [-0.035397, 0.110635] | 0.860900 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.724023 | 0.751569 | 0.027545 | [-0.057710, 0.108005] | 0.745300 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

Seed44:

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.651169 | 0.483833 | 0.167336 | [-0.008646, 0.382762] | 0.967300 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.837950 | 0.916846 | 0.078896 | [-0.037698, 0.190939] | 0.906700 | 10000/10000 | not_distinguished |
| Avg | mae | 0.660877 | 0.739349 | 0.078472 | [-0.014152, 0.173713] | 0.949400 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.724231 | 0.758433 | 0.034202 | [-0.040370, 0.113785] | 0.804400 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.673469 | 0.747138 | 0.073669 | [-0.020817, 0.170008] | 0.935500 | 10000/10000 | not_distinguished |

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

Pooled (chỉ các seeds đã có; thiếu3 seed không đủ điều kiện đổi backbone):

Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.

| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |
|---|---|---:|---:|---:|---|---:|---|---|
| Avg | spearman | 0.609294 | 0.497219 | 0.112075 | [-0.018996, 0.270835] | 0.954700 | 10000/10000 | not_distinguished |
| Avg | rmse | 0.858770 | 0.915615 | 0.056845 | [-0.031681, 0.139275] | 0.901600 | 10000/10000 | not_distinguished |
| Avg | mae | 0.685185 | 0.742647 | 0.057462 | [-0.016113, 0.127648] | 0.940000 | 10000/10000 | not_distinguished |
| Avg | delta_mae | 0.721735 | 0.754089 | 0.032354 | [-0.029710, 0.094319] | 0.845600 | 10000/10000 | not_distinguished |
| Avg | mae_macro | 0.692751 | 0.753785 | 0.061034 | [-0.012793, 0.133129] | 0.948100 | 10000/10000 | not_distinguished |

Fixed fitted seeds: [42, 43, 44]. Pooled CI covers expression sampling, not future-training uncertainty.

`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.
Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.

## Blockers

- Đã loại 0 file không đủ contract; chi tiết filename/reason ở STATUS.json (local).
- Chỉ dùng source/version và manifest thuộc scope người dùng đã chọn trong protocol; không trộn hai split.
- Dataset version1 là bằng chứng nguồn; saved notebook versions chưa có đầy đủ, không suy đoán URL hoặc ngày train.
- Rule không tự chứng nhận hạn chạy GPU hoặc PR/review; không gia hạn deadline thay nhóm.

Tóm tắt bàn giao: [Cuong.md](Cuong.md).
