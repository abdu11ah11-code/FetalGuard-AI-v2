# Recalibration of binary models (fitted on development out-of-fold predictions only)

Pooled = all rows (development rows cross-fitted, test rows from a calibrator fitted on all development rows).
ECE: 8 equal-count bins for CTU-UHB, 10 for JNU-CTG. Platt scaling keeps the ROC-AUC unchanged.

## CTU-UHB pH < 7.05 (552 deliveries, 40 acidaemic)

| Model | Mean predicted, raw (observed) | Pooled ECE raw | Platt | Isotonic | Test ECE raw | Platt | Isotonic | Test Brier raw | Platt |
|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.270 (0.072) | 0.219 | 0.026 | 0.028 | 0.224 | 0.032 | 0.056 | 0.154 | 0.065 |
| SVM | 0.302 (0.072) | 0.229 | 0.035 | 0.020 | 0.231 | 0.030 | 0.050 | 0.116 | 0.062 |
| RandomForest | 0.150 (0.072) | 0.077 | 0.023 | 0.018 | 0.101 | 0.054 | 0.045 | 0.070 | 0.059 |
| XGBoost | 0.114 (0.072) | 0.071 | 0.025 | 0.018 | 0.095 | 0.055 | 0.048 | 0.094 | 0.061 |
| LightGBM | 0.130 (0.072) | 0.063 | 0.021 | 0.012 | 0.090 | 0.055 | 0.047 | 0.082 | 0.060 |
| CNN1D | 0.376 (0.072) | 0.304 | 0.018 | 0.039 | 0.305 | 0.059 | 0.050 | 0.152 | 0.062 |
| CNN-LSTM | 0.445 (0.072) | 0.372 | 0.011 | 0.017 | 0.380 | 0.052 | 0.033 | 0.204 | 0.059 |
| Transformer | 0.386 (0.072) | 0.314 | 0.016 | 0.028 | 0.324 | 0.065 | 0.058 | 0.168 | 0.058 |
| MultimodalCNN | 0.464 (0.072) | 0.392 | 0.021 | 0.033 | 0.395 | 0.061 | 0.059 | 0.216 | 0.062 |
| supervised-linear-probe | 0.215 (0.072) | 0.154 | 0.011 | 0.019 | 0.162 | 0.035 | 0.031 | 0.113 | 0.061 |
| supervised-fine-tune | 0.411 (0.072) | 0.339 | 0.020 | 0.029 | 0.346 | 0.084 | 0.053 | 0.179 | 0.065 |
| ssl-linear-probe | 0.187 (0.072) | 0.119 | 0.023 | 0.017 | 0.116 | 0.056 | 0.049 | 0.069 | 0.050 |
| ssl-fine-tune | 0.414 (0.072) | 0.342 | 0.041 | 0.032 | 0.358 | 0.069 | 0.062 | 0.183 | 0.057 |

## JNU-CTG Normal / Abnormal

| Model | Mean predicted, raw (observed) | Pooled ECE raw | Platt | Isotonic | Test ECE raw | Platt | Isotonic | Test Brier raw | Platt |
|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.516 (0.538) | 0.025 | 0.011 | 0.006 | 0.026 | 0.020 | 0.011 | 0.148 | 0.147 |
| SVM | 0.516 (0.538) | 0.053 | 0.015 | 0.005 | 0.055 | 0.023 | 0.016 | 0.150 | 0.147 |
| RandomForest | 0.524 (0.538) | 0.015 | 0.007 | 0.007 | 0.018 | 0.017 | 0.017 | 0.153 | 0.153 |
| XGBoost | 0.520 (0.538) | 0.019 | 0.007 | 0.006 | 0.021 | 0.012 | 0.015 | 0.150 | 0.149 |
| LightGBM | 0.519 (0.538) | 0.024 | 0.010 | 0.008 | 0.025 | 0.017 | 0.018 | 0.149 | 0.148 |
| CNN1D | 0.464 (0.538) | 0.074 | 0.006 | 0.006 | 0.069 | 0.018 | 0.013 | 0.136 | 0.129 |
| CNN-LSTM | 0.496 (0.538) | 0.045 | 0.011 | 0.005 | 0.036 | 0.020 | 0.024 | 0.133 | 0.131 |
| Transformer | 0.502 (0.538) | 0.040 | 0.009 | 0.003 | 0.030 | 0.014 | 0.016 | 0.142 | 0.141 |
| MultimodalCNN | 0.453 (0.538) | 0.085 | 0.011 | 0.009 | 0.081 | 0.022 | 0.019 | 0.139 | 0.130 |
