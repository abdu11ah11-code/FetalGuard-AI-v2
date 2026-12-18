# CTU-UHB robustness: all 552 deliveries instead of 8 test positives

The step 1-4 CTU-UHB test set has 111 deliveries but only 8 acidaemic (pH < 7.05), so one
misranked baby moves the test ROC-AUC by several points. The analyses below use every delivery.

## A. Pooled out-of-sample predictions (n = 552, 40 acidaemic)

Development out-of-fold predictions (441) + test predictions (111) of the saved models; no refitting.
DeLong p = paired two-sided test on the same 552 deliveries. ECE = expected calibration error (8 equal-count bins).

| Model | Pooled ROC-AUC (95 % CI) | Test-only AUC (8 pos.) | PR-AUC | Sens. at 15 % FPR | vs XGBoost: diff (p) | vs CNN1D: diff (p) | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| LogReg | 0.640 (0.543-0.737) | 0.658 | 0.229 | 0.325 | -0.121 (0.02) | -0.061 (0.32) | 0.173 | 0.219 |
| SVM | 0.703 (0.631-0.775) | 0.638 | 0.150 | 0.200 | -0.058 (0.14) | +0.002 (0.97) | 0.119 | 0.229 |
| RandomForest | 0.735 (0.658-0.813) | 0.851 | 0.168 | 0.400 | -0.026 (0.34) | +0.035 (0.47) | 0.076 | 0.077 |
| XGBoost | 0.761 (0.692-0.830) | 0.850 | 0.176 | 0.500 | - | +0.060 (0.18) | 0.091 | 0.071 |
| LightGBM | 0.754 (0.677-0.832) | 0.850 | 0.178 | 0.450 | -0.006 (0.78) | +0.054 (0.21) | 0.084 | 0.063 |
| LightGBM+quality | 0.758 (0.695-0.821) | 0.808 | 0.165 | 0.350 | -0.003 (0.90) | +0.057 (0.15) | 0.079 | 0.054 |
| CNN1D | 0.700 (0.619-0.782) | 0.842 | 0.154 | 0.375 | -0.060 (0.18) | - | 0.171 | 0.304 |
| CNN-LSTM | 0.751 (0.676-0.826) | 0.843 | 0.221 | 0.450 | -0.010 (0.80) | +0.050 (0.17) | 0.205 | 0.372 |
| Transformer | 0.771 (0.691-0.851) | 0.808 | 0.240 | 0.500 | +0.010 (0.81) | +0.071 (0.05) | 0.168 | 0.314 |
| MultimodalCNN | 0.702 (0.615-0.789) | 0.850 | 0.192 | 0.450 | -0.059 (0.27) | +0.001 (0.97) | 0.219 | 0.392 |
| supervised-linear-probe | 0.704 (0.617-0.790) | 0.760 | 0.188 | 0.425 | -0.057 (0.18) | +0.003 (0.95) | 0.120 | 0.154 |
| supervised-fine-tune | 0.606 (0.513-0.698) | 0.879 | 0.145 | 0.250 | -0.155 (0.00) | -0.095 (0.05) | 0.188 | 0.339 |
| ssl-linear-probe | 0.813 (0.742-0.885) | 0.951 | 0.339 | 0.625 | +0.053 (0.16) | +0.113 (0.01) | 0.096 | 0.119 |
| ssl-fine-tune | 0.758 (0.674-0.841) | 0.915 | 0.215 | 0.475 | -0.003 (0.95) | +0.057 (0.13) | 0.183 | 0.342 |

### ROC-AUC by last-30-min signal quality (pooled predictions)

Group sizes (acidaemic / all): good 11 / 251, acceptable 10 / 197, poor 19 / 104.

| Model | good | acceptable | poor | good + acceptable |
|---|---|---|---|---|
| LogReg | 0.666 | 0.536 | 0.598 | 0.599 |
| SVM | 0.680 | 0.661 | 0.621 | 0.676 |
| RandomForest | 0.789 | 0.691 | 0.584 | 0.740 |
| XGBoost | 0.711 | 0.824 | 0.629 | 0.762 |
| LightGBM | 0.712 | 0.779 | 0.608 | 0.739 |
| LightGBM+quality | 0.785 | 0.732 | 0.555 | 0.756 |
| CNN1D | 0.654 | 0.632 | 0.651 | 0.647 |
| CNN-LSTM | 0.711 | 0.726 | 0.659 | 0.719 |
| Transformer | 0.610 | 0.798 | 0.736 | 0.698 |
| MultimodalCNN | 0.730 | 0.522 | 0.641 | 0.635 |
| supervised-linear-probe | 0.599 | 0.700 | 0.673 | 0.640 |
| supervised-fine-tune | 0.474 | 0.576 | 0.664 | 0.522 |
| ssl-linear-probe | 0.802 | 0.851 | 0.697 | 0.823 |
| ssl-fine-tune | 0.647 | 0.786 | 0.690 | 0.716 |

## B / C. Repeated nested cross-validation of feature models (n = 552, 5 x 5-fold)

Tuning (Optuna TPE, 15 trials, inner 3-fold CV) runs inside every outer training fold, so no
outer-fold record is ever used for tuning. Mean over repeats; DeLong test on repeat-averaged predictions.

| Model | Features | ROC-AUC mean ± SD over repeats | 95 % CI (DeLong) | Single-fold range | PR-AUC | Sens. at 15 % FPR | vs XGBoost: diff (p) | ECE |
|---|---|---|---|---|---|---|---|---|
| LogReg | figo | 0.622 ± 0.032 | 0.527-0.730 | 0.41-0.93 | 0.224 | 0.331 | -0.091 (0.10) | 0.249 |
| RandomForest | figo | 0.695 ± 0.028 | 0.627-0.791 | 0.54-0.84 | 0.154 | 0.345 | -0.011 (0.74) | 0.068 |
| XGBoost | figo | 0.712 ± 0.024 | 0.634-0.806 | 0.50-0.88 | 0.162 | 0.455 | - | 0.069 |
| LightGBM | figo | 0.672 ± 0.017 | 0.625-0.798 | 0.54-0.85 | 0.148 | 0.395 | -0.008 (0.80) | 0.051 |
| LightGBM+quality | figo+quality | 0.664 ± 0.036 | 0.635-0.796 | 0.50-0.86 | 0.146 | 0.350 | -0.005 (0.87) | 0.052 |
| Quality only (LogReg) | quality | 0.632 ± 0.015 | 0.501-0.717 | 0.41-0.83 | 0.129 | 0.375 | -0.111 (0.05) | 0.399 |
