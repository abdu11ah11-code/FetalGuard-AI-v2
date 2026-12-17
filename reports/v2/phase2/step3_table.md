# Phase 2 step 3: deep models on raw traces

CV = grouped 5-fold out-of-fold ROC-AUC on the development set. Test = same held-out test set as step 1 (mean of the 5 fold models), 95 % grouped-bootstrap CI. Threshold = Youden point of the development out-of-fold predictions. Best classical model from step 1 shown for comparison.

## CTU (test n = 111)

| Model | Params | CV ROC-AUC | Test ROC-AUC (CI) | Test PR-AUC | Accuracy | Precision | Recall | Specificity | F1 | Sens. at 15 % FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN1D | 109,185 | 0.664 | 0.842 (0.70-0.96) | 0.407 | 0.838 | 0.250 | 0.625 | 0.854 | 0.357 | 0.625 |
| CNN-LSTM | 110,753 | 0.728 | 0.843 (0.70-0.96) | 0.444 | 0.748 | 0.188 | 0.750 | 0.748 | 0.300 | 0.750 |
| Transformer | 141,825 | 0.761 | 0.808 (0.60-0.96) | 0.320 | 0.703 | 0.179 | 0.875 | 0.689 | 0.298 | 0.625 |
| MultimodalCNN | 105,033 | 0.669 | 0.850 (0.68-0.98) | 0.429 | 0.577 | 0.118 | 0.750 | 0.563 | 0.203 | 0.750 |
| *XGBoost (step 1, features)* | - | 0.738 | 0.850 (0.71-0.95) | 0.275 | - | - | - | - | - | 0.875 |

## JNU (test n = 4154)

| Model | Params | CV ROC-AUC | Test ROC-AUC (CI) | Test PR-AUC | Accuracy | Precision | Recall | Specificity | F1 | Sens. at 15 % FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN1D | 109,185 | 0.890 | 0.898 (0.89-0.91) | 0.920 | 0.813 | 0.855 | 0.786 | 0.844 | 0.819 | 0.778 |
| CNN-LSTM | 110,753 | 0.888 | 0.895 (0.88-0.90) | 0.918 | 0.808 | 0.858 | 0.770 | 0.852 | 0.812 | 0.773 |
| Transformer | 141,825 | 0.879 | 0.879 (0.87-0.89) | 0.904 | 0.795 | 0.831 | 0.776 | 0.817 | 0.803 | 0.748 |
| MultimodalCNN | 105,033 | 0.888 | 0.897 (0.89-0.91) | 0.918 | 0.803 | 0.859 | 0.759 | 0.855 | 0.806 | 0.763 |
| *LogReg (step 1, features)* | - | 0.866 | 0.869 (0.86-0.88) | 0.897 | - | - | - | - | - | 0.727 |
