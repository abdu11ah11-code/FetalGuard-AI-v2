# Phase 2 final results

All models of steps 1-4 plus two ensembles, built from development out-of-fold predictions only. UCI and JNU-CTG: held-out test set, 95 % grouped-bootstrap CI; binary thresholds from the development Youden point. CTU-UHB: pooled 552 deliveries (development out-of-fold + test, Platt-recalibrated as in section IV-F), DeLong CI, paired DeLong test against XGBoost (section IV-F explains why the 8-positive test set alone cannot rank models).

## UCI: Normal / Suspect / Pathological (test n = 425)

| Model | CV bal. acc. | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Bal. acc. (95 % CI) | Pathological recall |
|---|---|---|---|---|---|---|---|
| LogReg | 0.843 | 0.882 | 0.753 | 0.859 | 0.794 | 0.859 (0.69-0.93) | 0.743 |
| SVM | 0.865 | 0.873 | 0.743 | 0.858 | 0.786 | 0.858 (0.70-0.93) | 0.800 |
| RandomForest | 0.851 | 0.885 | 0.763 | 0.907 | 0.817 | 0.907 (0.84-0.96) | 0.914 |
| XGBoost | 0.882 | 0.927 | 0.855 | 0.908 | 0.878 | 0.908 (0.85-0.96) | 0.857 |
| LightGBM | 0.888 | 0.939 | 0.894 | 0.939 | 0.910 | 0.939 (0.88-0.98) | 0.914 |
| Ensemble: soft vote of top 3 (LightGBM, XGBoost, SVM) | 0.890 | 0.922 | 0.837 | 0.932 | 0.877 | 0.932 (0.88-0.97) | 0.914 |
| Ensemble: stacking (all models) | 0.876 | 0.899 | 0.798 | 0.922 | 0.846 | 0.922 (0.87-0.96) | 0.914 |

- Ensemble: soft vote of top 3 (LightGBM, XGBoost, SVM): test balanced accuracy vs best single model (LightGBM) -0.007 (95 % CI -0.023 to +0.003)
- Ensemble: stacking (all models): test balanced accuracy vs best single model (LightGBM) -0.017 (95 % CI -0.042 to +0.007)

## JNU-CTG: expert Normal vs Abnormal (test n = 4,154)

| Model | CV ROC-AUC | ROC-AUC (95 % CI) | Accuracy | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|---|
| LogReg | 0.866 | 0.869 (0.858-0.880) | 0.783 | 0.853 | 0.721 | 0.855 | 0.781 |
| SVM | 0.867 | 0.870 (0.859-0.880) | 0.783 | 0.829 | 0.751 | 0.819 | 0.788 |
| RandomForest | 0.858 | 0.858 (0.847-0.870) | 0.770 | 0.828 | 0.722 | 0.825 | 0.771 |
| XGBoost | 0.865 | 0.864 (0.853-0.876) | 0.779 | 0.815 | 0.761 | 0.799 | 0.787 |
| LightGBM | 0.866 | 0.866 (0.855-0.877) | 0.778 | 0.830 | 0.739 | 0.824 | 0.782 |
| CNN1D | 0.890 | 0.898 (0.888-0.907) | 0.813 | 0.855 | 0.786 | 0.844 | 0.819 |
| CNN-LSTM | 0.888 | 0.895 (0.884-0.904) | 0.808 | 0.858 | 0.770 | 0.852 | 0.812 |
| Transformer | 0.879 | 0.879 (0.868-0.890) | 0.795 | 0.831 | 0.776 | 0.817 | 0.803 |
| MultimodalCNN | 0.888 | 0.897 (0.887-0.906) | 0.803 | 0.859 | 0.759 | 0.855 | 0.806 |
| Ensemble: mean-rank of top 3 (CNN1D, MultimodalCNN, CNN-LSTM) | 0.897 | 0.901 (0.891-0.909) | 0.812 | 0.845 | 0.795 | 0.831 | 0.819 |
| Ensemble: stacking (all models) | 0.897 | 0.900 (0.890-0.909) | 0.814 | 0.846 | 0.799 | 0.831 | 0.822 |

- Ensemble: mean-rank of top 3 (CNN1D, MultimodalCNN, CNN-LSTM): test AUC vs best single model (CNN1D) +0.003 (95 % CI +0.001 to +0.005)
- Ensemble: stacking (all models): test AUC vs best single model (CNN1D) +0.003 (95 % CI +0.000 to +0.005)

## CTU-UHB: umbilical pH < 7.05 (552 deliveries, 40 acidaemic)

| Model | CV ROC-AUC (dev) | Pooled ROC-AUC, 552 (95 % CI) | vs XGBoost: diff (p) | Test-only AUC (8 pos.) |
|---|---|---|---|---|
| Ensemble: mean-rank of top 3 (ssl-linear-probe, Transformer, XGBoost) | 0.808 | 0.829 (0.76-0.90) | +0.076 (p = 0.01) | 0.912 |
| ssl-linear-probe | 0.777 | 0.810 (0.74-0.88) | +0.057 (p = 0.14) | 0.951 |
| Ensemble: stacking (all models) | 0.767 | 0.799 (0.72-0.88) | +0.046 (p = 0.11) | 0.930 |
| Transformer | 0.755 | 0.767 (0.68-0.85) | +0.014 (p = 0.75) | 0.808 |
| XGBoost | 0.728 | 0.753 (0.68-0.83) | - | 0.850 |
| LightGBM | 0.725 | 0.751 (0.67-0.83) | -0.001 (p = 0.96) | 0.850 |
| CNN-LSTM | 0.724 | 0.747 (0.67-0.82) | -0.006 (p = 0.89) | 0.843 |
| ssl-fine-tune | 0.706 | 0.745 (0.66-0.83) | -0.007 (p = 0.88) | 0.915 |
| RandomForest | 0.700 | 0.731 (0.65-0.81) | -0.021 (p = 0.43) | 0.851 |
| MultimodalCNN | 0.659 | 0.695 (0.61-0.78) | -0.057 (p = 0.28) | 0.850 |
| SVM | 0.712 | 0.695 (0.62-0.77) | -0.057 (p = 0.15) | 0.638 |
| CNN1D | 0.628 | 0.674 (0.59-0.76) | -0.078 (p = 0.08) | 0.842 |
| LogReg | 0.639 | 0.635 (0.54-0.73) | -0.118 (p = 0.02) | 0.658 |