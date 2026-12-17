# Phase 2 step 4: transfer learning JNU-CTG -> CTU-UHB (pH < 7.05)

Encoder = CNN1D body. Pre-training on JNU-CTG development recordings only. CTU-UHB: same grouped 5-fold CV and test set as steps 1-3; fine-tuning averages 3 seeds per fold. Test AUC with 95 % grouped-bootstrap CI; paired differences from a 2,000-sample bootstrap of the 111 test deliveries.

| Model | CV ROC-AUC | Test ROC-AUC (CI) | Test PR-AUC | Sens. at 15 % FPR | Test AUC diff vs CNN1D scratch (CI) | vs XGBoost (CI) |
|---|---|---|---|---|---|---|
| supervised-linear-probe | 0.688 | 0.760 (0.57-0.92) | 0.256 | 0.375 | -0.083 (-0.33 to +0.16) | -0.090 (-0.30 to +0.09) |
| supervised-fine-tune | 0.564 | 0.879 (0.79-0.95) | 0.292 | 0.625 | +0.036 (-0.06 to +0.16) | +0.029 (-0.08 to +0.16) |
| ssl-linear-probe | 0.781 | 0.951 (0.90-0.99) | 0.613 | 0.875 | +0.109 (-0.01 to +0.25) | +0.102 (-0.01 to +0.25) |
| ssl-fine-tune | 0.720 | 0.915 (0.84-0.97) | 0.386 | 0.750 | +0.073 (-0.04 to +0.21) | +0.066 (-0.04 to +0.19) |
| *CNN1D from scratch (step 3)* | 0.664 | 0.842 (0.70-0.96) | 0.407 | 0.625 | - | - |
| *Transformer from scratch (step 3)* | 0.761 | 0.808 (0.60-0.96) | 0.320 | 0.625 | - | - |
| *XGBoost on features (step 1)* | 0.738 | 0.850 (0.71-0.95) | 0.275 | 0.875 | - | - |

## Linear probe on JNU-CTG itself (frozen encoder, test AUC)

| Encoder | 100 % labels | 10 % labels | 1 % labels |
|---|---|---|---|
| supervised | 0.894 | 0.885 | 0.882 |
| ssl | 0.849 | 0.831 | 0.765 |