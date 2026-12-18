# CTU-UHB features with the refined deceleration rule

Refined rule: depth 20 bpm, duration 15 s, merge gap 15 s (FIGO: 15 bpm, 15 s, no merge). The FIGO rebuild reproduces the committed table (max abs difference 0.0e+00).

## Deceleration counts, last 30 minutes (552 deliveries)

| Feature | FIGO median (mean) | Refined median (mean) |
|---|---|---|
| last30_figo_decel_per_10min | 3.66 (3.56) | 2.90 (2.97) |
| last30_figo_n_decel_variable | 7.00 (7.53) | 5.00 (4.91) |
| last30_figo_n_decel_late | 0.00 (0.16) | 0.00 (0.30) |
| last30_figo_n_decel_prolonged | 0.00 (0.05) | 0.00 (0.32) |
| last30_uci_DL | 0.01 (0.01) | 0.00 (0.00) |
| last30_uci_DS | 0.00 (0.00) | 0.00 (0.00) |
| last30_uci_DP | 0.00 (0.00) | 0.00 (0.00) |

## Rule-based FIGO class, last 30 minutes (0 Normal, 1 Suspicious, 2 Pathological)

| Rule | Counts | Acidaemia rate per class |
|---|---|---|
| figo | 0.0: 102, 1.0: 424, 2.0: 10, nan: 16 | 0.0: 0.069, 1.0: 0.059, 2.0: 0.300 |
| refined | 0.0: 103, 1.0: 375, 2.0: 58, nan: 16 | 0.0: 0.049, 1.0: 0.067, 2.0: 0.086 |

## Repeated nested CV, pH < 7.05 (5 x 5-fold, same outer splits for both tables)

AUC columns: mean ± SD over repeats. Difference: paired DeLong test on the repeat-averaged predictions.

| Model | FIGO rule AUC | Refined rule AUC | Difference (95 % CI), DeLong p | Sens. at 15 % FPR, FIGO / refined |
|---|---|---|---|---|
| LogReg | 0.622 ± 0.032 | 0.635 ± 0.021 | +0.012 (-0.061 to +0.084), p = 0.75 | 0.331 / 0.344 |
| RandomForest | 0.695 ± 0.028 | 0.677 ± 0.020 | -0.014 (-0.067 to +0.039), p = 0.59 | 0.345 / 0.335 |
| XGBoost | 0.712 ± 0.024 | 0.700 ± 0.021 | +0.004 (-0.050 to +0.057), p = 0.89 | 0.455 / 0.385 |
| LightGBM | 0.672 ± 0.017 | 0.697 ± 0.024 | +0.009 (-0.055 to +0.074), p = 0.78 | 0.395 / 0.375 |
