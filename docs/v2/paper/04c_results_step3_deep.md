# IV-C. Deep models on raw traces (draft, Phase 2 step 3)

Full table: `reports/v2/phase2/step3_table.md`. ROC graph: `reports/v2/phase2/step3_roc.png`.
Regenerate with `python scripts/v2/phase2_step3_deep.py`. It takes about 45 minutes on an RTX 4050
Laptop GPU: about 2.6 minutes for CTU-UHB and 44 minutes for JNU-CTG.

**Setup.** Four networks of 0.1-0.14 M parameters read the cleaned 30-minute trace at 1 Hz: a 1D-CNN,
a CNN-LSTM, a Transformer over 30-s patches, and a multimodal CNN with separate FHR, UC and
signal-quality branches (after Petrozziello et al. [4]). They used the same grouped folds and test
sets as the classical models, class-weighted loss, early stopping on a group-held-out 15 % of the
training folds (never the scored fold), and shift / noise augmentation. The test set was scored
with the mean of the 5 fold models. Section III-B describes the input channels. UCI has no raw
signals, so it is not used here.

**JNU-CTG: the deep models beat every feature model.**

| Model | CV ROC-AUC | Test ROC-AUC (95 % CI) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| CNN1D | 0.890 | **0.898 (0.89-0.91)** | 0.813 | 0.855 | 0.786 | 0.819 |
| MultimodalCNN | 0.888 | 0.897 (0.89-0.91) | 0.803 | 0.859 | 0.759 | 0.806 |
| CNN-LSTM | 0.888 | 0.895 (0.88-0.90) | 0.808 | 0.858 | 0.770 | 0.812 |
| Transformer | 0.879 | 0.879 (0.87-0.89) | 0.795 | 0.831 | 0.776 | 0.803 |
| Logistic regression (step 1) | 0.866 | 0.869 (0.86-0.88) | 0.784 | 0.848 | 0.729 | 0.784 |

Threshold metrics: deep models at the development Youden threshold, logistic regression at 0.5. On JNU-CTG the choice barely matters: in step 2 the Youden threshold changed LightGBM balanced accuracy from 0.782 to 0.781.

The CNN1D improves test AUC over the best feature models by 0.029 against logistic regression
(paired grouped bootstrap 95 % CI 0.022-0.036) and 0.032 against LightGBM (0.025-0.039). Both
p < 0.001, and the gain also shows in cross-validation (0.890 vs 0.866). It raises accuracy from
0.784 to 0.813 and recall from 0.729 to 0.786. The networks see the whole waveform: the shape of
decelerations and the texture of variability beyond what 38 summary features encode. That is the
likely reason for the gain when 16,600 training recordings are available. Adding the signal-quality
branch (multimodal CNN) made no difference (-0.001, CI -0.004 to 0.003). The quality channel is
redundant here because JNU traces are mostly clean (median quality 0.996). The Transformer was the
weakest network, as expected for an attention model with 60 tokens and no pre-training. Step 4
tests pre-training.

**CTU-UHB: no reliable gain with 441 training recordings.**

| Model | CV ROC-AUC | Test ROC-AUC (95 % CI) | Sensitivity at 15 % FPR (test) |
|---|---|---|---|
| Transformer | **0.761** | 0.808 (0.60-0.96) | 0.625 |
| CNN-LSTM | 0.728 | 0.843 (0.70-0.96) | 0.750 |
| MultimodalCNN | 0.669 | 0.850 (0.68-0.98) | 0.750 |
| CNN1D | 0.664 | 0.842 (0.70-0.96) | 0.625 |
| XGBoost on features (step 1) | 0.738 | 0.850 (0.71-0.95) | 0.875 |

The Transformer has the best cross-validated AUC (0.761 vs 0.738 for XGBoost), but on the test set it
is not better: the difference is -0.041, with CI -0.144 to 0.049. Per-fold early-stopping AUCs ranged
from 0.63 to 0.95 between folds, so the networks are unstable with 32 positive training examples.
Petrozziello et al. [4] reached AUC 0.81 on CTU-UHB with a multimodal CNN trained on about 30,000
Oxford births. Training on JNU-CTG first (step 4) is this project's substitute for that large
training set.

**Problems faced.** Early stopping on the scored fold would have inflated the CV scores, so a
separate group-held-out early-stopping set was used. CTU-UHB results vary strongly between folds
and seeds, which is why each fold averages 3 seeds. Installing the GPU build of PyTorch required a
2 GB download on a slow connection.
