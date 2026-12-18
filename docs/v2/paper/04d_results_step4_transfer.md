# IV-D. Transfer learning from JNU-CTG (draft, Phase 2 step 4)

Table: `reports/v2/phase2/step4_table.md`. Graph: `reports/v2/phase2/step4_transfer.png`. Robustness:
`reports/v2/phase2/step4_robustness.json`. Regenerate with `python scripts/v2/phase2_step4_transfer.py`
(about 15 minutes on the GPU) and `python scripts/v2/phase2_step4_robustness.py`.

**Setup.** The step 3 CNN1D encoder was pre-trained on the 16,615 JNU-CTG development recordings in
two ways: *supervised*, on the expert Normal / Abnormal label, and *self-supervised* with SimCLR
[Chen et al. 2020]. SimCLR learns to give two randomly altered copies of the same trace similar
embeddings, by shifting, adding noise, changing gain and blanking 1-3 stretches of 1-3 min, and it
uses no labels. Neither run saw JNU test recordings or any CTU-UHB recording. Each encoder was then
moved to CTU-UHB acidaemia prediction in two ways. A *linear probe* freezes the encoder and fits L2
logistic regression on its 256-d embedding. *Fine-tuning* retrains the whole network at a 3x lower
learning rate. Both used the same grouped folds and test set as steps 1-3.

**Results on CTU-UHB (pH < 7.05).**

| Model | CV ROC-AUC | Test ROC-AUC (95 % CI) | Sens. at 15 % FPR (test) |
|---|---|---|---|
| **SimCLR encoder + linear probe** | **0.781** | **0.951 (0.90-0.99)** | 0.875 (7 / 8) |
| SimCLR encoder + fine-tune | 0.720 | 0.915 (0.84-0.97) | 0.750 |
| Supervised encoder + linear probe | 0.688 | 0.760 (0.57-0.92) | 0.375 |
| Supervised encoder + fine-tune | 0.564 | 0.879 (0.79-0.95) | 0.625 |
| Transformer from scratch (step 3) | 0.761 | 0.808 (0.60-0.96) | 0.625 |
| XGBoost on features (step 1) | 0.738 | 0.850 (0.71-0.95) | 0.875 |
| CNN1D from scratch (step 3) | 0.664 | 0.842 (0.70-0.96) | 0.625 |

1. **Self-supervised pre-training gave the best CTU-UHB model of the project.** By development CV,
   which was used for every choice, the SimCLR linear probe reaches 0.781, above XGBoost on
   features (0.738) and every network trained from scratch. On the test set it reaches AUC 0.951
   and a PR-AUC of 0.613, against 0.850 and 0.275 for XGBoost. That test set holds only 8 acidaemic
   deliveries, though. The paired difference against XGBoost is +0.102 with a CI of -0.01 to +0.25,
   so the test gain is not significant, and the CV figure is the one to quote.
2. **The result is robust.** Across two independent SimCLR runs and probe strengths C = 0.01-1, the
   CV AUC stays between 0.738 and 0.795, and is 0.767 or higher in 5 of 6 settings. It was not
   picked out of many tries.
3. **Supervised pre-training hurt.** The JNU-trained encoder is excellent on JNU itself (linear probe
   AUC 0.894 with all labels, still 0.882 with 1 % of labels), but transfers poorly to acidaemia (CV
   0.564-0.688). This fits the Phase 1 finding that the JNU expert label is unrelated to neonatal
   outcome: an encoder trained to copy that label learns what the experts look for, not what predicts
   acidaemia. SimCLR learns general trace structure without that label bias. Its JNU linear probe is
   lower (0.849), but it transfers better.
4. **Freezing beats fine-tuning with 32 positive cases.** Retraining the whole network on 441
   recordings overfits. A linear model on frozen embeddings has far fewer parameters to estimate.

**Transfer to UCI is not applicable.** UCI provides only 21 SisPorto summary features, no traces, so
a raw-signal encoder cannot be applied to it. The planned "fine-tune on UCI" step was therefore
replaced by evaluating cross-dataset feature models in Phase 3 (train on one dataset, test on
another), where the features are reproducible.

**Caveats.** CTU-UHB is intrapartum while JNU-CTG is antepartum, and the two use different monitors.
The pre-training augmentations were chosen once, a priori, and not tuned. The test-set estimates rest
on 8 positive cases.
