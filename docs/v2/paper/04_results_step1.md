# IV. Results and Discussion (draft, Phase 2 step 1: classical models)

Full table with 95 % CIs: `reports/v2/phase2/results_table.md`. Graphs: `reports/v2/phase2/results_*.png`
and `step1_*.png`. Regenerate with `python scripts/v2/phase2_step1_classical.py` and then
`python scripts/v2/phase2_results_table.py` (about 45 min on an 8-core laptop CPU).

## A. Headline results (same test set per task)

| Task (test n) | Best model | Key test metric (95 % CI) | Range across the 5 models |
|---|---|---|---|
| UCI 3-class (425 segments, 71 exams) | LightGBM | balanced accuracy 0.939 (0.88-0.98); macro-F1 0.910; Pathological recall 0.914 (32 of 35) | balanced accuracy 0.858-0.939 |
| JNU-CTG Normal vs Abnormal (4,154) | SVM / LogReg (tied) | ROC-AUC 0.870 (0.86-0.88); accuracy 0.78 | ROC-AUC 0.858-0.870 |
| CTU-UHB pH < 7.05 (111, 8 acidaemic) | XGBoost (best CV) | CV ROC-AUC 0.738; test ROC-AUC 0.850 (0.71-0.95) | CV ROC-AUC 0.644-0.738 |

## B. Which algorithm performed better, and why

**UCI.** The gradient-boosted trees (LightGBM, then XGBoost) beat the other models. They had the
highest development CV score (0.888 and 0.882), so they would have been chosen without looking at
the test set, and they also led on the test set. The UCI features are heterogeneous: rates near
zero, percentages and bpm values, with strong interactions. Decelerations matter mostly when
variability is abnormal, for example. Boosted trees model such thresholds and interactions directly,
while LR (0.859) and an RBF SVM (0.858) need the scaled feature space to be close to separable. Random
forest catches as many Pathological cases (0.914) but raises more false alarms (macro precision
0.763 vs 0.894).

Under the exam-grouped protocol, the v1 project's reported 96.5 % accuracy becomes **93.9 %**
accuracy for the best model, and Pathological recall falls from "35 of 35" to 32 of 35. Part of the
v1 figure came from leakage between segments of the same exam (Section III-A).

**JNU-CTG.** All five models are within 0.012 AUC of each other, and plain logistic regression
(0.869) is as good as the boosted trees (0.864-0.866). When a linear model matches flexible ones on
16,615 training recordings, the limit is not model capacity. It is the information in the features
and the noise in the label: the expert binary label has a 53.8 % "Abnormal" rate and no relation to
neonatal outcome (Section III-A). The deep models in step 3, which read the raw trace, test whether
the hand-crafted features are the bottleneck.

**CTU-UHB.** This is the hardest task and has the least data. With 40 acidaemic deliveries in total,
the test set holds only 8, so its AUC has a CI 0.24 wide. The 5-fold development CV (441 recordings,
32 positives) is the more reliable estimate: XGBoost 0.738, LightGBM 0.728, SVM 0.724, RF 0.704,
LR 0.644. Predicting acidaemia from the trace alone is far harder than reproducing an expert label. The test AUCs of 0.85 for the tree models are probably optimistic chance in a small sample.

## C. Signal quality as a shortcut (ablation)

Adding the five signal-quality features to LightGBM changed JNU-CTG AUC from 0.866 to 0.872 (CV 0.866
to 0.871). On CTU-UHB it raised CV AUC from 0.728 to 0.746 but lowered test AUC from 0.850 to 0.808.
The models can use signal loss as a weak proxy for the label. The main models leave quality out so
that they rely on fetal physiology. Phase 3 will report the effect with proper uncertainty.

## D. Problems faced

1. **Leakage in the original evaluation.** UCI rows are segments of 352 exams. Grouped splitting
   lowered every UCI score, and it is the honest protocol.
2. **Severe imbalance and few positives in CTU-UHB.** At the default 0.5 threshold, the models flag
   only 2-4 of the 8 acidaemic test cases (recall 0.25-0.50), even with balanced class weights.
   Probabilities need calibration and a threshold chosen on development data for a clinical
   operating point (step 2 and Phase 3). At a 15 % false-positive rate, XGBoost detects 7 of 8
   (0.875, CI 0.17-1.00), compared with 53 % reported for the Oxford deep model [4] on a much larger
   test set.
3. **Features that can't be reproduced.** Five UCI features (MLTV, histogram variance and others)
   could not be recomputed from raw signals, so the raw-signal models use 38 features, not 21 + 22.
4. **Run time.** The RBF SVM is quadratic in sample size. On JNU-CTG it was tuned on a 4,000-record
   group subsample (15 trials) and refitted on all 16,615 development recordings. Random forest took
   15 minutes to tune there. Every other model and task tuned in under 5 minutes.
5. **Label validity.** For JNU-CTG, a better score means closer agreement with two experts, not
   better prediction of harm. The paper reports it as such.
