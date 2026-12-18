# IV-B. Imbalance handling and decision thresholds (draft, Phase 2 step 2)

Full table with 95 % CIs: `reports/v2/phase2/step2_table.md`. Graph: `reports/v2/phase2/step2_imbalance.png`.
Regenerate with `python scripts/v2/phase2_step2_imbalance.py` (about 10 minutes).

**Setup.** The tuned LightGBM from step 1 was retrained four ways on each task: no re-weighting,
balanced class weights, SMOTE oversampling of the training folds only, and focal loss (gamma = 2,
balanced alpha; a custom LightGBM objective whose gradient was checked against the analytic
cross-entropy gradient in the tests). Each was then scored on the same test set with two decision
rules, both chosen on development out-of-fold predictions only: the default rule (argmax, or a 0.5
threshold), and a tuned rule (per-class probability weights for UCI, the Youden threshold for the
binary tasks). Strategies are compared on development CV, because the CTU-UHB test set has only 8
positives. The CV value for a tuned rule is slightly optimistic, since the rule was chosen on the
same out-of-fold predictions.

**Results.**

| Task | Best strategy (by CV) | CV balanced accuracy | Test result with the tuned rule |
|---|---|---|---|
| UCI 3-class | class weights | 0.890 | balanced accuracy 0.944 (0.89-0.98), Pathological recall 0.914 (32 / 35), Suspect recall 0.983 |
| CTU-UHB pH < 7.05 | class weights + Youden threshold | 0.726 | sensitivity 0.875 (7 / 8), specificity 0.660 (35 false alarms of 103) |
| JNU-CTG | no difference | 0.784-0.785 for all four | balanced accuracy 0.781-0.784 for all four |

1. **Class weights were the best or joint-best strategy on all three tasks.** On UCI, development
   balanced accuracy was 0.888 with class weights, against 0.870 for focal loss, 0.848 for SMOTE and
   0.834 with no re-weighting (default rule).
2. **SMOTE was the worst on every imbalanced task.** It lowered UCI test balanced accuracy to 0.863
   and CTU-UHB test AUC from 0.850 to 0.773. With 21-38 features and few minority examples (141
   Pathological development segments, correlated within exams; 32 acidaemic development deliveries), synthetic
   points interpolated between neighbours tend to fall in regions that belong to the other class.
3. **Focal loss** improved on no re-weighting but did not beat simple class weights on any task.
4. **On CTU-UHB, the threshold matters more than the training strategy.** With the default 0.5
   threshold, every strategy caught at most 3 of the 8 acidaemic test cases. The threshold chosen on
   development data raised development balanced accuracy from 0.50-0.56 to 0.63-0.73 and caught 5-8
   of 8 test cases, at the cost of more false alarms. That trade-off is the clinical decision: here,
   7 of 8 caught for 35 false alarms in 111 deliveries.
5. **JNU-CTG is almost balanced** (53.8 % Abnormal), so all four strategies give the same result,
   which serves as a sanity check.

**Decision for the rest of the project.** Keep balanced class weights, and choose the operating
threshold on development data, reporting sensitivity at a fixed false-positive rate as well. Phase 3
adds probability calibration before the threshold is applied.
