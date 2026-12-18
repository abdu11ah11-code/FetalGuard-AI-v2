# IV-F. Robustness checks on the weakest results (draft)

Tables: `reports/v2/phase2/ctu_robustness_table.md`, `reports/v2/phase2/detector_refine_table.md`,
updated `reports/v2/phase2/step5_table.md`. Graph: `reports/v2/phase2/ctu_robustness.png`.
Regenerate with `python scripts/v2/phase2_ctu_robustness.py` (about 6 minutes on 4 CPU cores;
`--skip-nested` re-scores the saved predictions in seconds) and
`python scripts/v2/phase2_detector_refine.py` (about 15 seconds, needs the FHRMA download).

## 1. CTU-UHB: 8 test positives are not enough

The CTU-UHB test set has 111 deliveries, of which only 8 are acidaemic (pH < 7.05). With 8
positives, moving one acidaemic baby from the top to the bottom of the ranking changes the ROC-AUC by 0.125, so the test AUCs in
sections IV-A to IV-D (0.84-0.95) cannot separate the models. Two checks use all 552 deliveries
(40 acidaemic), and neither chooses a model on the test set.

**Pooled out-of-sample predictions.** Every model already has out-of-fold predictions for the 441
development deliveries and test predictions for the other 111. Pooled, they score each model on 552
deliveries with no refitting.

| Model | Test-only AUC (8 pos.) | Pooled AUC, 552 (95 % CI) | vs XGBoost, DeLong p |
|---|---|---|---|
| SimCLR encoder + linear probe | 0.951 | **0.813 (0.74-0.89)** | 0.16 |
| Transformer (scratch) | 0.808 | 0.771 (0.69-0.85) | 0.81 |
| XGBoost (features) | 0.850 | 0.761 (0.69-0.83) | - |
| SimCLR encoder + fine-tune | 0.915 | 0.758 (0.67-0.84) | 0.95 |
| LightGBM (features) | 0.850 | 0.754 (0.68-0.83) | 0.78 |
| CNN1D (scratch) | 0.842 | 0.700 (0.62-0.78) | 0.18 |
| Supervised encoder + fine-tune | 0.879 | 0.606 (0.51-0.70) | < 0.01 |

Every test-only AUC was higher than the pooled one: the test split happened to contain easy
positives. The ranking mostly holds. The SimCLR linear probe stays first and is significantly better
than the CNN1D trained from scratch (+0.113, p = 0.01), which supports the transfer result of section
IV-D. Its lead over XGBoost (+0.053) is **not** significant (p = 0.16). Supervised fine-tuning, which
looked strong on the test set (0.879), is the weakest model when all deliveries are used.

A caveat: pooled out-of-fold scores mix five fold models whose outputs are not on one scale. This
lowers pooled AUC somewhat, more so for the poorly calibrated networks, so pooled AUC is a
conservative estimate.

**Repeated nested cross-validation (feature models).** Five repetitions of stratified 5-fold CV on
all 552 deliveries, with Optuna tuning (15 trials, inner 3-fold) repeated inside every outer
training fold. No delivery ever helps tune the model that scores it.

| Model | AUC mean ± SD over repeats | Single-fold range |
|---|---|---|
| XGBoost | 0.712 ± 0.024 | 0.50-0.88 |
| Random forest | 0.695 ± 0.028 | 0.54-0.84 |
| LightGBM | 0.672 ± 0.017 | 0.54-0.85 |
| LightGBM + quality columns | 0.664 ± 0.036 | 0.50-0.86 |
| Quality columns only (LogReg) | 0.632 ± 0.015 | 0.41-0.83 |
| Logistic regression | 0.622 ± 0.032 | 0.41-0.93 |

Fully nested estimates for the feature models are 0.02-0.08 lower than pooled ones, because in the
earlier protocol hyper-parameters were tuned on the same development folds that were then scored.
A single fold of about 110 deliveries can give any AUC from 0.50 to 0.88 for the same XGBoost
pipeline, which is the direct evidence that the original 111-delivery test set was too small to rank
models.

**What we report from now on.** For CTU-UHB, the pooled AUC with DeLong CI and the nested-CV mean
are the primary numbers. The test-only AUC is kept for comparison with the literature.

## 2. Signal quality as a shortcut

Phase 1 found that poor-quality recordings are more often acidaemic (19 of 104 vs 21 of 448). A model
that sees only five signal-quality columns, with no physiology, reaches nested-CV AUC 0.632, as high
as logistic regression on the FIGO features (0.622). Adding the quality columns to LightGBM does not
help (0.664 vs 0.672). Restricted to good and acceptable recordings (448 deliveries, 21 acidaemic),
the SimCLR probe keeps AUC 0.823 and XGBoost 0.762, so their results do not come from signal loss.
On poor recordings every model falls to 0.56-0.74. A deployed system should therefore show a
quality warning and not score poor-quality segments with the same confidence.

## 3. Calibration

Brier score and expected calibration error (ECE, 8 equal-count bins) on the pooled predictions:
tree models are reasonably calibrated (ECE 0.05-0.08), the linear probes less so (0.12-0.15), and the
networks trained end-to-end are not (ECE 0.30-0.39). Those networks were trained with a positive-class
weight of about 13 (n_neg / n_pos), so their mean predicted risk is 0.38-0.46 against an observed rate
of 0.072; their scores rank
deliveries usefully but their probabilities must not be read as risks.

**Recalibration** (`scripts/v2/phase2_recalibration.py`, `reports/v2/phase2/recalibration_table.md`).
Platt scaling and isotonic regression were fitted on development out-of-fold predictions only:
development rows are cross-fitted (calibrator from the other four folds) and test rows use a
calibrator fitted on all development rows. On CTU-UHB, Platt scaling brings the pooled ECE of the
end-to-end networks from 0.30-0.39 to 0.01-0.04 and their test Brier score from 0.15-0.22 to about 0.06,
with ROC-AUC unchanged (the mapping is monotone). On the test set alone, ECE after Platt is 0.03-0.08
for every model; with 8 positives this is about as low as can be measured. On JNU-CTG the networks
underpredict slightly (mean 0.45-0.50 against 0.54 observed, ECE 0.04-0.09) and Platt scaling brings
them to 0.01-0.02 on the test set. Platt-scaled scores are saved next to the raw ones
(`data/processed/v2/preds/ctu_*_platt.csv`), and any alarm threshold should be set on them.

## 4. Deceleration over-detection

The detector found 1,378 decelerations where the FHRMA experts marked 907 (section IV-E). Two
findings:

1. **The FHRMA overlap rule rewards merging.** Under that rule one long detected event can match
   several expert decelerations. Merging events separated by 120 s raised F1 from 0.719 to 0.808 while
   cutting detections to 399, which is clearly not better detection. We therefore added *strict*
   one-to-one matching and report both. Under strict matching the published ranking is unchanged:
   WMFB 0.717, FetalGuard 0.679, SisPorto 0.617, Maeda 0.616, Wrobel 0.608.
2. **A cross-validated rule reduces over-detection at equal F1.** Depth (15 / 20 bpm), minimum
   duration (15 / 20 / 30 s) and merge gap (0-120 s) were chosen by 5-fold CV over records, repeated
   10 times, with strict matching. On held-out records the chosen rule found 996 decelerations (907
   expert) with PPV 0.656 instead of 0.563, at sensitivity 0.720 instead of 0.856. Held-out F1 was
   0.686 vs 0.679. The setting chosen on all records (20 bpm, 15 s, 15 s merge) is available as
   `figo.DECEL_REFINED`. It is opt-in: the feature tables of steps 1-4 use the FIGO definitions, and
   switching would need the features rebuilt and every model retrained.

The honest conclusion is that the count of decelerations can be brought close to the experts' count,
but the agreement on *which* decelerations are real does not improve.

**Downstream effect** (`scripts/v2/phase2_refined_features.py`,
`reports/v2/phase2/refined_features_table.md`). All 552 CTU-UHB recordings were re-extracted twice. The
FIGO-rule rebuild reproduces the committed feature table exactly (maximum difference 0), and the
refined-rule table was scored with the same repeated nested CV (same outer splits and seeds). Variable
decelerations in the last 30 minutes fall from a median of 7 to 5. The acidaemia AUC does not change
for any feature model: differences of -0.014 to +0.012, every DeLong p > 0.5 (XGBoost 0.712 vs 0.700 mean
over repeats). The rule-based FIGO class gets *worse*: merging turns more events into prolonged
decelerations, so "Pathological" grows from 10 to 58 deliveries while its acidaemia rate falls from
30 % to 8.6 %, close to the base rate of 7.2 %. **Decision: the FIGO definitions stay the default** for
every feature table. The refined rule remains available (`FETALGUARD_DECEL=refined`) for detection
counts, where it matches the expert count better. Closing the remaining gap to
WMFB (F1 0.717 strict, trained on these records) probably needs a better baseline estimate rather than
a different event threshold; this was not tested.
