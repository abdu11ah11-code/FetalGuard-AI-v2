# FetalGuard AI v2: research-grade rebuild plan

Owner: M Abdullah (UMT). Supervisor: Sir Tariq Mahmood.
Status: Phases 1 to 3 done; parts of Phases 4 to 6 done (see Status below). This file is the single source of truth for scope, order and
decisions; every phase PR updates the "Status" and "Decisions" sections.

## 1. Goals

1. Replace the v1 single-dataset demo (UCI, 2,126 rows, SisPorto features, expert 3-class labels)
   with a multi-dataset, raw-signal pipeline whose results survive external validation.
2. Report only measured numbers, with confidence intervals, and state every limitation.
3. Ship a system a clinician could pilot in a research setting (not a certified medical device).

## 2. Datasets

| Dataset | Unit | Size | Signals | Labels used | Grouping key for splits |
|---|---|---|---|---|---|
| UCI Cardiotocography (= Kaggle fetal_health) | 1 exam segment | 2,126 rows | none (21 SisPorto features) | NSP 3-class (Normal / Suspect / Pathological), 10-class morphological pattern | source exam file (`FileName` from the original CTG.xls) |
| CTU-UHB Intrapartum CTG (PhysioNet) | 1 recording = 1 delivery | 552 | FHR + UC, 4 Hz, up to 90 min | umbilical artery pH, BDecf, Apgar 1/5 | record (one per woman) |
| JNU-CTG (Zenodo 21800730) | 1 recording | 20,769 from 12,606 pregnancies | FHR + UC, 4 Hz, 30 min | expert FIGO Normal / Abnormal, Apgar, neonatal asphyxia | pregnancy / patient id |

The three datasets measure different things: UCI and JNU carry *CTG interpretation* labels
(what an expert thought of the trace), CTU-UHB carries *outcome* labels (what happened to the
baby). The project keeps those apart and never reports an outcome claim from an interpretation
label.

## 3. Phases

### Phase 1: data engineering (this PR)
- `fetalguard/data/*`: one loader per dataset returning a common schema (`record_id`,
  `group_id`, `dataset`, signals or features, harmonised labels, clinical fields).
- Dataset reports: size, classes, missingness, recording length, per-dataset figures.
- `fetalguard/signal/*`: resampling to 4 Hz, gap detection, artifact (spike / jump / out-of-range)
  removal, maternal-heart-rate (MHR) confusion heuristics, per-segment signal-quality score.
- `fetalguard/features/figo.py`: FIGO 2015 / NICE 2022 features (baseline, variability,
  accelerations, decelerations with early/late/variable/prolonged typing, Dawes-Redman-style STV,
  LTV, sinusoidal check) plus a rule-based FIGO class; `uci_compat` produces the 21 UCI columns.
- Feature validation: synthetic traces with known ground truth, distribution comparison against
  UCI, and agreement with the 108 features JNU-CTG ships (once the download finishes).
- `fetalguard/labels.py`: explicit mapping tables (3-class, 2-class, pH < 7.05, Apgar5 < 7,
  asphyxia) and `fetalguard/splits.py`: grouped stratified splits with a leakage assertion.

### Phase 2: modelling
Classical (XGBoost, LightGBM, RF, SVM, LR + Optuna), deep (1D-CNN, CNN-LSTM, Transformer,
multimodal FHR+UC+quality CNN after Petrozziello 2019), transfer (pre-train on JNU, fine-tune on
UCI features and CTU-UHB signals), imbalance comparison (class weights vs focal loss vs SMOTE),
stacking ensemble. All tuning strictly inside training folds.

### Phase 3: evaluation
Grouped stratified k-fold with bootstrap CIs; cross-dataset external validation; balanced accuracy,
macro-F1, per-class recall (Pathological sensitivity first), ROC-AUC, PR-AUC, sensitivity at fixed
FPR; reliability plots and ECE; MC dropout and conformal prediction; leakage audit, ablations,
DeLong / McNemar / paired bootstrap tests; subgroup checks (gestational age, parity, signal quality,
recording type).

### Phase 4: explainability
SHAP for feature models, Grad-CAM / integrated gradients on raw traces mapped back to time, and a
templated clinician-facing explanation built from FIGO findings plus model attributions.

### Phase 5: system
FastAPI + PostgreSQL, auth and roles, raw CTG upload (CSV / WFDB), model registry and versions,
audit log; dashboard with trace viewer, risk-region overlay, quality warning, uncertainty, patient
history, PDF report; Docker, docker-compose, GitHub Actions, >= 80% coverage, ruff, monitoring,
public deployment.

### Phase 6: documentation
Paper-style report, README, architecture diagrams, model card, dataset cards, viva slides, Q&A.

## 4. Working rules
- One branch and one PR per phase; every change is pushed.
- Raw data never enters git (`data/external/` is ignored); scripts re-create everything.
- Every number in a report is produced by a script in the repo and can be regenerated.
- Seeds fixed (`SEED = 42`); splits are saved to `data/splits/` and versioned.

## 5. Status
| Phase | State | PR |
|---|---|---|
| 1 Data engineering | done | #5 |
| 2 Modelling | steps 1-5 done (classical, imbalance, deep, transfer, FHRMA detector check); robustness pass done (pooled and repeated nested CV on CTU-UHB, DeLong tests, calibration, quality ablation, CV-refined deceleration rule); step 6 ensembles and final comparison done (`reports/v2/phase2/final_results.md`) | branch `claude/v2-phase2-models` (Phase 2 PR) |
| 3 Evaluation | done: selection-free ensemble, Holm adjustment, FIGO comparison, conformal sets, subgroups, cross-dataset test (`reports/v2/phase3/evaluation.md`); route-of-delivery shortcut found and removed by a new window (`reports/v2/phase3/shortcut.md`). Not done: MC dropout | Phase 3 PR |
| 4 Explainability | occlusion maps of the retrained Transformer mapped to time, shown in the web demo. Not done: SHAP for v2 models | Phase 3 PR |
| 5 System | web demo reads raw recordings and CSV files in the browser, with quality warning and refusal. Not done: server, accounts, database | Phase 3 PR |
| 6 Documentation | IEEE paper, slides, viva notes | Phase 3 PR |

### Known weaknesses and what was done about them
| Weakness | Status |
|---|---|
| CTU-UHB test set has only 8 acidaemic deliveries | Pooled out-of-sample and 5 x 5-fold nested CV on all 552 (40 acidaemic): `reports/v2/phase2/ctu_robustness_table.md` |
| Models ranked by single test-set AUCs | Paired DeLong tests (`fetalguard/stats.py`) |
| Signal quality confounded with acidaemia | Quality-only model and AUC by quality grade in the same report |
| No calibration for v2 models | Brier and ECE per model; Platt / isotonic recalibration fitted on development folds (`recalibration_table.md`): CTU-UHB network ECE 0.30-0.39 → 0.01-0.04 |
| Detector over-detects decelerations | CV-chosen rule `figo.DECEL_REFINED` cuts the count to near the experts' (`detector_refine_table.md`); CTU-UHB features rebuilt with it give no AUC change and a worse FIGO rule class (`refined_features_table.md`), so FIGO definitions stay the default |
| Ensemble members were chosen on births that were then scored | Members re-chosen per scored part: AUC 0.829 falls to 0.799, p against XGBoost 0.18 |
| CTU-UHB models recognise Caesareans by the empty end of the file | Same-route AUC reported; window now ends when monitoring stopped (`fetalguard/shortcut.py`) |
| SimCLR probe not retrained on the new window | Open: encoder weights were not kept; needs the JNU-CTG download and about 15 min of GPU time |
| UCI has no patient id | Cannot be fixed; exams grouped by source file |
| JNU label is an expert reading, not outcome | Stated in every result; CTU-UHB is the only outcome dataset |
| No automated checks | GitHub Actions: lint, tests, frontend build (`.github/workflows/ci.yml`) |

## 6. Open decisions
Listed at the end of each phase report (`docs/v2/phase1_report.md`, ...).
