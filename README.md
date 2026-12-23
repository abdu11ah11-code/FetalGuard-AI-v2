# FetalGuard AI

Fetal health classification from cardiotocography (CTG) features. AI372 Machine Learning term project.

An end-to-end ML application: data validation, four classifiers with class-balancing experiments,
cross-validated model selection, holdout evaluation, calibration, SHAP explanations, a FastAPI backend
with SQLite history, and a React dashboard.

> **Research prototype, not a medical device.** Predictions show resemblance to expert-labelled CTG
> records, not confirmed clinical outcomes, and must not be used for diagnosis.

## v2 web demo

A polished, static research demo of the Phase 2 models lives in [`web/`](web/README.md) and deploys free to GitHub Pages:
**https://abdu11ah11-code.github.io/FetalGuard-AI-v2/** (try the UCI model in the browser, read a raw CTG recording or your own CSV file, explore CTU-UHB birth
outcomes, compare all models).

## Course submission (AI372)

| Item | Where |
|---|---|
| Term paper, IEEE format, 8 pages | [`docs/v2/paper/final/`](docs/v2/paper/final/) (Word and PDF; `build_paper.js` rebuilds it) |
| Slides (6) | [`docs/v2/slides/FetalGuard_viva_slides.pdf`](docs/v2/slides/FetalGuard_viva_slides.pdf) |
| Viva questions and contribution form | [`docs/v2/viva_notes.md`](docs/v2/viva_notes.md) |
| Results tables | [`reports/v2/phase2/final_results.md`](reports/v2/phase2/final_results.md), [`reports/v2/phase3/`](reports/v2/phase3/) |

## v2 research pipeline

The v1 dashboard below is a single-dataset demo. The v2 rebuild (`fetalguard/`, `scripts/v2/`,
plan in [`docs/v2/PLAN.md`](docs/v2/PLAN.md)) works on raw CTG signals from three datasets: UCI
(features, expert class), JNU-CTG (20,769 recordings, expert Normal / Abnormal) and CTU-UHB (552
deliveries, umbilical pH outcome). Paper-style drafts of every step are in `docs/v2/paper/`.

Headline numbers, stated with their weaknesses:

- **CTU-UHB acidaemia (pH < 7.05)** is the only *outcome* task and the hardest. Its test set has only
  8 acidaemic babies, so single test-set AUCs (0.84-0.95) were too optimistic. Scored on all 552
  deliveries (40 acidaemic) the best saved models reach ROC-AUC 0.76-0.81 (SimCLR linear probe
  0.81), repeated nested CV puts tuned feature models at 0.62-0.71, and a model that sees only
  signal-quality columns already reaches 0.63. Most differences between models are not
  statistically significant (DeLong). See
  [`reports/v2/phase2/ctu_robustness_table.md`](reports/v2/phase2/ctu_robustness_table.md).
- **The CTU-UHB ensemble** (SimCLR probe, Transformer and XGBoost averaged) gave pooled AUC 0.829
  (0.76-0.90) in Phase 2. Phase 3 corrects the claim that it clearly beats XGBoost: with members chosen
  without the scored births it reaches 0.799 (0.72-0.88), +0.047 over XGBoost, p = 0.18.
- **Shortcut in CTU-UHB:** monitoring stops a median of 17.9 min before the end of Caesarean files (19 s
  for vaginal births), and Caesareans hold 15 of the 40 acidaemic babies. Every Phase 2 model partly
  recognises them. Within the same route of delivery the ensemble scores 0.755. Models retrained on
  the 30 min before monitoring stopped can no longer tell Caesareans apart and score 0.68-0.73. See
  [`reports/v2/phase3/shortcut.md`](reports/v2/phase3/shortcut.md).
- **Confidence:** with class-conditional conformal prediction at 90 % coverage, 96 % of UCI segments but only
  52 % of CTU-UHB births get a single answer. FIGO rules, FIGO alarms, subgroups and other outcomes are in
  [`reports/v2/phase3/evaluation.md`](reports/v2/phase3/evaluation.md).
- **UCI** 3-class with exam-grouped splits: LightGBM balanced accuracy 0.939, accuracy 0.939,
  Pathological recall 0.914 (32 of 35). v1's 96.5 % used row-level splits that leaked segments of the
  same exam.
- **JNU-CTG** Normal / Abnormal: raw-trace CNN ROC-AUC 0.898 vs 0.869 for features (n = 4,154 test).
  This label is an expert reading of the trace, not an outcome.
- **Detector** vs the FHRMA expert consensus: second only to the method trained on those records.
  A cross-validated rule (`figo.DECEL_REFINED`) brings the deceleration count close to the experts',
  but rebuilding the CTU-UHB features with it did not change acidaemia AUC, so FIGO definitions stay.
- Raw deep-model probabilities overstate risk (ECE 0.30-0.39 on CTU-UHB). Platt scaling fitted on
  development folds brings this to 0.01-0.04; use the recalibrated scores for any alarm threshold.

Tests run on every push (GitHub Actions: `pytest`, error lint, both web builds, and a check that the browser
signal code gives the same feature values as Python).


### Running Phase 2 (models)

```
pip install -r requirements.txt            # GPU torch: pip install torch --index-url https://download.pytorch.org/whl/cu130
python scripts/v2/download_data.py all     # UCI, CTU-UHB, JNU-CTG, FHRMA into data/external/ (git-ignored)
python scripts/v2/phase1_build.py          # feature tables and grouped splits
python scripts/v2/phase2_step1_classical.py && python scripts/v2/phase2_results_table.py   # 5 classical models (~45 min CPU)
python scripts/v2/phase2_step2_imbalance.py                     # class weights vs SMOTE vs focal loss (~10 min)
python scripts/v2/phase2_step3_deep.py                          # CNN1D, CNN-LSTM, Transformer, multimodal CNN (~45 min GPU)
python scripts/v2/phase2_step4_transfer.py                      # JNU pre-training -> CTU-UHB (~15 min GPU)
python scripts/v2/phase2_step5_fhrma.py                         # detector vs FHRMA expert consensus (~20 s)
python scripts/v2/phase2_recalibration.py                       # Platt / isotonic recalibration
python scripts/v2/phase2_step6_ensemble.py                      # ensembles + final table (< 1 min)
```
Final Phase 2 table: [`reports/v2/phase2/final_results.md`](reports/v2/phase2/final_results.md).

### Running Phase 3 (evaluation)

```
python scripts/v2/phase3_evaluation.py       # honest selection, FIGO rules, conformal sets, subgroups (~10 s, saved predictions)
python scripts/v2/download_data.py ctu       # needed by the next three
python scripts/v2/phase3_shortcut.py         # route-of-delivery shortcut and retraining (~11 min on 4 CPU cores)
python scripts/v2/export_trace_demo.py       # model and example recordings for the "Read a trace" page
python scripts/v2/phase3_paper_figures.py    # figures of the paper
cd web && npm ci && npm run build && node tests/parity.mjs
```

## v1 results (row-level split, held-out test set, 423 records never used for training or tuning)

| Model | Balancing (chosen by CV) | Accuracy | Macro-F1 | Pathological recall | Pathological precision | ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost (selected)** | Class weighting | **96.5%** | **0.942** | **100%** | **97.2%** | **0.992** |
| Random Forest | SMOTE | 94.6% | 0.900 | 91.4% | 94.1% | 0.989 |
| SVM (RBF) | none | 92.7% | 0.854 | 85.7% | 88.2% | 0.975 |
| MLP | SMOTE | 92.0% | 0.846 | 82.9% | 87.9% | 0.980 |
| Majority baseline | | 78.0% | 0.292 | 0% | 0% | 0.500 |

XGBoost was selected on 5-fold cross-validated macro-F1 (0.896 ± 0.027) before the holdout was opened.
It caught all 35 Pathological holdout records, and all 15 of its errors involve the borderline Suspect class.
Full numbers: `models/metrics.json`, the ML laboratory page, or `notebooks/02_model_experiments.ipynb`.

**Research question** (guide section 7): can class weighting and resampling improve Pathological
identification without too many false positives? In cross-validation, balancing raised Pathological
recall for every model family (MLP 0.74 → 0.87, Random Forest 0.89 → 0.92, XGBoost 0.89 → 0.91).
For XGBoost the gain is within fold-to-fold noise. On the holdout, class weighting caught the one
Pathological record the unbalanced variant missed (recall 100% vs 97.1%) at a small cost in precision
(97.2% vs 100%), with nearly identical macro-F1 (0.942 vs 0.940). SMOTE also reached 100% recall but
with lower precision (87.5%, macro-F1 0.908). The balancing strategy was chosen by CV, never by the test set.

## Quick start

Requirements: Python 3.11+, Node.js 20+ (LTS), Git.

**Windows PowerShell** (as in the guide):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python ml\preprocessing.py      # download UCI data (falls back to the bundled copy offline)
python ml\eda.py                # charts -> reports\
python ml\train.py              # ~3 minutes: experiments, tuning, holdout, calibration, SHAP -> models\
python -m pytest -q             # 28 tests

cd frontend; npm install; npm run build; cd ..
python -m backend.seed_demo     # optional: 70 demo assessments so the dashboard isn't empty
uvicorn backend.main:app --port 8000
```
Open http://127.0.0.1:8000 (dashboard) or http://127.0.0.1:8000/docs (API docs).
After the first setup, `.\run_demo.ps1` (or `./run_demo.sh`) starts everything in one step.

**Frontend development** with hot reload: run the API as above, then `cd frontend; npm run dev`
and open http://localhost:5173 (requests to `/api` are proxied to port 8000).

`models/` and `data/processed/` are included, so the app runs without retraining.

**Online preview build** (no server needed): `python -m backend.export_static` writes precomputed results for the
423 held-out records to `frontend/demo/demo-data.json`, then `cd frontend; npm run build:demo` produces one
self-contained `frontend/dist-demo/index.html`. It works like the full app for held-out records and CSVs of them;
scoring new values needs the API.

## The dashboard

The app opens on a landing page (`/`) that introduces the project: an illustrative CTG trace annotated with
the measurements the model reads, how a record is classified, the held-out results (read live from the model
report), and links into each dashboard page. The dashboard itself starts at `/overview`.

| Page | What it does |
|---|---|
| Landing (`/`) | Project introduction, held-out confusion matrix and model comparison, links into the dashboard |
| Overview | Total assessments, class distribution, flagged records (urgent first), recent assessments, agreement with expert labels, dataset imbalance |
| New assessment | Held-out sample picker (filter by expert label, or random), manual entry of all 21 features with range checks, CSV upload for batch classification (sample file included) |
| CTG analytics | Class profiles for heart rate, accelerations, decelerations, contractions and variability; per-feature distributions by class; LB vs variability scatter; correlation with the label |
| Prediction results | Predicted class, probabilities, review priority, comparison with the expert label, the 21 measurements on CTG chart paper against the Normal range, SHAP reasons, all four models side by side |
| ML laboratory | Holdout comparison of the four models and the baseline, confusion matrices, impact of class balancing (CV and holdout), tuning results, per-class metrics, calibration (reliability diagram, Brier, ECE), error analysis |
| Explainable AI | Global SHAP importance by class, beeswarm for Pathological, per-assessment contributions for any class with the additive score breakdown |
| History and reports | Filter by class, priority, source, date, batch or text; CSV export; printable per-record HTML report (print to PDF) |

**Review priority** (teaching rule, `ml/predict.py`): *Urgent review* if predicted Pathological or
P(Pathological) ≥ 30%; *Review* if predicted Suspect or P(Suspect + Pathological) ≥ 35%; otherwise *Routine*.

**Final presentation demo** (guide section 15): New assessment → Held-out sample → filter Pathological →
Select (shows the 21 measurements) → Run model (probabilities) → result page shows SHAP and the expert
label → CSV upload tab with `sample_batch.csv` → ML laboratory for confusion matrices, model comparison
and the class-balancing chart.

## Method

1. **Data** (`ml/preprocessing.py`): UCI Cardiotocography (id 193) via `ucimlrepo`; 21 features, target
   NSP. `CLASS` and `NSP` are never predictors. If UCI is unreachable the script uses
   `data/raw/fetal_health_kaggle.csv`, the Kaggle mirror of the same 2,126 records, with columns renamed
   to UCI names. Validation checks missing values, labels, column count and order.
   **13 exact duplicate rows are removed before splitting** (2,113 records remain), so no record can
   appear in both train and test. The dataset has no patient identifiers, so grouping by patient is not possible.
2. **EDA** (`ml/eda.py`): class distribution, correlation matrix, heart rate by class, all 21 feature
   distributions by class, feature/label correlation → `reports/*.png`.
3. **Split**: stratified 80/20 (1,690 train / 423 holdout), seed 42. The holdout is saved and only
   touched once, for the final evaluation.
4. **Experiments** (`ml/train.py`): majority baseline; SVM (RBF), Random Forest, XGBoost and MLP, each
   with no balancing, class weighting (`class_weight="balanced"`, or balanced sample weights for XGBoost
   and MLP) and SMOTE. StandardScaler and SMOTE sit inside an imbalanced-learn `Pipeline`, so they are fitted
   on training folds only and SMOTE never touches validation or test data. 5-fold stratified CV.
5. **Tuning**: randomised search (12 candidates, 5-fold CV, macro-F1) for each model with its best balancing
   strategy. If the search cannot beat the default settings, the defaults are kept.
6. **Selection**: highest CV macro-F1, ties broken by CV Pathological recall. Then the locked models are
   evaluated on the holdout (accuracy, balanced accuracy, macro and per-class precision/recall/F1,
   ROC-AUC, log loss, Brier score, ECE, confusion matrices, error analysis).
7. **Calibration**: reliability bins, Brier and ECE for the selected model, compared with isotonic
   calibration (`CalibratedClassifierCV`). Calibration made things slightly worse (ECE 0.004 → 0.021,
   Brier 0.055 → 0.064), so the uncalibrated model is used, which also keeps SHAP exact.
8. **SHAP** (`ml/explain.py`): TreeExplainer on the scaled features for tree models (exact, in log-odds);
   permutation explainer for SVM/MLP. Global importance is mean |SHAP| over the holdout.

## API (FastAPI, `backend/`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/meta` | Features, units, groups, training ranges, model name |
| POST | `/api/predict` | Classify one record; returns probabilities, priority, SHAP, all-model comparison; saves to history |
| POST | `/api/predict/batch` | Classify a CSV upload (UCI or Kaggle column names; optional `record_id`, `fetal_health`) |
| GET | `/api/assessments` | History with filters (`predicted_class`, `priority`, `source`, `q`, `date_from`, `date_to`, `flagged`, `batch_id`) |
| GET | `/api/assessments/{id}` | One assessment with explanation |
| DELETE | `/api/assessments/{id}` | Delete an assessment |
| GET | `/api/assessments/export.csv` | CSV export with the same filters |
| GET | `/api/reports/{id}` | Printable HTML report |
| GET | `/api/overview`, `/api/analytics/dataset`, `/api/models`, `/api/explain/global` | Dashboard data |
| GET | `/api/samples`, `/api/samples/random`, `/api/samples/{record_id}` | Held-out records |

Inputs are validated with Pydantic (physiologically plausible bounds); errors return clear messages.

## Project structure

```
FetalGuard-AI/
  data/raw/                 downloaded + bundled source data
  data/processed/           fetal_health.csv (validated, de-duplicated), train.csv, holdout.csv
  notebooks/                01_eda.ipynb, 02_model_experiments.ipynb (executed)
  ml/                       config, preprocessing, eda, train, evaluate, predict, explain
  models/                   best_model.joblib, all_models.joblib, metrics.json
  backend/                  main.py, schemas.py, database.py, services.py, seed_demo.py, routes/
  frontend/                 React + TypeScript + Tailwind CSS + Recharts (Vite)
  tests/                    test_preprocessing.py, test_prediction.py (22 tests)
  reports/                  EDA charts, project report, viva slides
```

## Larger dataset: JNU-CTG (optional)

The UCI data has 2,126 records. The largest open CTG dataset, **JNU-CTG** (20,769 thirty-minute antepartum
recordings from 12,606 pregnancies, raw FHR + UC, expert FIGO Normal/Abnormal labels, CC BY 4.0), can be
downloaded and turned into the same 21 features:

```bash
python ml/jnu_ctg.py download   # 157 MB from Zenodo -> data/external/ (git-ignored)
python ml/jnu_ctg.py build      # UCI-style features -> data/processed/jnu_ctg_uci_features.csv
python ml/jnu_ctg.py baseline   # patient-grouped CV, Normal vs Abnormal
```

See [`docs/datasets.md`](docs/datasets.md) for the comparison with every other public CTG dataset and the
caveats (binary labels, approximated features, patient-level splitting).

## Limitations

- Small, single-source dataset (2,113 unique records from a single Portuguese source). External
  validation on another hospital's data is needed before any claim of generalisation.
- Labels are expert consensus classes, not confirmed outcomes. The model measures agreement with experts.
- Suspect is the weakest class (recall 79%); it is a borderline category where specialists also disagree.
- Features are pre-extracted. Working from raw CTG signals or paper images would need a separately validated
  feature-extraction pipeline (out of scope).
- SHAP values show associations the model learned, not causes. Correlated features (histogram mean,
  median, mode) share credit.
- Probabilities are well calibrated on this holdout (ECE 0.004), but most predictions are above 90%
  confidence, so the low-confidence region rests on few records.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, joblib, FastAPI, Pydantic, SQLite,
React 19, TypeScript, Tailwind CSS 4, Recharts, Vite. No paid APIs. Typeface: Atkinson Hyperlegible
(bundled), chosen for legibility of numbers.

Data: Ayres-de Campos, D., Bernardes, J., Garrido, A., Marques-de-Sá, J., Pereira-Leite, L. (2000).
*SisPorto 2.0: A program for automated analysis of cardiotocograms.* J Matern Fetal Med 5:311-318.
UCI ML Repository, dataset 193, https://archive.ics.uci.edu/dataset/193/cardiotocography (CC BY 4.0).
