# III. Dataset and Methodology (draft)

_Draft for the AI372 term paper (IEEE conference format, section III). Every number is produced by
the scripts named in brackets and can be regenerated; see `docs/v2/phase1_report.md` for the full
data audit._

## A. Datasets

Three public cardiotocography (CTG) datasets were used. Table I summarises them.

**TABLE I. Datasets**

| | UCI Cardiotocography [1] | CTU-UHB Intrapartum CTG [2] | JNU-CTG [3] |
|---|---|---|---|
| Source | UCI ML Repository, id 193 (also Kaggle "Fetal Health Classification") | PhysioNet, ctu-uhb-ctgdb 1.0.0 | Zenodo record 21800730 (v1.0.0) |
| Setting | Portugal, exams dated up to 1998 | intrapartum (labour), Czech Republic, 2010-2012 | antepartum, Guangzhou, China |
| Unit | CTG segment | recording (one per delivery) | 30-min recording |
| Size | 2,126 segments from 352 exams | 552 recordings | 20,769 recordings from 12,606 pregnancies |
| Input | 21 features computed by SisPorto 2.0 | raw FHR + UC, 4 Hz, 60-90 min | raw FHR + UC, 4 Hz, 30 min |
| Target used | expert NSP class: Normal 1,655 / Suspect 295 / Pathological 176 | umbilical-artery pH < 7.05: 40 positive (7.2 %) | expert FIGO label: Normal 9,598 / Abnormal 11,171 |
| Licence | CC BY 4.0 | ODC-By 1.0 | CC BY 4.0 |

Links: https://archive.ics.uci.edu/dataset/193/cardiotocography ;
https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/ ; https://zenodo.org/records/21800730

**Why these datasets.** UCI is the standard benchmark used by most published CTG classifiers, so it
allows a comparison with prior work. CTU-UHB is the only open dataset whose label is an objective
outcome (cord blood pH) rather than an expert opinion. JNU-CTG is the largest open CTG dataset and
gives enough recordings to train models on raw signals. Together they let the project test whether
a model that works on one dataset generalises to another.

**Data audit findings that shaped the method** [`scripts/v2/phase1_build.py`]:
1. *UCI rows are not independent.* The 2,126 rows are segments of only 352 exams (median 4 segments
   per exam, maximum 34), and 24 rows are exact duplicates within an exam. A random row split puts
   segments of the same exam in both train and test. With identical XGBoost settings, random-row
   5-fold CV gave macro-F1 0.922 against 0.858 for exam-grouped CV, and Pathological recall 0.928
   against 0.860. All splits in this work are therefore grouped.
2. *Signal quality is related to the label.* In CTU-UHB, 18 % of recordings with poor signal in the
   last 30 minutes were acidaemic, against 4-5 % of good-quality ones. In JNU-CTG, 73 % of poor
   traces are labelled Abnormal, against 52 % of good ones. Quality features are therefore kept out
   of the main models and tested separately.
3. *The JNU expert label is not associated with neonatal outcome.* Asphyxia occurs in 0.75 % of
   Normal-labelled and 0.74 % of Abnormal-labelled recordings, so the JNU task measures agreement
   with expert reading, not risk prediction.

## B. Preprocessing of raw signals

Raw FHR and UC traces (CTU-UHB, JNU-CTG) pass through one pipeline [`fetalguard/signal/preprocess.py`]:

1. Resampling to 4 Hz (NaN-aware block averaging or interpolation).
2. Signal loss: zero or missing samples are marked missing.
3. Range check: FHR outside 50-210 bpm is rejected.
4. Spike and jump removal: a sample more than 25 bpm from the previous accepted value is rejected
   until a stable run of 5 samples within 10 bpm begins (the rule used for CTU-UHB by Chudacek et
   al. [2]).
5. Maternal heart-rate pick-up (heuristic): stretches of at least 5 s at half or double the local
   baseline, and square plateaus at least 20 s long in the 50-110 bpm band entered and left by steps
   of at least 20 bpm, are masked.
6. Gaps up to 15 s are linearly interpolated, and longer gaps are left missing.

Each sample keeps a status code, and a **signal-quality score** is computed per 60-s segment and per
recording: the fraction of measured samples plus half the fraction of interpolated ones, graded good
(>= 0.85), acceptable (0.60-0.85) or poor (< 0.60) [`fetalguard/signal/quality.py`].

## C. Feature extraction

From each cleaned trace (for CTU-UHB, the last 30 minutes before delivery), two feature groups were
computed [`fetalguard/features/`]:

- **FIGO 2015 / NICE 2022 features (22):** baseline FHR and its variability over time,
  accelerations (>= 15 bpm for >= 15 s), decelerations (>= 15 bpm for >= 15 s), typed as early,
  late, variable, prolonged or unmatched by their timing relative to contractions, deceleration
  depth, duration and area, contraction rate, variability bandwidth with minutes of reduced (< 5
  bpm) and increased (> 25 bpm) variability, Dawes-Redman short- and long-term variation, a
  sinusoidal-pattern check, and a rule-based FIGO class.
- **UCI-compatible features (16):** the SisPorto definitions re-implemented on raw signals (baseline,
  accelerations, contractions, light, severe and prolonged decelerations by duration, abnormal STV
  and LTV, histogram width, min, max, mode, mean, median and tendency). Five UCI features (MLTV,
  histogram variance, number of peaks, number of zeros, fetal movements) could not be reproduced
  from raw signals and are excluded from raw-signal models.

Validation: 16 unit tests on synthetic traces with known ground truth; distribution comparison with
UCI (on CTU-UHB first-stage segments, every one of the 16 features except light decelerations lies within 0.4 IQR of the UCI median, and labour has more decelerations); and
agreement with the 108 features the JNU-CTG authors ship (Spearman 0.98 for baseline, 0.85 for STV,
0.71 for acceleration and deceleration counts) [`scripts/v2/validate_features.py`].

The UCI task uses the 21 original UCI features as published.

## D. Labels and data splits

| Task | Dataset | Target | Positive / classes |
|---|---|---|---|
| T1 | UCI | NSP 3-class | Normal / Suspect / Pathological |
| T2 | JNU-CTG | expert FIGO Normal vs Abnormal | Abnormal 53.8 % |
| T3 | CTU-UHB | umbilical-artery pH < 7.05 (acidaemia) | 7.2 % |

Each dataset was split once, with a fixed seed (42), into a **held-out test set (about 20 %)** and a
**development set divided into 5 cross-validation folds**, using stratified group k-fold so that no
exam (UCI), pregnancy (JNU-CTG) or delivery (CTU-UHB) appears on both sides [`fetalguard/splits.py`].
A leakage assertion runs after every split and in the test suite. The test sets hold 425 UCI
segments (71 exams), 4,154 JNU-CTG recordings (2,583 pregnancies) and 111 CTU-UHB recordings (8
acidaemic). Every algorithm is evaluated on the **same test set** for its task.

## E. Algorithms

Five classical classifiers were compared on each task [`fetalguard/models/classical.py`]:

1. **Logistic regression (LR)**: a linear baseline with L2 regularisation.
2. **Support vector machine (SVM)**: RBF kernel.
3. **Random forest (RF)**: a bagged ensemble of decision trees.
4. **XGBoost**: gradient-boosted trees with histogram splits.
5. **LightGBM**: gradient-boosted trees with leaf-wise growth.

Missing values were median-imputed and, for LR and SVM, features standardised, with both steps
fitted on the training data only inside a scikit-learn pipeline. Class imbalance was handled with
balanced class weights (balanced sample weights for XGBoost). A later step compares this with SMOTE
and focal loss.

## F. Training and hyper-parameter tuning

Hyper-parameters were tuned with Optuna (TPE sampler, seed 42, 30 trials per model and task; 15 for
the SVM on JNU-CTG, tuned on a 4,000-recording group-level subsample for run time). Each trial was
scored by the mean over the 5 grouped development folds, using balanced accuracy for T1 and ROC-AUC
for T2 and T3. The best configuration was refitted on the whole development set and evaluated
**once** on the test set. The test set was not used for any tuning or model selection.

## G. Evaluation metrics

Following the course guidelines and the clinical priority of not missing a compromised fetus:
accuracy, precision, recall (sensitivity), specificity and F1; balanced accuracy and macro-F1 for the
imbalanced 3-class task, with per-class recall (Pathological recall is the primary clinical metric);
ROC-AUC and PR-AUC for the binary tasks; and sensitivity at a 15 % false-positive rate, the operating
point reported by Petrozziello et al. [4]. 95 % confidence intervals come from 1,000 bootstrap
resamples of the test set that resample whole exams or pregnancies.

## H. Tools

Python 3.12, NumPy, pandas, SciPy, scikit-learn 1.10, XGBoost 3.4, LightGBM 4.7, Optuna 5.1,
imbalanced-learn, wfdb (cross-check of the CTU-UHB reader), Matplotlib, and pytest for 55 tests.
Code: https://github.com/abdu11ah11-code/FetalGuard-AI-v2. AI assistance (Claude) was used for code
and drafting, as the course guidelines require to be disclosed.

## References (for this section)
[1] D. Ayres-de-Campos et al., "SisPorto 2.0: a program for automated analysis of cardiotocograms," J. Matern. Fetal Med., 2000; dataset: UCI ML Repository, Cardiotocography, 2010.
[2] V. Chudacek et al., "Open access intrapartum CTG database," BMC Pregnancy and Childbirth, vol. 14, 16, 2014.
[3] JNU-CTG: Jinan University clinical CTG dataset, v1.0.0, Zenodo, doi:10.5281/zenodo.21800730.
[4] A. Petrozziello et al., "Multimodal convolutional neural networks to detect fetal compromise during labor and delivery," IEEE Access, vol. 7, pp. 112026-112036, 2019.
[5] D. Ayres-de-Campos, C. Y. Spong, E. Chandraharan, "FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography," Int. J. Gynecol. Obstet., 131(1), 2015.
