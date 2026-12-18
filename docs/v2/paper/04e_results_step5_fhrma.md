# IV-E. Validation of the feature detector against expert annotation (draft, Phase 2 step 5)

Table: `reports/v2/phase2/step5_table.md`. Example trace: `reports/v2/phase2/step5_fhrma_example.png`.
Regenerate with `python scripts/v2/download_data.py fhrma` and then
`python scripts/v2/phase2_step5_fhrma.py` (about 20 seconds).

**Data.** The FHRMA dataset (Boudet et al. 2019; Houze de l'Aulnoit et al. 2019) provides FHR
recordings with an expert-consensus baseline curve and expert-marked accelerations, decelerations and
overshoots. The authors withhold the annotations of their 90 test records, so the 66 public training
records were used: 584 expert accelerations and 907 decelerations. The FetalGuard detector (Section
III-C) is rule-based and was designed before this dataset was opened, so nothing was tuned on it.
The FHRMA authors also publish the outputs of other methods on the same records, and all methods
were scored with one script that follows the FHRMA toolbox definitions.

**Results.**

| Method | Baseline RMSD (bpm) | Time > 15 bpm off (%) | MADI (%) | Acceleration F1 | Deceleration F1 |
|---|---|---|---|---|---|
| WMFB (Boudet 2019)* | 4.42 | 1.05 | 6.49 | 0.675 | 0.741 |
| **FetalGuard (ours)** | **5.36** | **1.90** | **11.34** | **0.642** | **0.719** |
| Wrobel | 8.05 | 4.08 | 12.00 | 0.610 | 0.641 |
| Maeda | 7.38 | 6.67 | 15.69 | 0.553 | 0.642 |
| Ayres-de-Campos (SisPorto) | 8.23 | 7.98 | 15.16 | 0.564 | 0.649 |

*WMFB was developed by the FHRMA authors with these 66 records as its training set, so its scores
here are in-sample and favour it.

The FetalGuard detector agrees with the experts better than the three classic published methods,
including the SisPorto method that produced the UCI features, on every baseline metric and on both
event F1 scores. It is second only to WMFB, which was trained on these records. Our deceleration
sensitivity is 0.863 and our PPV 0.615. The main disagreement is over-detection: the detector found 1,378
decelerations where the experts marked 907. That is consistent with the high deceleration counts seen on CTU-UHB
(Section III-C). Raising the 15-s / 15-bpm threshold, or merging events closer than 30 s, is a
possible refinement. It was left unchanged so that this remains an untuned validation.

**Implementation notes.** Matching uses the FHRMA rule: events overlap by more than 5 s at both ends,
and unmatched accelerations near an expert "overshoot" are neutral. Counts are pooled over records
and F1 is the standard harmonic mean. The toolbox's handling of doubled matches and its
`filteraccident` step were not reproduced, so the absolute values may differ slightly from those
published by the FHRMA authors. The ranking is computed with identical code for every method.

Citation (required by the dataset licence): Boudet S. et al., "Fetal heart rate signal dataset for
training morphological analysis methods and evaluating them against an expert consensus," Preprints
2019, doi:10.20944/preprints201907.0039.v1; Houze de l'Aulnoit A. et al., Biomed. Signal Process.
Control 49:113-123, 2019.
