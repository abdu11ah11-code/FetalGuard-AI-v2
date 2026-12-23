# IV-G. Ensembles and final Phase 2 comparison (draft, Phase 2 step 6)

> **Corrected in Phase 3.** The ensemble's lead over XGBoost on CTU-UHB (p = 0.007) does not hold when its members are
> chosen without the scored births (AUC 0.799, p = 0.18). Part of every CTU-UHB score comes from recognising Caesarean
> births. The final text is in `docs/v2/paper/final/`; see also `reports/v2/phase3/`.

Full table: `reports/v2/phase2/final_results.md`. Graph: `reports/v2/phase2/final_comparison.png`.
Regenerate with `python scripts/v2/phase2_step6_ensemble.py` (under a minute, using the saved
predictions of steps 1-4).

**Ensembles.** Two ensembles per task were built only from development out-of-fold predictions:
1. **Top-3 average.** The three best single models by development CV, combined by averaging their
   rank-normalised scores (binary tasks) or their probabilities (soft vote, UCI).
2. **Stacking.** An L2 logistic-regression meta-model on the logits of all single models.

The stacking meta-model was cross-fitted over the same grouped folds, so its development score is
honest. CTU-UHB is compared on all 552 deliveries, with Platt-recalibrated scores and DeLong tests
(section IV-F). UCI and JNU-CTG are compared on their held-out test sets.

**TABLE: Best model per task (final Phase 2 results)**

| Task | Best single model | Best ensemble | Verdict |
|---|---|---|---|
| UCI 3-class (test, 425) | LightGBM: balanced accuracy 0.939 (0.88-0.98), accuracy 0.939, macro-F1 0.910, Pathological recall 0.914 | soft vote of LightGBM, XGBoost, SVM: 0.932 | no gain (-0.007, CI -0.023 to +0.003); **LightGBM is the final UCI model** |
| JNU-CTG expert label (test, 4,154) | CNN1D: AUC 0.898 (0.888-0.907), accuracy 0.813, F1 0.819 | top-3 average of CNN1D, multimodal CNN, CNN-LSTM: AUC 0.901 (0.891-0.909) | +0.003 (CI +0.001 to +0.005): statistically detectable on 4,154 recordings, clinically negligible |
| CTU-UHB pH < 7.05 (552 pooled) | SimCLR linear probe: AUC 0.810 (0.74-0.88) | top-3 average of SimCLR probe, Transformer, XGBoost: **AUC 0.829 (0.76-0.90)** | the only model significantly better than XGBoost on features (+0.076, DeLong p = 0.01) |

**Discussion.**
- *UCI:* averaging adds nothing, because the boosted-tree members make nearly the same errors. Stacking
  all five models was slightly worse (0.922), since weaker members (LR, SVM) add noise. With 425
  test segments from 71 exams, none of these differences is significant.
- *JNU-CTG:* the three convolutional networks are already strongly correlated. Averaging them gains
  0.003 AUC, and stacking the classical models on top gains the same, so the waveform models carry
  nearly all the information the features have.
- *CTU-UHB:* the three members are of different kinds: a self-supervised representation, a
  Transformer trained from scratch, and gradient-boosted FIGO features. Their errors are less
  correlated, and averaging them gives the best acidaemia discrimination of the project. Caveat: the
  members were chosen by development CV, and the development deliveries are part of the 552-delivery
  pooled estimate, so that estimate is slightly optimistic for the ensemble. On the 111 test
  deliveries alone, which played no part in the choice, it reaches AUC 0.912. Phase 3's external
  validation is the proper confirmation.
- *Comparison with the literature:* Petrozziello et al. reported AUC 0.81 on CTU-UHB for a multimodal
  CNN trained on about 30,000 Oxford births. Our ensemble's 0.83 (CI 0.76-0.90) is in the same
  range, using only public data. The CIs are wide, so "comparable" is the defensible claim, not
  "better".

**Final models carried into Phase 3:** UCI LightGBM; JNU-CTG CNN1D (or the top-3 network average);
CTU-UHB top-3 ensemble, with XGBoost on features as the interpretable baseline.
