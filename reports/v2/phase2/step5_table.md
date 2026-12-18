# Phase 2 step 5: detector vs FHRMA expert consensus (66 training records)

Same evaluation code for every method. Baseline: per-record median of RMSD, % time > 15 bpm apart and MADI (lower is better). Events: pooled over records; match = overlap > 5 s at both ends (FHRMA rule).

| Method | Baseline RMSD (bpm) | Time > 15 bpm off (%) | MADI (%) | Accel. sens. | Accel. PPV | Accel. F1 | Decel. sens. | Decel. PPV | Decel. F1 |
|---|---|---|---|---|---|---|---|---|---|
| FetalGuard (ours) | 5.36 | 1.90 | 11.34 | 0.736 | 0.568 | 0.642 | 0.863 | 0.615 | 0.719 |
| WMFB (Boudet 2019, best published) | 4.42 | 1.05 | 6.49 | 0.709 | 0.645 | 0.675 | 0.885 | 0.638 | 0.741 |
| Ayres-de-Campos (SisPorto) | 8.23 | 7.98 | 15.16 | 0.769 | 0.445 | 0.564 | 0.879 | 0.514 | 0.649 |
| Wrobel | 8.05 | 4.08 | 12.00 | 0.777 | 0.502 | 0.610 | 0.928 | 0.490 | 0.641 |
| Maeda | 7.38 | 6.67 | 15.69 | 0.779 | 0.428 | 0.553 | 0.882 | 0.504 | 0.642 |

Expert events: 584 accelerations, 907 decelerations.