# Deceleration detector: cross-validated refinement against FHRMA (66 records)

Choice of depth / duration / merge-gap by 5-fold CV over records, repeated 10 times; numbers are pooled
over held-out folds only, then averaged over the 10 repeats. Matching is strict one-to-one (each expert and each
detected event used once); step 5 used the FHRMA overlap rule, under which one long merged event can match
several expert decelerations, so merging would be rewarded unfairly.

| Rule | Decel. found (held-out) | Sensitivity | PPV | F1 |
|---|---|---|---|---|
| FIGO default (15 bpm, 15 s, no merge) | 1378 | 0.856 | 0.563 | 0.679 |
| CV-chosen refinement | 996 | 0.720 | 0.656 | 0.686 (SD 0.005) |

Expert decelerations: 907. Setting chosen on all 66 records: depth 20 bpm, duration 15 s, merge gap 15 s (in-sample F1 0.699, 979 found).
Grid points chosen across the 50 CV training sets: 20/15/15: 29, 20/20/0: 11, 20/15/0: 8, 20/20/15: 1, 15/20/0: 1.

## All grid points on the 66 records (in-sample, for reference)

| Depth (bpm) | Duration (s) | Merge gap (s) | Found | Sensitivity | PPV | F1 | F1, FHRMA overlap rule |
|---|---|---|---|---|---|---|---|
| 15 | 15 | 0 | 1378 | 0.856 | 0.563 | 0.679 | 0.719 |
| 15 | 15 | 15 | 1263 | 0.811 | 0.583 | 0.678 | 0.718 |
| 15 | 15 | 30 | 1112 | 0.749 | 0.611 | 0.673 | 0.736 |
| 15 | 15 | 60 | 790 | 0.563 | 0.647 | 0.602 | 0.764 |
| 15 | 15 | 120 | 399 | 0.301 | 0.684 | 0.418 | 0.808 |
| 15 | 20 | 0 | 1148 | 0.785 | 0.620 | 0.693 | 0.723 |
| 15 | 20 | 15 | 1187 | 0.784 | 0.599 | 0.679 | 0.717 |
| 15 | 20 | 30 | 1080 | 0.735 | 0.618 | 0.671 | 0.736 |
| 15 | 20 | 60 | 779 | 0.559 | 0.651 | 0.601 | 0.765 |
| 15 | 20 | 120 | 396 | 0.299 | 0.684 | 0.416 | 0.807 |
| 15 | 30 | 0 | 848 | 0.659 | 0.705 | 0.681 | 0.702 |
| 15 | 30 | 15 | 1062 | 0.727 | 0.621 | 0.669 | 0.709 |
| 15 | 30 | 30 | 1019 | 0.702 | 0.625 | 0.661 | 0.729 |
| 15 | 30 | 60 | 755 | 0.541 | 0.650 | 0.591 | 0.758 |
| 15 | 30 | 120 | 391 | 0.295 | 0.685 | 0.413 | 0.807 |
| 20 | 15 | 0 | 1098 | 0.767 | 0.634 | 0.694 | 0.728 |
| 20 | 15 | 15 | 979 | 0.727 | 0.673 | 0.699 | 0.743 |
| 20 | 15 | 30 | 876 | 0.668 | 0.692 | 0.680 | 0.756 |
| 20 | 15 | 60 | 637 | 0.509 | 0.725 | 0.598 | 0.792 |
| 20 | 15 | 120 | 331 | 0.281 | 0.770 | 0.412 | 0.855 |
| 20 | 20 | 0 | 951 | 0.713 | 0.680 | 0.696 | 0.723 |
| 20 | 20 | 15 | 930 | 0.702 | 0.685 | 0.694 | 0.736 |
| 20 | 20 | 30 | 857 | 0.657 | 0.695 | 0.676 | 0.753 |
| 20 | 20 | 60 | 631 | 0.507 | 0.729 | 0.598 | 0.793 |
| 20 | 20 | 120 | 329 | 0.280 | 0.772 | 0.411 | 0.856 |
| 20 | 30 | 0 | 730 | 0.607 | 0.755 | 0.673 | 0.692 |
| 20 | 30 | 15 | 853 | 0.656 | 0.698 | 0.676 | 0.721 |
| 20 | 30 | 30 | 817 | 0.631 | 0.700 | 0.664 | 0.744 |
| 20 | 30 | 60 | 616 | 0.493 | 0.726 | 0.587 | 0.785 |
| 20 | 30 | 120 | 326 | 0.278 | 0.773 | 0.409 | 0.855 |
