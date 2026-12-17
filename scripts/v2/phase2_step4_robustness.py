"""Robustness of the step 4 headline (SimCLR linear probe on CTU-UHB):
1. sensitivity to the probe's regularisation C (0.01, 0.1, 1), using the saved seed-42 encoder;
2. a second, independent SimCLR pre-training run (seed 7), probed the same way.
Only development cross-validation is reported, so the test set is not consulted again.

    python scripts/v2/phase2_step4_robustness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.deep import data as D  # noqa: E402
from fetalguard.deep import models as M  # noqa: E402
from fetalguard.deep import transfer as TL  # noqa: E402
from fetalguard.paths import REPORTS, ROOT as R  # noqa: E402


def cv_probe(cnn, c, C):
    dev = c["split"] == "dev"
    E, y, f = TL.embed(cnn, c["X"][dev]), c["y"][dev].astype(int), c["fold"][dev]
    oof = np.zeros(len(y))
    for k in range(5):
        clf = TL.linear_probe(E[f != k], y[f != k], C=C)
        oof[f == k] = clf.predict_proba(E[f == k])[:, 1]
    return float(roc_auc_score(y, oof))


def main():
    c = D.load_cache("ctu")
    j = D.load_cache("jnu")
    res = {}
    m = M.CNN1D(cin=2)
    m.load_state_dict(torch.load(R / "models" / "v2" / "pretrain_ssl.pt", map_location="cpu"))
    for C in (0.01, 0.1, 1.0):
        res[f"seed42_C{C}"] = cv_probe(m, c, C)
        print(f"seed 42, C={C}: CTU CV AUC {res[f'seed42_C{C}']:.3f}", flush=True)
    dev = j["split"] == "dev"
    m2, _ = TL.pretrain_ssl(j["X"][dev].astype(np.float32), epochs=40, seed=7, verbose=False)
    for C in (0.01, 0.1, 1.0):
        res[f"seed7_C{C}"] = cv_probe(m2, c, C)
        print(f"seed 7, C={C}: CTU CV AUC {res[f'seed7_C{C}']:.3f}", flush=True)
    (REPORTS / "phase2" / "step4_robustness.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
