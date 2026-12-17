"""Training loop for the deep models.

Protocol per CV fold (no information from the scored fold or the test set is used):
* the 4 training folds are split again by group: 85 % fit, 15 % early-stopping set;
* loss: BCE-with-logits with pos_weight = n_neg / n_pos (class weights, step 2 decision);
* AdamW, one-cycle learning rate, early stopping on early-stopping-set ROC-AUC (patience 8);
* augmentation on fit batches: random shift of up to +-2 min (vacated samples marked missing),
  Gaussian noise (0.02) on FHR / UC, random gain (+-5 %) on UC;
* the scored fold gets predictions from the best epoch; the test set gets the mean prediction of
  the 5 fold models.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from . import models as M


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _augment(x, rng):
    b, c, t = x.shape
    x = x.clone()
    shifts = rng.integers(-120, 121, b)
    for i, s in enumerate(shifts):
        if s:
            x[i] = torch.roll(x[i], int(s), -1)
            if s > 0:
                x[i, :, :s] = 0
            else:
                x[i, :, s:] = 0
    x[:, :2] += 0.02 * torch.randn_like(x[:, :2])
    x[:, 1] *= torch.from_numpy(rng.uniform(0.95, 1.05, (b, 1))).float().to(x.device)
    return x


@torch.no_grad()
def predict(model, X, batch=512, dev=None):
    dev = dev or device()
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=dev)
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out)


def fit(name, X, y, groups, seed=0, max_epochs=40, patience=8, batch=128, lr=1e-3, wd=1e-2, verbose=False, init_model=None):
    """Train one model; returns (model, info). X is (n, 3, T); channels chosen by the model type."""
    dev = device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ug = np.unique(groups)
    es_groups = set(rng.choice(ug, max(1, int(0.15 * len(ug))), replace=False))
    es = np.array([g in es_groups for g in groups])
    if len(np.unique(y[es])) < 2:  # make sure the early-stopping set has both classes
        pos = np.flatnonzero(y == 1)
        es[rng.choice(pos, max(1, len(pos) // 7), replace=False)] = True
    if init_model is not None:  # transfer learning: start from pre-trained weights
        model, cin = init_model, 2
    else:
        model, cin = M.make(name)
    model.to(dev)
    sel = slice(0, cin) if cin == 2 else slice(0, 3)
    Xf, yf = X[~es][:, sel], y[~es]
    Xe, ye = X[es][:, sel], y[es]
    pos_weight = torch.tensor((yf == 0).sum() / max((yf == 1).sum(), 1), dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = max(1, int(np.ceil(len(yf) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max_epochs * steps)
    Xf_t = torch.as_tensor(Xf.astype(np.float32))
    yf_t = torch.as_tensor(yf.astype(np.float32))
    best, best_state, best_ep, wait, hist = -1.0, None, 0, 0, []
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(yf)))
        tot = 0.0
        for i in range(steps):
            idx = perm[i * batch:(i + 1) * batch]
            if len(idx) < 2:
                continue
            xb = _augment(Xf_t[idx].to(dev), rng)
            yb = yf_t[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        pe = predict(model, Xe, dev=dev)
        auc = roc_auc_score(ye, pe) if len(np.unique(ye)) > 1 else 0.5
        hist.append((ep, tot / len(yf), auc))
        if verbose:
            print(f"    ep {ep:2d} loss {tot / len(yf):.4f} es-auc {auc:.3f}")
        if auc > best:
            best, best_state, best_ep, wait = auc, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_es_auc": best, "best_epoch": best_ep, "epochs_run": len(hist),
                   "seconds": round(time.time() - t0, 1), "history": hist, "channels": cin}
