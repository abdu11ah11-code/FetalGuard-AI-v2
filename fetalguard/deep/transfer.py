"""Pre-training on JNU-CTG and transfer to CTU-UHB (Phase 2, step 4).

Encoder: the CNN1D body from step 3 (FHR + UC, 1 Hz, 1,800 samples) -> 256-d pooled embedding.

Pre-training (JNU-CTG *development* recordings only; JNU test recordings are never used, and no
CTU-UHB recording is used):
  supervised     binary expert FIGO label, class-weighted BCE (same as step 3)
  self-supervised SimCLR (Chen et al. 2020): two augmented views of each trace, NT-Xent loss,
                 temperature 0.2; augmentations = time shift, Gaussian noise, FHR/UC gain,
                 random masking of 1-3 stretches of 1-3 min. No labels are used.

Transfer to CTU-UHB (same grouped folds, 3 seeds per fold, as step 3):
  linear probe   encoder frozen; L2 logistic regression on standardised embeddings
  fine-tune      whole network trained from the pre-trained weights with a 3x smaller learning rate
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from . import models as M
from .train import _augment, device


class Encoder(nn.Module):
    def __init__(self, cnn: M.CNN1D):
        super().__init__()
        self.body = cnn.body

    def forward(self, x):
        h = self.body(x)
        return torch.cat([h.mean(-1), h.amax(-1)], 1)


def _ssl_view(x, rng):
    v = _augment(x, rng)
    b, _, t = v.shape
    v[:, 0] = v[:, 0] * torch.from_numpy(rng.uniform(0.9, 1.1, (b, 1))).float().to(v.device)
    for i in range(b):
        for _ in range(rng.integers(1, 4)):
            ln = int(rng.integers(60, 181))
            st = int(rng.integers(0, t - ln))
            v[i, :, st:st + ln] = 0
    return v


def nt_xent(z1, z2, tau=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    n = z1.shape[0]
    sim.fill_diagonal_(-1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def pretrain_ssl(X, epochs=40, batch=256, lr=1e-3, seed=0, verbose=True):
    dev = device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cnn = M.CNN1D(cin=2)
    enc = Encoder(cnn).to(dev)
    proj = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev)
    params = list(enc.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = len(X) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    Xt = torch.as_tensor(X[:, :2].astype(np.float32))
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        enc.train()
        proj.train()
        perm = torch.from_numpy(rng.permutation(len(X)))
        tot = 0.0
        for i in range(steps):
            xb = Xt[perm[i * batch:(i + 1) * batch]].to(dev)
            loss = nt_xent(proj(enc(_ssl_view(xb, rng))), proj(enc(_ssl_view(xb, rng))))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        hist.append(tot / steps)
        if verbose:
            print(f"    ssl ep {ep:2d} loss {hist[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return cnn.cpu(), {"loss": hist, "seconds": round(time.time() - t0, 1)}


@torch.no_grad()
def embed(cnn, X, batch=512):
    dev = device()
    enc = Encoder(cnn).to(dev).eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch, :2].astype(np.float32), device=dev)
        out.append(enc(xb).float().cpu().numpy())
    cnn.cpu()
    return np.concatenate(out)


def linear_probe(Etr, ytr, C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(Etr, ytr)


def init_from(cnn_pre):
    """A fresh CNN1D whose body carries the pre-trained weights (head re-initialised)."""
    m = M.CNN1D(cin=2)
    m.body.load_state_dict(copy.deepcopy(cnn_pre.body.state_dict()))
    return m
