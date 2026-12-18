"""Smoke tests for the deep models: shapes, a short training run that learns a planted signal."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fetalguard.deep import models as M  # noqa: E402
from fetalguard.deep import train as TR  # noqa: E402
from fetalguard.deep.data import T, trace_tensor  # noqa: E402
from fetalguard.synthetic import add_artifacts, make_trace  # noqa: E402


@pytest.mark.parametrize("name", list(M.MODELS))
def test_forward_shapes(name):
    model, cin = M.make(name)
    out = model(torch.zeros(4, cin, T))
    assert out.shape == (4,)


def test_trace_tensor_channels():
    fhr, uc, _ = make_trace(minutes=40, seed=0)
    x = trace_tensor(add_artifacts(fhr, gaps=[(2000, 120)]), uc)
    assert x.shape == (3, T)
    assert abs(x[0].mean()) < 0.5                      # 140 bpm -> 0
    assert x[2].min() == 0 and x[2].max() == 1          # the gap shows in the quality channel


def test_short_training_learns_planted_signal():
    rng = np.random.default_rng(0)
    n = 160
    X = rng.normal(0, 0.3, (n, 3, T)).astype(np.float32)
    X[:, 2] = 1
    y = rng.integers(0, 2, n)
    X[y == 1, 0, 600:900] -= 1.5                         # positives carry a 5-min deceleration
    groups = np.arange(n)
    model, info = TR.fit("CNN1D", X, y, groups, seed=0, max_epochs=6, patience=6, batch=32)
    p = TR.predict(model, X[:, :2])
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, p) > 0.9
    assert info["epochs_run"] >= 1
