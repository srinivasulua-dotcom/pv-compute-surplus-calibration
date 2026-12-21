"""Shading-state classifier on array I-V curves (the Paper 1 component).

We simulate I-V sweeps of the 2-string array from the bypass-diode model with
random shading pattern, irradiance, diffuse fraction and temperature, add
measurement noise, and train a small 1-D CNN that maps a sweep to one of four
loss classes (none / light / moderate / severe). The trained network's
confusion, measured on held-out sweeps binned by pattern and irradiance, is what
the forecaster sees in the year-long simulation: at each sweep the observed class
is drawn from the confusion row of the true condition.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import shading as S
from . import events as E

NV = 64


def sweep(pattern, G, kd, T, rng, noise=0.01):
    V, I, P = S.array_iv(list(pattern), G, kd, T, n_mod=12, npts=300)
    Voc_ref, Isc_ref = 430.0, 2 * 8.96
    v = np.linspace(0, 1.0, NV) * Voc_ref
    i = np.interp(v, V, I, right=0.0)
    i = i / max(I.max(), 1e-6)              # shape only: normalised by sweep's own Isc
    i = i + rng.normal(0, noise, NV)
    di = np.gradient(i)
    return np.stack([i, di * 10]).astype(np.float32), P.max()


def make_set(n, seed=0, p0=0.35):
    rng = np.random.default_rng(seed)
    w = np.r_[p0, (1 - p0) * E._transient_weights()]
    X = np.zeros((n, 2, NV), np.float32)
    y = np.zeros(n, int)
    meta = np.zeros((n, 4))
    for k in range(n):
        pi = rng.choice(len(E.PATTERNS), p=w)
        G = rng.uniform(50, 1150); kd = rng.uniform(0.15, 1.0); T = rng.uniform(5, 65)
        X[k], pm = sweep(E.PATTERNS[pi], G, kd, T, rng)
        base = S.gmpp([0, 0], G, 1.0, T)
        loss = 1 - pm / base
        y[k] = 0 if pi == 0 else int(np.searchsorted(S.CLASS_EDGES, loss))
        meta[k] = (pi, G, kd, T)
    return X, y, meta


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(2, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(4),
            nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        return self.f(x)


def train(X, y, epochs=30, seed=0):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt), 256):
            idx = perm[b:b + 256]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
    return net


def predict(net, X):
    with torch.no_grad():
        return net(torch.tensor(X)).argmax(1).numpy()


G_BINS = np.array([0, 200, 400, 700, 2000])


def confusion_by_condition(meta, y_true, y_pred):
    """Counts of predicted class by (true class, pattern, G-bin), shape (4, n_pattern, n_gbin, 4)."""
    npat, ng = len(E.PATTERNS), len(G_BINS) - 1
    C = np.zeros((4, npat, ng, 4))
    gb = np.clip(np.searchsorted(G_BINS, meta[:, 1]) - 1, 0, ng - 1)
    for i in range(len(y_true)):
        C[y_true[i], int(meta[i, 0]), gb[i], y_pred[i]] += 1
    return C


def observe(pidx, true_cls, G, day, C, every=5, seed=0):
    """Observed class per minute: a sweep every `every` minutes, held until the next sweep.

    The observed class is drawn from the classifier's held-out confusion for the
    true class, pattern and irradiance bin; where that cell has fewer than 20 test
    sweeps, the true class's row of the overall confusion is used. Night minutes
    report class 0.
    """
    rng = np.random.default_rng(seed)
    n = len(pidx)
    obs = np.zeros(n, int)
    ng = len(G_BINS) - 1
    gb = np.clip(np.searchsorted(G_BINS, G) - 1, 0, ng - 1)
    tot = C.sum((1, 2))  # by true class only
    last = 0
    for t in range(n):
        if not day[t]:
            last = 0; obs[t] = 0; continue
        if t % every == 0:
            row = C[true_cls[t], pidx[t], gb[t]]
            if row.sum() < 20:
                row = tot[true_cls[t]]
            last = rng.choice(4, p=row / row.sum())
        obs[t] = last
    return obs
