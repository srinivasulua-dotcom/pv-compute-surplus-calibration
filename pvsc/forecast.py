"""Minute-level PV power forecasts at 5-60 min horizons, shading-blind vs shading-aware.

Power is averaged into 5-min slots. For slot t and horizon h (slots ahead), the
target is the mean power in slot t+h. Both forecasters see past power, the
clear-sky power proxy and the sun's position at the target slot. The aware
forecaster also sees the array's observed shading class (from the I-V
classifier), how long that class has lasted, and the class observed at the same
slot one day earlier. Each forecaster is a gradient-boosted quantile model; the
lower quantile is then calibrated split-conformally (CQR, one-sided) so that
P(actual < lower bound) is at most alpha on held-out weeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SLOT = "5min"
HORIZONS = list(range(1, 13))          # 5 ... 60 min ahead
PER_DAY = 288


def slots(frame, P, obs_cls, true_cls, k_cs):
    """5-min slot table: mean power, clear-sky proxy, sun position, classes."""
    df = pd.DataFrame(dict(P=P, Pcs=k_cs * frame.poa_cs.fillna(0).values, az=frame.az.values,
                           elev=frame.elev.values, obs=obs_cls, cls=true_cls,
                           day=frame.day.values.astype(float)), index=frame.index)
    agg = df.resample(SLOT).agg(dict(P="mean", Pcs="mean", az="mean", elev="mean",
                                     obs="last", cls="max", day="mean"))
    agg["P"] = agg.P.interpolate(limit=3).fillna(0.0)
    agg["P"] = np.where(agg.elev < 0, 0.0, agg.P)
    agg["obs"] = agg.obs.fillna(0).astype(int)
    agg["cls"] = agg.cls.fillna(0).astype(int)
    return agg


def features(agg, h, aware):
    P, Pcs = agg.P.values, agg.Pcs.values
    n = len(agg)
    def lag(x, k):
        out = np.full(n, np.nan); out[k:] = x[:n - k]; return out
    def lead(x, k):
        out = np.full(n, np.nan); out[:n - k] = x[k:]; return out
    eps = 50.0
    kc = P / np.maximum(Pcs, eps)
    F = dict(P0=P, P1=lag(P, 1), P2=lag(P, 2), P3=lag(P, 3), P6=lag(P, 6), P12=lag(P, 12),
             kc0=kc, kc1=lag(kc, 1), kc3=lag(kc, 3), kcsd=pd.Series(kc).rolling(6).std().values,
             Pcs0=Pcs, Pcsh=lead(Pcs, h), azh=lead(agg.az.values, h), elh=lead(agg.elev.values, h),
             Pday=lag(P, PER_DAY - h) if PER_DAY > h else np.nan)
    if aware:
        obs = agg.obs.values.astype(float)
        run = np.zeros(n)
        for t in range(1, n):
            run[t] = run[t - 1] + 1 if obs[t] == obs[t - 1] and obs[t] > 0 else 0
        F.update(obs0=obs, obs1=lag(obs, 1), obsrun=run, obsday=lag(obs, PER_DAY - h),
                 obsdayh=lag(obs, PER_DAY - 2 * h) if PER_DAY > 2 * h else np.nan)
    X = pd.DataFrame(F, index=agg.index)
    y = lead(P, h)
    return X, y


def split_weeks(index):
    w = ((index - index[0]).days // 7) % 4
    return np.asarray(w)


class QModel:
    def __init__(self, qs=(0.1, 0.5), seed=0):
        self.qs = qs
        self.m = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300,
                                                   learning_rate=0.05, max_leaf_nodes=31,
                                                   random_state=seed) for q in qs}

    def fit(self, X, y):
        for q, m in self.m.items():
            m.fit(X, y)
        return self

    def predict(self, X):
        return {q: m.predict(X) for q, m in self.m.items()}


def cqr_lower(lo_cal, y_cal, alpha):
    """One-sided CQR offset so that P(y < lo - c) <= alpha."""
    s = lo_cal - y_cal                      # positive where actual falls below the bound
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(s)[min(k, n) - 1]
