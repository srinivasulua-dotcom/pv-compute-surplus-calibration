"""Joint calibration of the on-site PV surplus for minute-level compute scheduling.

The scheduler commits deferrable compute against the surplus S_t = PV_t - L_t, where
L_t is the interactive (non-deferrable) load. It needs a lower bound B_t with
P(S_t < B_t) <= alpha, so that opportunistic work is covered by PV with
probability at least 1 - alpha.

Bounds compared (all at a 5-min commitment lead, h = 1 slot, unless stated):

* median     : point forecast of S (no risk margin);
* pv_only    : conformal lower bound on PV at alpha, load at its median
               (PV-only conformal, as in hourly data-centre work);
* separate   : PV lower bound at alpha/2 minus load upper bound at alpha/2
               (union bound over the two parts);
* joint      : one conformal lower bound on S itself, from a normalised joint score
               s = (S_med - S) / spread (calibrate the aggregate, not the parts);
* joint_rss  : the aggregate built from the parts, as Paper 2's host margin:
               s = (P_med - L_med - S) / sqrt(sP^2 + sL^2), one conformal quantile;
* joint_aci  : joint, with adaptive conformal inference (online alpha_t);
* joint_ctrl : joint, with a feedback controller (quantile tracking) on the
               normalised margin itself, rather than on alpha as ACI does.

Models are gradient-boosted quantile regressors on lagged PV, load and clear-sky
features (pvsc.forecast).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PER_DAY = 288
EPS = 25.0  # spread floor (W) for the normalised scores


def _lag(x, k):
    n = len(x); o = np.full(n, np.nan)
    if k < n: o[k:] = x[:n - k]
    return o


def _lead(x, k):
    n = len(x); o = np.full(n, np.nan)
    if k < n: o[:n - k] = x[k:]
    return o


def features(df, h):
    """Common feature table for PV, load and surplus targets at lead h (slots)."""
    P, L, Pcs = df.P.values, df.L.values, df.Pcs.values
    S = P - L
    kc = P / np.maximum(Pcs, 50.0)
    tod = (df.index.hour * 60 + df.index.minute).values / 1440.0
    tod_h = _lead(tod, h)
    X = pd.DataFrame(dict(
        P0=P, P1=_lag(P, 1), P3=_lag(P, 3), P6=_lag(P, 6), P12=_lag(P, 12), Pday=_lag(P, PER_DAY - h),
        kc0=kc, kc1=_lag(kc, 1), kcsd=pd.Series(kc).rolling(6).std().values,
        Pcs0=Pcs, Pcsh=_lead(Pcs, h), elh=_lead(df.elev.values, h), azh=_lead(df.az.values, h),
        L0=L, L1=_lag(L, 1), L3=_lag(L, 3), L12=_lag(L, 12), Lday=_lag(L, PER_DAY - h),
        Lweek=_lag(L, 7 * PER_DAY - h), Lsd=pd.Series(L).rolling(6).std().values,
        S0=S, tod=tod_h, dow=_lead(df.index.dayofweek.values.astype(float), h)), index=df.index)
    Y = dict(P=_lead(P, h), L=_lead(L, h), S=_lead(S, h))
    return X, Y


def qfit(X, y, q, seed):
    m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                      max_leaf_nodes=31, random_state=seed)
    return m.fit(X, y)


def conf_q(scores, alpha):
    """Upper (1 - alpha) split-conformal quantile of scores."""
    s = np.sort(scores); n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return s[min(max(k, 1), n) - 1]


def fit_models(X, Y, tr, seed=0):
    """Quantile models: PV (lo, med), load (med, hi), surplus (lo, med)."""
    m = {}
    m["P_med"] = qfit(X[tr], Y["P"][tr], 0.5, seed)
    m["P_lo"] = qfit(X[tr], Y["P"][tr], 0.1, seed)
    m["L_med"] = qfit(X[tr], Y["L"][tr], 0.5, seed)
    m["L_hi"] = qfit(X[tr], Y["L"][tr], 0.9, seed)
    m["S_med"] = qfit(X[tr], Y["S"][tr], 0.5, seed)
    m["S_lo"] = qfit(X[tr], Y["S"][tr], 0.1, seed)
    return m


def predict(m, X):
    return {k: v.predict(X) for k, v in m.items()}


def scores(p, Y):
    """Nonconformity scores (larger = actual below the bound) for each method's part."""
    eps = EPS
    return dict(
        P=(p["P_lo"] - Y["P"]),                                    # CQR one-sided on PV
        L=(Y["L"] - p["L_hi"]),                                    # CQR one-sided on load
        S=(p["S_med"] - Y["S"]) / np.maximum(p["S_med"] - p["S_lo"], eps),   # normalised joint
        R=(p["P_med"] - p["L_med"] - Y["S"]) / rss_spread(p),               # aggregate of the parts
    )


def rss_spread(p, eps=None):
    eps = EPS if eps is None else eps
    sP = np.maximum(p["P_med"] - p["P_lo"], 0.0)
    sL = np.maximum(p["L_hi"] - p["L_med"], 0.0)
    return np.maximum(np.sqrt(sP ** 2 + sL ** 2), eps)


def static_bounds(pc, Yc, pt, alpha):
    """Surplus lower bounds on the test set for the static methods."""
    sc = scores(pc, Yc)
    eps = EPS
    qP = conf_q(sc["P"], alpha); qP2 = conf_q(sc["P"], alpha / 2)
    qL2 = conf_q(sc["L"], alpha / 2)
    qS = conf_q(sc["S"], alpha)
    qR = conf_q(sc["R"], alpha)
    spread = np.maximum(pt["S_med"] - pt["S_lo"], eps)
    return dict(
        joint_rss=pt["P_med"] - pt["L_med"] - qR * rss_spread(pt),
        median=pt["S_med"],
        pv_only=(pt["P_lo"] - qP) - pt["L_med"],
        separate=(pt["P_lo"] - qP2) - (pt["L_hi"] + qL2),
        joint=pt["S_med"] - qS * spread,
    ), dict(qS=qS, spread=spread)


def online_bounds(pc, Yc, pt, St, alpha, gamma=0.005, lr=0.2):
    """ACI and controller versions of the joint bound, run forward over the test slots.

    St: actual surplus on the test slots (revealed after each slot). Both start from
    the static calibration and update after every daylight slot.
    """
    eps = EPS
    sc = np.sort(scores(pc, Yc)["S"])
    spread = np.maximum(pt["S_med"] - pt["S_lo"], eps)
    n = len(St)
    aci = np.empty(n); ctl = np.empty(n)
    a_t = alpha
    k_t = conf_q(sc, alpha)
    scale = max(abs(k_t), 0.05)
    for t in range(n):
        q = conf_q(sc, min(max(a_t, 1e-4), 0.999)) if a_t > 0 else sc[-1] * 2
        aci[t] = pt["S_med"][t] - q * spread[t]
        ctl[t] = pt["S_med"][t] - k_t * spread[t]
        e_aci = float(St[t] < aci[t]); e_ctl = float(St[t] < ctl[t])
        a_t = a_t + gamma * (alpha - e_aci)
        # quantile tracking on the margin: up by lr*scale*(1-alpha) after a miss,
        # down by lr*scale*alpha after a covered slot (long-run miss rate -> alpha)
        k_t = k_t + lr * scale * (e_ctl - alpha)
    return dict(joint_aci=aci, joint_ctrl=ctl)
