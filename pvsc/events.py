"""Shading scenario generator applied to measured 1-min PV power.

Two kinds of partial shading are laid over a measured year:

* a static obstacle (a building or tree) occupying a box in solar azimuth and
  elevation. While the sun is inside the box, the number of shaded submodules per
  string grows with how deep the sun sits below the obstacle's top edge. It recurs
  every day the sun's path crosses the box, so it is predictable from geometry;
* transient obstructions (debris, leaves, droppings, partial snow) that arrive as a
  Poisson process in daylight, last a lognormal time and shade a random pattern
  from the library. They are not predictable from geometry or from past days.

For each minute we get a pattern index; the measured power is multiplied by the
ratio r(pattern, kd, G) from the bypass-diode array model (pvsc.shading), so a
shaded minute under overcast sky (kd near 1) loses almost nothing, as it should.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from . import shading as S

# shaded submodules in each of the two strings (12 modules x 3 submodules each)
PATTERNS = [(0, 0), (1, 0), (3, 0), (6, 0), (12, 0), (3, 3), (6, 6), (24, 0), (12, 12), (36, 0), (24, 24)]
KDS = np.array([0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0])
GS = np.array([100, 200, 350, 500, 700, 900, 1100.0])


def build_table(T=40.0):
    r = S.loss_table([list(p) for p in PATTERNS], KDS, GS, T=T, n_mod=12, n_str=2)
    return np.clip(r, 0.0, 1.0)


class Ratio:
    def __init__(self, table):
        self.f = [RegularGridInterpolator((KDS, GS), table[i], bounds_error=False, fill_value=None)
                  for i in range(len(PATTERNS))]

    def __call__(self, pidx, kd, G):
        out = np.ones(len(pidx))
        kd = np.clip(kd, KDS[0], KDS[-1])
        G = np.clip(G, GS[0], GS[-1])
        for i in np.unique(pidx):
            if i == 0:
                continue
            m = pidx == i
            out[m] = self.f[i](np.c_[kd[m], G[m]])
        return np.clip(out, 0.0, 1.0)


def static_pattern(az, elev, box=(95.0, 135.0, 28.0)):
    """Pattern index from a static obstacle box (az_lo, az_hi, top elevation)."""
    lo, hi, top = box
    inside = (az >= lo) & (az <= hi) & (elev < top) & (elev > 0)
    depth = np.where(inside, (top - elev) / top, 0.0)   # 0 at the top edge, 1 at the horizon
    # deeper -> more submodules shaded; map to library entries of growing severity
    ladder = np.array([1, 2, 3, 4, 7, 9])               # (1,0),(3,0),(6,0),(12,0),(24,0),(36,0)
    k = np.minimum((depth * len(ladder)).astype(int), len(ladder) - 1)
    return np.where(inside, ladder[k], 0)


def transient_pattern(index, day_mask, rate_per_day=1.5, med_min=40.0, sigma=1.0, seed=0):
    """Pattern index per minute from Poisson transient events in daylight minutes."""
    rng = np.random.default_rng(seed)
    n = len(index)
    p = np.zeros(n, int)
    days = np.flatnonzero(day_mask)
    n_day_min = len(days)
    n_ev = rng.poisson(rate_per_day * n_day_min / (60 * 10.0))   # ~10 daylight hours a day
    starts = rng.choice(days, size=n_ev, replace=False) if n_ev else np.array([], int)
    durs = np.maximum(1, rng.lognormal(np.log(med_min), sigma, n_ev).astype(int))
    pats = rng.choice(np.arange(1, len(PATTERNS)), size=n_ev,
                      p=_transient_weights())
    for s, d, q in zip(starts, durs, pats):
        e = min(n, s + d)
        p[s:e] = np.maximum(p[s:e], q)
    return p, np.c_[starts, durs, pats] if n_ev else np.zeros((0, 3), int)


def _transient_weights():
    w = np.array([3, 3, 2, 2, 2, 1.5, 1, 1, 0.5, 0.5], float)   # light events more common
    return w / w.sum()


def severity(p_a, p_b, table):
    """Combine two pattern indices by taking the one with the larger loss at mid irradiance."""
    loss = 1 - table[:, 3, 3]
    return np.where(loss[p_a] >= loss[p_b], p_a, p_b)


def apply(frame, table, box=(95.0, 135.0, 28.0), seed=0, rate_per_day=1.5, static=True):
    """Return shaded power, ratio, pattern index and true class per minute."""
    ratio = Ratio(table)
    ps = static_pattern(frame.az.values, frame.elev.values, box) if static else np.zeros(len(frame), int)
    pt, events = transient_pattern(frame.index, frame.day.values, rate_per_day=rate_per_day, seed=seed)
    pidx = severity(ps, pt, table)
    kd = frame.kd.fillna(1.0).values
    G = frame.poa.fillna(0).values
    r = ratio(pidx, kd, G)
    r = np.where(frame.day.values, r, 1.0)
    loss = 1 - r
    cls = np.searchsorted(S.CLASS_EDGES, loss)
    cls = np.where(pidx == 0, 0, cls)
    return dict(P=frame.P.values * r, r=r, pidx=pidx, cls=cls, static=ps, transient=pt, events=events)
