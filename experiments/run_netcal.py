"""Joint net-surplus calibration + scheduling experiment.

For a PV site, a cluster trace and a seed: build the 5-min PV and interactive-load
series, fit quantile models (chronological split: train Jan-Apr, calibrate May,
test Jun-Dec 2016), form every method's surplus bound at each alpha, then run the
scheduler on the test months with the same batch jobs for every method.

Usage: python experiments/run_netcal.py --site 51 --trace google2019 --seed 0
Writes results/netcal_<site>_<trace>_s<seed>.csv (one row per method x alpha) and
results/cov_<site>_<trace>_s<seed>.csv (forecast-level coverage by month).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pvsc import netcal as NC  # noqa: E402
from pvsc import sched as SC  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
# 5-min cluster-trace arrays prepared with the Paper 2 repository (joint-conformal-vm-packing);
# set TRACE_DIR to the folder that holds them.
TRACE_DIR = os.environ.get("TRACE_DIR", os.path.join(ROOT, "data", "traces"))
TRACES = {t: os.path.join(TRACE_DIR, f"{t}_5min.npz") for t in ("google2019", "google2011", "alibaba")}
ALPHAS = (0.01, 0.05, 0.10)


def slot_frame(pv):
    kcs = float(np.nanmedian((pv.P / pv.poa)[pv.day & (pv.kc > 0.9)]))
    df = pd.DataFrame(dict(P=pv.P, Pcs=kcs * pv.poa_cs, elev=pv.elev, az=pv.az)).resample("5min").mean()
    df["P"] = df.P.interpolate(limit=3).fillna(0.0)
    df.loc[df.elev < 0, "P"] = 0.0
    return df


def build(site, trace, seed, load_frac=(0.15, 0.45)):
    pv = pd.read_pickle(os.path.join(ROOT, f"data/pv{site}_2016.pkl"))
    df = slot_frame(pv)
    C = float(df.P.quantile(0.999))
    n_days = len(df) // 288
    df["L"] = SC.interactive_bootstrap(TRACES[trace], n_days, load_frac[1] * C, load_frac[0] * C, seed=seed)
    return df, C


def run(site, trace, seed, h=1, out_dir=None, load_frac=(0.15, 0.45), jobs_per_day=12):
    df, C = build(site, trace, seed, load_frac)
    X, Y = NC.features(df, h)
    m = df.index.month.values
    elh = X.elh.values
    ok = np.isfinite(Y["S"]) & np.isfinite(X.Lweek.values) & (elh > 5)
    tr, ca, te = ok & (m <= 4), ok & (m == 5), ok & (m >= 6)
    models = NC.fit_models(X, Y, tr, seed)
    pc = NC.predict(models, X[ca]); pt = NC.predict(models, X[te])
    Yc = {k: v[ca] for k, v in Y.items()}; Yt = {k: v[te] for k, v in Y.items()}
    rows, cov = [], []
    # bound per test slot -> full-length array aligned to the decision slot t+h
    te_idx = np.flatnonzero(te) + h
    pv_act, L_act = df.P.values, df.L.values
    rng = np.random.default_rng(1000 + seed)
    sizes = SC.job_sizes(TRACES[trace])
    day_slots = (df.elev.values > 10) & (m >= 6)
    jobs = SC.make_jobs(len(df), day_slots, rng, sizes, rate_per_day=jobs_per_day,
                        mean_kwh=0.1 * C / 1000 * 1.0, pmax_w=0.15 * C)
    test_slots = np.flatnonzero(m >= 6)
    for a in ALPHAS:
        sb, _ = NC.static_bounds(pc, Yc, pt, a)
        sb.update(NC.online_bounds(pc, Yc, pt, Yt["S"], a))
        sb["oracle"] = Yt["S"]
        for name, b in sb.items():
            miss = Yt["S"] < b
            mon = df.index.month.values[te_idx]
            for mo in np.unique(mon):
                cov.append(dict(alpha=a, method=name, month=int(mo), miss=float(miss[mon == mo].mean())))
            full = np.full(len(df), -np.inf)
            full[te_idx] = b
            res = SC.simulate(pv_act, L_act, jobs, full, bmax_w=0.4 * C, slots=test_slots)
            met = SC.metrics(res, pv_act, L_act, jobs, test_slots)
            met.update(alpha=a, method=name, miss=float(miss.mean()),
                       miss_pos=float(miss[b > 0].mean()) if (b > 0).any() else np.nan,
                       mean_bound_kw=float(np.maximum(b, 0).mean() / 1000), C_kw=C / 1000,
                       site=site, trace=trace, seed=seed, h=h)
            rows.append(met)
    out_dir = out_dir or os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{site}_{trace}_s{seed}" + (f"_h{h}" if h != 1 else "")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"netcal_{tag}.csv"), index=False)
    pd.DataFrame(cov).to_csv(os.path.join(out_dir, f"cov_{tag}.csv"), index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=int, default=51)
    ap.add_argument("--trace", default="google2019")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h", type=int, default=1)
    a = ap.parse_args()
    print(run(a.site, a.trace, a.seed, a.h).round(3).to_string())
