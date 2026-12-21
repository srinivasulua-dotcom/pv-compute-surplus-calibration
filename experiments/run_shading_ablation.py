"""Ablation: does the array's electrical shading state help minute-level PV forecasts?

Simulated partial shading (static obstacle + Poisson transients) is applied to the
measured PVDAQ system 51 power through the bypass-diode array model. A 1-D CNN
trained on simulated I-V sweeps provides the observed shading class every 5 min.
Shading-blind and shading-aware quantile forecasters are compared at 5-60 min
horizons (weeks mod 4: 0-1 train, 2 calibrate, 3 test), with one-sided CQR lower
bounds at alpha = 0.05, with and without class-conditional (Mondrian) calibration.

Writes results/shading_ablation.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pvsc import classify as Cl  # noqa: E402
from pvsc import events as E  # noqa: E402
from pvsc import forecast as F  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def lower_bound(r, alpha, mondrian):
    if not mondrian:
        return r["lo"] - F.cqr_lower(r["lo_c"], r["y_c"], alpha)
    lo = np.empty_like(r["lo"])
    for g in range(4):
        mc, mt = r["g_c"] == g, r["g"] == g
        if not mt.any():
            continue
        c = F.cqr_lower(r["lo_c"][mc], r["y_c"][mc], alpha) if mc.sum() >= 30 else F.cqr_lower(r["lo_c"], r["y_c"], alpha)
        lo[mt] = r["lo"][mt] - c
    return lo


def main(seeds=(0, 1, 2, 3, 4), rates=(1.5, 4.0), horizons=(1, 3, 6, 12), alpha=0.05):
    pv = pd.read_pickle(os.path.join(ROOT, "data/pv51_2016.pkl"))
    table = E.build_table()
    k_cs = float(np.nanmedian((pv.P / pv.poa)[pv.day & (pv.kc > 0.9)]))
    Xtr, ytr, _ = Cl.make_set(20000, seed=1)
    Xte, yte, mte = Cl.make_set(8000, seed=2)
    net = Cl.train(Xtr, ytr, epochs=30)
    yp = Cl.predict(net, Xte)
    C = Cl.confusion_by_condition(mte, yte, yp)
    acc = float((yp == yte).mean())
    cap = float(pv.P.quantile(0.999))
    rows = []
    for rate in rates:
        for seed in seeds:
            out = E.apply(pv, table, seed=seed, rate_per_day=rate)
            obs = Cl.observe(out["pidx"], out["cls"], pv.poa.fillna(0).values, pv.day.values, C, every=5, seed=seed)
            agg = F.slots(pv, out["P"], obs, out["cls"], k_cs)
            wk = F.split_weeks(agg.index)
            for h in horizons:
                for aware in (False, True):
                    X, y = F.features(agg, h, aware)
                    ok = np.isfinite(y) & (X.elh.values > 5) & np.isfinite(X.P12.values)
                    tr, ca, te = ok & (wk <= 1), ok & (wk == 2), ok & (wk == 3)
                    qm = F.QModel(seed=seed).fit(X[tr], y[tr])
                    pc, pt = qm.predict(X[ca]), qm.predict(X[te])
                    cls_h = np.r_[agg.cls.values[h:], np.zeros(h, int)]
                    r = dict(lo_c=pc[0.1], y_c=y[ca], g_c=agg.obs.values[ca], lo=pt[0.1], y=y[te],
                             g=agg.obs.values[te], sh=((cls_h > 0) | (agg.cls.values > 0))[te])
                    e = pt[0.5] - y[te]
                    for mond in ((False, True) if aware else (False,)):
                        lo = np.maximum(lower_bound(r, alpha, mond), 0)
                        miss = y[te] < lo
                        rows.append(dict(rate=rate, seed=seed, h=h, model=("aware" if aware else "blind") + ("_mondrian" if mond else ""),
                                         nrmse=np.sqrt(np.mean(e ** 2)) / cap * 100,
                                         nrmse_shaded=np.sqrt(np.mean(e[r["sh"]] ** 2)) / cap * 100,
                                         miss=miss.mean(), miss_shaded=miss[r["sh"]].mean(),
                                         lower_kw=lo.mean() / 1000, shaded_share=r["sh"].mean(),
                                         energy_loss=1 - np.nansum(out["P"][pv.day.values]) / np.nansum(pv.P.values[pv.day.values]),
                                         clf_acc=acc))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "shading_ablation.csv"), index=False)
    print(df.groupby(["rate", "h", "model"])[["nrmse", "nrmse_shaded", "miss", "miss_shaded", "lower_kw"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
