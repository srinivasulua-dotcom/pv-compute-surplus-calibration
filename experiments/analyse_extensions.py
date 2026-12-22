"""Analysis of the extension runs: reproduction check, paired significance, battery, priced
shortfall (cost-optimal alpha), a second test year, sensitivity and runtime.

Inputs: results/v2 (main grid with battery columns, alphas 0.01-0.2), results/y2017, results/sens,
and the original results/netcal_*.csv for the reproduction check. Writes CSV summaries to
results/analysis/ and prints the numbers quoted in the paper.

Energy is reported in kWh per kW of PV capacity over the June-December test period. Cost model:
every kWh of grid import caused by batch work costs 1 (planned import), and each unplanned kWh
(opportunistic power that PV did not cover) costs rho in total, rho >= 1, so
cost = batch_import + (rho - 1) * unplanned.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = lambda *p: os.path.join(ROOT, "results", *p)  # noqa: E731
OUT = R("analysis")
RHOS = (1, 3, 10, 30)
BATS = (0.25, 0.5, 1.0)
B = 5000


def load(pattern):
    fs = sorted(glob.glob(pattern))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["imp_n"] = df.batch_import_kwh / df.C_kw
    df["unp_n"] = df.unplanned_kwh / df.C_kw
    for bk in BATS:
        c = f"bat{bk}_batch_import_kwh"
        if c in df:
            df[f"b{bk}_imp_n"] = df[c] / df.C_kw
            df[f"b{bk}_unp_n"] = df[f"bat{bk}_unplanned_kwh"] / df.C_kw
    df["run"] = df.site.astype(str) + "-" + df.seed.astype(str)
    return df


def paired(df, m1, m2, col, rng):
    """Paired difference m1 - m2 over runs (site x seed): mean, bootstrap 95% CI, Wilcoxon p."""
    out = []
    for (tr, a), g in df.groupby(["trace", "alpha"]):
        p = g.pivot_table(index="run", columns="method", values=col)
        if m1 not in p or m2 not in p:
            continue
        d = (p[m1] - p[m2]).dropna().values
        bs = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
        out.append(dict(trace=tr, alpha=a, pair=f"{m1} - {m2}", metric=col, n=len(d), mean=d.mean(),
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                        p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0, wins=int((d > 0).sum())))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    v2 = load(R("v2", "netcal_*.csv"))
    pd.set_option("display.width", 250)

    # 1. reproduction of the original runs
    old = load(R("netcal_*_s[0-9].csv"))
    k = ["site", "trace", "seed", "alpha", "method"]
    m = old.merge(v2, on=k, suffixes=("_old", "_new"))
    print("reproduction: rows", len(m), "max |diff| miss", (m.miss_old - m.miss_new).abs().max(),
          "pv share", (m.batch_pv_share_old - m.batch_pv_share_new).abs().max())

    # 2. main summary and paired tests
    agg = v2.groupby(["trace", "alpha", "method"]).agg(miss=("miss", "mean"), pv=("batch_pv_share", "mean"),
                                                       imp=("imp_n", "mean"), unp=("unp_n", "mean"),
                                                       late=("late_jobs", "mean"), n=("miss", "size"))
    agg.to_csv(os.path.join(OUT, "summary_v2.csv"))
    tests = []
    for m1 in ("joint", "joint_ctrl", "joint_aci"):
        for col in ("batch_pv_share", "miss"):
            tests += paired(v2, m1, "separate", col, rng)
    tests += paired(v2, "joint_ctrl", "joint", "batch_pv_share", rng)
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False)
    print("\npaired tests (alpha 0.05):")
    print(tests[tests.alpha == 0.05].round(4).to_string(index=False))

    # miss-rate CIs for the target check (bootstrap over runs)
    rows = []
    for (tr, a, me), g in v2.groupby(["trace", "alpha", "method"]):
        v = g.miss.values
        bs = v[rng.integers(0, len(v), (B, len(v)))].mean(axis=1)
        rows.append(dict(trace=tr, alpha=a, method=me, miss=v.mean(), lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "miss_ci.csv"), index=False)

    # 3. battery: import and unplanned import per kW of PV, pooled over traces
    cols = ["imp_n", "unp_n"] + [f"b{bk}_{x}" for bk in BATS for x in ("imp_n", "unp_n")]
    bat = v2.groupby(["alpha", "method"])[cols].mean()
    bat.to_csv(os.path.join(OUT, "battery.csv"))
    print("\nbattery (pooled over traces), alpha 0.05:")
    print(bat.xs(0.05, level="alpha").round(3).to_string())

    # 4. priced shortfall: cost per kW of PV, per run, then mean; best alpha per method
    crow = []
    for bk in (None,) + BATS:
        ic, uc = ("imp_n", "unp_n") if bk is None else (f"b{bk}_imp_n", f"b{bk}_unp_n")
        for rho in RHOS:
            c = v2[ic] + (rho - 1) * v2[uc]
            g = v2.assign(cost=c).groupby(["trace", "method", "alpha"]).cost.mean().reset_index()
            for (tr, me), gg in g.groupby(["trace", "method"]):
                best = gg.loc[gg.cost.idxmin()]
                crow.append(dict(battery=bk or 0, rho=rho, trace=tr, method=me, best_alpha=best.alpha,
                                 best_cost=best.cost, cost_at_005=gg.set_index("alpha").cost.get(0.05, np.nan)))
    cost = pd.DataFrame(crow)
    cost.to_csv(os.path.join(OUT, "cost.csv"), index=False)
    print("\ncost-optimal alpha (no battery and 0.5 kWh/kW), selected methods:")
    sel = cost[cost.method.isin(["median", "separate", "joint", "joint_ctrl", "pv_only", "oracle"])
               & cost.battery.isin([0, 0.5])]
    print(sel.round(3).to_string(index=False))

    # 5. second year
    fs = glob.glob(R("y2017", "netcal_*.csv"))
    if fs:
        y = load(R("y2017", "netcal_*.csv"))
        ya = y.groupby(["trace", "alpha", "method"]).agg(miss=("miss", "mean"), pv=("batch_pv_share", "mean"),
                                                         unp=("unp_n", "mean"))
        ya.to_csv(os.path.join(OUT, "summary_2017.csv"))
        print("\n2017, alpha 0.05:")
        print(ya.xs(0.05, level="alpha").round(4).to_string())
        t17 = []
        for m1 in ("joint", "joint_ctrl"):
            t17 += paired(y, m1, "separate", "batch_pv_share", rng)
        pd.DataFrame(t17).to_csv(os.path.join(OUT, "paired_tests_2017.csv"), index=False)

    # 6. sensitivity
    fs = glob.glob(R("sens", "netcal_*.csv"))
    if fs:
        s = pd.concat([pd.read_csv(f).assign(variant=os.path.basename(f).split("_s")[1].split("_", 1)[1]
                                             .removesuffix(".csv")) for f in fs])
        base = v2[(v2.site == 51) & (v2.trace == "google2019")].assign(variant="default")
        s = pd.concat([s, base])
        sm = s[s.method.isin(["joint", "joint_aci", "joint_ctrl", "separate"])].groupby(
            ["variant", "alpha", "method"]).agg(miss=("miss", "mean"), pv=("batch_pv_share", "mean"))
        sm.to_csv(os.path.join(OUT, "sensitivity.csv"))
        print("\nsensitivity, alpha 0.05:")
        print(sm.xs(0.05, level="alpha").unstack("method").round(4).to_string())

    # 7. runtime
    rt = v2.groupby("method")[["t_fit_s", "t_bound_s", "t_sched_s"]].mean()
    rt.to_csv(os.path.join(OUT, "runtime.csv"))
    print("\nruntime (s): fit per run, bound and schedule per slot")
    print(rt.to_string())


if __name__ == "__main__":
    main()
