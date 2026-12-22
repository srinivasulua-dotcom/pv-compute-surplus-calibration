"""LaTeX tables for the extension runs: battery buffer, priced shortfall (cost-optimal alpha),
second test year and sensitivity. Reads results/v2, results/y2017 and results/sens."""
import glob
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = lambda *p: os.path.join(ROOT, "results", *p)  # noqa: E731
T = lambda n: os.path.join(ROOT, "paper", "tables", n)  # noqa: E731
LAB = {"median": "Median", "pv_only": "PV-only CP", "separate": "Separate", "joint": "Joint",
       "joint_rss": "Joint (RSS)", "joint_aci": "Joint + ACI", "joint_ctrl": "Joint + tracking", "oracle": "Oracle"}
BATS = (0.25, 0.5, 1.0)


def load(pat):
    v = pd.concat([pd.read_csv(f) for f in glob.glob(pat)], ignore_index=True)
    for c in ["batch_import_kwh", "unplanned_kwh"] + [f"bat{b}_{x}" for b in BATS
                                                      for x in ("batch_import_kwh", "unplanned_kwh")]:
        if c in v:
            v[c] = v[c] / v.C_kw
    return v


def battery(v):
    M = ["median", "pv_only", "separate", "joint", "joint_ctrl", "oracle"]
    g = v[v.alpha == 0.05].groupby("method").mean(numeric_only=True)
    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{Effect of a battery, at $\alpha=0.05$ and a 5-min lead: grid import caused by batch work (Imp.) "
         r"and its unplanned part (Unpl.), in kWh per kW of PV over June--December, means over three traces, two "
         r"sites and five seeds. The schedule is the same in every column; battery capacity in kWh per kW of PV.}",
         r"\label{tab:battery}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{No battery} & \multicolumn{2}{c}{0.25} & \multicolumn{2}{c}{0.5} & \multicolumn{2}{c}{1.0}\\",
         r"Bound & Imp. & Unpl. & Imp. & Unpl. & Imp. & Unpl. & Imp. & Unpl.\\\midrule"]
    for m in M:
        r = g.loc[m]
        cells = [r.batch_import_kwh, r.unplanned_kwh] + [r[f"bat{b}_{x}"] for b in BATS
                                                          for x in ("batch_import_kwh", "unplanned_kwh")]
        L.append(LAB[m] + " & " + " & ".join(f"{c:.1f}" if i % 2 == 0 else f"{c:.2f}" for i, c in enumerate(cells)) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(T("battery.tex"), "w").write("\n".join(L) + "\n")


def cost(v):
    M = ["median", "pv_only", "separate", "joint", "joint_ctrl"]
    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{Priced shortfall, Eq.~\eqref{eq:cost}: lowest cost over $\alpha\in\{0.01,0.02,0.05,0.10,0.20\}$, "
         r"in units per kW of PV over June--December, with the cost-minimising $\alpha$ in parentheses; $\rho$ is the "
         r"price of an unplanned kWh relative to a planned one. Means over three traces, two sites and five seeds, "
         r"5-min lead. The median bound has no $\alpha$. Oracle: " + "{oracle}." + "}",
         r"\label{tab:cost}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Battery & $\rho$ & " + " & ".join(LAB[m] for m in M) + r"\\\midrule"]
    orc = []
    for bat in (0, 0.5):
        ic, uc = ("batch_import_kwh", "unplanned_kwh") if bat == 0 else (f"bat{bat}_batch_import_kwh",
                                                                         f"bat{bat}_unplanned_kwh")
        for rho in (1, 3, 10, 30):
            c = v.assign(cost=v[ic] + (rho - 1) * v[uc]).groupby(["method", "alpha"]).cost.mean()
            best = {m: (c.loc[m].min(), c.loc[m].idxmin()) for m in M}
            lo = min(b[0] for b in best.values())
            cells = []
            for m in M:
                s = f"{best[m][0]:.1f}" + ("" if m == "median" else f" ({best[m][1]:g})")
                cells.append(r"\textbf{" + s + "}" if best[m][0] <= lo + 1e-9 else s)
            L.append((("None" if bat == 0 else f"{bat:g} kWh/kW") if rho == 1 else "") + f" & {rho} & " + " & ".join(cells) + r"\\")
            if rho == 1:
                orc.append(f"{c.loc['oracle'].min():.1f} ({'no battery' if bat == 0 else f'{bat:g} kWh/kW'})")
        if bat == 0:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(T("cost.tex"), "w").write("\n".join(L).replace("{oracle}", ", ".join(orc)) + "\n")


def year2017():
    fs = glob.glob(R("y2017", "netcal_*.csv"))
    if not fs:
        return
    # system 4 recorded no output from 14 Dec 2016 to late 2017 (inverter outage in the PVDAQ data),
    # so the year-to-year comparison uses system 51 only, in both years
    y = load(R("y2017", "netcal_51_*.csv"))
    v = load(R("v2", "netcal_*.csv"))
    v = v[v.site == 51]
    M = ["median", "pv_only", "separate", "joint", "joint_aci", "joint_ctrl"]
    L = [r"\begin{table}[t]", r"\centering\footnotesize",
         r"\caption{Second test year: models trained on January--April, calibrated on May and tested on June--December "
         r"of 2017, against 2016, at $\alpha=0.05$ and a 5-min lead. Shortfall rate and PV share of batch energy (\%), "
         r"means over three traces and five seeds, system 51 only (system 4 recorded no output in 2017).}",
         r"\label{tab:y2017}", r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{2016} & \multicolumn{2}{c}{2017}\\",
         r"Bound & Shortfall & PV share & Shortfall & PV share\\\midrule"]
    a, b = (d[d.alpha == 0.05].groupby("method")[["miss", "batch_pv_share"]].mean() for d in (v, y))
    for m in M:
        L.append(LAB[m] + f" & {100 * a.loc[m, 'miss']:.1f} & {100 * a.loc[m, 'batch_pv_share']:.1f} & "
                 f"{100 * b.loc[m, 'miss']:.1f} & {100 * b.loc[m, 'batch_pv_share']:.1f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(T("y2017.tex"), "w").write("\n".join(L) + "\n")


def sensitivity():
    fs = glob.glob(R("sens", "netcal_*.csv"))
    if not fs:
        return
    rows = []
    for f in fs:
        d = pd.read_csv(f)
        d["variant"] = os.path.basename(f)[:-4].split("_s", 1)[1].split("_", 1)[1]
        rows.append(d)
    v = load(R("v2", "netcal_*.csv"))
    base = v[(v.site == 51) & (v.trace == "google2019")].assign(variant="default")
    s = pd.concat(rows + [base])
    s = s[s.alpha == 0.05].groupby(["variant", "method"])[["miss", "batch_pv_share"]].mean()
    VAR = [("default", r"Default"),
           ("eps10", r"$\epsilon=10$\,W"), ("eps50", r"$\epsilon=50$\,W"), ("eps100", r"$\epsilon=100$\,W"),
           ("lr0.05", r"Tracking step factor 0.05"), ("lr0.1", r"Tracking step factor 0.1"),
           ("lr0.5", r"Tracking step factor 0.5"), ("gamma0.001", r"ACI $\gamma=0.001$"),
           ("gamma0.02", r"ACI $\gamma=0.02$"), ("loadlow", r"Load 5--25\% of PV capacity"),
           ("loadhigh", r"Load 30--70\% of PV capacity")]
    M = ["separate", "joint", "joint_aci", "joint_ctrl"]
    L = [r"\begin{table*}[t]", r"\centering\footnotesize",
         r"\caption{Sensitivity on system 51 with the Google 2019 load, $\alpha=0.05$, 5-min lead, five seeds: "
         r"shortfall rate and PV share of batch energy (\%). Default: $\epsilon=25$\,W, tracking step factor 0.2, ACI $\gamma=0.005$, load 15--45\% of PV capacity; one setting is changed at a time.}",
         r"\label{tab:sens}", r"\begin{tabular}{l" + "rr" * len(M) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + LAB[m] + "}" for m in M) + r"\\",
         "Setting & " + " & ".join(["Short. & PV"] * len(M)) + r"\\\midrule"]
    for k, lab in VAR:
        if k not in s.index.get_level_values(0):
            continue
        L.append(lab + " & " + " & ".join(f"{100 * s.loc[(k, m), 'miss']:.1f} & {100 * s.loc[(k, m), 'batch_pv_share']:.1f}"
                                         for m in M) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(T("sens.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    v = load(R("v2", "netcal_*.csv"))
    battery(v)
    cost(v)
    year2017()
    sensitivity()
    print("tables written")
