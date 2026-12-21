"""LaTeX tables for Paper 3 from results/*.csv."""
import glob
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "paper", "tables")
M = ["median", "pv_only", "separate", "joint", "joint_rss", "joint_aci", "joint_ctrl", "oracle"]
LAB = {"median": "Median", "pv_only": "PV-only conformal", "separate": "Separate (union)", "joint": "Joint", "joint_rss": "Joint (RSS of parts)",
       "joint_aci": "Joint + ACI", "joint_ctrl": "Joint + tracking", "oracle": "Oracle"}
TR = {"google2019": "Google 2019", "google2011": "Google 2011", "alibaba": "Alibaba 2018"}


def load(h):
    pat = "netcal_*_s[0-9].csv" if h == 1 else f"netcal_*_s[0-9]_h{h}.csv"
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", pat))])
    df = df[~df.method.isna()]
    # per kW of PV capacity, so the 6.7 kW and 1 kW sites can be averaged
    df["imp_n"] = df.batch_import_kwh / df.C_kw
    df["unp_n"] = df.unplanned_kwh / df.C_kw
    return df


def main_table(df, name, caption, label):
    g = df.groupby(["trace", "alpha", "method"]).agg(miss=("miss", "mean"), pv=("batch_pv_share", "mean"),
                                                      imp=("batch_import_kwh", "mean"), unp=("unplanned_kwh", "mean"),
                                                      imp_sd=("batch_import_kwh", "std"))
    lines = [r"\begin{table}[p]", r"\centering\footnotesize", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{$\alpha=0.01$} & \multicolumn{2}{c}{$\alpha=0.05$} & \multicolumn{2}{c}{$\alpha=0.10$}\\",
             r"Trace & Method & short.\,\% & PV\,\% & short.\,\% & PV\,\% & short.\,\% & PV\,\%\\", r"\midrule"]
    for tr in ["google2019", "google2011", "alibaba"]:
        for i, m in enumerate(M):
            cells = []
            for a in (0.01, 0.05, 0.10):
                r = g.loc[(tr, a, m)]
                cells += [f"{100 * r.miss:.1f}", f"{100 * r.pv:.1f}"]
            lines.append((TR[tr] if i == 0 else "") + f" & {LAB[m]} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule" if tr != "alibaba" else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")
    return g


def energy_table(df, name, caption, label, a=0.05):
    g = df[df.alpha == a].groupby(["trace", "method"]).agg(imp=("imp_n", "mean"), sd=("imp_n", "std"),
                                                           unp=("unp_n", "mean"), late=("late_jobs", "mean"),
                                                           batch=("batch_kwh", "mean"))
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Method & \multicolumn{2}{c}{Google 2019} & \multicolumn{2}{c}{Google 2011} & \multicolumn{2}{c}{Alibaba 2018}\\",
             r" & import & unplanned & import & unplanned & import & unplanned\\", r"\midrule"]
    for m in M:
        cells = []
        for tr in ["google2019", "google2011", "alibaba"]:
            r = g.loc[(tr, m)]
            cells += [f"{r.imp:.1f}", f"{r.unp:.2f}"]
        lines.append(LAB[m] + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")
    return g


def shading_table(name="shading.tex"):
    f = os.path.join(ROOT, "results", "shading_ablation.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    g = d.groupby(["rate", "h", "model"])[["nrmse", "nrmse_shaded", "miss", "miss_shaded"]].mean()
    lab = {"blind": "Shading-blind", "aware": "Shading-aware", "aware_mondrian": "Aware + Mondrian"}
    lines = [r"\begin{table}[t]", r"\centering\footnotesize",
             r"\caption{Shading ablation on PVDAQ system 51 with simulated partial shading (static obstacle plus 1.5 or 4 transient events per day). nRMSE of the median forecast (\% of capacity), all test daylight slots and shaded slots, and miss rate of the one-sided CQR lower bound at $\alpha=0.05$ (\%), all and shaded. Means over five seeds.}",
             r"\label{tab:shading}", r"\begin{tabular}{rrlrrrr}", r"\toprule",
             r"Events/day & Lead & Forecaster & nRMSE & nRMSE shaded & miss & miss shaded\\", r"\midrule"]
    for rate in sorted(d.rate.unique()):
        for h in sorted(d.h.unique()):
            for i, m in enumerate(["blind", "aware", "aware_mondrian"]):
                r = g.loc[(rate, h, m)]
                lines.append((f"{rate:g}" if (h == d.h.min() and i == 0) else "") + " & " + (f"{5 * h} min" if i == 0 else "") +
                             f" & {lab[m]} & {r.nrmse:.2f} & {r.nrmse_shaded:.2f} & {100 * r.miss:.1f} & {100 * r.miss_shaded:.1f}\\\\")
        lines.append(r"\midrule" if rate != d.rate.max() else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    shading_table()
    d1 = load(1)
    main_table(d1, "main.tex", "Realised shortfall rate (share of test daylight slots in which the actual surplus fell below the bound, \\%) and share of batch energy supplied by PV (\\%) at a 5-min commitment lead. Means over two PV sites and five seeds; June--December 2016.", "tab:main")
    energy_table(d1, "energy.tex", "Grid energy imported for batch work and its unplanned part, in kWh per kW of PV capacity over June--December (mean over two sites and five seeds), at $\\alpha=0.05$ and a 5-min lead.", "tab:energy")
    h3 = glob.glob(os.path.join(ROOT, "results", "netcal_*_h3.csv"))
    if h3:
        main_table(load(3), "main_h3.tex", "As Table~\\ref{tab:main}, at a 15-min commitment lead.", "tab:h3")
