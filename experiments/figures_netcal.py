"""Figures for Paper 3 from results/*.csv (plain matplotlib)."""
from __future__ import annotations

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figs")
METHODS = ["median", "pv_only", "separate", "joint", "joint_aci", "joint_ctrl"]
LABEL = {"median": "Median (no margin)", "pv_only": "PV-only conformal", "separate": "Separate (union bound)",
         "joint": "Joint (ours)", "joint_aci": "Joint + ACI (ours)", "joint_ctrl": "Joint + tracking (ours)"}
COLOR = {"median": "#9A9A9A", "pv_only": "#C58A3A", "separate": "#7B6FB0", "joint": "#1F5FA8",
         "joint_aci": "#2E8B8B", "joint_ctrl": "#164A7E"}
MARK = {"median": "x", "pv_only": "s", "separate": "^", "joint": "o", "joint_aci": "D", "joint_ctrl": "v"}
TRACE = {"google2019": "Google 2019", "google2011": "Google 2011", "alibaba": "Alibaba 2018"}


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, pattern))])


def fig_risk_efficiency(df, path, alphas=(0.01, 0.05, 0.10)):
    """Achieved shortfall rate vs batch PV share, per cluster trace, pooled over sites and seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    g = df.groupby(["trace", "method", "alpha"])[["miss", "batch_pv_share"]].mean().reset_index()
    for ax, tr in zip(axes, ["google2019", "google2011", "alibaba"]):
        for a in alphas:
            ax.axvline(a * 100, color="#D0D0D0", lw=0.6, zorder=0)
        for m in METHODS[1:]:
            d = g[(g.trace == tr) & (g.method == m)].sort_values("alpha")
            ax.plot(d.miss * 100, d.batch_pv_share * 100, marker=MARK[m], color=COLOR[m], lw=1.0, ms=4,
                    label=LABEL[m])
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
        ax.set_title(TRACE[tr], loc="left", fontsize=9)
        ax.set_xlabel("Shortfall slots (%)")
    axes[0].set_ylabel("Batch energy from PV (%)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=400, bbox_inches="tight")
    return fig


def fig_monthly(cov, path, alpha=0.05):
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    c = cov[cov.alpha == alpha].groupby(["method", "month"]).miss.mean().reset_index()
    for m in ["pv_only", "separate", "joint", "joint_aci", "joint_ctrl"]:
        d = c[c.method == m]
        ax.plot(d.month, d.miss * 100, marker=MARK[m], color=COLOR[m], lw=1.0, ms=3.5, label=LABEL[m])
    ax.axhline(alpha * 100, color="#B22222", lw=0.8, ls="--")
    ax.text(6.0, alpha * 100 + 0.25, "target", color="#B22222", fontsize=7, va="bottom")
    ax.set_xticks(range(6, 13)); ax.set_xticklabels(["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Shortfall slots (%)")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=400, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    df = load("netcal_*_s[0-9].csv")
    cov = load("cov_*_s[0-9].csv")
    plt.close(fig_risk_efficiency(df, os.path.join(FIG, "fig_risk_efficiency.png")))
    plt.close(fig_monthly(cov, os.path.join(FIG, "fig_monthly_coverage.png")))
