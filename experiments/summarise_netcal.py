"""Aggregate netcal_*.csv over seeds: mean and standard deviation per site, trace, alpha, method."""
import glob
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
H = sys.argv[1] if len(sys.argv) > 1 else ""
files = [f for f in glob.glob(os.path.join(ROOT, "results", "netcal_*.csv")) if ("_h" in os.path.basename(f)) == bool(H)]
df = pd.concat([pd.read_csv(f) for f in files])
cols = ["miss", "miss_pos", "batch_pv_share", "batch_import_kwh", "unplanned_kwh", "shortfall_rate", "late_jobs"]
g = df.groupby(["site", "trace", "alpha", "method"])[cols]
out = g.mean().join(g.std(), rsuffix="_sd").join(g.size().rename("n"))
out.to_csv(os.path.join(ROOT, "results", f"summary_netcal{('_h' + H) if H else ''}.csv"))
pooled = df.groupby(["alpha", "method"])[cols].mean()
print(pooled.round(4).to_string())
