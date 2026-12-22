"""Run the net-surplus experiment over sites x traces x seeds in parallel."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
import run_netcal as RN  # noqa: E402

SITES = tuple(int(x) for x in os.environ.get("SITES", "51,4").split(","))
TRACES = tuple(os.environ.get("TRACES", "google2019,google2011,alibaba").split(","))


KW = dict(year=int(os.environ.get("YEAR", 2016)), eps=float(os.environ.get("EPS", 25.0)),
          gamma=float(os.environ.get("GAMMA", 0.005)), lr=float(os.environ.get("LR", 0.2)),
          load_frac=tuple(float(x) for x in os.environ.get("LOAD", "0.15,0.45").split(",")),
          suffix=os.environ.get("SUFFIX", ""), out_dir=os.environ.get("OUT") or None)


def go(a):
    s, t, k, h = a
    try:
        RN.run(s, t, k, h, **KW)
        return a, "ok"
    except Exception as e:  # report and continue with the other configurations
        return a, repr(e)


if __name__ == "__main__":
    seeds = range(int(os.environ.get("SEEDS", 5)))
    h = int(os.environ.get("H", 1))
    jobs = [(s, t, k, h) for k in seeds for s in SITES for t in TRACES]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        for r in ex.map(go, jobs):
            print(r, flush=True)
