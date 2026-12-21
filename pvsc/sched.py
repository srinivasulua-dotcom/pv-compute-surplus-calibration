"""Risk-calibrated scheduling of deferrable compute on on-site PV.

A small edge cluster sits next to the PV array. Each 5-min slot it draws an
interactive load L_t (not deferrable, from the Google 2019 cluster's aggregate CPU
profile) and may run deferrable batch jobs. Each job has an energy demand, a
maximum power, a release slot and a deadline. Power not covered by PV is imported
from the grid.

At the start of slot t the scheduler has a PV forecast for slot t (h=1, issued at
the end of slot t-1) and medians for the next hour. It sets the batch power b_t:

* forced power: the least power needed so that every job can still finish by its
  deadline running at full power afterwards (EDF order) - this may import;
* opportunistic power: up to the forecast's PV surplus, lo_t - L_t, where lo_t is a
  policy-specific bound (median, conformal lower bound at alpha, etc.).

Outcomes per slot use the actual PV: import = max(0, L_t + b_t - PV_t). The
'unplanned import' is the part of opportunistic power that PV did not cover.
"""
from __future__ import annotations

import numpy as np

DT = 5 / 60.0  # hours per slot


def interactive_profile(npz_path, n_slots, peak_w, floor_w):
    d = np.load(npz_path, allow_pickle=True)
    cpu = d["Y"][:, :, 0].astype(np.float64).sum(0)
    cpu = (cpu - cpu.min()) / (cpu.max() - cpu.min())
    reps = int(np.ceil(n_slots / len(cpu)))
    prof = np.tile(cpu, reps)[:n_slots]
    return floor_w + (peak_w - floor_w) * prof


def job_sizes(npz_path):
    """Per-instance CPU-slot totals (relative job size) from the Google 2019 trace."""
    d = np.load(npz_path, allow_pickle=True)
    s = d["Y"][:, :, 0].astype(np.float64).sum(1)
    return s[s > 0] / np.median(s[s > 0])


def make_jobs(n_slots, day_mask_slots, rng, sizes, rate_per_day=12, mean_kwh=0.6, pmax_w=800,
              slack_h=(2, 10)):
    """Batch jobs released in daylight; energy from the trace's size distribution."""
    days = n_slots // 288
    n = rng.poisson(rate_per_day * days)
    cand = np.flatnonzero(day_mask_slots)
    rel = np.sort(rng.choice(cand, n))
    e = rng.choice(sizes, n)
    e = np.minimum(e / e.mean() * mean_kwh, 4 * mean_kwh)        # kWh, capped
    p = np.full(n, float(pmax_w))
    min_slots = np.ceil(e * 1000 / p / DT).astype(int)
    slack = rng.uniform(*slack_h, n) * 12
    dl = np.minimum(n_slots - 1, rel + min_slots + slack.astype(int))
    return dict(rel=rel, e=e * 1000.0, p=p, dl=dl)  # energy in Wh


def simulate(pv, L, jobs, bound, bmax_w=2400.0, slots=None):
    """Run the scheduler. pv: actual PV (W) per slot; bound: PV bound used to commit (W) per slot."""
    n = len(pv)
    rem = jobs["e"].copy()
    rel, dl, pj = jobs["rel"], jobs["dl"], jobs["p"]
    order = np.argsort(dl)
    t_range = range(n) if slots is None else slots
    b = np.zeros(n); imp = np.zeros(n); unpl = np.zeros(n); pv_used = np.zeros(n)
    done_late = np.zeros(len(rem), bool)
    for t in t_range:
        act = order[(rel[order] <= t) & (rem[order] > 1e-6)]
        if len(act) == 0:
            imp[t] = max(0.0, L[t] - pv[t]); pv_used[t] = min(pv[t], L[t]); continue
        # forced power: EDF feasibility at full power after this slot
        forced = np.zeros(len(act))
        cum = 0.0
        for k, j in enumerate(act):
            cum += rem[j]
            avail_after = max(0, dl[j] - t) * DT          # hours after this slot until deadline
            need_now = cum - avail_after * min(bmax_w, pj[j] * (k + 1))
            forced[k] = max(0.0, need_now / DT)
        f = min(bmax_w, forced.max() if len(forced) else 0.0)
        surplus = max(0.0, bound[t] - L[t])
        cap = min(bmax_w, pj[act].sum())
        bt = min(cap, max(f, surplus))
        # allocate bt to jobs in EDF order
        left = bt
        for j in act:
            if left <= 0: break
            x = min(left, pj[j], rem[j] / DT)
            rem[j] -= x * DT; left -= x
        b[t] = bt - left
        tot = L[t] + b[t]
        imp[t] = max(0.0, tot - pv[t]); pv_used[t] = min(pv[t], tot)
        opp = max(0.0, b[t] - f)
        cover = max(0.0, pv[t] - L[t] - min(b[t], f))
        unpl[t] = max(0.0, opp - cover)
    late = rem > 1e-3
    return dict(b=b, imp=imp, unpl=unpl, pv_used=pv_used, late=late, rem=rem)


def metrics(res, pv, L, jobs, slots):
    s = np.asarray(slots)
    batch_e = res["b"][s].sum() * DT
    imp_e = res["imp"][s].sum() * DT
    base_imp = np.maximum(0, L[s] - pv[s]).sum() * DT          # import without any batch work
    batch_imp = imp_e - base_imp
    opp_slots = res["b"][s] > 0
    return dict(batch_kwh=batch_e / 1000, batch_import_kwh=batch_imp / 1000,
                batch_pv_share=1 - batch_imp / max(batch_e, 1e-9),
                unplanned_kwh=res["unpl"][s].sum() * DT / 1000,
                shortfall_rate=float(np.mean(res["unpl"][s][opp_slots] > 1.0)) if opp_slots.any() else 0.0,
                late_jobs=int(res["late"].sum()), n_jobs=len(jobs["e"]),
                pv_self=float(res["pv_used"][s].sum() / max(pv[s].sum(), 1e-9)))
