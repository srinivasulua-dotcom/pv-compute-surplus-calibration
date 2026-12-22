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


def interactive_bootstrap(npz_path, n_days, peak_w, floor_w, seed=0):
    """Year-long interactive load from an 8-day cluster trace.

    Each simulated day takes one of the trace's whole days (midnight to midnight)
    at random, with the trace's instances resampled (Poisson(1) weights), so days
    differ in level and shape while keeping the trace's diurnal and 5-min
    variability. The aggregate CPU is scaled linearly to [floor_w, peak_w] using
    the 1st and 99th percentiles of the resampled year.
    """
    rng = np.random.default_rng(seed)
    d = np.load(npz_path, allow_pickle=True)
    Y = np.nan_to_num(d["Y"][:, :, 0].astype(np.float32))   # missing slots = no usage
    n_inst, T = Y.shape
    n_trace_days = T // 288
    out = np.empty(n_days * 288)
    for k in range(n_days):
        j = rng.integers(n_trace_days)
        w = rng.poisson(1.0, n_inst).astype(np.float32)
        out[k * 288:(k + 1) * 288] = w @ Y[:, j * 288:(j + 1) * 288]
    lo, hi = np.percentile(out, [1, 99])
    out = np.clip((out - lo) / (hi - lo), 0, 1.05)
    return floor_w + (peak_w - floor_w) * out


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
    s = np.nansum(d["Y"][:, :, 0].astype(np.float64), 1)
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


def simulate(pv, L, jobs, sbound, bmax_w=2400.0, slots=None):
    """Run the scheduler. pv, L: actual PV and interactive load (W) per slot;
    sbound: the policy's lower bound on the surplus PV - L (W) used to commit."""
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
        surplus = max(0.0, sbound[t]) if np.isfinite(sbound[t]) else 0.0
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


def battery_metrics(res, pv, L, slots, cap_wh, p_w, eta=0.95):
    """Pass a battery under the schedule: it charges from PV left over after interactive and batch
    load and discharges to cover any deficit (power limit p_w, one-way efficiency sqrt(eta)).
    The schedule itself is unchanged. Batch grid import is measured against the same battery
    serving the interactive load alone; unplanned grid import is the unplanned part of each
    slot's remaining deficit, pro rata."""
    s = np.asarray(slots)
    e1 = np.sqrt(eta)

    def run(tot, unpl_in):
        soc = 0.0
        imp = np.zeros(len(s)); unpl = np.zeros(len(s))
        for i, t in enumerate(s):
            net = pv[t] - tot[t]
            if net >= 0:
                soc += min(net, p_w, (cap_wh - soc) / (e1 * DT)) * e1 * DT
            else:
                dis = min(-net, p_w, soc * e1 / DT)
                soc -= dis / e1 * DT
                imp[i] = -net - dis
                if unpl_in is not None and unpl_in[t] > 0:
                    unpl[i] = unpl_in[t] * imp[i] / (-net)
        return imp, unpl

    imp, unpl = run(L + res["b"], res["unpl"])
    imp0, _ = run(L, None)
    batch_e = res["b"][s].sum() * DT
    opp = res["b"][s] > 0
    return dict(batch_import_kwh=(imp.sum() - imp0.sum()) * DT / 1000,
                unplanned_kwh=unpl.sum() * DT / 1000,
                shortfall_rate=float(np.mean(unpl[opp] > 1.0)) if opp.any() else 0.0,
                batch_kwh=batch_e / 1000)
