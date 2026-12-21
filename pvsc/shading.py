"""Partial-shading model of a small PV array with bypass diodes.

The array has `n_str` parallel strings of `n_mod` series modules; each module has
three bypass-diode submodules. A shading pattern gives, for each string, how many
submodules lose their beam irradiance. A shaded submodule receives only the diffuse
part of the plane-of-array irradiance, G * kd.

For a pattern, irradiance G, diffuse fraction kd and cell temperature T, we compute
the array's I-V curve (string voltages from submodule single-diode curves, a
bypassed submodule clamped at -0.5 V, strings in parallel at a common voltage) and
its global maximum power point. The ratio of shaded to unshaded maximum power is
tabulated over (pattern, kd, G) and applied to measured array power.
"""
from __future__ import annotations

import numpy as np
import pvlib

# 60-cell x-Si module, CEC-style single-diode parameters (typical 250 W module)
MOD = dict(alpha_sc=0.0045, a_ref=1.5, I_L_ref=8.9, I_o_ref=1.0e-10, R_s=0.3, R_sh_ref=300.0, Adjust=8.0,
           gamma_ref=1.0)
N_SUB = 3          # bypass-diode submodules per module
V_BYPASS = -0.5    # forward drop of a conducting bypass diode
CLASSES = ["none", "light", "moderate", "severe"]
CLASS_EDGES = [0.02, 0.15, 0.40]  # loss-fraction thresholds between classes


def sub_params(G, T):
    """Single-diode parameters of one submodule (a third of the module's cells)."""
    IL, I0, Rs, Rsh, nNsVth = pvlib.pvsystem.calcparams_desoto(
        np.atleast_1d(G), np.atleast_1d(T), MOD["alpha_sc"], MOD["a_ref"], MOD["I_L_ref"], MOD["I_o_ref"],
        MOD["R_sh_ref"], MOD["R_s"], EgRef=1.121, dEgdT=-0.0002677)
    return IL / 1.0, I0, Rs / N_SUB, Rsh / N_SUB, nNsVth / N_SUB


def sub_v_of_i(I, G, T):
    """Submodule voltage at string current I (array), clamped by the bypass diode."""
    IL, I0, Rs, Rsh, nNsVth = sub_params(G, T)
    I = np.asarray(I, float)
    Iclip = np.minimum(I, IL * 0.9999)
    V = pvlib.pvsystem.v_from_i(Iclip, IL, I0, Rs, Rsh, nNsVth, method="lambertw")
    V = np.where(I >= IL * 0.9999, V_BYPASS, V)
    return np.maximum(V, V_BYPASS)


def array_iv(pattern, G, kd, T=40.0, n_mod=12, npts=400):
    """Array I-V curve. pattern: shaded submodules per string (list). Returns V grid, I(V), P(V)."""
    Gs = max(G * kd, 1.0)
    Imax = sub_params(G, T)[0][0]
    Igrid = np.linspace(0, Imax * 0.9999, npts)
    Vu = sub_v_of_i(Igrid, G, T)
    Vs = sub_v_of_i(Igrid, Gs, T)
    n_sub = n_mod * N_SUB
    strings = []
    for k in pattern:
        Vstr = (n_sub - k) * Vu + k * Vs   # V(I) of the string, decreasing in I
        strings.append(Vstr)
    Vmax = max(s[0] for s in strings)
    Vg = np.linspace(0, Vmax, npts)
    Itot = np.zeros_like(Vg)
    for Vstr in strings:
        # invert the monotone V(I): current of this string at each array voltage
        Itot += np.interp(Vg, Vstr[::-1], Igrid[::-1], left=Igrid[-1], right=0.0)
    return Vg, Itot, Vg * Itot


def gmpp(pattern, G, kd, T=40.0, n_mod=12):
    _, _, P = array_iv(pattern, G, kd, T, n_mod)
    return P.max()


def loss_class(loss):
    return int(np.searchsorted(CLASS_EDGES, loss))


def loss_table(patterns, kds, Gs, T=40.0, n_mod=12, n_str=2):
    """Ratio r[p, kd, G] of shaded to unshaded array MPP."""
    base = np.array([gmpp([0] * n_str, G, 1.0, T, n_mod) for G in Gs])
    r = np.zeros((len(patterns), len(kds), len(Gs)))
    for i, p in enumerate(patterns):
        for j, kd in enumerate(kds):
            for k, G in enumerate(Gs):
                r[i, j, k] = gmpp(p, G, kd, T, n_mod) / base[k]
    return r
