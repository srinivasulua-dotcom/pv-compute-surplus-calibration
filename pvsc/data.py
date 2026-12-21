"""Measured 1-minute PV data (NREL PVDAQ) with solar geometry, clear-sky index and diffuse fraction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

SITES = {  # PVDAQ system: (lat, lon, alt, tilt, azimuth, timezone of timestamps)
    51: (39.7416, -105.1734, 1994.7, 45.0, 158.0, "Etc/GMT+7"),
    4: (39.7406, -105.1774, 1994.7, 40.0, 180.0, "Etc/GMT+7"),
}


def load(path, system):
    lat, lon, alt, tilt, az, tz = SITES[system]
    d = pd.read_csv(path)
    col = lambda p: [c for c in d.columns if c.startswith(p)][0]
    t = pd.to_datetime(d["measured_on"]).dt.tz_localize(tz)
    df = pd.DataFrame({"P": d[col("dc_power__")].clip(lower=0).to_numpy(),
                       "poa": d[col("poa_irradiance")].clip(lower=0).to_numpy(),
                       "tmod": d[col("module_temp_1")].to_numpy()}, index=t)
    df = df[~df.index.duplicated()].sort_index()
    full = pd.date_range(df.index[0].floor("D"), df.index[-1].ceil("D"), freq="1min", inclusive="left")
    df = df.reindex(full).interpolate(limit=5)
    loc = pvlib.location.Location(lat, lon, tz=tz, altitude=alt)
    sp = loc.get_solarposition(df.index)
    cs = loc.get_clearsky(df.index, model="ineichen")
    poa_cs = pvlib.irradiance.get_total_irradiance(tilt, az, sp.apparent_zenith, sp.azimuth,
                                                    cs.dni, cs.ghi, cs.dhi)["poa_global"]
    df["elev"] = 90 - sp.apparent_zenith.to_numpy()
    df["az"] = sp.azimuth.to_numpy()
    df["poa_cs"] = poa_cs.fillna(0).to_numpy()
    df["kc"] = np.where(df.poa_cs > 50, df.poa / df.poa_cs.clip(lower=1), np.nan)
    # Diffuse fraction of POA from the clear-sky index (assumption, documented in the paper):
    # kd = 0.15 when kc >= 0.9, 1.0 when kc <= 0.3, linear in between.
    df["kd"] = np.clip(1.0 - (df.kc - 0.3) / 0.6 * 0.85, 0.15, 1.0)
    df["day"] = (df.elev > 5) & (df.poa_cs > 50)
    return df
