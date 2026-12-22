"""Download one year of 1-minute PVDAQ data for an NREL system (public, AWS Open Data).

    python experiments/fetch_pvdaq.py --system 4 --year 2016 --out data/raw
Writes data/raw/pvdaq_<system>_<year>.csv.gz (all daily files concatenated).
"""
import argparse
import gzip
import io
import os
import time
import urllib.request

import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

BASE = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/pvdata/system_id={s}/year={y}/month={m}/day={d}/system_{s}__date_{y}_{mm:02d}_{dd:02d}.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--system", type=int, required=True)
ap.add_argument("--year", type=int, required=True)
ap.add_argument("--out", default="data/raw")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def get(day):
    url = BASE.format(s=a.system, y=day.year, m=day.month, d=day.day, mm=day.month, dd=day.day)
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return day, r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return day, None
            time.sleep(2 * (k + 1))
        except Exception:
            time.sleep(2 * (k + 1))
    return day, None


days = [date(a.year, 1, 1) + timedelta(i) for i in range((date(a.year + 1, 1, 1) - date(a.year, 1, 1)).days)]
with ThreadPoolExecutor(8) as ex:
    res = sorted(ex.map(get, days), key=lambda x: x[0])
out = os.path.join(a.out, f"pvdaq_{a.system}_{a.year}.csv.gz")
# daily files can change their column set during a year: align on column names
frames = [pd.read_csv(io.StringIO(txt)) for _, txt in res if txt]
missing = sum(1 for _, txt in res if not txt)
pd.concat(frames, ignore_index=True, sort=False).to_csv(out, index=False, compression="gzip")
print(f"system {a.system} {a.year}: {len(days) - missing} days, {missing} missing -> {out}")
