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
missing, header = 0, None
with gzip.open(out, "wt") as f:
    for day, txt in res:
        if not txt:
            missing += 1
            continue
        lines = txt.strip().split("\n")
        if header is None:
            header = lines[0]
            f.write(header + "\n")
        elif lines[0] != header:
            print("header changed on", day)
        f.write("\n".join(lines[1:]) + "\n")
print(f"system {a.system} {a.year}: {len(days) - missing} days, {missing} missing -> {out}")
