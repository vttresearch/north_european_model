# -*- coding: utf-8 -*-
"""
fetch_station_hourly.py
=======================

One FMI station's air temperature on the hour (`t2m`, the reading at HH:00 UTC), from FMI's
keyless open data WFS, over a span of years. The stored query allows at most 168 hours a
request, so the script asks a week at a time, caches each week as
cache_hourly/<fmisid>/<monday>.csv, and skips what is cached: it can be run again after a stop.
Requests go one at a time, with a pause between them.

An hour FMI has no reading for is blank. At Helsinki Kaisaniemi that is most hours before
2000, when the station read three times a day, at 06, 12 and 18 UTC.

Output: hourly_<fmisid>_<first>-<last>.csv, `time_utc` and `t2m` in degrees Celsius.

    python fetch_station_hourly.py 100971 1979-2025          Helsinki Kaisaniemi
    python fetch_station_hourly.py 100971 1979-2025 --check  what the cache holds

Data: Finnish Meteorological Institute, open data, CC BY 4.0.
"""

from __future__ import annotations

import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://opendata.fmi.fi/wfs"
QUERY = "fmi::observations::weather::simple"
PAUSE = 0.3     # seconds between requests; FMI allows 600 requests in 5 minutes


def fetch_week(fmisid: int, monday: pd.Timestamp) -> pd.Series:
    """The station's hourly readings of the 168 hours from `monday`, indexed by UTC hour."""
    params = dict(service="WFS", version="2.0.0", request="getFeature", storedquery_id=QUERY,
                  fmisid=str(fmisid), parameters="t2m", timestep="60",
                  starttime=monday.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  endtime=(monday + pd.Timedelta(167, unit="h")).strftime("%Y-%m-%dT%H:%M:%SZ"))
    url = BASE + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                xml = response.read().decode("utf-8")
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    pairs = re.findall(r"<BsWfs:Time>([^<]+)</BsWfs:Time>.*?<BsWfs:ParameterValue>([^<]+)</BsWfs:ParameterValue>",
                       xml, re.S)
    return pd.Series({pd.Timestamp(t[:19]): (float(v) if v != "NaN" else float("nan")) for t, v in pairs},
                     dtype="float64", name="t2m")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.exit(__doc__)
    fmisid = int(argv[0])
    first, _, last = argv[1].partition("-")
    first, last = int(first), int(last or first)
    cache = os.path.join(HERE, "cache_hourly", str(fmisid))
    os.makedirs(cache, exist_ok=True)
    mondays = pd.date_range(pd.Timestamp(f"{first}-01-01") - pd.Timedelta(7, unit="D"),
                            f"{last}-12-31", freq="W-MON")
    check = "--check" in argv
    fetched = 0
    for monday in mondays:
        path = os.path.join(cache, monday.strftime("%Y%m%d") + ".csv")
        if os.path.exists(path) or check:
            continue
        fetch_week(fmisid, monday).rename_axis("time_utc").to_csv(path, lineterminator="\n")
        fetched += 1
        if fetched % 100 == 0:
            print(f"  {fetched} weeks fetched, at {monday.date()}", flush=True)
        time.sleep(PAUSE)
    parts = [pd.read_csv(os.path.join(cache, m.strftime("%Y%m%d") + ".csv"), index_col="time_utc", parse_dates=True)["t2m"]
             for m in mondays if os.path.exists(os.path.join(cache, m.strftime("%Y%m%d") + ".csv"))]
    parts = [p for p in parts if len(p)]
    series = pd.concat(parts).sort_index() if parts else pd.Series(dtype="float64")
    series = series[~series.index.duplicated()]
    hours = pd.date_range(f"{first - 1}-12-31", f"{last}-12-31 23:00", freq="h")
    series = series.reindex(hours)
    by_year = series.notna().groupby(series.index.year).sum()
    print(f"fmisid {fmisid}: {int(series.notna().sum())} of {len(series)} hours with a reading; per year: "
          + ", ".join(f"{y}: {int(n)}" for y, n in by_year.items()))
    if not check:
        out = os.path.join(HERE, f"hourly_{fmisid}_{first}-{last}.csv")
        series.rename_axis("time_utc").round(1).to_csv(out, lineterminator="\n")
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
