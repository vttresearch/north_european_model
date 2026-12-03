# -*- coding: utf-8 -*-
"""
fetch_city_daily_temps.py
=========================

Daily mean air temperature (FMI's `tday`) for one long-record station in each
Finnish city that has a district heating node of its own in the model, from
FMI's keyless open data WFS, 1979-2025.

Why daily: FMI's open data holds hourly temperature only from about 2000
(Helsinki Kaisaniemi) or 2005 (Helsinki-Vantaa), and none at the Turku, Oulu and
Jyvaskyla airports; before 2000 Kaisaniemi has three observations a day, at 06,
12 and 18 UTC. The daily means reach 1980 at every station below, so they are
the one series that covers all 46 climate years.

The stored query allows at most 8928 hours (372 days) a request, so the script
asks for one calendar year at a time, caches each answer as
cache_daily/<fmisid>_<year>.csv, and skips what is cached: it can be run again
after a stop. Requests go one at a time, with a pause between them.

Output: city_daily_temps_1979-2025.csv, `date` (the day as FMI labels it, UTC)
and one column a station, degrees Celsius; a day FMI has no value for is blank.

Usage, with any Python that has pandas:

    python fetch_city_daily_temps.py            fetch what is missing, then write the CSV
    python fetch_city_daily_temps.py --check    say what the cache holds, fetch nothing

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
CACHE = os.path.join(HERE, "cache_daily")
OUT = os.path.join(HERE, "city_daily_temps_1979-2025.csv")
BASE = "https://opendata.fmi.fi/wfs"
QUERY = "fmi::observations::weather::daily::simple"
FIRST, LAST = 1979, 2025
PAUSE = 0.4     # seconds between requests; FMI allows 600 requests in 5 minutes

#: station name -> FMISID, from FMI's station list (stored query fmi::ef::stations).
STATIONS = {
    "Helsinki Kaisaniemi": 100971,
    "Helsinki-Vantaa lentoasema": 100968,
    "Turku lentoasema": 101065,
    "Tampere-Pirkkala lentoasema": 101118,
    "Tampere Harmala": 101124,
    "Oulu lentoasema": 101786,
    "Jyvaskyla lentoasema": 137208,
    # Second stations, for the airports' gap of 2011
    "Turku Artukainen": 100949,
    "Oulu Vihreasaari satama": 101794,
}


def fetch_year(fmisid: int, year: int) -> pd.Series:
    """One station's daily means of one year, indexed by date; raises on an FMI error."""
    params = dict(service="WFS", version="2.0.0", request="getFeature", storedquery_id=QUERY,
                  fmisid=str(fmisid), parameters="tday",
                  starttime=f"{year}-01-01T00:00:00Z", endtime=f"{year}-12-31T00:00:00Z")
    url = BASE + "?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                xml = response.read().decode("utf-8")
            break
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    pairs = re.findall(r"<BsWfs:Time>([^<]+)</BsWfs:Time>.*?<BsWfs:ParameterValue>([^<]+)</BsWfs:ParameterValue>",
                       xml, re.S)
    values = {pd.Timestamp(t[:10]): (float(v) if v != "NaN" else float("nan")) for t, v in pairs}
    return pd.Series(values, dtype="float64", name="tday")


def cached(fmisid: int, year: int) -> str:
    return os.path.join(CACHE, f"{fmisid}_{year}.csv")


def main(argv: list[str]) -> int:
    os.makedirs(CACHE, exist_ok=True)
    check = "--check" in argv
    for name, fmisid in STATIONS.items():
        for year in range(FIRST, LAST + 1):
            path = cached(fmisid, year)
            if os.path.exists(path) or check:
                continue
            series = fetch_year(fmisid, year)
            series.rename_axis("date").to_csv(path, lineterminator="\n")
            time.sleep(PAUSE)
        print(f"{name}: cached", flush=True)

    columns = {}
    for name, fmisid in STATIONS.items():
        parts = [pd.read_csv(cached(fmisid, y), index_col="date", parse_dates=True)["tday"]
                 for y in range(FIRST, LAST + 1) if os.path.exists(cached(fmisid, y))]
        parts = [p for p in parts if len(p)]
        columns[name] = pd.concat(parts) if parts else pd.Series(dtype="float64")
    days = pd.date_range(f"{FIRST}-01-01", f"{LAST}-12-31", freq="D")
    table = pd.DataFrame(columns).reindex(days)
    table.index.name = "date"
    for name in table.columns:
        s = table[name]
        first = s.first_valid_index()
        print(f"  {name:28s} {int(s.notna().sum()):6d} of {len(s)} days, first {first.date() if first is not None else '-'}")
    if not check:
        table.round(1).to_csv(OUT, lineterminator="\n")
        print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
