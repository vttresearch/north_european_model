# -*- coding: utf-8 -*-
"""
fetch_helsinki_temps.py
=======================

Fetch air temperature from 10 FMI observation stations around Helsinki, compute
1-hour averages, and write a wide CSV (one column per station).

Uses the `fmiopendata` library (>=0.5.0, see requirements.txt) against FMI's
keyless open data WFS.

Design:
  * Stage 1 (download): pull native 10-min temperature for all stations in
    chunked, RESUMABLE requests -> one CSV per chunk under ./cache.
  * Stage 2 (aggregate): concatenate the cache, apply the timestep guard,
    average to 1 h (hour-beginning, mean of whatever samples exist), convert
    UTC -> Europe/Helsinki, pivot to wide, write the final CSV.

We request `timestep=10` so EVERY station is returned on a uniform 10-minute
grid. This (a) matches the requirement "10-min data -> 1-h averages", (b) keeps
each request's point count predictable (10 stations x 144/day) so we stay well
under FMI's 20 000-points-per-request cap, and (c) collapses stations that
natively report at 1-min cadence (e.g. Helsinki Vuosaari satama) onto the same
grid as everyone else.

Time format (read this before interpreting the output)
------------------------------------------------------
  * Request times (--start/--end, internal WFS calls): ISO-8601 UTC with a
    trailing Z, e.g. "2015-01-01T00:00:00Z". FMI returns timestamps in UTC.
  * Cache files (./cache/raw_*.csv, column `time_utc`): naive UTC, written as
    "YYYY-MM-DDTHH:MM:SS" (no zone suffix; UTC is implied). Raw 10-min samples.
  * Hourly bucketing happens in UTC, HOUR-BEGINNING: the value labelled HH:00
    is the mean of the samples in [HH:00, HH:59] (:00,:10,:20,:30,:40,:50),
    averaging however many of the six exist (>=1; gaps are simply skipped).
  * Output CSV (column `time_local`): the hourly labels are converted from UTC
    to Europe/Helsinki and written tz-AWARE, so each row carries its real offset
    -- "2025-01-01 02:00:00+02:00" in winter (EET) and "...+03:00" in summer
    (EEST). This makes the ~22 DST transitions over 2015-2026 unambiguous (no
    skipped/duplicated local hours). Pandas' default rendering is used: a SPACE
    between date and time and a colon in the offset (not a "T" separator).
    Temperatures are degrees Celsius, rounded to 2 decimals.
  * Reading the output back in pandas: because the column mixes +02:00/+03:00,
    parse it with utc=True and convert, e.g.
        df = pd.read_csv(path)
        idx = pd.to_datetime(df["time_local"], utc=True).dt.tz_convert("Europe/Helsinki")
        df = df.drop(columns="time_local").set_index(idx)
    (A plain pd.to_datetime without utc=True raises on the mixed offsets.)

Usage:
  python fetch_helsinki_temps.py all
  python fetch_helsinki_temps.py download [--start ... --end ... --chunk-days 7]
  python fetch_helsinki_temps.py aggregate [--out helsinki_temps_hourly_2015-2026.csv]
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd

from fmiopendata.wfs import download_stored_query

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# name -> FMISID. Order here defines the column order in the output CSV.
# FMISIDs resolved + verified against opendata.fmi.fi (Kaisaniemi=100971 anchor).
STATIONS: dict[str, int] = {
    "Helsinki Kaisaniemi": 100971,
    "Helsinki Kumpula": 101004,
    "Helsinki Harmaja": 100996,
    "Espoo Tapiola": 874863,
    "Helsinki Malmi lentokenttä": 101009,
    "Helsinki Vuosaari satama": 151028,
    "Sipoo Itätoukki": 105392,
    "Vantaa Helsinki-Vantaan lentoasema": 100968,
    "Espoo Nuuksio": 852678,
    "Porvoo Kilpilahti satama": 100683,
}
FMISID_TO_NAME = {fmisid: name for name, fmisid in STATIONS.items()}

QUERY = "fmi::observations::weather::multipointcoverage"
PARAM = "t2m"            # instantaneous air temperature (-> "Air temperature")
TIMESTEP_MIN = 10        # force a uniform 10-minute grid for all stations
TEMP_KEY = "Air temperature"   # data key fmiopendata assigns to t2m

START = "2015-01-01T00:00:00Z"
END = "2026-05-31T23:59:59Z"
CHUNK_DAYS = 7

TZ_OUT = "Europe/Helsinki"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
OUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "helsinki_temps_hourly_2015-2026.csv")

# Timestep guard thresholds (minutes, on the spacing of *finite* samples).
GUARD_10MIN_MAX = 20     # <= this -> 10-min (or finer): aggregate to 1 h
GUARD_HOURLY_MAX = 90    # <= this -> hourly: accept (resample is a pass-through)
                         # >  this -> daily (or coarser): DISCARD the station

_WFS_TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"


class FMIServerError(RuntimeError):
    """Raised when FMI returns an exception report (vs. a genuinely empty window)."""


# --------------------------------------------------------------------------- #
# Stage 1: download
# --------------------------------------------------------------------------- #

def _iter_chunks(start: dt.datetime, end: dt.datetime, chunk_days: int):
    """Yield (chunk_start, chunk_end_inclusive) non-overlapping windows."""
    step = dt.timedelta(days=chunk_days)
    s = start
    while s <= end:
        e = min(s + step - dt.timedelta(seconds=1), end)
        yield s, e
        s = s + step


def _fetch(args: list[str]):
    """Call fmiopendata once; turn an FMI exception report into an exception.

    fmiopendata's read_url() does NOT raise on HTTP/FMI errors -- it warns and
    returns the error XML, which parses into an empty result. We capture that
    warning so the caller can retry instead of silently caching an empty chunk.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Pass a fresh list: download_and_parse() mutates args (removes the
        # "timeseries=True" sentinel).
        obs = download_stored_query(QUERY, args=list(args))
    for w in caught:
        if "FMI servers responded" in str(w.message):
            raise FMIServerError(str(w.message).strip())
    return obs


def _fetch_with_retry(args: list[str], retries: int = 3, base_delay: float = 2.0):
    last = None
    for attempt in range(1, retries + 1):
        try:
            return _fetch(args)
        except Exception as exc:  # network errors + FMIServerError
            last = exc
            if attempt < retries:
                delay = base_delay * (2 ** (attempt - 1))
                print(f"    ! attempt {attempt}/{retries} failed ({exc!r}); "
                      f"retrying in {delay:.0f}s", flush=True)
                time.sleep(delay)
    raise last


def _obs_to_rows(obs) -> list[tuple[str, int, float]]:
    """Flatten a MultiPoint (timeseries=True) into (time_utc_iso, fmisid, temp)."""
    rows: list[tuple[str, int, float]] = []
    for name, station in obs.data.items():
        meta = obs.location_metadata.get(name, {})
        fmisid = meta.get("fmisid")
        if fmisid not in FMISID_TO_NAME:
            continue  # ignore anything we didn't ask for
        times = station.get("times", [])
        values = station.get(TEMP_KEY, {}).get("values", [])
        for t, v in zip(times, values):
            rows.append((t.strftime("%Y-%m-%dT%H:%M:%S"), int(fmisid), float(v)))
    return rows


def download(start: str, end: str, chunk_days: int, cache_dir: str,
             delay: float = 0.5) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    start_dt = dt.datetime.strptime(start, _WFS_TIME_FMT)
    end_dt = dt.datetime.strptime(end, _WFS_TIME_FMT)
    chunks = list(_iter_chunks(start_dt, end_dt, chunk_days))
    fmisid_args = [f"fmisid={i}" for i in STATIONS.values()]
    failed: list[str] = []

    print(f"Downloading {len(chunks)} chunks of {chunk_days}d "
          f"({start} .. {end}) into {cache_dir}", flush=True)

    for idx, (s, e) in enumerate(chunks, 1):
        tag = s.strftime("%Y%m%d")
        chunk_file = os.path.join(cache_dir, f"raw_{tag}.csv")
        if os.path.exists(chunk_file):
            continue  # resume: already fetched

        args = fmisid_args + [
            f"parameters={PARAM}",
            f"timestep={TIMESTEP_MIN}",
            f"starttime={s.strftime(_WFS_TIME_FMT)}",
            f"endtime={e.strftime(_WFS_TIME_FMT)}",
            "timeseries=True",
        ]
        try:
            obs = _fetch_with_retry(args)
        except Exception as exc:
            print(f"  [{idx}/{len(chunks)}] {tag}: FAILED, will retry next run "
                  f"({exc!r})", flush=True)
            failed.append(tag)
            continue

        rows = _obs_to_rows(obs)
        df = pd.DataFrame(rows, columns=["time_utc", "fmisid", "temp"])
        # Write even when empty (header only) so the chunk isn't re-fetched.
        df.to_csv(chunk_file, index=False, encoding="utf-8")
        print(f"  [{idx}/{len(chunks)}] {tag}: {len(df):5d} rows", flush=True)
        time.sleep(delay)

    if failed:
        print(f"\n{len(failed)} chunk(s) failed and were left uncached "
              f"(re-run `download` to retry): {', '.join(failed)}", flush=True)
    else:
        print("\nAll chunks cached.", flush=True)


# --------------------------------------------------------------------------- #
# Stage 2: aggregate
# --------------------------------------------------------------------------- #

def _load_cache(cache_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(cache_dir, "raw_*.csv")))
    if not files:
        raise SystemExit(f"No cache files in {cache_dir}; run `download` first.")
    frames = []
    for f in files:
        part = pd.read_csv(f, dtype={"fmisid": "Int64"})
        if len(part):
            frames.append(part)
    if not frames:
        raise SystemExit("Cache is present but empty (no observations).")
    df = pd.concat(frames, ignore_index=True)
    df["time_utc"] = pd.to_datetime(df["time_utc"])  # naive UTC
    df = df.drop_duplicates(subset=["time_utc", "fmisid"])
    return df


def _classify(median_gap_min: float) -> str:
    if median_gap_min <= GUARD_10MIN_MAX:
        return "10min"
    if median_gap_min <= GUARD_HOURLY_MAX:
        return "1h"
    return "daily"


def aggregate(cache_dir: str, out_csv: str) -> None:
    df = _load_cache(cache_dir)
    print(f"Loaded {len(df):,} raw rows for {df['fmisid'].nunique()} stations.",
          flush=True)

    columns: dict[str, pd.Series] = {}
    for name, fmisid in STATIONS.items():  # config order -> column order
        sub = (df[df["fmisid"] == fmisid]
               .set_index("time_utc")["temp"].sort_index())
        finite = sub.dropna()
        if len(finite) < 2:
            print(f"  - {name}: no usable data, column left empty.", flush=True)
            columns[name] = pd.Series(dtype="float64")
            continue

        gaps = (finite.index[1:] - finite.index[:-1]).total_seconds() / 60
        median_gap = float(np.median(gaps))
        kind = _classify(median_gap)

        if kind == "daily":
            print(f"  - {name}: native ~{median_gap:.0f} min (daily) -> "
                  f"DISCARDED per guard.", flush=True)
            continue

        # 10-min -> aggregate; 1-h -> accept (resample of hourly data is a no-op).
        hourly = sub.resample("1h").mean()  # hour-beginning, mean skips NaN
        columns[name] = hourly.round(2)
        action = "aggregated" if kind == "10min" else "accepted (already hourly)"
        print(f"  - {name}: native ~{median_gap:.0f} min ({kind}) -> {action}, "
              f"{hourly.notna().sum():,} hourly values.", flush=True)

    wide = pd.DataFrame(columns)
    if wide.empty:
        raise SystemExit("No stations survived the guard; nothing to write.")

    # Regular continuous hourly grid (UTC), then convert labels to local time.
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="1h")
    wide = wide.reindex(full)
    wide.index = wide.index.tz_localize("UTC").tz_convert(TZ_OUT)
    wide.index.name = "time_local"

    wide.to_csv(out_csv, encoding="utf-8-sig")  # utf-8-sig: Excel reads ä/ö
    print(f"\nWrote {out_csv}", flush=True)
    print(f"  {len(wide):,} hourly rows x {wide.shape[1]} stations "
          f"({wide.index.min()} .. {wide.index.max()})", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    pd_ = sub.add_parser("download", help="Stage 1: fetch raw 10-min data to cache")
    pd_.add_argument("--start", default=START)
    pd_.add_argument("--end", default=END)
    pd_.add_argument("--chunk-days", type=int, default=CHUNK_DAYS)
    pd_.add_argument("--cache", default=CACHE_DIR)
    pd_.add_argument("--delay", type=float, default=0.5)

    pa = sub.add_parser("aggregate", help="Stage 2: build the wide hourly CSV")
    pa.add_argument("--cache", default=CACHE_DIR)
    pa.add_argument("--out", default=OUT_CSV)

    pall = sub.add_parser("all", help="Run download then aggregate with defaults")
    pall.add_argument("--start", default=START)
    pall.add_argument("--end", default=END)
    pall.add_argument("--chunk-days", type=int, default=CHUNK_DAYS)
    pall.add_argument("--cache", default=CACHE_DIR)
    pall.add_argument("--out", default=OUT_CSV)
    pall.add_argument("--delay", type=float, default=0.5)

    a = p.parse_args(argv)
    if a.stage == "download":
        download(a.start, a.end, a.chunk_days, a.cache, a.delay)
    elif a.stage == "aggregate":
        aggregate(a.cache, a.out)
    elif a.stage == "all":
        download(a.start, a.end, a.chunk_days, a.cache, a.delay)
        aggregate(a.cache, a.out)


if __name__ == "__main__":
    main()
