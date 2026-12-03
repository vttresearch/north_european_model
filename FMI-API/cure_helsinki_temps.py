# -*- coding: utf-8 -*-
"""
cure_helsinki_temps.py
======================

Gap-fill the wide hourly temperature CSV produced by fetch_helsinki_temps.py.

Reads <input>.csv, interpolates only SHORT interior gaps, reports what remains,
and writes <input>_cured.csv (or --out).

Rules (deliberately conservative):
  * All-or-nothing per gap: an interior gap of <= MAX_GAP hours (default 3) is
    filled completely; a gap of MAX_GAP+1 hours or longer is left ENTIRELY
    untouched. This differs from pandas' `limit=3`, which would fill the first 3
    hours of a longer gap -- we explicitly do NOT want that partial fill.
  * No extrapolation: leading/trailing NaNs outside a station's real coverage
    window (before it came online / after it went offline) are never filled.
    Only gaps bounded by genuine observations on BOTH sides are touched.
  * Interpolation is linear in time on the regular hourly grid (method="time").

The input's `time_local` column mixes +02:00/+03:00 offsets, so it is read with
utc=True (per the note in fetch_helsinki_temps.py). Processing is done on the
monotonic UTC grid; output is written back in Europe/Helsinki, same format as the
source (tz-aware, utf-8-sig, 2 decimals).

Usage:
  python cure_helsinki_temps.py [input.csv] [--out ...] [--max-gap 3]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "helsinki_temps_hourly_2015-2026.csv")
DEFAULT_MAX_GAP = 3
TZ_OUT = "Europe/Helsinki"


def read_wide(path: str) -> pd.DataFrame:
    """Read the wide CSV; return frame indexed by a monotonic UTC hourly grid."""
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["time_local"], utc=True)   # mixed +02/+03 -> UTC
    df = df.drop(columns="time_local").set_index(idx).sort_index()
    df.index.name = "time_utc"
    return df


def _find_runs(mask_na: np.ndarray):
    """Yield (start_pos, length, interior) for each maximal run of True.

    A run is `interior` iff it has a non-NaN neighbour on BOTH sides (i.e. it is
    a real gap inside the coverage, not a leading/trailing edge).
    """
    a = np.asarray(mask_na)
    n = a.size
    runs = []
    i = 0
    while i < n:
        if a[i]:
            j = i
            while j < n and a[j]:
                j += 1
            runs.append((i, j - i, (i > 0) and (j < n)))
            i = j
        else:
            i += 1
    return runs


def cure_column(s: pd.Series, max_gap: int):
    """Fill interior gaps <= max_gap. Returns (cured_series, stats_dict)."""
    isna = s.isna().to_numpy()
    interp = s.interpolate(method="time", limit_area="inside")  # interior only
    out = s.copy()

    filled_hours = 0
    edge_hours = 0
    interior_gaps = 0
    remaining = []  # (length, start_ts, end_ts)

    for start, length, interior in _find_runs(isna):
        if not interior:
            edge_hours += length            # not-yet-online / offline-at-end
            continue
        interior_gaps += 1
        if length <= max_gap:
            sl = slice(start, start + length)
            out.iloc[sl] = interp.iloc[sl]
            filled_hours += length
        else:
            remaining.append((length, s.index[start], s.index[start + length - 1]))

    present = int((~isna).sum())
    stats = {
        "present_before": present,
        "missing_before": int(isna.sum()),
        "edge_hours": edge_hours,            # honestly absent (never filled)
        "interior_gaps": interior_gaps,
        "filled_hours": filled_hours,
        "remaining_gaps": len(remaining),
        "remaining_hours": sum(g[0] for g in remaining),
        "largest_remaining": max((g[0] for g in remaining), default=0),
        "remaining": remaining,
    }
    return out, stats


def cure(input_path: str, output_path: str, max_gap: int) -> None:
    df = read_wide(input_path)
    n = len(df)
    print(f"Read {os.path.basename(input_path)}: {n:,} hourly rows x "
          f"{df.shape[1]} stations\n")

    cured = {}
    stats = {}
    for col in df.columns:
        cured[col], stats[col] = cure_column(df[col], max_gap)
    out = pd.DataFrame(cured)

    # ---- per-station report ---------------------------------------------- #
    hdr = (f"{'station':36s} {'cover%':>7s} {'edge(out)':>9s} "
           f"{'gaps':>5s} {'filled':>7s} {'remain_h':>8s} {'remain_g':>8s} "
           f"{'maxgap':>6s}")
    print(f"Interpolating interior gaps <= {max_gap} h (all-or-nothing, no "
          f"extrapolation):\n")
    print(hdr)
    print("-" * len(hdr))
    for col in df.columns:
        st = stats[col]
        cover = st["present_before"] / n * 100
        print(f"{col[:36]:36s} {cover:6.1f}% {st['edge_hours']:9,d} "
              f"{st['interior_gaps']:5,d} {st['filled_hours']:7,d} "
              f"{st['remaining_hours']:8,d} {st['remaining_gaps']:8,d} "
              f"{st['largest_remaining']:6,d}")

    tot_filled = sum(st["filled_hours"] for st in stats.values())
    tot_remain = sum(st["remaining_hours"] for st in stats.values())
    tot_edge = sum(st["edge_hours"] for st in stats.values())
    print("-" * len(hdr))
    print(f"TOTAL filled: {tot_filled:,} h   |   remaining interior gaps: "
          f"{tot_remain:,} h   |   honestly-absent edges (left blank): "
          f"{tot_edge:,} h")

    # ---- longest remaining gaps ------------------------------------------ #
    all_remaining = []
    for col in df.columns:
        for length, t0, t1 in stats[col]["remaining"]:
            all_remaining.append((length, col, t0, t1))
    all_remaining.sort(reverse=True)
    if all_remaining:
        print(f"\nLongest remaining gaps (> {max_gap} h, left unfilled) -- top 15:")
        for length, col, t0, t1 in all_remaining[:15]:
            t0l = t0.tz_convert(TZ_OUT)
            t1l = t1.tz_convert(TZ_OUT)
            days = length / 24
            print(f"  {length:6,d} h ({days:6.1f} d)  {col[:32]:32s}  "
                  f"{t0l:%Y-%m-%d %H:%M} .. {t1l:%Y-%m-%d %H:%M}")
    else:
        print("\nNo interior gaps longer than the limit remain.")

    # ---- write ----------------------------------------------------------- #
    out.index = out.index.tz_convert(TZ_OUT)
    out.index.name = "time_local"
    out = out.round(2)
    out.to_csv(output_path, encoding="utf-8-sig")
    print(f"\nWrote {output_path}")
    print(f"  {len(out):,} rows x {out.shape[1]} stations; "
          f"{tot_filled:,} cells interpolated.")


def _default_out(input_path: str) -> str:
    root, ext = os.path.splitext(input_path)
    return f"{root}_cured{ext or '.csv'}"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default=DEFAULT_IN,
                   help="wide hourly CSV from fetch_helsinki_temps.py")
    p.add_argument("--out", default=None,
                   help="output path (default: <input>_cured.csv)")
    p.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP,
                   help="max interior gap length (hours) to fill completely")
    a = p.parse_args(argv)
    out = a.out or _default_out(a.input)
    cure(a.input, out, a.max_gap)


if __name__ == "__main__":
    main()
