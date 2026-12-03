# -*- coding: utf-8 -*-
"""
compare_city_methods.py
=======================

How best to give a city its own hourly temperature for 1980-2025, decided at Helsinki
Kaisaniemi, where FMI's open data has the real hourly readings from about 2000.

A city's column in src_files/timeseries/temperature_PECD42.csv is built from PECD 4.2's
hourly zone temperature, FI00, adjusted to what the city's station saw. Before 2000 the
station read three times a day, at 06, 12 and 18 UTC, and FMI's daily value (`tday`) of
those years cannot be a mean of 24 hours. So every method is scored here on the hours that
have a real reading, using only what the old years would have had:

    zone          FI00 alone
    fmi_daily     FI00 shifted, day by day, so that the day's mean is FMI's `tday`
    readings_day  FI00 shifted by the city's mean difference to FI00 at 06, 12 and 18 UTC
    readings_hour FI00 plus that difference, interpolated hour by hour between the readings
    true_daily    FI00 shifted to the real 24-hour mean: the best a daily shift can do

Scored against the readings on the 24-hour mean (what district heating follows), on each
year's heating degree-hours under 17 C, and on each winter's coldest 24-hour mean.
It also says what FMI's `tday` is in each era, set against the readings of the same day.

    python compare_city_methods.py           prints the tables
    python compare_city_methods.py --means   truth = the hourly means of 10-minute data,
                                             helsinki_temps_hourly_2015-2026_cured.csv, 2015-2025

Reads hourly_100971_1979-2025.csv (fetch_station_hourly.py), city_daily_temps_1979-2025.csv
(fetch_city_daily_temps.py) and the zone FI00 of src_files/timeseries/temperature_PECD42.csv.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
STATION = "Helsinki Kaisaniemi"
READING_HOURS = (6, 12, 18)
BALANCE = 17.0


def load(means=False):
    if means:
        frame = pd.read_csv(os.path.join(HERE, "helsinki_temps_hourly_2015-2026_cured.csv"), encoding="utf-8-sig")
        index = pd.to_datetime(frame["time_local"], utc=True).dt.tz_convert(None)
        obs = pd.Series(frame[STATION].to_numpy(), index=pd.DatetimeIndex(index))
    else:
        obs = pd.read_csv(os.path.join(HERE, "hourly_100971_1979-2025.csv"), index_col="time_utc", parse_dates=True)["t2m"]
    tday = pd.read_csv(os.path.join(HERE, "city_daily_temps_1979-2025.csv"), index_col="date", parse_dates=True)[STATION]
    zone = pd.read_csv(os.path.join(MODEL, "src_files", "timeseries", "temperature_PECD42.csv"),
                       usecols=["Time", "FI00"], index_col="Time", parse_dates=True)["FI00"]
    hours = zone.index
    return obs.reindex(hours), tday, zone


def daily_mean(series):
    return series.groupby(series.index.normalize()).mean()


def on_hours(daily, hours):
    return pd.Series(daily.reindex(hours.normalize()).to_numpy(), index=hours)


def methods(obs, tday, zone):
    """Each method's hourly series, built from the zone and the old era's information only."""
    hours = zone.index
    zone_day = daily_mean(zone)
    out = {"zone": zone}
    out["fmi_daily"] = zone + on_hours(tday - zone_day, hours)
    # The city's difference to the zone at the reading hours only.
    at_readings = obs.where(np.isin(obs.index.hour, READING_HOURS))
    diff = at_readings - zone
    diff_day = diff.groupby(diff.index.normalize()).mean()
    out["readings_day"] = zone + on_hours(diff_day, hours)
    out["readings_hour"] = zone + diff.interpolate(method="time", limit_area="inside")
    full = obs.groupby(obs.index.normalize()).count() == 24
    true_day = daily_mean(obs).where(full)
    out["true_daily"] = zone + on_hours(true_day - zone_day, hours)
    return out


def score(built, truth, years):
    """Errors against the readings, over the days whose 24 hours all have one."""
    rows = {}
    complete = truth.groupby(truth.index.normalize()).transform("count") == 24
    mask = complete & truth.index.year.isin(years)
    t24 = truth.rolling(24, min_periods=24).mean()
    hdh_true = (BALANCE - t24).clip(lower=0)[mask].groupby(truth.index[mask].year).sum()
    cold_true = t24[mask].groupby(_winter(truth.index[mask])).min()
    for name, series in built.items():
        s24 = series.rolling(24, min_periods=24).mean()
        ok = mask & s24.notna() & t24.notna()
        err = (s24 - t24)[ok]
        hdh = (BALANCE - s24).clip(lower=0)[ok].groupby(truth.index[ok].year).sum()
        hdh_err = (hdh / hdh_true.reindex(hdh.index) - 1) * 100
        cold = s24[ok].groupby(_winter(truth.index[ok])).min()
        cold_err = cold - cold_true.reindex(cold.index)
        hourly = (series - truth)[ok]
        rows[name] = {
            "hours": int(ok.sum()),
            "24h mean bias": err.mean(), "24h mean RMSE": np.sqrt((err ** 2).mean()),
            "24h |err| p99": err.abs().quantile(0.99),
            "hourly RMSE": np.sqrt((hourly ** 2).mean()),
            "heating deg-h, mean err %": hdh_err.mean(), "worst year %": hdh_err.abs().max(),
            "coldest 24h, mean err": cold_err.mean(), "worst winter": cold_err.abs().max(),
        }
    return pd.DataFrame(rows).T


def _winter(index):
    """July to June: a winter's label is the year it ends."""
    return index.year + (index.month >= 7)


def main():
    pd.set_option("display.width", 200)
    obs, tday, zone = load(means="--means" in sys.argv)
    hours_per_day = obs.groupby(obs.index.normalize()).count()
    by_year = hours_per_day.groupby(hours_per_day.index.year).agg(lambda s: (s == 24).mean() * 100)
    print("Days with all 24 readings, % of the year:")
    print(" ".join(f"{y}:{v:.0f}" for y, v in by_year.items()))
    old = obs[(obs.index.year < 2000) & obs.notna()]
    print(f"Readings before 2000 fall on hours (UTC): {sorted(set(old.index.hour))}")

    built = methods(obs, tday, zone)
    years = [y for y, v in by_year.items() if v >= 95]
    print(f"\nScored over {years[0]}-{years[-1]} ({len(years)} years with 95 % of days complete), degrees C:")
    print(score(built, obs, years).round(2).to_string())

    # What FMI's daily value is, era by era.
    utc_mean = daily_mean(obs).where(hours_per_day == 24)
    local = obs.copy()
    local.index = local.index + pd.Timedelta(2, unit="h")     # Finnish winter time, UTC+2
    local_mean = daily_mean(local).where(local.groupby(local.index.normalize()).count() == 24)
    three = obs.where(np.isin(obs.index.hour, READING_HOURS))
    three_mean = three.groupby(three.index.normalize()).mean().where(three.groupby(three.index.normalize()).count() == 3)
    frame = pd.DataFrame({"tday": tday, "utc": utc_mean, "local": local_mean, "three": three_mean})
    print("\nFMI's daily value against the readings of the same day, mean and sd of the difference, C:")
    for era, (a, b) in {"1980-1999": (1980, 1999), "2005-2025": (2005, 2025)}.items():
        f = frame[(frame.index.year >= a) & (frame.index.year <= b)]
        parts = []
        for col in ("utc", "local", "three"):
            d = (f["tday"] - f[col]).dropna()
            if len(d):
                parts.append(f"tday - {col}: {d.mean():+.2f} ± {d.std():.2f} ({len(d)} days)")
        print(f"  {era}: " + "; ".join(parts))
    d = (frame["tday"] - frame["three"]).dropna()
    by_month = d.groupby([np.where(d.index.year < 2000, "1980-1999", "2005-2025"), d.index.month]).mean().unstack()
    print("\ntday - mean of the three readings, by month, C:")
    print(by_month.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
