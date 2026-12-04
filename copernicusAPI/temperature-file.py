"""Join PECD 4.2's temperature download into the one file the district heating processor reads.

    src_files/timeseries/temperature_PECD42.csv

Time, then a column a temperature key, hourly degrees Celsius in UTC, from the last day of the year before the
first (the 24-hour mean of the first hour needs it) to the last hour of the last year:

  - a bidding zone's population-weighted temperature, under its PECD code: FI00, SE01, NOS0, UK00, ...
  - the same under a shorter key where PECD's zones are coarser than the model's (ZONE_ALIASES): NOS
  - a city's own, under a model zone and a node suffix (CITY_KEYS): FI00_HKI, FI00_TKU, ...

DH_demand_fromTemperature looks a node's keys up in that order: its own (FI00_HKI for FI00_dheat_HKI), then its
zone code's first four, three and two letters. docs/dh-demand-timeseries.html is the documentation.

A city's column is its zone's hours shifted day by day, so that each day's mean is the city's own: FMI's daily mean
temperature at the city's station, from FMI-API/city_daily_temps_1979-2025.csv (FMI-API/fetch_city_daily_temps.py
writes it). FMI's open data has hourly temperature only from about 2000, and daily means from 1979; PECD 4.2's own
city points are 54 cities of North Africa and the Middle East. A day the station lacks takes the city's second
station's mean plus the two stations' mean difference in that calendar month. Without the FMI file the city columns
are left out, and the script says so.

Fetch first, from the model folder: download_timeseries.py takes each year under the file version PECD serves it
in (fv2 up to 2021, fv1 from 2022), one request at a time:

    python download_timeseries.py src_files --folder PECD42-temperature-populationWeighted-ERA5 --years 1979-2025

then run

    python -I copernicusAPI/temperature-file.py [--years 1980-2025] [--check]

A climate model's projection (--source, a climate source such as CMR5-SSP245) is read from its own folder,
PECD42-temperature-populationWeighted-<source>, and written to src_files/timeseries/temperature-<source>/, which a
district heating spec on that source names as its input_sub_folder. The projection has no city points: a city is its
zone plus the city's mean difference to the zone in that calendar month, measured on the history 1980-2025 (FMI's
daily means against PECD's zone). The year before the first is needed here too, so a projection's first year is 2016:

    python -I copernicusAPI/temperature-file.py --source CMR5-SSP245 --years 2025-2034

--check says what the folder holds and writes nothing. The script stops, writing nothing, at a folder that misses an
hour or holds one twice, at a unit it does not know, and at a temperature outside -70 to 60 degrees Celsius.

Data: Copernicus Climate Change Service, PECD, DOI 10.24381/cds.f323c5ec, CC BY 4.0.
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cds  # noqa: E402

TARGET = HERE.parent / "src_files" / "timeseries"
HISTORY = "ERA5"
ZONES = "PECD42-temperature-populationWeighted-ERA5"
OUTPUT = "temperature_PECD42.csv"
#: The history years a city's monthly offset to its zone is measured over, for a projection.
OFFSET_YEARS = (1980, 2025)

#: A shorter key -> the PECD zone it carries. PECD's zones hold southern Norway as one, NOS0, where the model has
#: NOS1, NOS2 and NOS3: under NOS, the three reach it by their three-letter key.
ZONE_ALIASES = {"NOS": "NOS0"}

#: FMI's daily means at the city stations, as FMI-API/fetch_city_daily_temps.py writes them.
CITY_SOURCE = HERE.parent / "FMI-API" / "city_daily_temps_1979-2025.csv"

#: A node's own key -> (the zone whose hours it takes, its FMI station, the station that fills that one's gaps).
#: Espoo has no station with daily means before 2013 and takes Helsinki's; Jyvaskyla's airport starts in 1998 and has
#: no second station in the open data, so Jyvaskyla and the rest of Finland (ROF) read FI00.
CITY_KEYS = {
    "FI00_HKI": ("FI00", "Helsinki Kaisaniemi", None),
    "FI00_ESP": ("FI00", "Helsinki Kaisaniemi", None),
    "FI00_VAN": ("FI00", "Helsinki-Vantaa lentoasema", "Helsinki Kaisaniemi"),
    "FI00_TKU": ("FI00", "Turku lentoasema", "Turku Artukainen"),
    "FI00_TRE": ("FI00", "Tampere-Pirkkala lentoasema", "Tampere Harmala"),
    "FI00_OUL": ("FI00", "Oulu lentoasema", "Oulu Vihreasaari satama"),
}

#: Degrees Celsius outside which a value is a fault, not weather.
PLAUSIBLE = (-70.0, 60.0)


def years_of(text):
    a, _, b = text.partition("-")
    return int(a), int(b or a)


def read_folder(folder):
    """Every CSV of a PECD download as one frame indexed by hour, and the units its files state."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        sys.exit(f"{folder} holds no CSV files: fetch it first (see this script's docstring)")
    frames, units = [], set()
    for path in files:
        head, frame = cds.read_pecd(path)
        for i, line in enumerate(head):
            if line.strip() == "## Unit" and i + 1 < len(head):
                units.add(head[i + 1].lstrip("# ").strip())
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("Date")), name="Time")
        frames.append(frame)
    return pd.concat(frames).sort_index(), units


def hours_of(frame, first, last, name):
    """The frame's hours from first to last, or a stop that says what is wrong."""
    doubled = frame.index.duplicated()
    if doubled.any():
        sys.exit(f"{name}: {int(doubled.sum())} hour(s) appear twice, first {frame.index[doubled][0]}")
    wanted = pd.date_range(first, last, freq="h")
    missing = wanted.difference(frame.index)
    if len(missing):
        sys.exit(f"{name}: {len(missing)} hour(s) from {first} to {last} are missing, first {missing[0]}")
    return frame.loc[wanted]


def celsius(frame, units, name):
    """The frame in degrees Celsius, from the unit its files state."""
    if len(units) != 1:
        sys.exit(f"{name}: its files state {len(units)} units ({', '.join(sorted(units)) or 'none'})")
    unit = units.pop()
    if unit in ("K", "Kelvin", "kelvin"):
        return frame - 273.15
    if unit in ("°C", "C", "degC", "Celsius", "celsius", "degree Celsius"):
        return frame
    sys.exit(f"{name}: unit {unit!r} is not one this script converts")


def city_daily(daily, station, second):
    """A station's daily means, its missing days from the second station plus their mean difference that month."""
    own = daily[station]
    if second is None:
        return own, 0
    other = daily[second]
    both = own.notna() & other.notna()
    offset = (own - other)[both].groupby(own.index[both].month).mean()
    fill = other + offset.reindex(other.index.month).to_numpy()
    filled = own.isna() & fill.notna()
    return own.where(~filled, fill), int(filled.sum())


def city_columns(zones, first, last):
    """{key: hourly series} for CITY_KEYS from the FMI file, and lines saying what was done."""
    if not CITY_SOURCE.is_file():
        return {}, [f"no city columns: {CITY_SOURCE} is not there (FMI-API/fetch_city_daily_temps.py writes it)"]
    daily = pd.read_csv(CITY_SOURCE, index_col="date", parse_dates=True)
    days = pd.date_range(first.normalize(), last.normalize(), freq="D")
    out, lines = {}, []
    for key, (zone, station, second) in CITY_KEYS.items():
        for name in (station, second):
            if name is not None and name not in daily.columns:
                sys.exit(f"{CITY_SOURCE.name} has no station {name!r}, which CITY_KEYS names for {key}")
        series, filled = city_daily(daily, station, second)
        series = series.reindex(days)
        if series.isna().any():
            sys.exit(f"{key}: {int(series.isna().sum())} day(s) without a value at {station}"
                     + (f" or {second}" if second else "") + f", first {series.index[series.isna()][0].date()}")
        hourly = zones[zone]
        shift = series - hourly.groupby(hourly.index.normalize()).mean()
        out[key] = hourly + shift.reindex(hourly.index.normalize()).to_numpy()
        lines.append(f"{key}: {station}" + (f", {filled} day(s) from {second}" if filled else ""))
    return out, lines


def city_offsets():
    """{key: mean difference to its zone by calendar month}, measured on the history, and lines saying so.

    A climate model's projection has no city points, so a city is its zone plus the difference the history shows
    between the two in that month: a coastal city's milder winter, an inland one's colder.
    """
    first, last = pd.Timestamp(f"{OFFSET_YEARS[0] - 1}-12-31 00:00"), pd.Timestamp(f"{OFFSET_YEARS[1]}-12-31 23:00")
    zones, units = read_folder(TARGET / ZONES)
    zones = celsius(hours_of(zones, first, last, ZONES), units, ZONES)
    cities, lines = city_columns(zones, first, last)
    offsets = {}
    for key, series in cities.items():
        difference = (series - zones[CITY_KEYS[key][0]])[f"{OFFSET_YEARS[0]}-01-01":]
        offsets[key] = difference.groupby(difference.index.month).mean()
        lines.append(f"{key}: {', '.join(f'{v:+.1f}' for v in offsets[key])} C by month, "
                     f"{OFFSET_YEARS[0]}-{OFFSET_YEARS[1]}")
    return offsets, lines


def main():
    args = sys.argv[1:]
    source = args[args.index("--source") + 1] if "--source" in args else HISTORY
    if source != HISTORY and "--years" not in args:
        sys.exit("a projection needs --years, e.g. --years 2025-2034")
    first_year, last_year = years_of(args[args.index("--years") + 1] if "--years" in args else "1980-2025")
    first = pd.Timestamp(f"{first_year - 1}-12-31 00:00")
    last = pd.Timestamp(f"{last_year}-12-31 23:00")
    folder = ZONES if source == HISTORY else ZONES.replace(f"-{HISTORY}", f"-{source}")

    zones, units = read_folder(TARGET / folder)
    print(f"{folder}: {len(zones.columns)} zones, {zones.index[0]} to {zones.index[-1]}, unit {', '.join(units)}")
    unknown = sorted({zone for zone in ZONE_ALIASES.values() if zone not in zones.columns})
    if unknown:
        sys.exit(f"{folder} holds no zone named {', '.join(unknown)}")
    if "--check" in args:
        hours_of(zones, first, last, folder)
        print(f"complete from {first} to {last}")
        return 0

    zones = celsius(hours_of(zones, first, last, folder), units, folder)
    aliases = pd.DataFrame({key: zones[zone] for key, zone in ZONE_ALIASES.items()}, index=zones.index)
    if source == HISTORY:
        cities, lines = city_columns(zones, first, last)
    else:
        offsets, lines = city_offsets()
        cities = {key: zones[CITY_KEYS[key][0]] + offset.reindex(zones.index.month).to_numpy()
                  for key, offset in offsets.items()}
    for line in lines:
        print(line)
    out = pd.concat([zones, aliases, pd.DataFrame(cities, index=zones.index)], axis=1)

    empty = [c for c in out.columns if out[c].isna().all()]
    out = out.drop(columns=empty)
    holes = out.isna().sum()
    if holes.any():
        sys.exit(f"hours without a value: {holes[holes > 0].to_dict()}")
    low, high = out.min().min(), out.max().max()
    if low < PLAUSIBLE[0] or high > PLAUSIBLE[1]:
        sys.exit(f"temperatures from {low:.1f} to {high:.1f} C: outside {PLAUSIBLE}")

    path = TARGET / OUTPUT if source == HISTORY else TARGET / f"temperature-{source}" / OUTPUT
    path.parent.mkdir(exist_ok=True)
    out.round(2).to_csv(path, index_label="Time", date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")
    print(f"Wrote {path}: {len(out)} hours, {len(out.columns) - len(aliases.columns) - len(cities)} zones, "
          f"{len(aliases.columns)} alias(es) and {len(cities)} city key(s)"
          + (f"; left out {len(empty)} zone(s) empty in the download: {', '.join(empty)}" if empty else "")
          + f"; {path.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
