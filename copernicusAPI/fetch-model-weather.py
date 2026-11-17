"""Fetch the PECD 4.2 wind and solar folders the model's configs read, one request after another.

Usage: python -I fetch-model-weather.py [--years 1980-2025] [--only <folder>[,<folder>...]] [--into <dir>]
       python -I fetch-model-weather.py --check [--years ...] [--only ...] [--into <dir>]
       python -I fetch-model-weather.py --list

Each folder is one technology of PECD 4.2's historical stream (ERA5) in one zoning, and one request to the CDS: all
years at once, which is far faster than a request a year. The folders land in src_files/timeseries/, where the
timeseries specs of a config point at them with input_sub_folder. A folder that is already complete is skipped, so
the script can be run again after a stop. A folder that holds something else is left alone and reported.

The requests go out one at a time, each checked against the CDS form first (cds.fetch), and the script stops at the
first one that fails: the CDS suspends accounts that send invalid or parallel requests. A request takes roughly ten
to fifteen minutes. Every request adds a row to pecd_fetch_log.csv in the target folder: its values and timing,
never the key.

Folder names follow <PECD version>-<main technology>-<sub technology>. Wind and solar thermal power come in PEON and
PEOF zones, solar in SZON zones; wind takes resource grade B.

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

#: folder -> (kind, PECD technology, zoning)
FOLDERS = {
    "PECD42-onshore-current": ("onshore", 30, "peon"),
    "PECD42-offshore-current": ("offshore", 20, "peof"),
    "PECD42-offshore-future21": ("offshore", 21, "peof"),
    "PECD42-offshore-future22": ("offshore", 22, "peof"),
    "PECD42-PV-rooftopIndustrial": ("pv", 60, "szon"),
    "PECD42-PV-rooftopResidential": ("pv", 61, "szon"),
    "PECD42-PV-utilityFixed": ("pv", 62, "szon"),
    "PECD42-PV-utilityTracking": ("pv", 63, "szon"),
    "PECD42-CSP-noStoragePreDispatch": ("csp", 40, "peon"),
    "PECD42-CSP-noStorage": ("csp", 41, "peon"),
    "PECD42-CSP-storage7hPreDispatch": ("csp", 42, "peon"),
    "PECD42-CSP-storage7h": ("csp", 43, "peon"),
}


def years_of(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def state(folder, years):
    """(complete, what is there) for one folder: a complete hourly year per file, one file per year, the same zones."""
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    if not files:
        return False, "empty"
    by_year = {cds.pecd_year(path): path for path in files}
    missing = [year for year in years if year not in by_year]
    if missing:
        return False, f"{len(files)} files, none for {missing[0]}" + (f" and {len(missing) - 1} more years" if len(missing) > 1 else "")
    zones = None
    for year in years:
        _, frame = cds.read_pecd(by_year[year])
        hours = len(pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 23:00", freq="h"))
        if len(frame) != hours:
            return False, f"{by_year[year].name}: {len(frame)} rows, not the {hours} hours of {year}"
        these = tuple(c for c in frame.columns if c != "Date")
        if zones is not None and these != zones:
            return False, f"{by_year[year].name}: its zones differ from the first file's"
        zones = these
    return True, f"{len(years)} complete years, {years[0]}-{years[-1]}, {len(zones)} zones"


def main():
    args = sys.argv[1:]
    if "--list" in args:
        for name, (kind, technology, zoning) in FOLDERS.items():
            print(f"{name:34s} {kind:8s} {technology}  {zoning}  {cds.TECHNOLOGIES[str(technology)]}")
        return 0

    def value(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    years = years_of(value("--years", "1980-2025"))
    target = Path(value("--into", str(TARGET)))
    names = value("--only", ",".join(FOLDERS)).split(",")
    unknown = [name for name in names if name not in FOLDERS]
    if unknown:
        sys.exit(f"not a folder of this script: {', '.join(unknown)}. --list shows them.")
    check_only = "--check" in args

    failed = 0
    for name in names:
        kind, technology, zoning = FOLDERS[name]
        folder = target / name
        complete, what = state(folder, years)
        if complete or check_only:
            print(f"{name}: {what}", flush=True)
            failed += not complete
            continue
        if what != "empty":
            print(f"{name}: left alone, it holds {what}. Empty it to fetch again.", flush=True)
            failed += 1
            continue
        wind = kind in ("onshore", "offshore")
        request = cds.pecd_request(kind, technology, zoning, years, energy_scenario="resource_grade_b" if wind else None)
        print(f"{name}: submitting {kind} {technology} {zoning} {years[0]}-{years[-1]}", flush=True)
        row = dict(folder=name, kind=kind, technology=technology, spatial=zoning, years=f"{years[0]}-{years[-1]}",
                   **cds.fetch(request, folder))
        print(f"{name}: {row['status']}, queue {row['queue_s']} s, run {row['run_s']} s, wait {row['wait_s']} s, "
              f"download {row['download_s']} s, {row['MB']} MB, {row['files']} files {row['detail']}", flush=True)
        log = target / "pecd_fetch_log.csv"
        pd.DataFrame([row]).to_csv(log, index=False, mode="a", header=not log.exists(), lineterminator="\n")
        if row["status"] != "successful":
            print("Stopping here: nothing more is sent after a request that did not succeed.", flush=True)
            return 1
        complete, what = state(folder, years)
        print(f"{name}: {what}", flush=True)
        if not complete:
            print("Stopping here: the download is not what was asked for.", flush=True)
            return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
