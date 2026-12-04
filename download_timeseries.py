"""
Download the Copernicus folders a build reads, from the Climate Data Store (CDS).

    python download_timeseries.py <input_folder> <config_file>            fetch what the config reads and this machine lacks
    python download_timeseries.py <input_folder> <config_file> --check    say what is there; fetch nothing
    python download_timeseries.py <input_folder> --folder <folder> --years 1980-2025 [--check]

A folder is a stem of the registry, <input_folder>/timeseries_sources.csv, and a climate source:
PECD42-onshore-SP277HH100-ERA5 is onshore wind of turbine SP277 HH100 in PECD 4.2's history, and
PECD42-onshore-SP277HH100-CMR5-SSP245 the same in climate model CMR5's projection under SSP2-4.5. A config
names its folders in its timeseries_specs, with {climate_source} filled from its climate_source. Only the
years a folder lacks are fetched, so an interrupted download is picked up where it stopped.

Running this script is the approval: it fetches what it lists. build_input_data.py asks first, and waits a
minute for the answer.

The requests go out one at a time, each checked against the CDS form first, and the script stops at the
first that fails: the CDS suspends accounts that send invalid requests or many at once. A request of one
technology over many years takes roughly ten minutes. Every request adds a row to
<input_folder>/timeseries/pecd_fetch_log.csv: its values and timing, never the key.

Needs a CDS account and key, set up as copernicusAPI/README.md says, and the package
ecmwf-datastores-client, which environment.yml lists. docs/climate-sources.html is the documentation.

Data: Copernicus Climate Change Service, PECD, DOI 10.24381/cds.f323c5ec, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.infrastructure import config_reader  # noqa: E402
from src.timeseries import climate_sources  # noqa: E402

COPERNICUS = HERE / "copernicusAPI"
LOG_FILE = "pecd_fetch_log.csv"
#: A fetch unpacks here first, inside the timeseries folder, so that a stop leaves the folder as it was.
STAGING = "_download"
#: What one request may cost: a file is a year of one variable.
MAX_COST = 300


# ----------------------------------------------------------------------
# What to fetch
# ----------------------------------------------------------------------

def needs_of_config(input_folder: Path, config_file: Path) -> list:
    """Every registry folder the config reads, with the years each lacks here."""
    config = config_reader.load_config(config_file)
    return climate_sources.folder_needs(input_folder, config)


def need_of_folder(input_folder: Path, name: str, years: list) -> climate_sources.FolderNeed:
    """One registry folder by name, over the given years. Stops at a name the registry does not know."""
    registry = climate_sources.read_registry(input_folder / climate_sources.REGISTRY_FILE)
    matched = climate_sources.match_folder(name, registry)
    if matched is None:
        sys.exit(f"{name} is not a folder of {climate_sources.REGISTRY_FILE}: a registry stem, a hyphen and a "
                 f"climate source ({climate_sources.allowed_sources()}).")
    entry, source = matched
    outside = [y for y in years if not source.first_data_year <= y <= source.years[1]]
    if outside:
        sys.exit(f"{name}: {source.describe()} has the years {source.first_data_year}-{source.years[1]}, "
                 f"not {climate_sources.describe_years(outside)}.")
    folder = input_folder / "timeseries" / name
    return climate_sources.FolderNeed(folder, entry, source, tuple(years),
                                      tuple(climate_sources.missing_years(folder, entry, source, years)), ())


def describe(needs) -> list:
    """A line a folder: what it is, and what it lacks."""
    lines = []
    for need in needs:
        state = (f"lacks {climate_sources.describe_years(need.missing)}" if need.missing
                 else f"complete, {climate_sources.describe_years(need.years)}")
        lines.append(f"{need.folder.name}: {need.entry.holds}, {need.source.describe()}; {state}")
    return lines


# ----------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------

def base_request(need: climate_sources.FolderNeed) -> dict:
    """The request of a folder, without its years and file version."""
    request = {"pecd_version": ["pecd4_2"], **need.source.request_fields(),
               "variable": list(need.entry.variables), "spatial_resolution": [need.entry.spatial]}
    if need.entry.technology:
        request["technology"] = [need.entry.technology]
    if need.entry.is_wind:
        # The only resource grade the CDS offers for existing turbines, and the one used for all.
        request["energy_scenario"] = ["resource_grade_b"]
    return request


def requests_of(need: climate_sources.FolderNeed, client, dataset: str) -> list:
    """The requests that fetch a folder's missing years: one per file version, years split by cost.

    Each year goes under the newest file version the form offers for it. Copernicus reprocesses files as a
    new version and withdraws the old, so a year is offered under one version only.
    """
    base = base_request(need)
    left = sorted(need.missing)
    versions = client.apply_constraints(dataset, {**base, "year": [str(y) for y in left]}).get("file_version", [])
    requests = []
    for version in sorted(versions, reverse=True):
        offered = set(client.apply_constraints(dataset, {**base, "file_version": [version]}).get("year", []))
        take = [y for y in left if str(y) in offered]
        left = [y for y in left if str(y) not in offered]
        per_request = max(1, MAX_COST // len(need.entry.variables))
        for i in range(0, len(take), per_request):
            chunk = take[i:i + per_request]
            requests.append({**base, "year": [str(y) for y in chunk], "file_version": [version]})
    return requests, left


# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------

def hourly_rows_wrong(path: Path) -> str | None:
    """Why an hourly file does not hold its year's hours, or None. Weekly files are not checked here."""
    fields = climate_sources.file_fields(path)
    if fields is None or "01h" not in fields:
        return None
    year = climate_sources.file_year(fields)
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("Date")), None)
    if start is None:
        return "no Date row"
    rows = len([line for line in lines[start + 1:] if line.strip()])
    hours = len(pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h"))
    return None if rows == hours else f"{rows} rows, not the {hours} hours of {year}"


def settle(staging: Path, folder: Path) -> tuple:
    """Move a request's files from staging into the folder. Returns (moved, faults).

    A file the folder already has stays as it is. `faults` names the hourly files that do not hold their
    year's hours, which are dropped.
    """
    folder.mkdir(parents=True, exist_ok=True)
    moved, faults = [], []
    for path in sorted(staging.glob("*.csv")):
        fault = hourly_rows_wrong(path)
        if fault:
            faults.append(f"{path.name}: {fault}")
            path.unlink()
            continue
        target = folder / path.name
        if target.exists():
            path.unlink()
            continue
        shutil.move(str(path), str(target))
        moved.append(target.name)
    return moved, faults


# ----------------------------------------------------------------------
# Fetching
# ----------------------------------------------------------------------

def _cds():
    """copernicusAPI/cds.py, or None having said what is missing."""
    sys.path.insert(0, str(COPERNICUS))
    try:
        import ecmwf.datastores  # noqa: F401
    except ImportError:
        print("The package ecmwf-datastores-client is not in this Python environment, so nothing can be "
              "downloaded. environment.yml lists it: conda install -c conda-forge ecmwf-datastores-client")
        return None
    import cds
    try:
        cds.read_key()
    except cds.KeyFileError as e:
        print(cds.clean_error(e))
        return None
    return cds


def download(needs, input_folder: Path, out=None) -> int:
    """Fetch every folder's missing years, one request at a time. 0 when every folder is complete."""
    out = out or (lambda line: print(line, flush=True))
    needs = [need for need in needs if need.missing]
    if not needs:
        return 0
    cds = _cds()
    if cds is None:
        return 1
    timeseries = Path(input_folder) / "timeseries"
    staging = timeseries / STAGING
    if staging.exists() and any(staging.iterdir()):
        out(f"{staging} holds files from an earlier download that did not finish. Look, empty it, and run "
            f"again.")
        return 1
    client = cds.client()
    for need in needs:
        requests, unoffered = requests_of(need, client, cds.PECD)
        if unoffered:
            out(f"{need.folder.name}: the CDS form offers no file for "
                f"{climate_sources.describe_years(unoffered)}. Nothing is fetched for it.")
            return 1
        for request in requests:
            years = [int(y) for y in request["year"]]
            out(f"{need.folder.name}: requesting {climate_sources.describe_years(years)} "
                f"({request['file_version'][0]}), {len(years) * len(need.entry.variables)} file(s)")
            row = cds.fetch(request, staging)
            # The columns copernicusAPI/query-pecd.py writes to the same log.
            log_row = dict(kind=";".join(need.entry.variables), technologies=need.entry.technology or "-",
                           spatial=need.entry.spatial, years=climate_sources.describe_years(years),
                           out_dir=str(need.folder.resolve()), **row)
            log = timeseries / LOG_FILE
            pd.DataFrame([log_row]).to_csv(log, index=False, mode="a", header=not log.exists(),
                                           lineterminator="\n")
            out(f"  {row['status']}: queue {row['queue_s']} s, run {row['run_s']} s, download "
                f"{row['download_s']} s, {row['MB']} MB, {row['files']} file(s) {row['detail']}".rstrip())
            if row["status"] != "successful":
                out("Stopping here: nothing more is sent after a request that did not succeed.")
                return 1
            moved, faults = settle(staging, need.folder)
            if faults:
                out(f"  {len(faults)} file(s) dropped: {'; '.join(faults[:3])}"
                    + (f" and {len(faults) - 3} more" if len(faults) > 3 else ""))
                out("Stopping here: the download is not what was asked for.")
                return 1
            if staging.exists() and not any(staging.iterdir()):
                staging.rmdir()
        still = climate_sources.missing_years(need.folder, need.entry, need.source, need.years)
        if still:
            out(f"{need.folder.name}: still lacks {climate_sources.describe_years(still)} after the download. "
                f"Stopping here.")
            return 1
        out(f"{need.folder.name}: complete, {climate_sources.describe_years(need.years)}")
    return 0


def years_of(text: str) -> list:
    """Years as written: 1980-2025, 2036,2039 or 2015-2020,2030."""
    years = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        years += range(int(a), int(b or a) + 1)
    return sorted(set(years))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_folder", help="the input folder, e.g. src_files")
    parser.add_argument("config_file", nargs="?", help="a config in the input folder, e.g. config_NT2026-ERA5-1980-2025.ini")
    parser.add_argument("--folder", help="one registry folder instead of a config's, e.g. "
                                         "PECD42-onshore-SP277HH100-ERA5")
    parser.add_argument("--years", help="with --folder: the years, e.g. 1980-2025 or 2036,2039")
    parser.add_argument("--check", action="store_true", help="say what is there and fetch nothing")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    input_folder = Path(args.input_folder)
    if bool(args.folder) == bool(args.config_file):
        parser.error("name a config, or a folder with --folder and --years")
    if args.folder:
        if not args.years:
            parser.error("--folder needs --years")
        needs = [need_of_folder(input_folder, args.folder, years_of(args.years))]
    else:
        needs = needs_of_config(input_folder, input_folder / args.config_file)
        if not needs:
            print(f"{args.config_file} reads no folder of {climate_sources.REGISTRY_FILE}.")
            return 0
    for line in describe(needs):
        print(line, flush=True)
    if args.check:
        return 1 if any(need.missing for need in needs) else 0
    return download(needs, input_folder)


if __name__ == "__main__":
    sys.exit(main())
