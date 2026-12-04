"""Shared code for the Copernicus Climate Data Store (CDS): the key, a client, PECD requests, a timed fetch, a CSV reader.

The key is one line in API-key/API-key.txt next to this file, and that is the only place it is read from. It is
private: this module never prints it, clean_error scrubs it from error text, and read_key refuses a key file that git
tracks. README.md says how to get a key. Needs the packages in requirements.txt.

ECMWF suspends accounts that send invalid requests or many requests at once. So fetch checks every request against the
dataset's form constraints before it submits, sends nothing that fails, and holds a lock file next to this one while
it runs, so that a second fetch from anywhere on this machine stops instead of running beside it.
"""
import os
import re
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KEY_FILE = HERE / "API-key" / "API-key.txt"
URL = "https://cds.climate.copernicus.eu/api"
LOCK = HERE / ".fetch.lock"
PECD = "sis-energy-pecd"

# From the CDS form of sis-energy-pecd
VARIABLES = {
    "onshore": "wind_power_onshore_capacity_factor",
    "offshore": "wind_power_offshore_capacity_factor",
    "pv": "solar_photovoltaic_generation_capacity_factor",
    "csp": "concentrated_solar_generation_capacity_factor",
    # Hydro: weekly or daily energy per zone, zones SZON only, no technology and no energy scenario
    "hydro_reservoir_inflow": "hydropower_reservoir_inflow",
    "hydro_ror_inflow": "hydropower_run_of_river_inflow",
    "hydro_pondage_inflow": "hydropower_run_of_river_with_pondage_inflow",
    "hydro_psopen_inflow": "hydropower_open_loop_pumped_storage_inflow",
    "hydro_reservoir_generation": "hydropower_reservoir_generation",
    "hydro_ror_generation": "hydropower_run_of_river_generation",
    "hydro_pondage_generation": "hydropower_run_of_river_with_pondage_generation",
}
HYDRO_INFLOW = ("hydro_reservoir_inflow", "hydro_ror_inflow", "hydro_pondage_inflow", "hydro_psopen_inflow")
HYDRO_GENERATION = ("hydro_reservoir_generation", "hydro_ror_generation", "hydro_pondage_generation")
# The projection stream's climate models: TYNDP 2026's three as its weather scenario table spells them, and the
# form's other three. src/timeseries/climate_sources.py holds the same names for the build.
CLIMATE_MODELS = {"CMR5": "cmcc_cm2_sr5", "ECE3": "ec_earth3", "MEHR": "mpi_esm1_2_hr",
                  "AWI": "awi_cm_1_1_mr", "BCC": "bcc_csm2_mr", "MRI": "mri_esm2_0"}
TECHNOLOGIES = {
    "20": "offshore, existing technologies", "21": "offshore SP316 HH155", "22": "offshore SP370 HH155",
    "30": "onshore, existing technologies", "31": "onshore SP199 HH100", "32": "onshore SP199 HH150",
    "33": "onshore SP199 HH200", "34": "onshore SP277 HH100", "35": "onshore SP277 HH150", "36": "onshore SP277 HH200",
    "37": "onshore SP335 HH100", "38": "onshore SP335 HH150", "39": "onshore SP335 HH200",
    "40": "solar thermal, before dispatch, no storage", "41": "solar thermal, dispatched, no storage",
    "42": "solar thermal, before dispatch, 7 hours of storage", "43": "solar thermal, dispatched, 7 hours of storage",
    "60": "PV industrial rooftop", "61": "PV residential rooftop", "62": "PV utility-scale fixed",
    "63": "PV utility-scale 1-axis tracker",
}


class KeyFileError(RuntimeError):
    """The key file is missing, malformed, or tracked by git."""


def _tracked_by_git(path):
    """Whether git tracks the file. False when git is absent or the folder is not a checkout."""
    try:
        done = subprocess.run(["git", "ls-files", "--error-unmatch", path.name], cwd=path.parent,
                              capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def read_key(path=None):
    """The key from the key file: one line and nothing else. Stops if the file is missing, malformed or in git."""
    path = Path(path) if path else KEY_FILE
    if not path.is_file():
        raise KeyFileError(f"No key file at {path}. README.md next to cds.py says how to get a key; "
                           f"save it there as one line.")
    if _tracked_by_git(path):
        raise KeyFileError(f"{path} is tracked by git, and a key must never be. Take it out of the index with "
                           f"'git rm --cached \"{path}\"', and replace the key if it was ever pushed.")
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) != 1 or any(c.isspace() for c in lines[0]):
        raise KeyFileError(f"{path} must hold the key and nothing else, on one line.")
    return lines[0]


def client():
    from ecmwf.datastores import Client
    return Client(url=URL, key=read_key(), progress=False)


def clean_error(e):
    """An error as one short line, with the key taken out of it."""
    text = f"{type(e).__name__}: {e}"
    if isinstance(e, KeyFileError):
        return text[:400]
    try:
        text = text.replace(read_key(), "***")
    except KeyFileError:
        pass
    return text[:300]


def pecd_request(kind, technology, spatial, years, energy_scenario="resource_grade_b", temporal_period="historical",
                 origin="era5_reanalysis", file_version="fv1", emission_scenario=None):
    """A PECD 4.2 request. kind is a key of VARIABLES or a CDS variable name, or several of them in a list or tuple.

    Wind takes a resource grade; solar and solar thermal power take no energy scenario, so energy_scenario=None
    leaves it out. Hydro takes neither that nor a technology: technology=None leaves it out. The projection stream
    is temporal_period="future_projections" with a climate model as origin and an emission_scenario such as "ssp2_4_5".
    """
    kinds = [kind] if isinstance(kind, str) else list(kind)
    request = {
        "pecd_version": "pecd4_2",
        "temporal_period": [temporal_period],
        "origin": [origin],
        "variable": [VARIABLES.get(k, k) for k in kinds],
        "spatial_resolution": [spatial],
        "year": [str(y) for y in years],
        "file_version": [file_version],
    }
    if technology is not None:
        request["technology"] = [str(technology)]
    if energy_scenario:
        request["energy_scenario"] = [energy_scenario]
    if emission_scenario:
        request["emission_scenario"] = [emission_scenario]
    return request


def invalid(request, dataset=PECD, cdsclient=None):
    """What the dataset's form would refuse in a request, as a list of lines; empty when it is valid.

    The constraints are the form's own: for each field, the values that fit the other fields' choices. A field the
    constraints leave out is not checked.
    """
    allowed = (cdsclient or client()).apply_constraints(dataset, request)
    problems = []
    for field, values in request.items():
        if field in allowed:
            bad = [v for v in ([values] if isinstance(values, str) else values) if v not in allowed[field]]
            if bad:
                problems.append(f"{field}: {', '.join(bad[:5])}" + (f" and {len(bad) - 5} more" if len(bad) > 5 else ""))
    return problems


def _lock():
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"another fetch holds {LOCK.name} ({LOCK.read_text().strip()}); if none runs, delete it")
    os.write(fd, f"pid {os.getpid()}, since {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".encode())
    os.close(fd)


def _seconds(a, b):
    return round((b - a).total_seconds(), 1) if a and b else None


def unpack(path, out_dir):
    """Unzip the CSV files of a download into out_dir and remove the zip; a plain CSV is only renamed."""
    path, out_dir = Path(path), Path(out_dir)
    if not zipfile.is_zipfile(path):
        csv = path.with_suffix(".csv")
        path.rename(csv)
        return [csv]
    root = out_dir.resolve()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for name in names:
            if root not in (out_dir / name).resolve().parents or not name.lower().endswith(".csv"):
                raise ValueError(f"unexpected member in the zip: {name}")
        z.extractall(out_dir)
    path.unlink()
    return [out_dir / n for n in names]


def fetch(request, out_dir, dataset=PECD, poll_max=30.0):
    """Submit a request, wait, download and unpack it into out_dir. Returns one row of timings and sizes.

    queue_s and run_s are the CDS's own clocks (created to started, started to finished); both are empty when the CDS
    serves the request from its cache. wait_s and download_s are this machine's clocks. A request the form would
    refuse comes back with status "invalid" and is never submitted. A request the CDS finished that cannot be
    downloaded or unpacked here comes back with status "error": only "successful" means the files are in out_dir.
    The row never holds the key.
    """
    out_dir = Path(out_dir)
    row = dict(submitted="", status="", request_id="", queue_s=None, run_s=None, wait_s=None, download_s=None, MB=None,
               files=0, detail="")
    try:
        _lock()
    except RuntimeError as e:
        return dict(row, status="locked", detail=str(e))
    try:
        cdsclient = client()
        problems = invalid(request, dataset, cdsclient)
        if problems:
            return dict(row, status="invalid", detail="; ".join(problems))
        out_dir.mkdir(parents=True, exist_ok=True)
        row["submitted"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.time()
        remote = cdsclient.submit(dataset, request)
        row["request_id"] = remote.request_id
        sleep = 1.0
        while (status := remote.status) in ("accepted", "running"):
            time.sleep(sleep)
            sleep = min(sleep * 1.5, poll_max)
        row["status"] = status
        row["wait_s"] = round(time.time() - t0, 1)
        row["queue_s"], row["run_s"] = _seconds(remote.created_at, remote.started_at), _seconds(remote.started_at, remote.finished_at)
        if status != "successful":
            remote.results_ready  # raises with the CDS's message
            return row
        t1 = time.time()
        target = out_dir / "download.zip"
        remote.download(str(target))
        row["download_s"] = round(time.time() - t1, 1)
        row["MB"] = round(target.stat().st_size / 1e6, 2)
        row["files"] = len(unpack(target, out_dir))
    except Exception as e:
        # the CDS's own word stands when the request failed there; failing after it succeeded is an error here
        row["status"] = "error" if row["status"] in ("", "successful") else row["status"]
        row["detail"] = clean_error(e)
    finally:
        LOCK.unlink(missing_ok=True)
    return row


def pecd_year(path):
    """The year of a PECD CSV, from the _S<yyyymmddhhmm>_E part of its name."""
    m = re.search(r"_S(\d{4})\d{8}_E", Path(path).name)
    return int(m.group(1)) if m else None


def read_pecd(path):
    """A PECD CSV as (header lines, frame). The row starting Date is the header; the lines above it are metadata."""
    with open(path, encoding="utf-8", errors="replace") as f:
        head = []
        for line in f:
            if line.startswith("Date"):
                break
            head.append(line.rstrip("\n"))
    return head, pd.read_csv(path, skiprows=len(head))
