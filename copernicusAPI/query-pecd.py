"""Fetch one PECD 4.2 request into a folder: the historical stream (ERA5), or a climate model's projection.

Usage: python -I query-pecd.py <kind> <technologies> <spatial> <years> <out_dir> [--model M --scenario S] [--version V]

  kind          onshore, offshore, pv or csp; hydro_inflow (the four inflow series) or hydro_generation (the
                three generation series); or keys of cds.VARIABLES or CDS variable names, comma separated
  technologies  codes of cds.TECHNOLOGIES, comma separated: 30 = onshore existing, 20 = offshore existing,
                60-63 = PV industrial rooftop, residential rooftop, utility fixed, utility tracking,
                40-43 = solar thermal power. Hydro has none: write -
  spatial       peon or p2on (onshore, csp), peof or p2of (offshore), szon (pv, hydro), nuts_0, nuts_2
  years         2013, 2019-2024 or 1980,1990
  out_dir       a new or empty folder
  --model       a climate model of the projection stream instead of history: CMR5, ECE3, MEHR as TYNDP 2026
                names them, or the CDS's own name such as cmcc_cm2_sr5
  --scenario    its emission scenario, ssp2_4_5 unless given
  --version     the file version, fv1 unless given. The form decides which years a version holds: zone
                temperatures are fv2 up to 2021 and fv1 from 2022, so they take two requests

Wind takes resource grade B, the only one the CDS offers for existing turbines; PV, solar thermal power and hydro
have no energy scenario. One request may cost at most 300, and a year of one technology or hydro series costs 1.
Appends a row to pecd_fetch_log.csv in the folder that holds out_dir: the request's values and its timing, never
the key.
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cds  # noqa: E402

KIND_GROUPS = {"hydro_inflow": cds.HYDRO_INFLOW, "hydro_generation": cds.HYDRO_GENERATION}


def years_of(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def options_of(args):
    """The --name value pairs after the five positional arguments, as a dict."""
    if len(args) % 2 or any(not a.startswith("--") for a in args[::2]):
        sys.exit(__doc__)
    options = {a[2:]: b for a, b in zip(args[::2], args[1::2])}
    if set(options) - {"model", "scenario", "version"} or ("scenario" in options and "model" not in options):
        sys.exit(__doc__)
    return options


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    kind, technologies, spatial, years, out_dir = sys.argv[1:6]
    options = options_of(sys.argv[6:])
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"{out_dir} is not empty")
    kinds = [k for part in kind.split(",") for k in KIND_GROUPS.get(part, (part,))]
    wind = any(k in ("onshore", "offshore") for k in kinds)
    stream = {}
    if "model" in options:
        stream = dict(temporal_period="future_projections", origin=cds.CLIMATE_MODELS.get(options["model"], options["model"]),
                      emission_scenario=options.get("scenario", "ssp2_4_5"))
    request = cds.pecd_request(kinds, None, spatial, years_of(years), energy_scenario="resource_grade_b" if wind else None,
                               file_version=options.get("version", "fv1"), **stream)
    if technologies != "-":
        request["technology"] = technologies.split(",")
    print(f"submitting {kind} {technologies} {spatial} {years} {' '.join(sys.argv[6:])}".rstrip(), flush=True)
    row = dict(kind=kind, technologies=technologies, spatial=spatial, years=years, out_dir=str(out_dir.resolve()),
               **cds.fetch(request, out_dir))
    print(f"{row['status']}: queue {row['queue_s']} s, run {row['run_s']} s, wait {row['wait_s']} s, "
          f"download {row['download_s']} s, {row['MB']} MB, {row['files']} files {row['detail']}")
    log = out_dir.resolve().parent / "pecd_fetch_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    frame.to_csv(log, index=False, mode="a", header=not log.exists(), lineterminator="\n")
    sys.exit(0 if row["status"] == "successful" else 1)


if __name__ == "__main__":
    main()
