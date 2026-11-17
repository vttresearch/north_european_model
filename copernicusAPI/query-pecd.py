"""Fetch one PECD 4.2 request (historical stream, ERA5) into a folder.

Usage: python -I query-pecd.py <kind> <technologies> <spatial> <years> <out_dir>

  kind          onshore, offshore, pv or csp, or a CDS variable name
  technologies  codes of cds.TECHNOLOGIES, comma separated: 30 = onshore existing, 20 = offshore existing,
                60-63 = PV industrial rooftop, residential rooftop, utility fixed, utility tracking,
                40-43 = solar thermal power
  spatial       peon or p2on (onshore, csp), peof or p2of (offshore), szon, nuts_0, nuts_2
  years         2013, 2019-2024 or 1980,1990
  out_dir       a new or empty folder

Wind takes resource grade B, the only one the CDS offers for existing turbines; PV and solar thermal power have no
energy scenario. One request may cost at most 300, and a year of one technology costs 1. Appends a row to
pecd_fetch_log.csv in the folder that holds out_dir: the request's values and its timing, never the key.
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cds  # noqa: E402


def years_of(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    kind, technologies, spatial, years, out_dir = sys.argv[1:]
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"{out_dir} is not empty")
    wind = kind in ("onshore", "offshore")
    request = cds.pecd_request(kind, 0, spatial, years_of(years), energy_scenario="resource_grade_b" if wind else None)
    request["technology"] = technologies.split(",")
    print(f"submitting {kind} {technologies} {spatial} {years}", flush=True)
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
