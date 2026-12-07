"""Does a set of hydro source data hold together, before anything is built from it?

Hydro reaches the model in three parts that come from different places:

- the **fleet**: turbine and pump power in MW, storage size in MWh;
- the **water**: inflow per climate year, weekly or daily;
- the **limits**: a level floor and ceiling through the year, and a minimum and
  maximum generation.

Each part can be right on its own and still not fit the others: a turbine fleet
smaller than its river, a level floor that rises faster than the water arrives, an
inflow series for a plant kind the fleet does not have. This tool takes the three
parts from named sources, in any combination, and says where they do not fit. It
reads source files only. Whether a *built folder* holds together is the Hydro
chapter of ``tools/input_data_summary.py``.

Sources
-------
- ``tyndp2026``  the TYNDP 2026 package as downloaded (``--tyndp2026 DIR``, the
  folder holding ``PEMMDB_2.X`` and ``Hydro-Inflow``), for one ``--year``: fleet
  from the PEMMDB workbooks, inflow per weather scenario, limits from its hydro
  constraint files. Pondage is counted with run-of-river.
- ``maf2019``    today's files in ``--timeseries DIR``: the three
  ``PECD-hydro-*.csv`` of 1982 to 2017 and Norway's ``PEMMDB_*_Hydro Inflow_SOR
  20.xlsx``. Inflow and level limits; no fleet.
- ``pecd42``     PECD 4.2 hydro inflow from Copernicus (``--pecd42 DIR``, the CSV
  files as ``copernicusAPI/query-pecd.py hydro_inflow`` unpacks them). Inflow only.
- ``workbook``   a source workbook with ``unitdata`` and ``nodedata`` sheets
  (``--workbook FILE``, by default ``hydropower-compilation.xlsx``): the fleet, and
  each turbine's ``minGen`` and ``availability`` as its generation limits.
- ``table``      a fleet as a CSV table (``--table FILE``): ``zone``, ``kind``,
  ``turbine_mw``, ``pump_mw``, ``storage_mwh`` and, where wanted, ``min_mw`` and
  ``max_mw``. For a fleet no source states as it is, such as one fitted to an inflow.

The four kinds are the model's: ``reservoir``, ``ror``, ``psOpen``, ``psClosed``.

What is checked, per zone and kind
----------------------------------
1. **Coverage.** Water that no turbine takes, turbines without water, storage
   without a turbine, a storage kind without a size.
2. **Gaps.** Steps missing from a climate year, and steps of exactly zero.
3. **Full-load hours**: a mean year's inflow over the turbine power. Above 8,760
   the turbines cannot pass the water whatever the storage.
4. **The band**: floor above ceiling, a share outside 0 to 1, a band without room.
5. **Limits against each other and the fleet**: a minimum above a maximum, a
   limit above the installed power.
6. **Holding back.** Each climate year on its own, from a full storage, giving
   only the minimum generation: does the level ever fall below the floor? Then the
   minimum or the floor asks for water that is not there.
7. **Drawing down.** Each climate year on its own, from an empty storage, with
   the turbines at their maximum: how much water rises above the ceiling? That
   water cannot be used, whatever the run does.

A finding is ``act`` when the data contradicts itself, ``watch`` when it may, and
``note`` when something is absent that the reader should know about.

What it cannot see
------------------
It cannot tell a wrong number from a wrong classification: a zone's water booked
under another kind than its turbines looks the same as a wrong capacity. A year is
run on its own and from the kindest start, so a finding of checks 6 and 7 is
certain and their silence is not proof. Generation is counted as water one to
one: a source file states no turbine efficiency.

Usage
-----
    python tools/check_hydro_sources.py --capacities SRC --inflow SRC [--limits SRC[,SRC]]
        [--against SRC] [--year 2030] [--zones AT00,FI00] [--fold NOS0=NOS1+NOS2+NOS3]
        [--tyndp2026 DIR] [--pecd42 DIR] [--timeseries DIR] [--workbook FILE]
        [--table FILE] [--scenario NAME] [--skip-limits energy] [--csv DIR] [--all]

``--against`` sets a second inflow source beside the first: mean yearly inflow of
both, and how the years they share compare. ``--fold`` makes one zone of several,
in every part. ``--all`` prints the notes too. ``--csv`` writes both tables.
``tyndp2026:2035`` names a part's own target year, for a fleet of one year on the
water of another. ``--skip-limits`` leaves a kind of limit out: ``levels``, ``power``
or ``energy``. Without ``--zones`` the zones are those of the fleet.

Exit 0 when nothing is to act on, 1 otherwise.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

KINDS = ("reservoir", "ror", "psOpen", "psClosed")
STORAGE_KINDS = ("reservoir", "psOpen", "psClosed")
WATER_KINDS = ("reservoir", "ror", "psOpen")

CAPACITY_COLUMNS = ["turbine_mw", "pump_mw", "storage_mwh", "min_mw", "max_mw"]
LIMIT_COLUMNS = ["floor", "ceiling", "min_mw", "max_mw", "min_mwh", "max_mwh"]

HOURS_A_YEAR = 8760
# Share of all inflow that the drawing-down run cannot pass: watch from 1 %, act from 10 %.
SPILL_WATCH, SPILL_ACT = 0.01, 0.10
# A shortfall or spill below this is arithmetic, not water.
TOLERANCE_MWH = 1.0

# TYNDP 2026's codes and PEMMDB's labels. The model has no pondage kind: its
# plants are run-of-river with a small pond, and are counted there.
TYNDP_KIND = {"HRI": "reservoir", "HRR": "ror", "HPI": "ror", "HOL": "psOpen", "HCL": "psClosed"}
PEMMDB_KIND = {
    "Reservoir": "reservoir", "Run of River": "ror", "Pondage": "ror",
    "Pump Storage (open loop, with natural inflows)": "psOpen",
    "Pure Pump Storage (closed loop, no natural inflows)": "psClosed",
}
PEMMDB_COLUMN = {"turbining": "turbine_mw", "pumping": "pump_mw", "reservoir": "storage_mwh"}
PEMMDB_ROW = re.compile(r"^(.*) - Total (turbining|pumping|reservoir) capacity \((MW|GWh)\)$")

# The model's unit types, by kind and by what they do.
TURBINE_TYPE = {"reservoirTurbine": "reservoir", "rorTurbine": "ror",
                "psOpenTurbine": "psOpen", "psClosedTurbine": "psClosed"}
PUMP_TYPE = {"psOpenPump": "psOpen", "psClosedPump": "psClosed"}

# A PECD 4.2 file name carries its series as a three-letter code between underscores.
PECD42_KIND = {"HRI": "reservoir", "HRR": "ror", "HPI": "ror", "HOL": "psOpen"}


class SourceError(Exception):
    """A source cannot be read as asked: the message says what is missing."""


@dataclass
class HydroSet:
    """The three parts, each a frame with ``zone`` and ``kind``.

    ``capacities``: one row a zone and kind, CAPACITY_COLUMNS.
    ``inflow``: ``year`` (a label), ``step``, ``hours`` of the step, ``mwh``.
    ``limits``: ``step``, ``hours``, LIMIT_COLUMNS; floor and ceiling in MWh.
    """
    capacities: pd.DataFrame
    inflow: pd.DataFrame
    limits: pd.DataFrame
    notes: list = field(default_factory=list)


def empty_capacities() -> pd.DataFrame:
    return pd.DataFrame(columns=["zone", "kind"] + CAPACITY_COLUMNS)


def empty_inflow() -> pd.DataFrame:
    return pd.DataFrame(columns=["zone", "kind", "year", "step", "hours", "mwh"])


def empty_limits() -> pd.DataFrame:
    return pd.DataFrame(columns=["zone", "kind", "step", "hours"] + LIMIT_COLUMNS)


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _files(folder: Path, pattern: str) -> list:
    """Files under a folder by name pattern, without the copies macOS leaves in a zip."""
    return sorted(p for p in Path(folder).rglob(pattern)
                  if "__MACOSX" not in p.parts and not p.name.startswith("._"))


def read_tyndp2026_capacities(folder: Path, year: int) -> pd.DataFrame:
    """The fleet from the Hydro sheet of each ``PEMMDB_<node>_NationalTrends_<year>.xlsx``."""
    import openpyxl

    files = _files(folder, f"PEMMDB_*_NationalTrends_{year}.xlsx")
    if not files:
        raise SourceError(f"no PEMMDB_*_NationalTrends_{year}.xlsx under {folder}")
    rows = []
    for path in files:
        zone = re.match(r"PEMMDB_(.+)_NationalTrends_", path.name).group(1)
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            if "Hydro" not in book.sheetnames:
                continue
            for label, value, *_ in book["Hydro"].iter_rows(min_col=1, max_col=3, values_only=True):
                found = PEMMDB_ROW.match(str(label or "").strip())
                if not found or not isinstance(value, (int, float)):
                    continue
                kind = PEMMDB_KIND.get(found.group(1))
                if kind is None:
                    raise SourceError(f"{path.name}: hydro kind '{found.group(1)}' is not known")
                scale = 1000.0 if found.group(3) == "GWh" else 1.0
                rows.append({"zone": zone, "kind": kind,
                             "column": PEMMDB_COLUMN[found.group(2)], "value": value * scale})
        finally:
            book.close()
    if not rows:
        return empty_capacities()
    wide = (pd.DataFrame(rows).groupby(["zone", "kind", "column"])["value"].sum()
            .unstack("column").reset_index())
    wide = wide.reindex(columns=["zone", "kind"] + CAPACITY_COLUMNS)
    numbers = wide[["turbine_mw", "pump_mw", "storage_mwh"]].fillna(0.0)
    return wide[numbers.sum(axis=1) > 0].reset_index(drop=True)


def _tyndp_file(path: Path, what: str):
    found = re.match(rf"(.+)_Hydro_{what}_([A-Z]{{3}})_(\d{{4}})\.csv$", path.name)
    if not found or found.group(2) not in TYNDP_KIND:
        raise SourceError(f"{path.name}: not a TYNDP 2026 hydro file name")
    return found.group(1), TYNDP_KIND[found.group(2)]


def _tyndp_steps(frame: pd.DataFrame, name: str):
    """``(step, hours)`` of a TYNDP hydro file, whose first column is WEEK or DAY.

    A weekly file has 53 rows and the 53rd stands for the year's last day:
    weeks 1 to 52 and a seventh of week 53 add up to TYNDP's own yearly
    generation of a reservoir, to the GWh. So week 53 is 24 hours long here and
    its energies are divided by seven.
    """
    unit = str(frame.columns[0]).strip().upper()
    if unit not in ("WEEK", "DAY"):
        raise SourceError(f"{name}: the first column is '{frame.columns[0]}', not WEEK or DAY")
    step = frame.iloc[:, 0].astype(int)
    hours = pd.Series(168.0 if unit == "WEEK" else 24.0, index=frame.index)
    if unit == "WEEK":
        hours[step == 53] = 24.0
    return step, hours


def read_tyndp2026_inflow(folder: Path, year: int) -> pd.DataFrame:
    """Inflow per weather scenario from ``<node>_Hydro_Inflows_<kind>_<year>.csv``, in MWh."""
    files = _files(folder, f"*_Hydro_Inflows_*_{year}.csv")
    if not files:
        raise SourceError(f"no *_Hydro_Inflows_*_{year}.csv under {folder}")
    parts = []
    for path in files:
        zone, kind = _tyndp_file(path, "Inflows")
        frame = pd.read_csv(path)
        # Some files end in a run of empty, unnamed columns.
        frame = frame.loc[:, [not str(c).startswith("Unnamed") for c in frame.columns]].dropna(how="all")
        step, hours = _tyndp_steps(frame, path.name)
        values = frame.iloc[:, 1:].mul(hours / hours.max(), axis=0) if hours.max() == 168 else frame.iloc[:, 1:]
        long = values.assign(step=step, hours=hours).melt(["step", "hours"], var_name="year", value_name="mwh")
        parts.append(long.assign(zone=zone, kind=kind))
    inflow = pd.concat(parts, ignore_index=True).dropna(subset=["mwh"])
    # Run-of-river and pondage of one zone are one kind here.
    return (inflow.groupby(["zone", "kind", "year", "step", "hours"], as_index=False)["mwh"].sum())


def read_tyndp2026_limits(folder: Path, year: int) -> pd.DataFrame:
    """Limits from ``<node>_Hydro_Constraints_<kind>_<year>.csv``.

    The files state no units. Read against PEMMDB and TYNDP's hourly results:
    MAX_TURB, MIN_TURB and MAX_PUMP are GW, the two ``_EN`` columns GWh a step,
    MAX_RES and MIN_RES shares of the storage size.
    """
    files = _files(folder, f"*_Hydro_Constraints_*_{year}.csv")
    if not files:
        raise SourceError(f"no *_Hydro_Constraints_*_{year}.csv under {folder}")
    names = {"MIN_RES": "floor", "MAX_RES": "ceiling", "MIN_TURB": "min_mw", "MAX_TURB": "max_mw",
             "MIN_TURB_EN": "min_mwh", "MAX_TURB_EN": "max_mwh"}
    parts = []
    for path in files:
        zone, kind = _tyndp_file(path, "Constraints")
        frame = pd.read_csv(path)
        frame = frame.loc[:, [not str(c).startswith("Unnamed") for c in frame.columns]].dropna(how="all")
        step, hours = _tyndp_steps(frame, path.name)
        part = pd.DataFrame({"zone": zone, "kind": kind, "step": step, "hours": hours})
        for source, column in names.items():
            if source in frame.columns:
                part[column] = pd.to_numeric(frame[source], errors="coerce")
        for column in ("min_mw", "max_mw"):
            if column in part:
                part[column] *= 1000.0
        for column in ("min_mwh", "max_mwh"):
            if column in part:
                part[column] *= 1000.0 * hours / hours.max() if hours.max() == 168 else 1000.0
        parts.append(part)
    limits = pd.concat(parts, ignore_index=True).reindex(columns=empty_limits().columns)
    # Pondage and run-of-river of one zone: their powers and energies add up.
    keys = ["zone", "kind", "step", "hours"]
    summed = limits.groupby(keys)[["min_mw", "max_mw", "min_mwh", "max_mwh"]].sum(min_count=1)
    shares = limits.groupby(keys)[["floor", "ceiling"]].first()
    return summed.join(shares).reset_index().reindex(columns=empty_limits().columns)


def read_maf2019_inflow(folder: Path) -> pd.DataFrame:
    """Inflow from ``PECD-hydro-weekly-inflows.csv`` and ``PECD-hydro-daily-ror-generation.csv``.

    Weeks 1 to 52 and days 1 to 365, as the build reads them. A zone and kind
    whose every step is zero or empty is a plant the file says is not there.
    """
    weekly_file = Path(folder) / "PECD-hydro-weekly-inflows.csv"
    daily_file = Path(folder) / "PECD-hydro-daily-ror-generation.csv"
    for path in (weekly_file, daily_file):
        if not path.is_file():
            raise SourceError(f"{path} is not there")
    weekly = pd.read_csv(weekly_file)
    weekly = weekly[weekly["week"] <= 52]
    parts = []
    for position, kind in ((3, "reservoir"), (4, "psOpen")):
        parts.append(pd.DataFrame({
            "zone": weekly["zone"], "kind": kind, "year": weekly["year"].astype(str),
            "step": weekly["week"].astype(int), "hours": 168.0,
            "mwh": pd.to_numeric(weekly.iloc[:, position], errors="coerce") * 1000.0}))
    daily = pd.read_csv(daily_file)
    daily = daily[daily["Day"] <= 365]
    parts.append(pd.DataFrame({
        "zone": daily["zone"], "kind": "ror", "year": daily["year"].astype(str),
        "step": daily["Day"].astype(int), "hours": 24.0,
        "mwh": pd.to_numeric(daily.iloc[:, 4], errors="coerce") * 1000.0}))
    inflow = pd.concat(parts, ignore_index=True).dropna(subset=["mwh"])
    total = inflow.groupby(["zone", "kind"])["mwh"].transform("sum")
    return inflow[total > 0].reset_index(drop=True)


def read_maf2019_limits(folder: Path) -> pd.DataFrame:
    """Level limits from ``PECD-hydro-weekly-reservoir-levels.csv`` and Norway's PEMMDB workbooks.

    The CSV's limits are one pattern repeated for every year, so its mean over the
    years is the pattern. The workbooks hold the open-loop limits of the three
    Norwegian zones, the first 52 rows of columns L and M.
    """
    levels_file = Path(folder) / "PECD-hydro-weekly-reservoir-levels.csv"
    if not levels_file.is_file():
        raise SourceError(f"{levels_file} is not there")
    levels = pd.read_csv(levels_file)
    levels = levels[levels["week"] <= 52]
    pattern = pd.DataFrame({
        "zone": levels["zone"], "step": levels["week"].astype(int),
        "floor": pd.to_numeric(levels.iloc[:, 3], errors="coerce"),
        "ceiling": pd.to_numeric(levels.iloc[:, 4], errors="coerce"),
    }).groupby(["zone", "step"], as_index=False).mean()
    parts = [pattern.assign(kind="reservoir")]
    for path in _files(folder, "PEMMDB_*_Hydro Inflow_SOR 20.xlsx"):
        zone = path.name.split("_")[1]
        sheet = pd.read_excel(path, sheet_name="Pump storage - Open Loop", usecols="L,M",
                              names=["floor", "ceiling"], skiprows=12, header=None).head(52)
        sheet = sheet.apply(pd.to_numeric, errors="coerce")
        parts.append(sheet.assign(zone=zone, kind="psOpen", step=np.arange(1, len(sheet) + 1)))
    limits = pd.concat(parts, ignore_index=True).assign(hours=168.0)
    return limits.reindex(columns=empty_limits().columns)


def read_pecd42_inflow(folder: Path, pattern: str = "*.csv") -> pd.DataFrame:
    """Inflow from PECD 4.2 hydro CSV files as Copernicus serves them, in MWh.

    One file is one series and one year: the series is the three-letter code in
    the file name (HRI reservoir, HRR run-of-river, HPI pondage, HOL open-loop
    pumped storage), the lines above the row starting ``Date`` are metadata, and
    each zone is a column. Weekly files give a week's energy, daily files a
    day's. ``pattern`` picks the files of a folder that holds several climate
    models, e.g. ``*_CMR5_*.csv``.
    """
    files = [p for p in _files(folder, pattern) if re.search(r"_(HRI|HRR|HPI|HOL)_", p.name)]
    if not files:
        raise SourceError(f"no PECD 4.2 hydro inflow CSV (HRI, HRR, HPI, HOL) matching {pattern} under {folder}")
    parts = []
    for path in files:
        kind = PECD42_KIND[re.search(r"_(HRI|HRR|HPI|HOL)_", path.name).group(1)]
        with open(path, encoding="utf-8", errors="replace") as handle:
            skip = 0
            for line in handle:
                if line.startswith("Date"):
                    break
                skip += 1
        frame = pd.read_csv(path, skiprows=skip)
        dates = pd.to_datetime(frame.iloc[:, 0])
        weekly = len(frame) < 60
        long = frame.iloc[:, 1:].assign(
            year=dates.dt.year.astype(str).mode().iloc[0],
            step=np.arange(1, len(frame) + 1), hours=168.0 if weekly else 24.0,
        ).melt(["year", "step", "hours"], var_name="zone", value_name="mwh")
        parts.append(long.assign(kind=kind))
    inflow = pd.concat(parts, ignore_index=True)
    inflow["mwh"] = pd.to_numeric(inflow["mwh"], errors="coerce")
    inflow = inflow.dropna(subset=["mwh"])
    inflow = inflow.groupby(["zone", "kind", "year", "step", "hours"], as_index=False)["mwh"].sum()
    total = inflow.groupby(["zone", "kind"])["mwh"].transform("sum")
    return inflow[total > 0].reset_index(drop=True)


def _sheet(path: Path, name: str) -> pd.DataFrame:
    """A source workbook sheet: the header row, and the columns before the first ``##``."""
    frame = pd.read_excel(path, sheet_name=name)
    keep = []
    for column in frame.columns:
        if str(column).startswith("##") or str(column).startswith("Unnamed"):
            break
        keep.append(column)
    return frame[keep].dropna(how="all")


def _rows_for(frame: pd.DataFrame, keys: list, scenario: str | None, year: int | None) -> pd.DataFrame:
    """The row that applies to each key: scenario ``all`` or the named one, the latest year not after ``year``."""
    if "Scenario" in frame.columns:
        wanted = {"all"} | ({scenario} if scenario else set())
        frame = frame[frame["Scenario"].astype(str).isin(wanted)]
    if "Year" in frame.columns:
        if year is not None:
            frame = frame[pd.to_numeric(frame["Year"], errors="coerce") <= year]
        frame = frame.sort_values("Year")
    return frame.groupby(keys, as_index=False).last()


def read_table_capacities(path: Path) -> pd.DataFrame:
    """A fleet from a CSV table: ``zone``, ``kind`` and any of CAPACITY_COLUMNS, one row a zone and kind.

    For a fleet that no source states as it is: one made to fit an inflow, or a
    candidate to try before it is written into a workbook.
    """
    path = Path(path)
    if not path.is_file():
        raise SourceError(f"{path} is not there")
    table = pd.read_csv(path)
    missing = {"zone", "kind"} - set(table.columns)
    if missing:
        raise SourceError(f"{path.name}: no column {', '.join(sorted(missing))}")
    unknown = sorted(set(table["kind"]) - set(KINDS))
    if unknown:
        raise SourceError(f"{path.name}: kind {', '.join(map(str, unknown))} is not one of {', '.join(KINDS)}")
    if table.duplicated(["zone", "kind"]).any():
        raise SourceError(f"{path.name}: a zone and kind is there twice")
    return table.reindex(columns=["zone", "kind"] + CAPACITY_COLUMNS)


def read_workbook_capacities(path: Path, scenario: str | None = None, year: int | None = None) -> pd.DataFrame:
    """The fleet from ``unitdata`` and ``nodedata``, with ``minGen`` and ``availability`` as limits.

    A turbine's ``capacity_output1`` is its power, a pump's the power it puts
    into the storage, a hydro node's ``upwardLimit`` the storage size in MWh.
    """
    path = Path(path)
    if not path.is_file():
        raise SourceError(f"{path} is not there")
    units = _rows_for(_sheet(path, "unitdata"), ["Country", "unittype"], scenario, year)
    nodes = _rows_for(_sheet(path, "nodedata"), ["Country", "Grid"], scenario, year)
    rows = {}

    def row(zone, kind):
        return rows.setdefault((zone, kind), {"zone": zone, "kind": kind})

    for record in units.to_dict("records"):
        unittype, power = str(record["unittype"]), pd.to_numeric(record.get("capacity_output1"), errors="coerce")
        if unittype in TURBINE_TYPE and pd.notna(power):
            target = row(record["Country"], TURBINE_TYPE[unittype])
            target["turbine_mw"] = target.get("turbine_mw", 0.0) + power
            minimum = pd.to_numeric(record.get("minGen"), errors="coerce")
            if pd.notna(minimum) and minimum > 0:
                target["min_mw"] = target.get("min_mw", 0.0) + minimum
            share = pd.to_numeric(record.get("availability"), errors="coerce")
            target["max_mw"] = target.get("max_mw", 0.0) + power * (share if pd.notna(share) else 1.0)
        elif unittype in PUMP_TYPE and pd.notna(power):
            target = row(record["Country"], PUMP_TYPE[unittype])
            target["pump_mw"] = target.get("pump_mw", 0.0) + power
    for record in nodes.to_dict("records"):
        size = pd.to_numeric(record.get("upwardLimit"), errors="coerce")
        if str(record["Grid"]) in KINDS and pd.notna(size):
            row(record["Country"], str(record["Grid"]))["storage_mwh"] = size
    if not rows:
        return empty_capacities()
    return pd.DataFrame(rows.values()).reindex(columns=["zone", "kind"] + CAPACITY_COLUMNS)


# ---------------------------------------------------------------------------
# Putting a set together
# ---------------------------------------------------------------------------

def parse_folds(texts: list) -> dict:
    """``['NOS0=NOS1+NOS2+NOS3']`` as ``{'NOS1': 'NOS0', 'NOS2': 'NOS0', 'NOS3': 'NOS0'}``."""
    zone_of = {}
    for text in texts or []:
        target, _, members = text.partition("=")
        if not target or not members:
            raise SourceError(f"--fold {text}: write it as ZONE=PART+PART")
        for member in members.split("+"):
            zone_of[member.strip()] = target.strip()
    return zone_of


def levels_in_mwh(limits: pd.DataFrame, capacities: pd.DataFrame) -> pd.DataFrame:
    """Floor and ceiling from shares of the storage size to MWh.

    A limit of a zone and kind without a storage size cannot be placed: its
    floor and ceiling become empty, and the checks say so.
    """
    if limits.empty:
        return limits
    size = capacities.set_index(["zone", "kind"])["storage_mwh"] if not capacities.empty else pd.Series(dtype=float)
    storage = pd.Series([size.get(key, np.nan) for key in zip(limits["zone"], limits["kind"])],
                        index=limits.index, dtype=float)
    out = limits.copy()
    out["floor_share"], out["ceiling_share"] = out["floor"], out["ceiling"]
    out["floor"], out["ceiling"] = out["floor"] * storage, out["ceiling"] * storage
    return out


def _limits_of_every_member(limits: pd.DataFrame, capacities: pd.DataFrame, zone_of: dict) -> pd.DataFrame:
    """Limits ready to be added up: a member that states none gets what its silence means.

    Where one zone of a fold states a limit and another, with a fleet of the same
    kind, does not, the sum of what is stated would be a limit on the whole fleet
    made from a part of it. So the silent member gets its own: no minimum, its
    turbines at full power as the maximum, an empty floor and its storage size as
    the ceiling. A limit no member states stays unstated.
    """
    fleet = capacities.set_index(["zone", "kind"])
    target = limits["zone"].map(lambda z: zone_of.get(z, z))
    added = []
    for (zone, kind), group in limits.groupby([target, "kind"]):
        members = [z for z in zone_of if zone_of[z] == zone]
        stated = [c for c in LIMIT_COLUMNS if group[c].notna().any()]
        grid = group[["step", "hours"]].drop_duplicates()
        for member in members:
            turbine, storage = (float(fleet[c].get((member, kind), 0.0) or 0.0) for c in ("turbine_mw", "storage_mwh"))
            if np.isnan(turbine):
                turbine = 0.0
            if np.isnan(storage):
                storage = 0.0
            if (group["zone"] == member).any() or (turbine <= 0 and storage <= 0):
                continue
            silence = {"min_mw": 0.0, "min_mwh": 0.0, "floor": 0.0, "ceiling": storage, "max_mw": turbine}
            row = grid.assign(zone=member, kind=kind)
            for column in stated:
                row[column] = turbine * row["hours"] if column == "max_mwh" else silence[column]
            added.append(row)
    for (zone, kind), group in limits.groupby(["zone", "kind"]):
        if zone not in zone_of:
            continue
        key = (limits["zone"] == zone) & (limits["kind"] == kind)
        peers = limits[(target == zone_of[zone]) & (limits["kind"] == kind)]
        turbine, storage = (fleet[c].get((zone, kind), np.nan) for c in ("turbine_mw", "storage_mwh"))
        fill = {"min_mw": 0.0, "min_mwh": 0.0, "floor": 0.0, "ceiling": storage, "max_mw": turbine}
        for column in LIMIT_COLUMNS:
            if peers[column].notna().any() and group[column].isna().any():
                value = turbine * limits.loc[key, "hours"] if column == "max_mwh" else fill[column]
                limits.loc[key, column] = limits.loc[key, column].fillna(value)
    return pd.concat([limits] + added, ignore_index=True) if added else limits


def fold(hydro: HydroSet, zone_of: dict) -> HydroSet:
    """Several zones as one, in every part: everything adds up, levels in MWh."""
    if not zone_of:
        return hydro

    def renamed(frame):
        return frame.assign(zone=frame["zone"].map(lambda z: zone_of.get(z, z)))

    capacities = renamed(hydro.capacities).groupby(["zone", "kind"], as_index=False)[CAPACITY_COLUMNS].sum(min_count=1)
    inflow = renamed(hydro.inflow).groupby(["zone", "kind", "year", "step", "hours"], as_index=False)["mwh"].sum()
    limits = hydro.limits
    if not limits.empty:
        limits = _limits_of_every_member(limits.copy(), hydro.capacities, zone_of)
        columns = [c for c in limits.columns if c not in ("zone", "kind", "step", "hours")]
        limits = renamed(limits).groupby(["zone", "kind", "step", "hours"], as_index=False)[columns].sum(min_count=1)
        if "floor_share" in limits:
            limits[["floor_share", "ceiling_share"]] = np.nan
    return HydroSet(capacities, inflow, limits, hydro.notes)


def only_zones(hydro: HydroSet, zones: list | None) -> HydroSet:
    """The zones asked for, or else the zones of the fleet.

    The fleet says which zones are looked at: an inflow file covers Europe, and
    water for a zone with no fleet at all is another study's zone, not a gap.
    """
    keep = set(zones) if zones else set(hydro.capacities["zone"])
    return HydroSet(*(frame[frame["zone"].isin(keep)].reset_index(drop=True)
                      for frame in (hydro.capacities, hydro.inflow, hydro.limits)), hydro.notes)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    state: str      # act, watch or note
    zone: str
    kind: str
    check: str
    text: str


def to_weeks(frame: pd.DataFrame, sums: list, firsts: list) -> pd.DataFrame:
    """Daily steps as weekly ones: day 1 to 7 is week 1, day 365 a week 53 of one day."""
    week = (frame["step"] - 1) // 7 + 1
    grouped = frame.assign(step=week).groupby([c for c in frame.columns if c not in sums + firsts + ["hours"]],
                                              as_index=False, sort=True)

    def total(values):
        return values.sum(min_count=1)      # a week of days that state nothing states nothing, not zero

    return grouped.agg({**{c: total for c in sums}, "hours": "sum", **{c: "first" for c in firsts}})


def run_band(water, out, floor, ceiling, start):
    """A storage followed step by step, one row a climate year.

    ``water`` is (years, steps) in MWh; ``out``, ``floor`` and ``ceiling`` are per
    step. The band of a step holds at its beginning, so the level after step t
    is held against the band of step t + 1, and after the last step against the
    first: a year ends where the next begins. What rises above the ceiling is
    counted and spilled; what falls below the floor is counted and made good.

    A step without a value is not run in that year: a year of 52 weeks beside
    one of 53 has no 53rd step, and a gap is reported by the gap check.

    Returns ``(short, spilled)``, MWh per year.
    """
    water = np.asarray(water, dtype=float)
    years, steps = water.shape
    level = np.full(years, float(start))
    short, spilled = np.zeros(years), np.zeros(years)
    for t in range(steps):
        nxt = (t + 1) % steps
        there = ~np.isnan(water[:, t])
        level = level + np.where(there, water[:, t] - out[t], 0.0)
        over = np.where(there, np.maximum(level - ceiling[nxt], 0.0), 0.0)
        spilled += over
        level -= over
        under = np.where(there, np.maximum(floor[nxt] - level, 0.0), 0.0)
        short += under
        level += under
    return short, spilled


def _step_table(inflow: pd.DataFrame, limits: pd.DataFrame):
    """Inflow and limits of one zone and kind on one step grid.

    Returns ``(years, hours, water, limit rows by step, note)``; a daily series
    beside a weekly one is summed to weeks first.
    """
    note = None
    daily_water = not inflow.empty and inflow["hours"].max() <= 24
    daily_limits = not limits.empty and limits["hours"].max() <= 24
    if not inflow.empty and not limits.empty and daily_water != daily_limits:
        if daily_water:
            inflow = to_weeks(inflow, ["mwh"], [])
        else:
            energy = [c for c in ("min_e", "max_e") if c in limits]
            limits = to_weeks(limits, energy, [c for c in limits.columns
                                               if c not in energy + ["zone", "kind", "step", "hours"]])
        note = "daily and weekly series, compared by week"
    table = inflow.pivot_table(index="year", columns="step", values="mwh", aggfunc="sum")
    hours = inflow.groupby("step")["hours"].first().reindex(table.columns)
    by_step = limits.set_index("step").reindex(table.columns) if not limits.empty else None
    return list(table.index), hours.to_numpy(float), table.to_numpy(float), by_step, note


def _longest_run(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def check(hydro: HydroSet):
    """The table of zones and kinds, and the findings.

    Returns ``(table, findings)``: the table has one row a zone and kind that any
    part names, the findings are sorted act, watch, note.
    """
    capacities = hydro.capacities.set_index(["zone", "kind"])
    inflow_groups = dict(tuple(hydro.inflow.groupby(["zone", "kind"]))) if not hydro.inflow.empty else {}
    limit_groups = dict(tuple(hydro.limits.groupby(["zone", "kind"]))) if not hydro.limits.empty else {}
    keys = sorted(set(capacities.index) | set(inflow_groups) | set(limit_groups),
                  key=lambda key: (key[0], KINDS.index(key[1]) if key[1] in KINDS else 9))
    rows, findings = [], []

    def add(state, key, check_name, text):
        findings.append(Finding(state, key[0], key[1], check_name, text))

    for key in keys:
        zone, kind = key
        cap = capacities.loc[key] if key in capacities.index else pd.Series(dtype=float)
        number = lambda name: float(cap.get(name)) if pd.notna(cap.get(name, np.nan)) else 0.0  # noqa: E731
        turbine, pump, storage = number("turbine_mw"), number("pump_mw"), number("storage_mwh")
        water_frame = inflow_groups.get(key, empty_inflow())
        limit_frame = limit_groups.get(key, empty_limits()).copy()
        row = {"zone": zone, "kind": kind, "turbine_mw": turbine, "pump_mw": pump, "storage_mwh": storage,
               "years": 0, "inflow_mean_mwh": np.nan, "inflow_dry_mwh": np.nan, "inflow_wet_mwh": np.nan,
               "full_load_h": np.nan, "storage_weeks": np.nan, "level_limits": False, "generation_limits": False,
               "short_years": np.nan, "short_max_mwh": np.nan, "spill_share": np.nan}
        rows.append(row)

        has_water = not water_frame.empty and water_frame["mwh"].sum() > 0
        has_levels = not limit_frame.empty and limit_frame[["floor", "ceiling"]].notna().any().any()
        share_columns = [c for c in ("floor_share", "ceiling_share") if c in limit_frame]
        stated_levels = has_levels or (bool(share_columns) and limit_frame[share_columns].notna().any().any())
        generation_columns = ["min_mw", "max_mw", "min_mwh", "max_mwh"]
        has_generation = ((not limit_frame.empty and limit_frame[generation_columns].notna().any().any())
                          or pd.notna(cap.get("min_mw", np.nan))
                          or (pd.notna(cap.get("max_mw", np.nan)) and number("max_mw") < turbine - 0.5))
        row["level_limits"], row["generation_limits"] = bool(stated_levels), bool(has_generation)

        # 1. Coverage
        if has_water and turbine <= 0:
            yearly = water_frame.groupby("year")["mwh"].sum().mean()
            add("act", key, "coverage", f"water without turbines: {yearly / 1e6:,.2f} TWh a year arrives "
                                         f"and no turbine of this kind is there to take it")
        if turbine > 0 and not has_water and kind in WATER_KINDS:
            state = "watch" if kind == "psOpen" else "act"
            tail = ": closed loop in all but name" if kind == "psOpen" else ""
            add(state, key, "coverage", f"turbines without water: {turbine:,.0f} MW and no inflow{tail}")
        if storage > 0 and turbine <= 0:
            add("watch", key, "coverage", f"storage without a turbine: {storage / 1e3:,.0f} GWh")
        if turbine > 0 and storage <= 0 and kind in STORAGE_KINDS:
            add("watch", key, "coverage", f"no storage size for {turbine:,.0f} MW of turbines")
        if stated_levels and storage <= 0:
            add("act", key, "band", "level limits and no storage size to hold them against")
        if not stated_levels and storage > 0 and kind in ("reservoir", "psOpen"):
            add("note", key, "coverage", f"no level limits: {storage / 1e3:,.0f} GWh on a flat bound")

        if not has_water:
            _limit_checks(add, key, limit_frame, turbine, has_levels)
            continue

        # Per-step energies of the limits, at the limits' own resolution
        if not limit_frame.empty:
            limit_frame["min_e"] = limit_frame["min_mwh"].fillna(limit_frame["min_mw"] * limit_frame["hours"])
            # The least of the three that are stated: the energy limit, the power limit, the fleet at full power.
            full = pd.Series(turbine if turbine > 0 else np.nan, index=limit_frame.index) * limit_frame["hours"]
            stated = pd.concat([limit_frame["max_mwh"], limit_frame["max_mw"] * limit_frame["hours"]], axis=1).min(axis=1)
            limit_frame["max_e"] = pd.concat([stated, full], axis=1).min(axis=1).where(stated.notna())
        years, hours, water, by_step, note = _step_table(water_frame, limit_frame)
        if note:
            add("note", key, "steps", note)

        # 2. Gaps. A year may be a step shorter than another (52 and 53 weeks): a step is
        # missing when it lies inside the length most years have.
        present = ~np.isnan(water)
        lengths = np.where(present.any(axis=1), water.shape[1] - np.argmax(present[:, ::-1], axis=1), 0)
        usual = int(pd.Series(lengths).mode().iloc[0])
        missing = int((~present[:, :usual]).sum())
        if missing:
            add("act", key, "gaps", f"{missing} step(s) missing from the climate years")
        zeros = water == 0
        if zeros.any() and turbine > 0:
            run = max(_longest_run(line) for line in zeros)
            add("watch", key, "gaps", f"{int(zeros.sum())} step(s) of exactly zero inflow in {len(years)} "
                                      f"climate years, the longest run {run}")

        yearly = np.nansum(water, axis=1)
        row.update(years=len(years), inflow_mean_mwh=yearly.mean(), inflow_dry_mwh=yearly.min(),
                   inflow_wet_mwh=yearly.max())
        if storage > 0 and yearly.mean() > 0:
            row["storage_weeks"] = storage / (yearly.mean() / 52.0)
        if turbine <= 0:
            continue

        # 3. Full-load hours
        row["full_load_h"] = yearly.mean() / turbine
        if yearly.mean() / turbine > HOURS_A_YEAR:
            add("act", key, "full-load hours", f"{yearly.mean() / turbine:,.0f} full-load hours: a mean year's "
                                               f"inflow is more than {turbine:,.0f} MW passes in a year")
        elif yearly.max() / turbine > HOURS_A_YEAR:
            add("watch", key, "full-load hours", f"{yearly.max() / turbine:,.0f} full-load hours in the wettest "
                                                 f"year ({years[int(yearly.argmax())]})")

        # The band and the generation limits per step
        steps = water.shape[1]
        floor = np.zeros(steps)
        ceiling = np.full(steps, storage)
        min_e = np.full(steps, number("min_mw")) * hours
        maximum = number("max_mw") if pd.notna(cap.get("max_mw", np.nan)) else turbine
        max_e = np.full(steps, min(maximum, turbine)) * hours
        if by_step is not None:
            if has_levels:
                floor = by_step["floor"].fillna(0.0).to_numpy(float)
                ceiling = by_step["ceiling"].fillna(storage).to_numpy(float)
            min_e = np.where(by_step["min_e"].notna(), by_step["min_e"], min_e).astype(float)
            max_e = np.where(by_step["max_e"].notna(), by_step["max_e"], max_e).astype(float)
        _limit_checks(add, key, limit_frame, turbine, has_levels)
        if (min_e > max_e + TOLERANCE_MWH).any():
            add("act", key, "limits", f"the minimum generation is above the maximum in "
                                      f"{int((min_e > max_e + TOLERANCE_MWH).sum())} step(s)")
        if min_e.sum() > yearly.mean() + TOLERANCE_MWH:
            add("act", key, "limits", f"a year's minimum generation, {min_e.sum() / 1e6:,.2f} TWh, is more than "
                                      f"a mean year's inflow, {yearly.mean() / 1e6:,.2f} TWh")
        if (floor > ceiling + TOLERANCE_MWH).any():
            continue    # said by _limit_checks; the runs mean nothing on such a band

        # 6. Holding back: from a full storage, giving only the minimum
        short, _ = run_band(water, min_e, floor, ceiling, ceiling[0])
        pumped, _ = run_band(water + pump * hours, min_e, floor, ceiling, ceiling[0])
        bad, with_pumps = short > TOLERANCE_MWH, pumped > TOLERANCE_MWH
        row["short_years"], row["short_max_mwh"] = int(bad.sum()), float(short.max())
        if bad.any():
            worst = int(short.argmax())
            what = "the floor rises, or the minimum generation runs," if has_levels else "the minimum generation runs"
            text = (f"{what} faster than the water arrives: short in {int(bad.sum())} of {len(years)} climate "
                    f"years, at most {short.max() / 1e3:,.0f} GWh ({years[worst]})")
            if pump > 0 and not with_pumps.any():
                add("watch", key, "holding back", text + f"; not short with {pump:,.0f} MW of pumps at full")
            else:
                add("act", key, "holding back", text)

        # 7. Drawing down: from an empty storage, turbines at their maximum
        _, spilled = run_band(water, max_e, floor, ceiling, floor[0])
        share = spilled.sum() / yearly.sum() if yearly.sum() > 0 else 0.0
        row["spill_share"] = share
        if share >= SPILL_WATCH:
            state = "act" if share >= SPILL_ACT else "watch"
            wet = int((spilled > TOLERANCE_MWH).sum())
            add(state, key, "drawing down", f"{share:.0%} of the inflow cannot pass the turbines: "
                                            f"{spilled.mean() / 1e6:,.2f} TWh a year, in {wet} of {len(years)} "
                                            f"climate years")

    order = {"act": 0, "watch": 1, "note": 2}
    findings.sort(key=lambda f: (order[f.state], f.zone, KINDS.index(f.kind) if f.kind in KINDS else 9))
    return pd.DataFrame(rows), findings


def _limit_checks(add, key, limits: pd.DataFrame, turbine: float, has_levels: bool) -> None:
    """Checks 4 and 5: the band and the limits as written, without the water."""
    if limits.empty:
        return
    steps = len(limits)
    for column in ("floor_share", "ceiling_share"):
        if column in limits and ((limits[column] < -1e-9) | (limits[column] > 1 + 1e-9)).any():
            add("act", key, "band", f"a {column.split('_')[0]} outside 0 to 1 of the storage size")
    if has_levels:
        floor, ceiling = limits["floor"], limits["ceiling"]
        above = int((floor > ceiling + TOLERANCE_MWH).sum())
        if above:
            add("act", key, "band", f"the floor is above the ceiling in {above} of {steps} step(s)")
        elif (ceiling - floor).abs().max() <= TOLERANCE_MWH:
            add("act", key, "band", f"floor and ceiling are the same in every step: a band without room")
    if turbine > 0:
        for column, word in (("max_mw", "maximum"), ("min_mw", "minimum")):
            top = limits[column].max()
            if pd.notna(top) and top > turbine * 1.001:
                add("watch", key, "limits", f"the {word} generation limit reaches {top:,.0f} MW, above the "
                                            f"{turbine:,.0f} MW installed")
        energy = (limits["min_mwh"] > turbine * limits["hours"] * 1.001).sum()
        if energy:
            add("act", key, "limits", f"the minimum energy of {int(energy)} step(s) is more than the turbines "
                                      f"give at full power")
        beyond = (limits["max_mwh"] > turbine * limits["hours"] * 1.001).sum()
        if beyond:
            add("watch", key, "limits", f"the maximum energy of {int(beyond)} of {steps} step(s) is more than the "
                                        f"turbines give at full power: no limit in those steps")


# ---------------------------------------------------------------------------
# Two inflow sources side by side
# ---------------------------------------------------------------------------

def compare_inflow(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Mean yearly inflow of two sources per zone and kind, and the years they share.

    ``ratio`` is the second over the first, on their means. Where both carry the
    same year labels, ``shared_years`` counts them, ``shared_ratio`` is the ratio
    over those years alone and ``correlation`` that of their yearly totals.

    A zone with more than one kind gets a row of kind ``all`` as well: two
    sources often book the same water under different kinds, and only the sum
    says whether they agree on the water.
    """
    def yearly(frame):
        by_kind = frame.groupby(["zone", "kind", "year"])["mwh"].sum()
        several = frame.groupby("zone")["kind"].nunique()
        both = frame[frame["zone"].isin(several.index)].assign(kind="all")
        return pd.concat([by_kind, both.groupby(["zone", "kind", "year"])["mwh"].sum()])

    a, b = yearly(first), yearly(second)
    kinds = {(zone, kind) for zone, kind, _ in list(a.index) + list(b.index) if kind != "all"}
    single = {zone for zone in {z for z, _ in kinds} if sum(z == zone for z, _ in kinds) == 1}
    a, b = (s[[zone not in single or kind != "all" for zone, kind, _ in s.index]] for s in (a, b))
    rows = []
    in_a, in_b = set(a.index.droplevel("year")), set(b.index.droplevel("year"))
    for key in sorted(in_a | in_b, key=lambda key: (key[0], KINDS.index(key[1]) if key[1] in KINDS else 9)):
        one = a.xs(key, level=("zone", "kind")) if key in in_a else pd.Series(dtype=float)
        two = b.xs(key, level=("zone", "kind")) if key in in_b else pd.Series(dtype=float)
        shared = one.index.intersection(two.index)
        row = {"zone": key[0], "kind": key[1], "first_years": len(one), "second_years": len(two),
               "first_mean_mwh": one.mean() if len(one) else np.nan,
               "second_mean_mwh": two.mean() if len(two) else np.nan, "shared_years": len(shared),
               "shared_ratio": np.nan, "correlation": np.nan}
        row["ratio"] = row["second_mean_mwh"] / row["first_mean_mwh"] if row["first_mean_mwh"] else np.nan
        if len(shared) and one[shared].sum() > 0:
            row["shared_ratio"] = two[shared].sum() / one[shared].sum()
        if len(shared) >= 3 and one[shared].std() > 0 and two[shared].std() > 0:
            row["correlation"] = float(np.corrcoef(one[shared], two[shared])[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _num(value, digits=0, scale=1.0, blank="-") -> str:
    if value is None or pd.isna(value):
        return blank
    return f"{value / scale:,.{digits}f}"


def _text_table(headers: list, rows: list, left: int = 2) -> str:
    """Columns padded to their widest cell; the first ``left`` are left-aligned."""
    cells = [headers] + rows
    widths = [max(len(str(line[i])) for line in cells) for i in range(len(headers))]
    lines = []
    for n, line in enumerate(cells):
        lines.append("  ".join(str(c).ljust(w) if i < left else str(c).rjust(w)
                               for i, (c, w) in enumerate(zip(line, widths))).rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def coverage_text(table: pd.DataFrame) -> str:
    """One line a zone: per kind, which parts name it."""
    def cell(row):
        return "".join((
            "F" if row["turbine_mw"] > 0 or row["storage_mwh"] > 0 else ".",
            "W" if row["years"] > 0 else ".",
            "L" if row["level_limits"] else ".",
            "G" if row["generation_limits"] else "."))

    marks = {(row["zone"], row["kind"]): cell(row) for row in table.to_dict("records")}
    rows = [[zone] + [marks.get((zone, kind), "") for kind in KINDS] for zone in sorted(table["zone"].unique())]
    return _text_table(["zone"] + list(KINDS), rows, left=5)


def fleet_text(table: pd.DataFrame) -> str:
    rows = []
    for row in table.to_dict("records"):
        water = "-" if not row["years"] else (f"{_num(row['inflow_mean_mwh'], 2, 1e6)} "
                                              f"({_num(row['inflow_dry_mwh'], 2, 1e6)}..{_num(row['inflow_wet_mwh'], 2, 1e6)})")
        rows.append([row["zone"], row["kind"], _num(row["turbine_mw"]), _num(row["pump_mw"]),
                     _num(row["storage_mwh"], 0, 1e3), water, _num(row["full_load_h"]),
                     _num(row["storage_weeks"], 1),
                     "-" if pd.isna(row["spill_share"]) else f"{row['spill_share']:.0%}",
                     "-" if pd.isna(row["short_years"]) else f"{int(row['short_years'])}"])
    return _text_table(["zone", "kind", "turbine MW", "pump MW", "storage GWh", "inflow TWh, mean (dry..wet)",
                        "full-load h", "weeks", "spill", "short"], rows)


def findings_text(findings: list, notes: bool) -> str:
    shown = [f for f in findings if notes or f.state != "note"]
    if not shown:
        return "Nothing to act on or watch."
    return "\n".join(f"{f.state:<5}  {f.zone} {f.kind}: {f.text}" for f in shown)


def comparison_text(table: pd.DataFrame) -> str:
    rows = [[r["zone"], r["kind"], _num(r["first_mean_mwh"], 2, 1e6), _num(r["second_mean_mwh"], 2, 1e6),
             _num(r["ratio"], 2), int(r["shared_years"]) or "-", _num(r["shared_ratio"], 2), _num(r["correlation"], 2)]
            for r in table.to_dict("records")]
    return _text_table(["zone", "kind", "first TWh", "second TWh", "ratio", "shared years", "their ratio",
                        "correlation"], rows)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _need(value, option: str, source: str):
    if value is None:
        raise SourceError(f"source '{source}' needs {option}")
    return value


def _named(text: str, args):
    """``'tyndp2026:2035'`` as ``('tyndp2026', 2035)``; without a year, the one of ``--year``."""
    source, _, year = text.partition(":")
    if year and not year.isdigit():
        raise SourceError(f"'{text}': after the colon comes a target year, as in tyndp2026:2035")
    return source, int(year) if year else args.year


def load_inflow(text: str, args) -> pd.DataFrame:
    source, year = _named(text, args)
    if source == "tyndp2026":
        return read_tyndp2026_inflow(_need(args.tyndp2026, "--tyndp2026 DIR", source), _need(year, "--year", source))
    if source == "maf2019":
        return read_maf2019_inflow(args.timeseries)
    if source == "pecd42":
        return read_pecd42_inflow(_need(args.pecd42, "--pecd42 DIR", source))
    raise SourceError(f"'{source}' is not an inflow source: tyndp2026, maf2019 or pecd42")


#: What ``--skip-limits`` takes, and the limit columns each name leaves out.
LIMIT_GROUPS = {"levels": ["floor", "ceiling"], "power": ["min_mw", "max_mw"], "energy": ["min_mwh", "max_mwh"]}


def without_limits(limits: pd.DataFrame, text: str | None) -> pd.DataFrame:
    """The limits with the named groups left out: ``'energy'``, ``'power,energy'``."""
    names = [name.strip() for name in (text or "").split(",") if name.strip()]
    unknown = [name for name in names if name not in LIMIT_GROUPS]
    if unknown:
        raise SourceError(f"--skip-limits {', '.join(unknown)}: one of {', '.join(LIMIT_GROUPS)}")
    limits = limits.copy()
    for name in names:
        limits[LIMIT_GROUPS[name]] = np.nan
    return limits


def load(args) -> HydroSet:
    source, year = _named(args.capacities, args)
    if source == "tyndp2026":
        capacities = read_tyndp2026_capacities(_need(args.tyndp2026, "--tyndp2026 DIR", source),
                                               _need(year, "--year", source))
    elif source == "workbook":
        capacities = read_workbook_capacities(args.workbook, args.scenario, year)
    elif source == "table":
        capacities = read_table_capacities(_need(args.table, "--table FILE", source))
    else:
        raise SourceError(f"'{source}' is not a capacity source: tyndp2026, workbook or table")
    inflow = load_inflow(args.inflow, args)
    parts = []
    for text in [s for s in (args.limits or "").split(",") if s]:
        source, year = _named(text, args)
        if source == "tyndp2026":
            parts.append(read_tyndp2026_limits(_need(args.tyndp2026, "--tyndp2026 DIR", source),
                                               _need(year, "--year", source)))
        elif source == "maf2019":
            parts.append(read_maf2019_limits(args.timeseries))
        else:
            raise SourceError(f"'{source}' is not a limits source: tyndp2026 or maf2019")
    limits = pd.concat(parts, ignore_index=True) if parts else empty_limits()
    return HydroSet(capacities, inflow, without_limits(limits, args.skip_limits))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capacities", required=True, help="tyndp2026, workbook or table")
    parser.add_argument("--inflow", required=True, help="tyndp2026, maf2019 or pecd42")
    parser.add_argument("--limits", help="tyndp2026, maf2019, or both with a comma")
    parser.add_argument("--skip-limits", metavar="GROUP[,GROUP]",
                        help="leave out levels, power or energy limits of the limit sources")
    parser.add_argument("--table", type=Path, metavar="FILE", help="a fleet as a CSV table")
    parser.add_argument("--against", help="a second inflow source to set beside the first")
    parser.add_argument("--year", type=int, help="the target year of tyndp2026, and of a workbook's rows")
    parser.add_argument("--scenario", help="the scenario of a workbook's rows, beside 'all'")
    parser.add_argument("--zones", help="only these zones, comma separated, after folding")
    parser.add_argument("--fold", action="append", metavar="ZONE=PART+PART", help="several zones as one")
    parser.add_argument("--tyndp2026", type=Path, metavar="DIR", help="the unpacked TYNDP 2026 package")
    parser.add_argument("--pecd42", type=Path, metavar="DIR", help="PECD 4.2 hydro CSV files")
    parser.add_argument("--timeseries", type=Path, metavar="DIR", default=REPO / "src_files" / "timeseries")
    parser.add_argument("--workbook", type=Path, metavar="FILE",
                        default=REPO / "src_files" / "data_files" / "hydropower-compilation.xlsx")
    parser.add_argument("--csv", type=Path, metavar="DIR", help="write the tables there")
    parser.add_argument("--all", action="store_true", help="print the notes too")
    args = parser.parse_args(argv)

    try:
        zone_of = parse_folds(args.fold)
        zones = [z.strip() for z in args.zones.split(",")] if args.zones else None
        hydro = load(args)
        hydro.limits = levels_in_mwh(hydro.limits, hydro.capacities)
        hydro = only_zones(fold(hydro, zone_of), zones)
        other = None
        if args.against:
            other = load_inflow(args.against, args)
            other = other.assign(zone=other["zone"].map(lambda z: zone_of.get(z, z)))
            other = other[other["zone"].isin(set(hydro.capacities["zone"]) | set(hydro.inflow["zone"]))]
    except SourceError as error:
        print(f"check_hydro_sources: {error}", file=sys.stderr)
        return 2

    table, findings = check(hydro)
    years = hydro.inflow["year"].nunique() if not hydro.inflow.empty else 0
    of_year = f", target year {args.year} where a source has one" if args.year else ""
    print(f"Hydro source data: fleet from {args.capacities}, water from {args.inflow} "
          f"({years} climate years), limits from {args.limits or 'nothing'}{of_year}")
    print("\n1. What each zone has   F fleet, W water, L level limits, G generation limits\n")
    print(coverage_text(table))
    print("\n2. Fleet and water\n")
    print(fleet_text(table))
    print("\n   full-load h: mean yearly inflow over turbine MW.  weeks: storage over a mean week of inflow.")
    print("   spill: share of the inflow that cannot pass the turbines.  short: climate years short of the floor.")
    counts = {state: sum(f.state == state for f in findings) for state in ("act", "watch", "note")}
    print(f"\n3. Findings: {counts['act']} to act on, {counts['watch']} to watch, {counts['note']} notes"
          f"{'' if args.all or not counts['note'] else ' (--all prints them)'}\n")
    print(findings_text(findings, args.all))
    comparison = None
    if other is not None:
        comparison = compare_inflow(hydro.inflow, other)
        print(f"\n4. Inflow of {args.inflow} (first) beside {args.against} (second), mean TWh a year\n")
        print(comparison_text(comparison))
    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.csv / "hydro_sources_table.csv", index=False, lineterminator="\n")
        pd.DataFrame([f.__dict__ for f in findings], columns=["state", "zone", "kind", "check", "text"]).to_csv(
            args.csv / "hydro_sources_findings.csv", index=False, lineterminator="\n")
        if comparison is not None:
            comparison.to_csv(args.csv / "hydro_sources_inflow_comparison.csv", index=False, lineterminator="\n")
        print(f"\nWrote the tables to {args.csv}")
    return 1 if counts["act"] else 0


if __name__ == "__main__":
    sys.exit(main())
