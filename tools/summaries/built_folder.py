"""What a built input-data folder holds, as both summaries read it.

The sheets of its inputData.xlsx, cleaned; which zone and country a node or a unit
belongs to; and what the build recorded about itself beside the data.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src import build_info
from src.timeseries.timeseries_helpers import timeseries_folder


# ============================================================================
# Constants
# ============================================================================

#: The two columns adjust_excel adds for Excel's own table formatting. Neither
#: is data, and one of them is named like a sentence.
JUNK_COLUMN_EXACT = "The first row labels are for excel Table headers."
JUNK_COLUMN_PREFIX = "Unnamed:"

#: The sheets the builder gives a second header row, repeating the parameter name
#: in every parameter column for GDXXRW's benefit. pandas reads it as data, so it
#: is skipped -- but only here. Every other sheet's first data row is its first
#: row, and skipping one there loses a real record.
MARKER_ROW_SHEETS = frozenset({
    "p_gn", "p_gnBoundaryPropertiesForStates", "p_gnn", "p_gnu_io", "p_unit",
})

#: Display names only. Country *aggregation* needs no table -- zone[:2] is exact
#: for every zone the build writes -- but "NOS3" tells a reader nothing.
COUNTRY_NAMES = {
    "AT": "Austria", "BE": "Belgium", "CH": "Switzerland", "CZ": "Czechia",
    "DE": "Germany", "DK": "Denmark", "EE": "Estonia", "ES": "Spain",
    "FI": "Finland", "FR": "France", "IE": "Ireland", "IT": "Italy",
    "LT": "Lithuania", "LV": "Latvia", "NL": "Netherlands", "NO": "Norway",
    "PL": "Poland", "PT": "Portugal", "SE": "Sweden", "UK": "United Kingdom",
}


# ============================================================================
# Workbook layer
# ============================================================================

def read_bb_sheet(xl: pd.ExcelFile, sheet_name: str) -> pd.DataFrame:
    """One sheet of a built inputData.xlsx, without the parts that are not data.

    The five parameter sheets carry a second header row that repeats the
    parameter name in every parameter column -- a marker for GDXXRW, which pandas
    reads as a data row -- plus the two formatting columns adjust_excel adds.
    Every other sheet starts its data on the row below the header, so skipping a
    row there would silently eat the first one: it cost a unit and a unittype off
    every count in this report before it was caught.
    """
    skip = [1] if sheet_name in MARKER_ROW_SHEETS else None
    try:
        df = xl.parse(sheet_name, header=0, skiprows=skip)
    except ValueError:
        return pd.DataFrame()
    keep = [
        c for c in df.columns
        if str(c) != JUNK_COLUMN_EXACT and not str(c).startswith(JUNK_COLUMN_PREFIX)
    ]
    return df[keep]


def col_or(df: pd.DataFrame, column: str, default=0.0) -> pd.Series:
    """A column if the build wrote one, else a column of `default`.

    A parameter column exists only if some row set it: the builder drops
    all-zero columns because 0, NA and "not set" are the same thing to GAMS. So
    an absent column means nobody set it, not that the sheet is malformed, and
    `df[column]` on an optional parameter is a bug waiting for a scenario that
    happens not to use it.
    """
    if column in df.columns:
        return df[column]
    return pd.Series(default, index=df.index)


def numeric_with_eps(series: pd.Series) -> pd.Series:
    """Numbers from a column that may carry the GAMS literal ``Eps``.

    ``errors='raise'``, not ``'coerce'``: in this workbook NaN already means
    "this row uses a timeseries instead of a constant", and coercing would make
    a genuinely new non-numeric value indistinguishable from that. Eps is a
    deliberate zero and is converted; anything else is louder than it is
    convenient.
    """
    # mask rather than replace: replace downcasts the column as a side effect,
    # which pandas 2.2 warns about and this project turns into a test failure.
    is_eps = series.map(lambda v: isinstance(v, str) and v.strip().lower() == "eps")
    return pd.to_numeric(series.mask(is_eps, 0.0), errors="raise")


@dataclass
class Workbook:
    """The sheets this report reads, already cleaned."""
    path: Path
    scenario: str
    year: str
    p_gnu_io: pd.DataFrame
    p_unit: pd.DataFrame
    p_gn: pd.DataFrame
    p_gnn: pd.DataFrame
    boundary: pd.DataFrame
    flow_unit: pd.DataFrame
    unit_unittype: pd.DataFrame
    n_emission: pd.DataFrame
    emission_price: pd.DataFrame
    grids: List[str]
    nodes: List[str]
    unittypes: List[str]
    userconstraint: pd.DataFrame = field(default_factory=pd.DataFrame)
    availability_limits: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: The build's name in the config's ``variants``; '' for the default build.
    build: str = ""

    def built_units(self) -> List[str]:
        """The units this folder carries parameters for.

        ``unitUnittype`` can list more: a unit the builder dropped for having no
        capacity keeps its row there, and a source workbook commonly names more
        unit types than one scenario uses. The report follows what was built.
        """
        if self.p_unit.empty or "unit" not in self.p_unit.columns:
            return []
        return sorted(set(self.p_unit["unit"].astype(str)))

    def built_unittypes(self) -> List[str]:
        """The unit types of the units this folder carries."""
        uu = self.unit_unittype
        if uu.empty or not {"unit", "unittype"} <= set(uu.columns):
            return []
        built = set(self.built_units())
        return sorted({str(t) for u, t in zip(uu["unit"].astype(str), uu["unittype"])
                       if u in built})


def load_workbook(xlsx_path: Path) -> Workbook:
    """Read every sheet the report needs, in one pass over the file."""
    xl = pd.ExcelFile(xlsx_path)

    tags = read_bb_sheet(xl, "add_scen_tags")
    scenario = str(tags["scenario"].iloc[0]) if "scenario" in tags and len(tags) else "unknown"
    year = str(tags["year"].iloc[0]) if "year" in tags and len(tags) else "unknown"
    build = tags["variant"].iloc[0] if "variant" in tags and len(tags) else ""
    build = "" if pd.isna(build) else str(build)

    p_gnu_io = read_bb_sheet(xl, "p_gnu_io")
    for c in ("capacity", "isActive", "conversionCoeff"):
        if c in p_gnu_io.columns:
            p_gnu_io[c] = pd.to_numeric(p_gnu_io[c], errors="coerce")

    p_gn = read_bb_sheet(xl, "p_gn")
    for c in ("price", "influx", "usePrice", "isActive"):
        if c in p_gn.columns:
            p_gn[c] = pd.to_numeric(p_gn[c], errors="coerce")

    p_gnn = read_bb_sheet(xl, "p_gnn")
    for c in ("transferCap", "availability", "transferLoss", "isActive"):
        if c in p_gnn.columns:
            p_gnn[c] = pd.to_numeric(p_gnn[c], errors="coerce")

    boundary = read_bb_sheet(xl, "p_gnBoundaryPropertiesForStates")
    if "constant" in boundary.columns:
        boundary["constant"] = numeric_with_eps(boundary["constant"])
    for c in ("useConstant", "useTimeseries"):
        if c in boundary.columns:
            boundary[c] = pd.to_numeric(boundary[c], errors="coerce")

    n_emission = read_bb_sheet(xl, "p_nEmission")
    if "value" in n_emission.columns:
        n_emission["value"] = pd.to_numeric(n_emission["value"], errors="coerce")

    emission_price = read_bb_sheet(xl, "ts_emissionPriceChange")
    if "value" in emission_price.columns:
        emission_price["value"] = pd.to_numeric(emission_price["value"], errors="coerce")

    userconstraint = read_bb_sheet(xl, "p_userconstraint")
    if "value" in userconstraint.columns:
        userconstraint["value"] = pd.to_numeric(userconstraint["value"], errors="coerce")

    def domain(sheet: str, column: str) -> List[str]:
        df = read_bb_sheet(xl, sheet)
        if column not in df.columns:
            return []
        return [str(v) for v in df[column].dropna().tolist()]

    return Workbook(
        path=xlsx_path,
        scenario=scenario,
        year=year,
        p_gnu_io=p_gnu_io,
        p_unit=read_bb_sheet(xl, "p_unit"),
        p_gn=p_gn,
        p_gnn=p_gnn,
        boundary=boundary,
        flow_unit=read_bb_sheet(xl, "flowUnit"),
        unit_unittype=read_bb_sheet(xl, "unitUnittype"),
        n_emission=n_emission,
        emission_price=emission_price,
        grids=domain("grid", "grid"),
        nodes=domain("node", "node"),
        unittypes=domain("unittype", "unittype"),
        userconstraint=userconstraint,
        availability_limits=read_bb_sheet(xl, "utAvailabilityLimits").dropna(how="all"),
        build=build,
    )


# ============================================================================
# Zones, countries, names
# ============================================================================

def zone_of(node_or_unit: str) -> str:
    """'FI00_elec' -> 'FI00'; 'AT00_BatteryCharger' -> 'AT00'."""
    return str(node_or_unit).split("_", 1)[0]


def country_of(zone: str) -> str:
    """'NOS3' -> 'NO'. Exact for every zone code the builder writes."""
    return str(zone)[:2]


def area_of(node_or_unit: str, zones: bool) -> str:
    z = zone_of(node_or_unit)
    return z if zones else country_of(z)


def display_name(code: str, zones: bool) -> str:
    """'FI00 (Finland)' at zone level, 'FI (Finland)' at country level."""
    name = COUNTRY_NAMES.get(country_of(code))
    return f"{code} ({name})" if name else str(code)


# ============================================================================
# What the build recorded about itself
# ============================================================================

@dataclass
class BuildRecord:
    """The build's own record of its settings, read from beside the data.

    ``config`` is the folder's ``build_info.json``, the settings under their config
    names, so it is what the build actually used even if the config file has
    changed since.
    """
    config: Dict = field(default_factory=dict)
    flags: Dict = field(default_factory=dict)
    config_file: Optional[str] = None
    built_at: Optional[str] = None
    variant_lines: List[str] = field(default_factory=list)
    warnings: int = 0
    errors: int = 0
    forecast_files: List[str] = field(default_factory=list)
    #: Every timeseries family in the folder's timeseries/, per-year or not.
    families: List[str] = field(default_factory=list)


def family_of(file_name: str) -> str:
    """'ts_influx_elec_1995.gdx' and 'ts_influx_elec_forecasts.gdx' -> 'ts_influx_elec'."""
    stem = Path(file_name).stem
    head, _, tail = stem.rpartition("_")
    return head if head and ((len(tail) == 4 and tail.isdigit()) or tail == "forecasts") else stem


#: Status marks the build log opens its lines with.
_LOG_MARKS = "✓⚠️❌⏩ "


def read_build_record(folder: Path) -> BuildRecord:
    """What ``build_input_data.py`` wrote about this folder: config, variants, status.

    The settings, the time and the status are ``build_info.json``'s; the variant
    lines and the warnings are ``summary.log``'s. Every part is optional. A folder
    copied without them still gets a report, with what it cannot tell left out.
    """
    record = BuildRecord()
    info = build_info.read(folder)
    record.config = info
    record.flags = {key: info[key] for key in ("workflow_run_successfully", "partial_causes")
                    if key in info}
    record.config_file = info.get("config_file")
    record.built_at = info.get("built_at")

    try:
        lines = (folder / "summary.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    in_summary = False
    for line in lines:
        text = line.strip()
        body = text.lstrip(_LOG_MARKS)
        if body.startswith("---") and "Previous logs" in body:
            break           # the builder appends earlier runs below the latest one
        if body.startswith(("Variant '", "Dormant variants")):
            record.variant_lines.append(body)
        elif "Warnings and errors summary" in text:
            in_summary = True
        elif in_summary and text.startswith("⚠"):
            record.warnings += 1
        elif in_summary and text.startswith("❌"):
            record.errors += 1
    record.forecast_files = sorted(
        p.name for p in timeseries_folder(folder).glob("ts_*_forecasts.gdx"))
    record.families = sorted({family_of(p.name) for p in timeseries_folder(folder).glob("ts_*.gdx")})
    return record
