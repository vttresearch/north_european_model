"""
The weather a build stands on, and the folders that hold it.

A build reads one climate source: ``ERA5``, PECD 4.2's history, or one climate model's
projection under one emission scenario, written ``<model>-<SSP>`` such as ``CMR5-SSP245``.
The config's ``climate_source`` names it. A folder of Copernicus files carries it as the last
part of its name,

    PECD42-<kind>-<technology>-<climate source>      PECD42-onshore-SP277HH100-ERA5
                                                     PECD42-onshore-SP277HH100-CMR5-SSP245

and a timeseries spec writes ``{climate_source}`` in its place, so that one line of the config
moves every folder at once. The registry, ``src_files/timeseries_sources.csv``, says what each
folder stem is as a Copernicus request: ``download_timeseries.py`` fetches from it, and
``build_input_data.py`` asks before it fetches a folder the build reads and this machine lacks.

docs/climate-sources.html is the documentation.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

#: PECD 4.2's history, the reanalysis stream.
HISTORY = "ERA5"
#: The climate years the history serves for every series a build reads: wind, solar, hydro
#: inflow and temperature alike. 2026 joins once Copernicus has consolidated it.
HISTORY_YEARS = (1980, 2025)
#: The first year Copernicus serves the history in: a year before the first climate year is
#: fetched from it where a 24-hour mean needs one.
HISTORY_DATA_FIRST = 1950
#: The years every climate model's projection covers.
PROJECTION_YEARS = (2015, 2100)

#: A model as a folder name spells it -> the CDS's `origin`. The first three are TYNDP 2026's
#: weather scenarios' models, spelled as TYNDP spells them and as the file names do.
CLIMATE_MODELS = {
    "CMR5": "cmcc_cm2_sr5",
    "ECE3": "ec_earth3",
    "MEHR": "mpi_esm1_2_hr",
    "AWI": "awi_cm_1_1_mr",
    "BCC": "bcc_csm2_mr",
    "MRI": "mri_esm2_0",
}
#: An emission scenario as a folder name spells it -> the CDS's `emission_scenario`.
EMISSION_SCENARIOS = {
    "SSP126": "ssp1_2_6",
    "SSP245": "ssp2_4_5",
    "SSP370": "ssp3_7_0",
    "SSP585": "ssp5_8_5",
}
#: The projection to choose first: TYNDP 2026's main climate model under the middle scenario.
DEFAULT_PROJECTION = "CMR5-SSP245"

#: What a spec's folder writes in place of its climate source.
PLACEHOLDER = "{climate_source}"
_ANY_PLACEHOLDER = re.compile(r"\{[^{}]*\}")

#: The registry, in the input folder beside the configs.
REGISTRY_FILE = "timeseries_sources.csv"

#: A PECD file name has 22 fields separated by underscores; these are read here.
_FIELDS = 22
_STREAM, _MODEL, _START, _SCENARIO = 0, 3, 8, 17


@dataclass(frozen=True)
class ClimateSource:
    """One climate source: its name and what it is as a CDS request."""

    name: str
    model: str | None = None
    ssp: str | None = None

    @property
    def is_history(self) -> bool:
        return self.model is None

    @property
    def years(self) -> tuple:
        """The climate years a build on this source may name."""
        return HISTORY_YEARS if self.is_history else PROJECTION_YEARS

    @property
    def first_data_year(self) -> int:
        """The first year Copernicus serves this source in."""
        return HISTORY_DATA_FIRST if self.is_history else PROJECTION_YEARS[0]

    def request_fields(self) -> dict:
        """The CDS request's stream fields for this source."""
        if self.is_history:
            return {"temporal_period": ["historical"], "origin": ["era5_reanalysis"]}
        return {"temporal_period": ["future_projections"], "origin": [CLIMATE_MODELS[self.model]],
                "emission_scenario": [EMISSION_SCENARIOS[self.ssp]]}

    def describe(self) -> str:
        if self.is_history:
            return "PECD 4.2's history (ERA5)"
        return f"climate model {self.model} under {self.ssp}"


def allowed_sources() -> str:
    """The values climate_source takes, in words."""
    return (f"'{HISTORY}' or '<model>-<SSP>' with a model of {', '.join(CLIMATE_MODELS)} and an "
            f"SSP of {', '.join(EMISSION_SCENARIOS)}, e.g. '{DEFAULT_PROJECTION}'")


def parse_climate_source(text) -> ClimateSource:
    """A climate_source value as a ClimateSource. Raises ValueError naming what it takes."""
    value = str(text).strip().strip("'\"").strip()
    if value.upper() == HISTORY:
        return ClimateSource(HISTORY)
    model, _, ssp = value.partition("-")
    model, ssp = model.upper(), ssp.upper()
    if model not in CLIMATE_MODELS or ssp not in EMISSION_SCENARIOS:
        raise ValueError(f"climate_source '{value}' is not one this build knows. It takes "
                         f"{allowed_sources()}.")
    return ClimateSource(f"{model}-{ssp}", model, ssp)


def fill_placeholder(text: str, source: ClimateSource, where: str) -> str:
    """A spec value with {climate_source} filled in. Any other {...} raises ValueError."""
    filled = str(text).replace(PLACEHOLDER, source.name)
    unknown = _ANY_PLACEHOLDER.findall(filled)
    if unknown:
        raise ValueError(f"{where}: '{text}' holds {', '.join(unknown)}; the one placeholder a "
                         f"folder may hold is {PLACEHOLDER}.")
    return filled


# ----------------------------------------------------------------------
# The registry
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class RegistryEntry:
    """One folder stem of the registry: what its folders hold as a Copernicus request."""

    stem: str
    variables: tuple
    technology: str | None
    spatial: str
    years_before: int
    holds: str

    @property
    def is_wind(self) -> bool:
        return any("wind_power" in v for v in self.variables)


def read_registry(path) -> dict:
    """{stem: RegistryEntry} from the registry file; an empty dict when there is none."""
    path = Path(path)
    if not path.is_file():
        return {}
    entries = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            stem = row["folder"].strip()
            technology = row["technology"].strip()
            entries[stem] = RegistryEntry(
                stem=stem,
                variables=tuple(v.strip() for v in row["variables"].split(";") if v.strip()),
                technology=None if technology in ("", "-") else technology,
                spatial=row["spatial"].strip(),
                years_before=int(row.get("years_before") or 0),
                holds=row.get("holds", "").strip(),
            )
    return entries


def match_folder(name: str, registry: dict):
    """(RegistryEntry, ClimateSource) of a folder name, or None when the registry does not know it.

    The name is a registry stem, a hyphen and a climate source. A stem can be the start of
    another (a second zoning), so the climate source decides: only a known one matches.
    """
    name = str(name).strip().rstrip("/\\")
    name = re.split(r"[/\\]", name)[-1]
    for stem in sorted(registry, key=len, reverse=True):
        if not name.startswith(stem + "-"):
            continue
        try:
            source = parse_climate_source(name[len(stem) + 1:])
        except ValueError:
            continue
        if f"{stem}-{source.name}" == name:
            return registry[stem], source
    return None


# ----------------------------------------------------------------------
# What a folder holds
# ----------------------------------------------------------------------

def file_fields(path) -> list | None:
    """A PECD file name's 22 fields, or None for a name that is not one."""
    stem = Path(path).name
    if not stem.lower().endswith(".csv"):
        return None
    parts = stem[:-4].split("_")
    return parts if len(parts) == _FIELDS else None


def file_year(fields: list) -> int | None:
    """The climate year a PECD file holds. A weekly file starts on the Monday on or before
    1 January, so the year is the one six days after its start."""
    stamp = fields[_START]
    if not re.fullmatch(r"S\d{12}", stamp):
        return None
    return (datetime.strptime(stamp[1:9], "%Y%m%d") + timedelta(days=6)).year


def file_source_matches(fields: list, source: ClimateSource) -> bool:
    """Whether a file is of the climate source: its stream, and a projection's model and SSP."""
    if source.is_history:
        return fields[_STREAM] == "H"
    if fields[_STREAM] != "P" or fields[_SCENARIO] != "SP" + source.ssp[3:]:
        return False
    # The file names spell TYNDP's three models as the folder names do; the others are
    # not checked by name.
    return fields[_MODEL] == source.model or source.model not in ("CMR5", "ECE3", "MEHR")


def years_needed(entry: RegistryEntry, source: ClimateSource, start: int, end: int) -> list:
    """The years a build of climate years start-end reads from a folder of this entry."""
    first = max(start - entry.years_before, source.first_data_year)
    return list(range(first, end + 1))


def years_present(folder, entry: RegistryEntry, source: ClimateSource) -> dict:
    """{year: number of files} of the folder's files that are of this source."""
    counts = {}
    folder = Path(folder)
    if not folder.is_dir():
        return counts
    for path in folder.glob("*.csv"):
        fields = file_fields(path)
        if fields is None or not file_source_matches(fields, source):
            continue
        year = file_year(fields)
        if year is not None:
            counts[year] = counts.get(year, 0) + 1
    return counts


def missing_years(folder, entry: RegistryEntry, source: ClimateSource, years) -> list:
    """The years of `years` the folder lacks a complete set of files for: a file per variable."""
    counts = years_present(folder, entry, source)
    return [year for year in years if counts.get(year, 0) < len(entry.variables)]


# ----------------------------------------------------------------------
# What a config reads
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class FolderNeed:
    """A registry folder a config reads, and the years it lacks on this machine."""

    folder: Path
    entry: RegistryEntry
    source: ClimateSource
    years: tuple
    missing: tuple
    specs: tuple


def config_folders(config: dict) -> dict:
    """{folder name as the specs write it, filled in: [spec names]} of every *_sub_folder,
    each folder of a mix ({folder: share}) among them."""
    folders = {}
    for name, spec in config.get("timeseries_specs", {}).items():
        for key, value in spec.items():
            if key.endswith("_sub_folder") and value:
                for folder in (value if isinstance(value, dict) else (value,)):
                    folders.setdefault(str(folder), []).append(name)
    return folders


def folder_needs(input_folder, config: dict) -> list:
    """Every registry folder the config reads, with the years each lacks here.

    A folder the registry does not know is not looked at: a processor says what it misses.
    """
    input_folder = Path(input_folder)
    registry = read_registry(input_folder / REGISTRY_FILE)
    needs = []
    for name, specs in config_folders(config).items():
        matched = match_folder(name, registry)
        if matched is None:
            continue
        entry, source = matched
        folder = input_folder / "timeseries" / name.strip().rstrip("/\\")
        years = years_needed(entry, source, config["start_year"], config["end_year"])
        needs.append(FolderNeed(folder, entry, source, tuple(years),
                                tuple(missing_years(folder, entry, source, years)), tuple(specs)))
    return needs


def describe_years(years) -> str:
    """Years as runs: 1980-1985, 1990."""
    years = sorted(years)
    runs, start = [], None
    for i, year in enumerate(years):
        if start is None:
            start = year
        if i + 1 == len(years) or years[i + 1] != year + 1:
            runs.append(str(start) if start == year else f"{start}-{year}")
            start = None
    return ", ".join(runs)
