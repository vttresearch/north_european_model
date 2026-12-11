"""
input_data_summary.py -- what is in one built input-data folder, as a report.

Reads <built_folder>/inputData.xlsx and the per-climate-year ts_influx_*, ts_cf_*
and ts_unit_EV_connected_* GDX files in its timeseries/ subfolder, with the hydro
storage limits there, filled to the window length its scheduleInit.gms gives,
plus what the build recorded about itself: build_info.json and summary.log.
Writes the report twice into a subfolder of the built folder, from one text:
report.html, one file that carries its figures, their data, its styles and its
scripts inside it, so it can be sent on and opened in any browser with nothing
installed, and report.md, the same numbers as text and tables, with
fig_abstract.svg beside it. Each run rewrites those three; any other file in
that subfolder is left as it is.

report.html is the report to read. Its figures are drawn in the page from data
the tool writes: each has a box of numbers under the pointer, a legend that
hides a series on a click and shows it alone on a double click, and export and
zoom controls in its corner, and several show the same numbers more than one
way. The page carries both levels, countries and bidding zones: its reader
switches between them and picks the areas to show, in the bar or by a click on
a map. A figure's numbers are a table folded under it. The styles and scripts
are tools/summary_page/, with plotly.js (MIT licence) kept there as
plotly-cartesian.min.js, and the looks are docs/assets/docs.css.

Usage:
    python tools/input_data_summary.py <built_folder> [--zones]
        [--no-neighbours] [--out-subdir NAME]

Examples:
    python tools/input_data_summary.py input-ERA5_NationalTrends2026_2030
    python tools/input_data_summary.py input-ERA5_NationalTrends2026_2030 --zones

What it shows
-------------
report.md is by country by default and by bidding zone with --zones, which is
also the level report.html opens on. First the build settings
-- which config and variants built the folder, its climate windows and forecast
branches, and the features this report does not handle yet. Then how far each
carrier reaches, counted at both levels whatever the report is written at, as a
map of what each area models and a list of where each carrier is missing
or has nothing demanding it.

Then one chapter per carrier, each for a mean climate year. Electricity has
generation, consumption, net load, interconnection, storage -- in two nested
groups, what the power system fills itself and what the weather fills for it --
and demand management. Hydro follows, from the water's side: volume by type,
inflow, and how close each hydro storage comes to its floor. Electric vehicles
follow, from the cars' side: what they draw, when, what the fleets' batteries
hold, and whether their chargers can serve them. Fixed charging, which the
cars draw in the hour they draw it, is in electricity demand; a fleet's is
the run's choice, and its chargers are consumers. District heat, industrial
steam and hydrogen each have generation, consumption, interconnection and
storage. Every megawatt is counted once in a chapter: storage discharge is
under storage rather than generation, demand response under demand management,
and storage charging under storage rather than consumption. Consumption ends by
setting dispatchable generation against everything that could take its output.

Then what varies between the climate years, fuel, CO2 and emission prices, what
Backbone may do with the units, and the checks. Last, what the report leaves
out: the build's unit capacity, corridors and demand set against what the
chapters show, with whatever no chapter shows named.

Climate windows: a window of a year or longer is reported; a shorter one is not.
The build starts a window in every climate year, so a window longer than 365
days overlaps the next. The annual and hourly figures therefore use the first
365 days of each window, which counts each climate year once, while the hydro
checks run every hour of every whole window, each window on its own, because
each is its own run. A window shorter than 365 days covers only part of
the seasons, so no annual figure can be made from it: the timeseries sections
are left out and the report says why.

Hydro is reported per type: storage, turbine draw, minimum generation, maximum
generation where availability is below one, pump delivery, full-load hours and
weeks of storage. Two checks run per bidding-zone storage node whatever the level:
whether inflow can carry the minimum generation in ``p_gnu_io`` (``minGen``)
without the storage falling below its floor, and whether a full storage can pass its
inflow with turbines and ``maxSpill`` at full. Every number is read from the
built folder, never from a source workbook.

A storage volume is reported three ways, because a reservoir bounded by two
seasonal series has no single size: usable is the mean of the gap between the
bounds, the seasonal envelope is the widest swing a year permits, and nameplate
is the ceiling alone. In the shipped scenarios the ceiling is about twice the
usable volume, and reporting it alone was wrong by that much.

The maps need ``tools/maps/zone_shapes.geojson`` and
``country_shapes.geojson``, which ``tools/prepare_zone_geometry.py`` writes: a
map is drawn at the level being read, and a zone map has the country borders
over it. Without them the rest of the report is unaffected and the page says
there is no map -- the same documented degradation as a missing GAMS install.
Nothing here imports a geometry library or a plotting library: the asset is
read with ``json``, projected here, and drawn by the page as filled outlines.

A carrier with no data still gets its chapter, saying so in one line: a chapter
that disappears cannot tell anyone it is empty. It gets no figure, which would
only repeat the line, and a carrier with one technology gets no share view of
its capacity, which would draw every bar at 100%. A carrier other than electricity
with no corridors or no storage says so in its opening paragraph instead of
carrying an empty subsection.

What it cannot see
------------------
Nothing below zone level -- there is no per-node figure at any flag setting,
except the hydro checks, which are per storage node because a minimum binds one.
No "Nordics" or "CWE" grouping: nothing in the tracked source data defines one,
so none is invented, and zone and country are the only two levels offered.

Where anything is inside an area. The maps place a zone's whole capacity at one
point, because the build states no location below the zone.

Whether a unit can actually run, outside hydro: availability and efficiency are
read, and only the hydro checks use them -- to turn a minimum into water, and to
bound what turbines can give and release.

What hydro does in the forecast branches. The checks see the realised climate
years; Backbone also solves a dry inflow quantile with storage limits that
``changes.inc`` narrows at run time, and that is where minimum generation has
actually run short. They also start each window from the middle of its range,
where Backbone starts a psOpen or reservoir storage at its ``relative`` share of
the band on the starting date and any other storage at its ``reference``.

How Backbone behaves. Every number here comes from the input data, never from a
solved run, so the net-load curve ignores storage, trade and dispatch, and the
VRE figures ignore curtailment and outages.

Investment. When the build lets Backbone invest -- ``p_gn('maxInvest')``,
``p_unit('maxUnitCount')`` or ``p_gnn('transferCapInvLimit')`` -- or limits when
a unit is available through ``utAvailabilityLimits``, the capacities here are
the starting fleet only, and the build settings section says so.

Which carrier a storage really serves. Storage is reported in the chapter of the
carrier it gives its energy back to, so heat storage is under district heat and
reaches the electricity balance only through whatever produced that heat.
Putting a number on that help needs a solved run.

The technology grouping is this tool's own: the source data names 63 unittypes
and no grouping of them. Units are grouped by which grids they touch, and the
report counts how many fell outside the groups -- watch that count, not this
paragraph, for a unittype the grouping has not met yet.

This is the only tool that draws figures, and the only one with tests
of its own -- ``tests/unit/test_input_data_summary.py`` pins the arithmetic
conventions whose failures a reader of the report could not see.

Exit code is 0 when the report was written -- including when the timeseries
sections were skipped for want of a GAMS install or a GDX file, which is
documented degradation rather than failure -- 1 when inputData.xlsx is there but
unreadable, and 2 when the folder or the workbook is missing, so it can gate a
loop.
"""

import argparse
import html
import json
import math
import re
import sys
import warnings
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


#: tools/ is not on sys.path as the repo root, and this tool imports src/.
#: profile_build.py does the same thing for the same reason.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import build_info  # noqa: E402
from src.timeseries.timeseries_helpers import t_range, timeseries_folder  # noqa: E402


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

#: Fuel grids to the label their capacity is reported under. The merges are
#: presentational: the per-grid number stays exact underneath.
FUEL_GRID_LABELS = {
    "nuclear": "nuclear",
    "gas": "gas",
    "coal": "coal & lignite",
    "lignite": "coal & lignite",
    "oilHeavy": "oil", "oilLight": "oil", "oilShale": "oil",
    "biomass": "bio & waste", "blackLiquor": "bio & waste", "waste": "bio & waste",
    # A carbon capture class draws from a fuel grid of its own, which carries the
    # captured CO2 factor. The fuel is the same.
    "gasCC": "gas", "coalCC": "coal & lignite", "ligniteCC": "coal & lignite",
    # Small biomass, geothermal and waste plants with a yearly output and no fuel
    # data of their own.
    "otherRES": "bio & waste",
}

#: Grids that hold a yearly energy budget: a node with a steady inflow of the energy
#: its units may use in a year. It has a state, and it is neither a storage nor
#: hydro; the label is what the units on it are.
ENERGY_BUDGET_GRID_LABELS = {
    "nonRES": "other thermal",
    # A demand response band that may run only some hours a day: the node holds
    # the day's energy.
    "DRdaily": "demand response",
}

#: Grids whose nodes receive natural inflow. Derived from the data at run time;
#: this is the fallback when no inflow GDX can be read. psOpen belongs here and
#: psClosed does not -- Norway's psOpenTurbine fleet is inflow-driven generation,
#: and a rule keyed on the unittype name instead would file the whole Norwegian
#: power system under storage.
HYDRO_INFLOW_GRIDS_FALLBACK = frozenset({"psOpen", "reservoir", "ror"})

#: Carrier chapters, in report order; hydro sits between electricity and district
#: heat. Hydrogen is last because not every scenario builds it. A carrier absent
#: from a build still gets its chapter.
CARRIERS = [
    ("elec", "Electricity", "elec"),
    ("dheat", "District heat", "dheat"),
    ("steam", "Industrial steam", "steam"),
    ("H2", "Hydrogen", "h2"),
]
CARRIER_GRIDS = frozenset(grid for grid, _, _ in CARRIERS)
CARRIER_TITLES = {grid: title for grid, title, _ in CARRIERS}

#: Which ts_influx family carries each carrier's demand. A carrier missing here
#: has no hourly demand in the build.
DEMAND_FAMILY = {"elec": "ts_influx_elec", "dheat": "ts_influx_dheat"}

#: Electric vehicles: the grid their nodes are on, and the two families the build
#: writes for them, what the cars draw from each node and the share of a fleet
#: charger with a car connected. A node on the grid that holds a state is a
#: fleet's battery; one that holds none is the fixed share, whose charger gives
#: the cars what they draw in the hour they draw it. See docs/ev-fleets.html.
EV_GRID = "EV"
EV_DEMAND_FAMILY = "ts_influx_EV_fleets"
EV_CONNECTED_FAMILY = "ts_unit_EV_connected"
EV_FIXED, EV_FLEET = "fixed", "fleet"
#: The hourly series of what fixed EV charging adds to electricity demand, MW.
EV_FIXED_KEY = "ev_fixed"

#: flow -> (gdx family, capacity label). 'solar thermal' has units but no
#: ts_cf family, so it is not here.
VRE_FAMILIES = {
    "onshore": ("ts_cf_wind_onshore", "wind onshore"),
    "offshore": ("ts_cf_wind_offshore", "wind offshore"),
    "PV": ("ts_cf_PV", "solar"),
    "CSP": ("ts_cf_CSP", "solar thermal"),
}

#: Every timeseries family a chapter reads. A ts_influx family outside it is
#: demand or inflow no chapter shows, and the reconciliation under Not
#: summarized names it; any other family is listed there as not read.
READ_FAMILIES = frozenset(
    set(DEMAND_FAMILY.values()) | {family for family, _ in VRE_FAMILIES.values()}
    | {"ts_influx_hydro", "ts_node_hydro_storage_limits", EV_DEMAND_FAMILY, EV_CONNECTED_FAMILY})

OTHER_LABEL = "other"

#: The colour of every series a figure can draw: ``(light theme, dark theme,
#: pattern)``. Explicit per label, not a cycle: a technology keeps its colour
#: when another is absent, and from one scenario to the next. Eight hues carry
#: the families -- water, wind, sun, atom, gas, biomass, hydrogen, oil -- and a
#: second member of a family takes a darker step of the hue with a pattern, so
#: it is told apart without colour as well. Coal and the two "other" classes
#: are neutrals, far from every hue in lightness.
SERIES = {
    "nuclear":          ("#6a4ce2", "#9887ef", ""),
    "gas":              ("#f47230", "#e76624", ""),
    "coal & lignite":   ("#2e2b25", "#dcd7cf", ""),
    "hydro":            ("#257de0", "#338ced", ""),
    "bio & waste":      ("#008a17", "#0aac23", ""),
    "oil":              ("#8c2d2c", "#a15651", ""),
    "other thermal":    ("#d2cdc5", "#4a4842", ""),
    "hydrogen":         ("#ee7fac", "#e24d8b", ""),
    "solar":            ("#f2a600", "#d28e05", ""),
    "solar thermal":    ("#a96100", "#955400", "/"),
    "wind onshore":     ("#00b894", "#00a888", ""),
    "wind offshore":    ("#007a5a", "#007457", "/"),
    "electric heat":    ("#77b5ff", "#70b3ff", ""),
    "electrolyser":     ("#a12e65", "#b11662", "/"),
    "import":           ("#c9c4bb", "#cfcac2", "/"),
    "other":            ("#e6e3dc", "#3a3935", ""),
    "battery":          ("#00b894", "#00a888", ""),
    "pumped storage":   ("#257de0", "#338ced", ""),
    "heat storage":     ("#f47230", "#e76624", ""),
    "hydrogen storage": ("#ee7fac", "#e24d8b", ""),
    "demand response":  ("#6a4ce2", "#9887ef", ""),
    # Hydro by type, for the hydro chapter's own figures.
    "reservoir":        ("#257de0", "#338ced", ""),
    "ror":              ("#00b894", "#00a888", ""),
    "psOpen":           ("#f47230", "#e76624", ""),
    "psClosed":         ("#a7a399", "#8a877f", ""),
}

#: The order of a stack of technologies. Not cosmetic: neighbours in a stack
#: are the pairs a colour-blind reader has to tell apart, and this is an order
#: in which every neighbouring pair passes, in both themes, for the sets of
#: technologies the scenarios build.
STACK_ORDER = ("nuclear", "gas", "coal & lignite", "hydro", "bio & waste", "oil", "other thermal",
               "hydrogen", "solar", "solar thermal", "wind onshore", "wind offshore",
               "electric heat", "electrolyser", "import", "other")

#: Colours for series that are roles rather than technologies -- firm, storage,
#: imports; this year's demand, wind and inflow -- taken in this order, never
#: cycled: ``(light, dark)``. The first three stay apart in any arrangement.
SLOTS = (("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"),
         ("#f2a600", "#d28e05"), ("#ee7fac", "#e24d8b"), ("#008a17", "#0aac23"),
         ("#6a4ce2", "#9887ef"), ("#ec4647", "#eb6263"))

#: How much, in one hue: light to dark on the light theme, and turned round on
#: the dark one, so "little" always fades into the surface.
SEQUENTIAL = {
    "light": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    "dark": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
}

#: Which side of a mean: blue below, red above, a neutral grey at the mean.
DIVERGING = {
    "light": ["#00429f", "#2c6ebb", "#6798d5", "#a1c2ec", "#efefef",
              "#e9aea9", "#cf7a74", "#b04642", "#8d000f"],
    "dark": ["#77c1ff", "#639ce4", "#5079ae", "#3e5879", "#383838",
             "#764945", "#a8605b", "#dc7973", "#ff948c"],
}

#: Plotly, as the one file of it the page carries: bars, lines, markers, boxes
#: and heatmaps, and no map engine -- the maps are drawn as filled outlines.
PLOTLY_BUNDLE = "plotly-cartesian.min.js"

#: The levels a page can show, and what it calls each and its areas.
LEVELS = {"countries": ("Countries", "countries"), "zones": ("Bidding zones", "bidding zones")}

#: Weather-driven output, and capacity that moves energy in time rather than
#: adding any. Both are subtracted from the headline to leave firm capacity.
#: Names, not positions, so a scenario missing one of them still splits right.
VRE_LABELS = frozenset({"wind onshore", "wind offshore", "solar", "solar thermal"})
SHIFTING_LABELS = frozenset({"battery", "pumped storage", "demand response"})

#: Output capacity that generates nothing: storage gives back what was put in,
#: and demand response is demand left unserved. Each has its own subsection, so
#: a generation table leaves them out and no megawatt is counted twice in one
#: chapter.
STORAGE_LABELS = frozenset({"battery", "pumped storage", "heat storage", "hydrogen storage"})
DEMAND_RESPONSE = "demand response"

#: A source unit on a carrier other than electricity: energy from outside the model.
IMPORT = "import"

HOURS_PER_YEAR = 8760


def annualise(hours: int) -> float:
    """The factor that turns a sum over ``hours`` into a per-year figure.

    A climate window is whatever length the build was configured with, and a
    sum over it is a per-year number only when it happens to be 8760 hours.
    """
    return HOURS_PER_YEAR / hours if hours else 0.0

#: Identifiers whose meaning a duration cannot supply. The pumped-storage pair
#: is the one that matters: psOpen has natural inflow and psClosed does not, and
#: filing Norway's psOpen fleet under storage would hide its whole power system.
GRID_GLOSS = {
    "psOpen": "pumped storage fed by natural inflow, so it generates as well as shifts",
    "psClosed": "pumped storage with no inflow, which only returns what was put in",
    "H2": "hydrogen",
    "dheat": "district heat",
    "steam": "industrial steam",
}

#: The two nested groups the electricity-balancing analysis reports, widest
#: last. Each contains the one before it, so the second row is the first plus
#: hydro rather than hydro alone.
#:
#: Fixed and ordered rather than discovered, so a build with no closed-loop
#: pumped hydro prints a zero instead of losing the row -- but *membership* is
#: derived from the data, in storage_group_of, because the scenario families
#: rename their grids.
STORAGE_GROUPS = [
    ("elec_literal", "electricity storage", "#1f5f52"),
    ("elec_practical", "+ inflow hydro", "#4f9d8c"),
]

#: What each group means, in one clause, for the reader who meets it in a table.
GROUP_GLOSS = {
    "elec_literal": "battery and closed-loop pumped hydro, which hold energy the "
                    "power system put there itself",
    "elec_practical": "plus reservoir, open-loop pumped hydro and run-of-river, which "
                      "hold energy the weather puts there",
}

#: Written by tools/prepare_zone_geometry.py, one per level. Absent is not an
#: error: the maps say what they wanted and the rest of the report is
#: unaffected. Both are cut from the same land, so flipping between the two
#: levels does not move a coastline -- bar a fraction of a pixel on the
#: Norwegian and Swedish mainlands, which are the only ones cut on a grid.
ZONE_ASSET = Path(__file__).resolve().parent / "maps" / "zone_shapes.geojson"
COUNTRY_ASSET = Path(__file__).resolve().parent / "maps" / "country_shapes.geojson"

#: What a carrier is doing in an area. Kept as words rather than booleans
#: because "a node exists but nothing demands it" is a third thing, and it is
#: the one worth seeing.
PRESENCE_ABSENT = "absent"
PRESENCE_NODE = "node"
PRESENCE_DEMAND = "demand"
PRESENCE_UNKNOWN = "unknown"

#: Below this mean annual inflow a country's hydro percentage swings say more
#: about a small denominator than about the system, so the variability figure
#: leaves it out and says how many it left out.
MATERIAL_HYDRO_TWH = 10.0

#: Names before a count, per the project's reporting rule.
NAME_LIMIT = 3

#: Production capacity this many times everything that could take its output
#: -- peak demand, the capacity that consumes the carrier, and export capacity
#: -- is capacity that can never run, and the check asks for it to be fixed.
#: In the shipped scenarios electricity stays below 1.3 everywhere, district
#: heat runs 1.0-1.5 apart from two countries, and industrial steam 1.1-8.6.
OVERSIZE_RATIO = 2.0

#: What the capacity check leaves out of production, per carrier: output that
#: is weather-driven or moves energy in time, neither of which ever runs at
#: nameplate against a peak.
NOT_DISPATCHABLE = {
    "elec": frozenset({"wind onshore", "wind offshore", "solar",
                       "battery", "pumped storage", "demand response"}),
    "dheat": frozenset({"solar", "heat storage"}),
}

MWH_TO_TWH = 1e-6
MW_TO_GW = 1e-3


def summarise(items: Sequence, limit: int = NAME_LIMIT, sep: str = ", ") -> str:
    """The first few names, then how many are left.

    One name over the limit is named rather than counted: "and 1 more" costs
    the reader a lookup and saves no space. ``sep`` is for items that carry
    commas of their own.
    """
    items = [str(i) for i in items]
    if len(items) <= limit + 1:
        return sep.join(items)
    return f"{sep.join(items[:limit])} and {len(items) - limit} more"


#: Plurals that are not the singular plus "s".
_PLURALS = {"country": "countries"}


def plural(count: int, word: str) -> str:
    """'1 country', '16 countries' -- a count with its noun in the right number."""
    if int(count) == 1:
        return f"{count} {word}"
    return f"{count} {plurals(word)}"


def plurals(word: str) -> str:
    """'zones', 'countries'."""
    return _PLURALS.get(word, word + "s")


def and_join(items: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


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
# Classifying units by the grids they touch
# ============================================================================

def state_grids(workbook: Workbook) -> set:
    """Every grid whose nodes hold energy, by Backbone's own definition.

    A state is ``p_gn.energyStoredPerUnitOfState`` above zero. Reading it from
    the boundary sheet instead -- every grid with a row there -- looked
    equivalent and was not: dheat and steam carry balancePenalty and maxSpill
    rows without holding anything, so both came back as storage grids and a
    district-heat charger was labelled pumped storage.

    Derived rather than listed, because the TYNDP scenarios rename 'battery' to
    'battery4h' and a literal set silently dropped a tenth of that build's
    capacity into "other" the one time it was tried.
    """
    gn = workbook.p_gn
    if gn.empty or not {"grid", "energyStoredPerUnitOfState"} <= set(gn.columns):
        # The builder drops an all-zero column, so an absent one means no node
        # in this build holds a state. That is an answer, not a gap.
        return set()
    held = pd.to_numeric(gn["energyStoredPerUnitOfState"], errors="coerce").fillna(0.0) > 0
    return set(gn.loc[held, "grid"].dropna().astype(str))


def buffered_demand_grids(workbook: Workbook) -> set:
    """Grids that hold energy which no unit can take out again.

    Units fill such a grid and none draws from it, so what it holds leaves only
    as its nodes' own demand: the battery of an electric vehicle fleet, which the
    cars drive from. The unit that fills it consumes its input carrier as any
    consumer does. Read as the charger of a storage, it left the consumption
    table and was flagged as capacity no technology group has a home for.
    """
    carriers = storage_carriers(workbook)
    nothing = (frozenset(), frozenset())
    return {grid for grid in state_grids(workbook)
            if carriers.get(grid, nothing)[0] and not carriers.get(grid, nothing)[1]}


def derive_storage_grids(workbook: Workbook, inflow_grids: Optional[set]) -> set:
    """Grids that hold energy but receive no natural inflow."""
    return state_grids(workbook) - set(inflow_grids or HYDRO_INFLOW_GRIDS_FALLBACK)


def technology_label(grid: str, inflow_grids: set) -> str:
    """What a storage grid is reported as, inflow taking precedence over form.

    The same ladder _label_for climbs: a grid with natural inflow is hydro
    whatever machinery sits on it. Without this, psOpen read as "pumped
    storage" in the storage tables and "hydro" in the capacity table, and the
    Norwegian fleet -- which pumps a few per cent of what it turbines -- was
    the whole difference between them.
    """
    return "hydro" if str(grid) in inflow_grids else storage_label(grid)


def storage_label(grid: str) -> str:
    """Storage grids kept apart where their duration story differs.

    An unrecognised grid falls to OTHER_LABEL, not to 'pumped storage'. The old
    fall-through made every future storage grid -- and, while dheat was wrongly
    counted as one, a heat charger -- read as a Norwegian reservoir.
    """
    g = str(grid).lower()
    if g.startswith("battery"):
        return "battery"
    if g.startswith("heatstor"):
        return "heat storage"
    if g.startswith("h2stor"):
        return "hydrogen storage"
    if g.startswith("ps"):
        return "pumped storage"
    if g in ("reservoir", "ror"):
        return "hydro"
    return OTHER_LABEL


@dataclass
class Classification:
    """Output-side capacity per unit, labelled, plus what could not be labelled."""
    rows: pd.DataFrame               # node, unit, carrier, capacity, label
    unlabelled: pd.DataFrame         # rows that fell to 'other', with the reason
    inflow_grids: set
    storage_grids: set               # states with no inflow, for the technology labels
    states: set                      # every grid that holds energy, inflow or not


def classify_capacity(
    workbook: Workbook,
    inflow_grids: Optional[set] = None,
    ) -> Classification:
    """Label every unit's output capacity by the grids that unit connects.

    The rule is which grids a unit touches, never the unittype's name. The two
    pumped-hydro families are the reason: psOpenTurbine receives real inflow and
    is generation, psClosedTurbine receives none and is storage, and their names
    differ by one word.

    Units are summed on their *output* side only. A CHP unit's fuel side and a
    battery's charging side are input-side rows of the same unit, and adding
    both would count one plant twice.
    """
    io = workbook.p_gnu_io
    if io.empty or "input_output" not in io.columns:
        empty = pd.DataFrame(columns=["node", "unit", "carrier", "capacity", "label"])
        return Classification(empty, empty, set(), set(), set())

    active = col_or(io, "isActive", 1.0).fillna(1.0) == 1
    io = io[active]

    inflow = set(inflow_grids) if inflow_grids else set(HYDRO_INFLOW_GRIDS_FALLBACK)
    # A buffer no unit draws from is a demand, and what fills it is no charger.
    states = state_grids(workbook) - buffered_demand_grids(workbook)
    storage = states - inflow

    outputs = io[io["input_output"].astype(str) == "output"].copy()
    inputs = io[io["input_output"].astype(str) == "input"]

    # Which grids feed each unit. A unit with none is either a flow-driven
    # generator (wind, solar) or something with no modelled fuel at all.
    feeds = (
        inputs.groupby("unit", observed=True)["grid"]
        .agg(lambda s: frozenset(str(v) for v in s))
        .to_dict()
    )
    feeds.update(main_fuel_of_fixed_mixes(inputs))
    flow_of = {}
    if {"flow", "unit"} <= set(workbook.flow_unit.columns):
        flow_of = dict(zip(workbook.flow_unit["unit"], workbook.flow_unit["flow"]))

    # A unit that produces without consuming any modelled commodity is flagged
    # in the data itself, by p_unit.isSource. On electricity those are the
    # demand-response tiers, and keying on the flag rather than on the unittype
    # name is what keeps a renamed tier in the group. On any other carrier such a
    # unit is a supply from outside the model: a hydrogen import route.
    sources = set()
    if not workbook.p_unit.empty and "isSource" in workbook.p_unit.columns:
        is_source = pd.to_numeric(workbook.p_unit["isSource"], errors="coerce").fillna(0) == 1
        sources = set(workbook.p_unit.loc[is_source, "unit"])

    labels, reasons = [], []
    for unit, out_grid in zip(outputs["unit"], outputs["grid"]):
        in_grids = feeds.get(unit, frozenset())
        flow = str(flow_of.get(unit, "")) if unit in flow_of else ""
        label, reason = _label_for(str(out_grid), in_grids, flow, inflow, storage, states)
        if label == OTHER_LABEL and unit in sources:
            label, reason = (DEMAND_RESPONSE if str(out_grid) == "elec" else IMPORT), ""
        labels.append(label)
        reasons.append(reason)

    outputs["label"] = labels
    outputs["reason"] = reasons
    outputs["carrier"] = outputs["grid"].astype(str)
    outputs["capacity"] = pd.to_numeric(outputs["capacity"], errors="coerce").fillna(0.0)

    rows = outputs[["node", "unit", "carrier", "capacity", "label"]].copy()
    unlabelled = outputs.loc[
        outputs["label"] == OTHER_LABEL, ["node", "unit", "carrier", "capacity", "reason"]
    ].copy()
    return Classification(rows, unlabelled, inflow, storage, states)


def main_fuel_of_fixed_mixes(inputs: pd.DataFrame) -> Dict[str, frozenset]:
    """The one grid to label by, for each unit that burns two fuels in a fixed ratio.

    Such a unit has two inputs and ``cb`` on one of them: Backbone holds that input
    at cb times the other. It is one plant, so it is listed once, under the fuel it
    burns more of -- the input carrying ``cb`` when cb is above 1, the other one
    otherwise, which on even shares is the fuel without the ratio. A unit with
    several inputs and no such ratio is not in the answer: what it burns is the
    run's choice, and the label has to say so.
    """
    if inputs.empty or "cb" not in inputs.columns:
        return {}
    ratio = pd.to_numeric(inputs["cb"], errors="coerce").fillna(0.0)
    tied_units = set(inputs.loc[ratio > 0, "unit"])
    main = {}
    for unit, part in inputs.assign(_cb=ratio)[inputs["unit"].isin(tied_units)].groupby(
            "unit", observed=True):
        tied = part[part["_cb"] > 0]
        if len(part) != 2 or len(tied) != 1:
            continue
        chosen = tied if float(tied["_cb"].iloc[0]) > 1 else part[part["_cb"] <= 0]
        main[unit] = frozenset([str(chosen["grid"].iloc[0])])
    return main


def _label_for(
    out_grid: str,
    in_grids: frozenset,
    flow: str,
    inflow_grids: set,
    storage_grids: set,
    states: set,
    ) -> Tuple[str, str]:
    """The technology label for one output row, and why, if it has none."""
    # A flow-driven generator has no input grid; the flow names the resource.
    if flow:
        for _, (_, label) in VRE_FAMILIES.items():
            pass
        mapping = {f: lbl for f, (_, lbl) in VRE_FAMILIES.items()}
        if flow in mapping:
            return mapping[flow], ""
        if "solar" in flow.lower():
            return "solar", ""
        if "wind" in flow.lower():
            return "wind onshore", ""

    # A unit whose output is a state is charging it, and the storage it fills is
    # the technology. A heat-storage charger consumes district heat and a pump
    # consumes electricity; neither is a district-heat or an electricity plant,
    # and labelling them by their input grid put 8.7 GW of heat chargers under
    # whatever the input grid happened to resolve to.
    if out_grid in states:
        charging = storage_label(out_grid)
        if charging != OTHER_LABEL:
            return charging, ""
        return OTHER_LABEL, f"storage grid '{out_grid}' is in no technology group"

    if not in_grids:
        return OTHER_LABEL, "no input grid and no flow"

    if len(in_grids) > 1:
        fuels = {FUEL_GRID_LABELS[g] for g in in_grids if g in FUEL_GRID_LABELS}
        if len(fuels) == 1:
            return fuels.pop(), ""
        return OTHER_LABEL, f"several input grids: {', '.join(sorted(in_grids))}"

    in_grid = next(iter(in_grids))

    if in_grid in ENERGY_BUDGET_GRID_LABELS:
        return ENERGY_BUDGET_GRID_LABELS[in_grid], ""
    if in_grid in inflow_grids:
        return "hydro", ""
    if in_grid in storage_grids:
        label = storage_label(in_grid)
        if label != OTHER_LABEL:
            return label, ""
        return OTHER_LABEL, f"storage grid '{in_grid}' is in no technology group"
    if in_grid in FUEL_GRID_LABELS:
        return FUEL_GRID_LABELS[in_grid], ""
    if in_grid == "H2":
        return "hydrogen", ""
    if in_grid == "elec":
        # Power-to-something: the output carrier says which.
        if out_grid == "H2":
            return "electrolyser", ""
        if out_grid in ("dheat", "steam"):
            return "electric heat", ""
        return "demand response", ""
    return OTHER_LABEL, f"input grid '{in_grid}' is in no technology group"


def consumption_capacity(workbook: Workbook, carrier: str, zones: bool,
                         leave_out: Iterable[str] = ()) -> pd.DataFrame:
    """Input-side capacity on a carrier, labelled by what it produces.

    This is what makes the hydrogen section say anything: its electrolysers are
    elec-consuming and its turbines are H2-consuming, and neither appears in a
    generation total. ``leave_out``: units whose consumption is in demand
    (``Timeseries.units_in_demand``), which are not consumers as well.
    """
    io = workbook.p_gnu_io
    if io.empty or "input_output" not in io.columns:
        return pd.DataFrame(columns=["area", "label", "capacity"])

    active = col_or(io, "isActive", 1.0).fillna(1.0) == 1
    io = io[active & ~io["unit"].astype(str).isin(set(leave_out))]
    inputs = io[(io["input_output"].astype(str) == "input")
                & (io["grid"].astype(str) == carrier)].copy()
    if inputs.empty:
        return pd.DataFrame(columns=["area", "label", "capacity"])

    outs = io[io["input_output"].astype(str) == "output"]
    produces = (
        outs.groupby("unit", observed=True)["grid"]
        .agg(lambda s: sorted({str(v) for v in s})[0])
        .to_dict()
    )
    inputs["label"] = [
        f"to {produces.get(u, 'nothing')}" for u in inputs["unit"]
    ]
    inputs["capacity"] = pd.to_numeric(inputs["capacity"], errors="coerce").fillna(0.0)
    inputs["area"] = [area_of(n, zones) for n in inputs["node"]]
    return (
        inputs.groupby(["area", "label"], observed=True)["capacity"].sum().reset_index()
    )


def split_consumption(consumption: pd.DataFrame,
                      storage_grids: set) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(consumers, charging)``: what a carrier is made into, and the storage it fills.

    A unit whose product is a storage grid is charging it, and the storage
    subsection reports it. Listing it among the consumers too would show the
    same megawatt twice in one chapter.
    """
    if consumption.empty:
        return consumption, consumption
    filling = consumption["label"].astype(str).str[3:].isin(set(storage_grids))
    return consumption[~filling], consumption[filling]


# ============================================================================
# Aggregation from the workbook
# ============================================================================

def capacity_by_area(classification: Classification, carrier: str, zones: bool) -> pd.DataFrame:
    """area x label capacity in GW for one carrier."""
    rows = classification.rows
    rows = rows[rows["carrier"] == carrier]
    if rows.empty:
        return pd.DataFrame()
    work = rows.copy()
    work["area"] = [area_of(n, zones) for n in work["node"]]
    table = (
        work.groupby(["area", "label"], observed=True)["capacity"].sum().unstack(fill_value=0.0)
        * MW_TO_GW
    )
    ordered = [l for l in SERIES if l in table.columns]
    extra = [c for c in table.columns if c not in ordered]
    return table[ordered + extra]


def generation_only(capacity: pd.DataFrame, carrier: str) -> pd.DataFrame:
    """``capacity_by_area`` less storage and, for electricity, demand response.

    Both have subsections of their own. Demand response is left in for any
    other carrier, which has no subsection to put it in: dropping it there
    would lose it from the report altogether.
    """
    if capacity is None or capacity.empty:
        return pd.DataFrame()
    moved = STORAGE_LABELS | ({DEMAND_RESPONSE} if carrier == "elec" else set())
    kept = capacity[[c for c in capacity.columns if c not in moved]]
    return kept[kept.sum(axis=1) > 0]


def constant_demand(workbook: Workbook, carrier: str, zones: bool) -> pd.DataFrame:
    """A carrier's constant demand per area, in the shape ``annual_range`` returns.

    Demand with no timeseries processor of its own is written as a flat MWh/h in
    ``p_gn``'s ``influx`` column instead of an hourly series, stored negative the
    way Backbone consumes it. Industrial steam is the whole of it in the shipped
    scenarios -- 495 TWh/yr, more than district heat -- and reading only the
    ``ts_influx`` families misses every watt of it.

    Only the outflux is summed, never the net. A grid with inflow at one node and
    demand at another would otherwise cancel down to a number that is neither.
    """
    gn = workbook.p_gn
    if gn.empty or "grid" not in gn.columns or "influx" not in gn.columns:
        return pd.DataFrame()
    rows = gn[gn["grid"].astype(str) == carrier].copy()
    if rows.empty:
        return pd.DataFrame()
    influx = col_or(rows, "influx", 0.0).fillna(0.0)
    rows["TWh"] = (-influx).clip(lower=0.0) * HOURS_PER_YEAR * MWH_TO_TWH
    rows["area"] = [area_of(n, zones) for n in rows["node"]]
    per_area = rows.groupby("area", observed=True)["TWh"].sum()
    per_area = per_area[per_area > 0]
    if per_area.empty:
        return pd.DataFrame()
    return (pd.DataFrame({"area": per_area.index, "mean": per_area.to_numpy()})
            .sort_values("mean", ascending=False))


def transfer_by_area(workbook: Workbook, zones: bool,
                     grid: str = "elec") -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """One carrier's transfer capacity per area, and the corridor matrix.

    Each corridor appears twice, once per direction, and 15 of the 44 in the
    shipped scenarios carry a different capacity each way. A corridor is
    summarised by the mean of its two directions: summing them double-counts,
    and taking one of them makes the answer depend on which row the builder
    happened to write first.

    A corridor is a node pair. For electricity that is a zone pair; district
    heat can link networks inside one zone -- the Helsinki-area links are three
    corridors in FI00 -- and calling them one would be wrong in the direction
    of reassurance. Links inside one area are kept apart from its cross-border
    total, so Sweden's number is not inflated by SE01-SE02.
    """
    gnn = workbook.p_gnn
    cols = {"grid", "from_node", "to_node"}
    if gnn.empty or not cols <= set(gnn.columns):
        return pd.DataFrame(), pd.DataFrame(), {}

    links = gnn[gnn["grid"].astype(str) == grid].copy()
    if links.empty:
        return pd.DataFrame(), pd.DataFrame(), {}
    links["cap"] = pd.to_numeric(col_or(links, "transferCap", 0.0), errors="coerce").fillna(0.0)
    links["pair"] = [tuple(sorted((str(a), str(b))))
                     for a, b in zip(links["from_node"], links["to_node"])]

    per_pair = links.groupby("pair", observed=True).agg(
        mean_cap=("cap", "mean"),
        directions=("cap", "size"),
        spread=("cap", lambda s: float(s.max() - s.min())),
    ).reset_index()

    asymmetric = per_pair[per_pair["spread"] > 0]
    one_way = per_pair[
        (per_pair["directions"] == 2) & (per_pair["mean_cap"] > 0)
        & per_pair["pair"].map(
            lambda p: bool(((links["pair"] == p) & (links["cap"] == 0)).any())
        )
    ]

    rows, inside = [], 0
    for (a, b), cap in zip(per_pair["pair"], per_pair["mean_cap"]):
        near_zone, far_zone = zone_of(a), zone_of(b)
        internal = (near_zone == far_zone) if zones else country_of(near_zone) == country_of(far_zone)
        inside += int(internal)
        # A cross-border corridor is capacity for the area at each of its ends,
        # so it is recorded twice, once per end. An internal one has both ends
        # in the same area and is recorded once: adding it per end would report
        # Sweden's own ring at twice its size.
        ends = ((near_zone, far_zone),) if internal else ((near_zone, far_zone), (far_zone, near_zone))
        for near, far in ends:
            rows.append({
                "area": near if zones else country_of(near),
                "other": far if zones else country_of(far),
                "cap": cap,
                "internal": internal,
            })
    long = pd.DataFrame(rows)

    per_area = long.groupby(["area", "internal"], observed=True)["cap"].sum().unstack(fill_value=0.0)
    per_area = per_area.rename(columns={False: "cross_border_MW", True: "inter_zonal_MW"})
    for c in ("cross_border_MW", "inter_zonal_MW"):
        if c not in per_area.columns:
            per_area[c] = 0.0

    matrix = (
        long[~long["internal"]]
        .groupby(["area", "other"], observed=True)["cap"].sum().unstack(fill_value=0.0)
    )

    def name(pair: Tuple[str, str]) -> str:
        """A zone pair for electricity, the nodes themselves where both share a zone."""
        a, b = pair
        return f"{zone_of(a)}-{zone_of(b)}" if zone_of(a) != zone_of(b) else f"{a}-{b}"

    facts = {
        "pairs": int(len(per_pair)),
        "asymmetric": int(len(asymmetric)),
        "one_way": int(len(one_way)),
        "inside": inside,
        "total_GW": float(per_pair["mean_cap"].sum() * MW_TO_GW),
        "largest_asymmetries": [
            (name(p), float(s))
            for p, s in asymmetric.nlargest(3, "spread")[["pair", "spread"]].itertuples(index=False)
        ],
        "transfer_loss": _uniform_or_none(links, "transferLoss"),
    }
    return per_area, matrix, facts


def _uniform_or_none(df: pd.DataFrame, column: str) -> Optional[float]:
    """The single value of a column, when the build wrote one and it is uniform."""
    if column not in df.columns:
        return None
    vals = pd.to_numeric(df[column], errors="coerce").dropna().unique()
    return float(vals[0]) if len(vals) == 1 else None


#: Per-node energy, in the three ways a storage's size can honestly be stated.
STORAGE_MEASURES = ["nameplate_MWh", "usable_mean_MWh", "usable_envelope_MWh"]


def storage_carriers(workbook: Workbook) -> Dict[str, Tuple[frozenset, frozenset]]:
    """``{grid: (charged from, discharged to)}`` for every grid units connect.

    Which carrier a storage serves is a fact about the units attached to it, not
    about its name, and the scenario families do not agree on the names.
    """
    io = workbook.p_gnu_io
    out: Dict[str, Tuple[set, set]] = {}
    if io.empty or not {"grid", "unit", "input_output"} <= set(io.columns):
        return {}
    active = col_or(io, "isActive", 1.0).fillna(1.0) == 1
    io = io[active]
    side = io["input_output"].astype(str)
    ins = io[side == "input"].groupby("unit", observed=True)["grid"].agg(
        lambda s: {str(v) for v in s}).to_dict()
    outs = io[side == "output"].groupby("unit", observed=True)["grid"].agg(
        lambda s: {str(v) for v in s}).to_dict()
    for unit, produced in outs.items():
        for grid in produced:                       # this unit charges `grid`
            entry = out.setdefault(grid, (set(), set()))
            entry[0].update(ins.get(unit, set()) - {grid})
    for unit, consumed in ins.items():
        for grid in consumed:                       # this unit discharges `grid`
            entry = out.setdefault(grid, (set(), set()))
            entry[1].update(outs.get(unit, set()) - {grid})
    return {g: (frozenset(a), frozenset(b)) for g, (a, b) in out.items()}


def storage_group_of(
    grid: str,
    inflow_grids: set,
    states: set,
    carriers: Dict[str, Tuple[frozenset, frozenset]],
    ) -> Optional[str]:
    """Which nested group a storage grid belongs to, or None for neither.

    Inflow makes a storage practical rather than literal: an open-loop pumped
    hydro node is filled by weather far more than by its pump -- Norwegian
    psOpen pumping is a few per cent of its turbining -- so counting it as
    energy the power system put there would be counting the spring melt.

    A literal storage must take electricity *and* give it back. Testing only one
    end would file an electrolyser's product under electricity storage. A storage
    charged and discharged on some other carrier is in neither group, which is
    where heat storage sits: it is real and it helps, but not at full value and
    not on this balance.
    """
    grid = str(grid)
    if grid not in states:
        return None
    if grid in inflow_grids:
        return "elec_practical"
    charged, discharged = carriers.get(grid, (frozenset(), frozenset()))
    if "elec" in charged and "elec" in discharged:
        return "elec_literal"
    return None


def storage_groups_by_grid(workbook: Workbook, inflow_grids: set) -> Dict[str, Optional[str]]:
    """The group of every grid that holds energy, derived from the data."""
    states = state_grids(workbook)
    carriers = storage_carriers(workbook)
    return {g: storage_group_of(g, set(inflow_grids), states, carriers) for g in states}


@dataclass
class StorageInventory:
    """Every storage node in the build, sized three ways and grouped two ways."""
    by_node: pd.DataFrame            # grid, node, area, group, label, source, measures, power_MW
    by_group: pd.DataFrame           # cumulative group x measures, TWh, plus power_GW
    by_area: pd.DataFrame            # area x group, cumulative, TWh and GW
    power: pd.DataFrame              # area x label discharge power, GW
    ratio_facts: Dict
    facts: Dict


def _boundary_storage_energy(
    workbook: Workbook,
    storage_limit: Optional[pd.DataFrame],
    facts: Dict,
    ) -> pd.DataFrame:
    """Per-node energy for the storage nodes whose size is an upwardLimit.

    A row either carries a constant or says useTimeseries, never both. The
    constant rows are paired with their downwardLimit, which the builder writes
    as Eps for every storage node, so their usable volume is the ceiling. The
    twelve rows that say useTimeseries are every large Nordic and Alpine
    reservoir; their size -- and the seasonal floor underneath it -- is only in
    the GDX, which is why reading the workbook alone sees a fraction of it.
    """
    boundary = workbook.boundary
    if boundary.empty or "param_gnBoundaryTypes" not in boundary.columns:
        return pd.DataFrame()
    kinds = boundary["param_gnBoundaryTypes"].astype(str)
    rows = boundary[kinds.isin(["upwardLimit", "downwardLimit"])].copy()
    if rows.empty:
        return pd.DataFrame()
    rows["kind"] = kinds[rows.index]
    rows["grid"] = rows["grid"].astype(str)
    rows["node"] = rows["node"].astype(str)
    rows["constant"] = col_or(rows, "constant", np.nan)
    rows["use_ts"] = col_or(rows, "useTimeseries", 0.0).fillna(0.0) == 1

    wide = rows.pivot_table(index=["grid", "node"], columns="kind",
                            values="constant", observed=True)
    tops = rows[rows["kind"] == "upwardLimit"].set_index(["grid", "node"])
    flags = tops["use_ts"]
    flags = flags[~flags.index.duplicated()]
    upward = tops.index.unique()
    if not len(upward):
        return pd.DataFrame()

    ceiling = wide["upwardLimit"] if "upwardLimit" in wide.columns else pd.Series(dtype="float64")
    floor = (wide["downwardLimit"] if "downwardLimit" in wide.columns
             else pd.Series(0.0, index=wide.index)).fillna(0.0)

    series = storage_limit if storage_limit is not None else pd.DataFrame()
    if not series.empty:
        series = series.set_index(
            pd.MultiIndex.from_arrays([series["grid"].astype(str), series["node"].astype(str)])
        )

    built, missing = [], []
    for key in upward:
        if bool(flags.get(key, False)):
            if not series.empty and key in series.index:
                row = series.loc[key]
                built.append({
                    "grid": key[0], "node": key[1], "source": "timeseries",
                    "nameplate_MWh": float(row["nameplate_MWh"]),
                    "usable_mean_MWh": float(row["usable_mean_MWh"]),
                    "usable_envelope_MWh": float(row["usable_envelope_MWh"]),
                })
            else:
                missing.append(key[1])
            continue
        top = float(ceiling.get(key, np.nan)) if len(ceiling) else float("nan")
        if not np.isfinite(top):
            continue
        usable = max(top - float(floor.get(key, 0.0)), 0.0)
        built.append({
            "grid": key[0], "node": key[1], "source": "workbook constant",
            "nameplate_MWh": top, "usable_mean_MWh": usable, "usable_envelope_MWh": usable,
        })
    facts["timeseries_nodes"] = sorted(str(k[1]) for k in upward if bool(flags.get(k, False)))
    facts["timeseries_missing"] = sorted(missing)
    return pd.DataFrame(built)


def storage_power_by_node(workbook: Workbook, states: set) -> pd.DataFrame:
    """Discharge power per storage node, read on the storage side of the unit.

    The input-side row of a discharging unit: a battery's charger has an output
    row on the same grid, and counting both would double every storage node. These are
    the same megawatts the electricity capacity table reports as hydro or
    battery -- read there per carrier, here per storage node.
    """
    return storage_side_power_by_node(workbook, states, "input")


def storage_side_power_by_node(workbook: Workbook, grids: set, side: str) -> pd.DataFrame:
    """Unit capacity per node, read on the storage's own row, from one side of the unit.

    ``side="input"`` is what units can draw out of a storage -- a turbine's water,
    a battery's discharge. ``side="output"`` is what units can put into it -- a
    pump's delivery. Both are the storage grid's row, so no efficiency sits
    between the number and the storage.
    """
    io = workbook.p_gnu_io
    empty = pd.DataFrame(columns=["grid", "node", "power_MW"])
    if io.empty or "input_output" not in io.columns:
        return empty
    active = col_or(io, "isActive", 1.0).fillna(1.0) == 1
    rows = io[active & (io["input_output"].astype(str) == side)].copy()
    rows["grid"] = rows["grid"].astype(str)
    wanted = rows[rows["grid"].isin(set(grids))]
    if wanted.empty:
        return empty
    work = wanted.copy()
    work["node"] = work["node"].astype(str)
    work["power_MW"] = pd.to_numeric(work["capacity"], errors="coerce").fillna(0.0)
    return work.groupby(["grid", "node"], observed=True)["power_MW"].sum().reset_index()


def storage_power_by_area(
    workbook: Workbook,
    zones: bool,
    states: set,
    inflow_grids: set,
    ) -> pd.DataFrame:
    """area x technology discharge power, GW, for every storage node in the build."""
    per_node = storage_power_by_node(workbook, states)
    if per_node.empty:
        return pd.DataFrame()
    work = per_node.copy()
    work["label"] = [technology_label(g, inflow_grids) for g in work["grid"]]
    work["area"] = [area_of(n, zones) for n in work["node"]]
    table = (
        work.groupby(["area", "label"], observed=True)["power_MW"].sum().unstack(fill_value=0.0)
        * MW_TO_GW
    )
    ordered = [l for l in SERIES if l in table.columns]
    return table[ordered + [c for c in table.columns if c not in ordered]]


def storage_inventory(
    workbook: Workbook,
    timeseries: "Timeseries",   # defined below, in the timeseries layer
    zones: bool,
    inflow_grids: Optional[set] = None,
    ) -> StorageInventory:
    """Every storage node, sized three ways, in two nested electricity groups.

    The two routes a size is written by stay separate until the last step: an
    upwardLimit in MWh for hydro, a duration per MW in p_gnu_io for battery and
    heat. Nothing in the shipped scenarios states both, and a node that did
    would be counted once, by its upwardLimit, and named.
    """
    inflow = set(inflow_grids) if inflow_grids else set(HYDRO_INFLOW_GRIDS_FALLBACK)
    states = state_grids(workbook)
    groups = storage_groups_by_grid(workbook, inflow)
    facts: Dict = {"timeseries_nodes": [], "timeseries_missing": [], "both_routes": [],
                   "grids_without_energy": [], "outside_groups": {}, "by_source": {},
                   "provenance": timeseries.storage_limit_from}

    bounded = _boundary_storage_energy(workbook, timeseries.storage_limit, facts)
    ratio_table, ratio_facts = storage_energy_from_ratio(workbook, zones)

    parts = [bounded] if not bounded.empty else []
    if not ratio_table.empty:
        seen = set(zip(bounded["grid"], bounded["node"])) if not bounded.empty else set()
        by_ratio = ratio_table.groupby(["grid", "node"], observed=True)["MWh"].sum().reset_index()
        by_ratio["grid"] = by_ratio["grid"].astype(str)
        by_ratio["node"] = by_ratio["node"].astype(str)
        facts["both_routes"] = sorted(
            n for g, n in zip(by_ratio["grid"], by_ratio["node"]) if (g, n) in seen)
        by_ratio = by_ratio[[(g, n) not in seen
                             for g, n in zip(by_ratio["grid"], by_ratio["node"])]]
        if not by_ratio.empty:
            # Storage sized as a duration has no seasonal bound, so its three measures agree.
            for measure in STORAGE_MEASURES:
                by_ratio[measure] = by_ratio["MWh"]
            parts.append(by_ratio.assign(source="duration in p_gnu_io").drop(columns=["MWh"]))

    power = storage_power_by_node(workbook, states)
    if not parts:
        empty = pd.DataFrame(columns=["grid", "node", "area", "group"] + STORAGE_MEASURES)
        facts["grids_without_energy"] = sorted(set(power["grid"])) if not power.empty else []
        return StorageInventory(empty, pd.DataFrame(), pd.DataFrame(),
                                storage_power_by_area(workbook, zones, states, inflow),
                                ratio_facts, facts)

    by_node = pd.concat(parts, ignore_index=True)
    by_node["area"] = [area_of(n, zones) for n in by_node["node"]]
    by_node["label"] = [technology_label(g, inflow) for g in by_node["grid"]]
    by_node["group"] = [groups.get(str(g)) for g in by_node["grid"]]
    by_node = by_node.merge(power, on=["grid", "node"], how="left")
    by_node["power_MW"] = by_node["power_MW"].fillna(0.0)

    # A state grid carrying discharge power but no stated energy anywhere is a
    # property of the data worth naming, not a gap in this tool.
    facts["grids_without_energy"] = (
        sorted(set(power["grid"]) - set(by_node["grid"].astype(str))) if not power.empty else [])
    facts["by_source"] = {
        str(s): float(v * MWH_TO_TWH)
        for s, v in by_node.groupby("source", observed=True)["usable_mean_MWh"].sum().items()
    }
    facts["outside_groups"] = {
        str(g): float(v * MWH_TO_TWH)
        for g, v in by_node[by_node["group"].isna()]
        .groupby("grid", observed=True)["usable_mean_MWh"].sum().items()
    }
    return StorageInventory(
        by_node=by_node,
        by_group=_group_totals(by_node, None),
        by_area=_group_totals(by_node, "area"),
        power=storage_power_by_area(workbook, zones, states, inflow),
        ratio_facts=ratio_facts,
        facts=facts,
    )


def _group_totals(by_node: pd.DataFrame, within: Optional[str]) -> pd.DataFrame:
    """Cumulative group totals in TWh and GW, for the build or per area.

    Cumulative because the groups are nested: the practical row is the literal
    row plus hydro, and a reader who has to add two rows to get the number the
    figure draws will eventually add them wrong.
    """
    if by_node.empty:
        return pd.DataFrame()
    keys = ([within] if within else []) + ["group"]
    columns = STORAGE_MEASURES + ["power_MW"]
    grouped = by_node.groupby(keys, observed=True)[columns].sum()
    areas = sorted(by_node[within].unique()) if within else [None]

    rows = []
    for area in areas:
        running = {c: 0.0 for c in columns}
        for key, _, _ in STORAGE_GROUPS:
            index = (area, key) if within else key
            if index in grouped.index:
                for column in columns:
                    running[column] += float(grouped.loc[index, column])
            row = {"group": key}
            if within:
                row[within] = area
            for measure in STORAGE_MEASURES:
                row[measure.replace("_MWh", "_TWh")] = running[measure] * MWH_TO_TWH
            row["power_GW"] = running["power_MW"] * MW_TO_GW
            rows.append(row)
    table = pd.DataFrame(rows)
    return table.set_index([within, "group"] if within else "group")


def storage_grids_serving(workbook: Workbook, carrier: str, inflow_grids: set) -> List[str]:
    """The storage grids that give their energy back to ``carrier``, inflow hydro aside.

    Storage is reported in the chapter of the carrier it discharges to: a
    battery under electricity, a heat pit under district heat. Inflow hydro
    discharges to electricity too, but the weather fills it, and the hydro
    chapter follows it from the water's side.

    A grid no unit charges is not storage either: it is an energy budget, a
    year's fuel for other thermal plant or a day's energy for demand response,
    and those units are already under Generation and Demand management.
    """
    carriers = storage_carriers(workbook)
    candidates = state_grids(workbook) - CARRIER_GRIDS - set(inflow_grids)
    return sorted(g for g in candidates
                  if carrier in carriers.get(g, (frozenset(), frozenset()))[1]
                  and carriers[g][0])


def storage_by_area(workbook: Workbook, inventory: StorageInventory, grids: Sequence[str],
                    zones: bool) -> pd.DataFrame:
    """Per area: discharge GW per technology, then ``charge_GW`` and ``energy_GWh``.

    Discharge and charge are read on the storage's own rows, so no efficiency sits
    between them and the storage. Energy is the usable volume, which for storage
    sized as a duration is its power times those hours.
    """
    grids = set(grids)
    if not grids:
        return pd.DataFrame()
    out = storage_side_power_by_node(workbook, grids, "input")
    into = storage_side_power_by_node(workbook, grids, "output")
    if out.empty and into.empty:
        return pd.DataFrame()

    def with_area(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(area=[area_of(n, zones) for n in frame["node"]],
                            label=[storage_label(g) for g in frame["grid"]])

    table = pd.DataFrame()
    if not out.empty:
        table = (with_area(out).groupby(["area", "label"], observed=True)["power_MW"].sum()
                 .unstack(fill_value=0.0) * MW_TO_GW)
        ordered = [l for l in SERIES if l in table.columns]
        table = table[ordered + [c for c in table.columns if c not in ordered]]
    charge = (with_area(into).groupby("area", observed=True)["power_MW"].sum() * MW_TO_GW
              if not into.empty else pd.Series(dtype="float64"))
    nodes = inventory.by_node
    energy = (nodes[nodes["grid"].astype(str).isin(grids)]
              .groupby("area", observed=True)["usable_mean_MWh"].sum() / 1e3
              if len(nodes) else pd.Series(dtype="float64"))
    index = table.index.union(charge.index).union(energy.index)
    table = table.reindex(index).fillna(0.0)
    table["charge_GW"] = charge.reindex(index).fillna(0.0)
    table["energy_GWh"] = energy.reindex(index).fillna(0.0)
    return table


def storage_discharge(table: pd.DataFrame) -> pd.Series:
    """Per area discharge GW from a ``storage_by_area`` table, every technology together."""
    if table is None or table.empty:
        return pd.Series(dtype="float64")
    return table[[c for c in table.columns if c not in ("charge_GW", "energy_GWh")]].sum(axis=1)


def demand_response(workbook: Workbook, classification: Classification,
                    zones: bool) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    """Electricity demand response, area x tier in GW, and each tier's cost range.

    A tier is a unit type: the build writes one unit per zone and tier, each
    flagged ``isSource`` because it makes electricity from nothing -- which is
    how input data writes demand that may go unserved. Its cost is the
    ``vomCosts`` on its electricity row, EUR/MWh.
    """
    rows = classification.rows
    rows = rows[(rows["carrier"] == "elec") & (rows["label"] == DEMAND_RESPONSE)]
    if rows.empty:
        return pd.DataFrame(), {}
    uu = workbook.unit_unittype
    tier_of = (dict(zip(uu["unit"].astype(str), uu["unittype"].astype(str)))
               if not uu.empty and {"unit", "unittype"} <= set(uu.columns) else {})
    work = rows.assign(area=[area_of(n, zones) for n in rows["node"]],
                       tier=[tier_of.get(str(u), str(u)) for u in rows["unit"]])
    table = (work.groupby(["area", "tier"], observed=True)["capacity"].sum()
             .unstack(fill_value=0.0) * MW_TO_GW)
    table = table[sorted(table.columns)]

    costs: Dict[str, Tuple[float, float]] = {}
    io = workbook.p_gnu_io
    if "vomCosts" in io.columns:
        elec_out = io[(io["input_output"].astype(str) == "output")
                      & (io["grid"].astype(str) == "elec")]
        by_unit = dict(zip(elec_out["unit"].astype(str),
                           pd.to_numeric(elec_out["vomCosts"], errors="coerce")))
        for tier, part in work.groupby("tier", observed=True):
            values = [by_unit.get(str(u)) for u in part["unit"]]
            values = [float(v) for v in values if v is not None and np.isfinite(v)]
            if values:
                costs[str(tier)] = (min(values), max(values))
    return table, costs


def carrier_links(workbook: Workbook, carrier: str) -> Dict:
    """How one carrier's generation is tied to electricity, in GW, for the whole build.

    For a carrier other than electricity: ``co_GW`` is its capacity on units
    that also generate electricity -- combined heat and power -- with
    ``co_elec_GW`` their electricity and ``flexible_GW`` the part whose two
    outputs may move apart between limits, ``cv`` on top of ``cb``. The rest
    keeps a fixed ratio. ``from_elec_GW`` is its capacity made from electricity.

    For electricity: ``co_by_carrier`` is its capacity on units that also make
    each other carrier.
    """
    io = workbook.p_gnu_io
    if io.empty or not {"grid", "unit", "input_output", "capacity"} <= set(io.columns):
        return {}
    io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1]
    side = io["input_output"].astype(str)
    outputs = io[side == "output"].assign(
        _grid=lambda f: f["grid"].astype(str), _unit=lambda f: f["unit"].astype(str),
        _cap=lambda f: pd.to_numeric(f["capacity"], errors="coerce").fillna(0.0))
    makes = outputs.groupby("_unit", observed=True)["_grid"].agg(set).to_dict()
    takes = (io[side == "input"].assign(_unit=lambda f: f["unit"].astype(str))
             .groupby("_unit", observed=True)["grid"].agg(lambda s: {str(v) for v in s}).to_dict())

    def gw(units: set, grid: str) -> float:
        part = outputs[outputs["_unit"].isin(units) & (outputs["_grid"] == grid)]
        return float(part["_cap"].sum() * MW_TO_GW)

    if carrier == "elec":
        co = {}
        for other, _, _ in CARRIERS:
            if other == "elec":
                continue
            value = gw({u for u, g in makes.items() if {"elec", other} <= g}, "elec")
            if value:
                co[other] = value
        return {"co_by_carrier": co}

    chp = {u for u, g in makes.items() if {"elec", carrier} <= g}
    flexible = set()
    if "cv" in outputs.columns:
        cv = pd.to_numeric(outputs["cv"], errors="coerce").fillna(0.0)
        flexible = set(outputs.loc[cv != 0, "_unit"]) & chp
    from_elec = {u for u, g in takes.items() if "elec" in g and carrier in makes.get(u, set())}
    return {
        "co_GW": gw(chp, carrier),
        "co_elec_GW": gw(chp, "elec"),
        "flexible_GW": gw(flexible, carrier),
        "from_elec_GW": gw(from_elec, carrier),
    }


def model_permissions(workbook: Workbook) -> Dict:
    """What the build lets a unit do, as counts.

    Counts and not conclusions, per the project's reporting rule: whether an
    unconstrained fleet is right for the question being asked is the reader's
    call, not this tool's. Zero is a good answer and worth printing -- every one
    of these is zero or all in the shipped scenarios, and a reader who assumed
    otherwise would misread every peak in the report.
    """
    io = workbook.p_gnu_io
    unit = workbook.p_unit
    gn = workbook.p_gn
    facts: Dict = {}

    def rows_with_any(columns: Sequence[str]) -> int:
        """Rows where any of these columns is set -- not the sum per column.

        A row carrying both an up and a down ramp cost is one row. Adding the
        two column counts reports 106 of 903 where the answer is 53.
        """
        present = [c for c in columns if c in io.columns]
        if not present or io.empty:
            return 0
        hit = pd.Series(False, index=io.index)
        for column in present:
            hit |= pd.to_numeric(io[column], errors="coerce").fillna(0).ne(0)
        return int(hit.sum())

    ramp_columns = [c for c in ("maxRampUp", "maxRampDown") if c in io.columns]
    facts["ramp_limited_rows"] = rows_with_any(("maxRampUp", "maxRampDown"))
    facts["ramp_columns_present"] = bool(ramp_columns)
    facts["ramp_cost_rows"] = rows_with_any(("rampUpCost", "rampDownCost"))
    facts["rows"] = int(len(io))

    if not unit.empty and "availability" in unit.columns:
        availability = pd.to_numeric(unit["availability"], errors="coerce")
        facts["units"] = int(len(unit))
        facts["derated_units"] = int((availability.fillna(1.0) < 1.0).sum())
    else:
        facts["units"] = int(len(unit))
        facts["derated_units"] = 0
    # A unit with this flag reads its availability from ts_unit; its constant is not used.
    flag = pd.to_numeric(col_or(unit, "useTimeseriesAvailability", 0.0), errors="coerce").fillna(0.0)
    facts["series_availability_units"] = int((flag == 1).sum()) if not unit.empty else 0

    # A storage node starts at a level (boundStart) or at a share of its band
    # (boundStartRelative), never both; either column is absent when no node set it.
    flags = [c for c in ("boundStart", "boundStartRelative") if c in gn.columns]
    if not gn.empty and flags:
        bound = gn[flags].apply(pd.to_numeric, errors="coerce").fillna(0).eq(1).any(axis=1)
        facts["bound_start_nodes"] = int(bound.sum())
        facts["nodes"] = int(len(gn))
    else:
        facts["bound_start_nodes"] = 0
        facts["nodes"] = int(len(gn))

    # Not read by load_workbook: it is empty in every shipped scenario, and the
    # fact that it is empty is exactly what this section reports.
    try:
        commitment = read_bb_sheet(pd.ExcelFile(workbook.path), "effLevelGroupUnit")
        facts["commitment_rows"] = int(len(commitment.dropna(how="all")))
    except Exception:                              # noqa: BLE001 -- a count, not a crash
        facts["commitment_rows"] = None
    return facts


def firm_and_shifting(capacity: pd.DataFrame) -> pd.DataFrame:
    """Split producing capacity into what supplies energy and what moves it in time.

    A battery, a pumped-storage plant and a demand-response block are all counted in the
    headline capacity, and none of them adds a megawatt-hour to the year: they
    move one from an hour that had it to an hour that did not. Against a peak
    they still count, which is why they are a column of their own rather than
    dropped.
    """
    if capacity is None or capacity.empty:
        return pd.DataFrame()
    shifting_columns = [c for c in capacity.columns if c in SHIFTING_LABELS]
    vre_columns = [c for c in capacity.columns if c in VRE_LABELS]
    firm_columns = [c for c in capacity.columns
                    if c not in SHIFTING_LABELS and c not in VRE_LABELS]
    return pd.DataFrame({
        "firm_GW": capacity[firm_columns].sum(axis=1) if firm_columns else 0.0,
        "shifting_GW": capacity[shifting_columns].sum(axis=1) if shifting_columns else 0.0,
        "vre_GW": capacity[vre_columns].sum(axis=1) if vre_columns else 0.0,
    }, index=capacity.index)


def potential_vre_share(capacity_factors: pd.DataFrame, demand: pd.DataFrame) -> pd.Series:
    """Wind and solar energy at their own capacity factors, over annual demand.

    Every term is already in the report and the product is never taken, so a
    reader cannot tell an area short of energy from one whose problem is only
    timing. Above 100% the area could in principle make its whole year's
    electricity from wind and sun, and what it lacks is the hour-by-hour match.
    """
    if capacity_factors is None or capacity_factors.empty or demand is None or demand.empty:
        return pd.Series(dtype="float64")
    energy = capacity_factors.assign(
        TWh=capacity_factors["capacity_GW"] * capacity_factors["cf"] * HOURS_PER_YEAR / 1000.0
    ).groupby("area", observed=True)["TWh"].sum()
    annual = demand.set_index("area")["mean"]
    shared = energy.index.intersection(annual.index)
    share = 100.0 * energy.loc[shared] / annual.loc[shared]
    share = share.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
    # The system's own share, from the totals rather than an average of the
    # parts: a mean of percentages would weight Latvia like Germany.
    if len(shared) and float(annual.loc[shared].sum()) > 0:
        share["system"] = 100.0 * float(energy.loc[shared].sum()) / float(annual.loc[shared].sum())
    return share


def storage_energy_from_ratio(workbook: Workbook, zones: bool) -> Tuple[pd.DataFrame, Dict]:
    """Energy capacity of the storages whose size is written as a ratio.

    ``p_gnu_io.upperLimitCapacityRatio`` is v_state units per MW of the unit's
    capacity, so where ``energyStoredPerUnitOfState`` is 1 -- which every
    storage node in the shipped scenarios sets -- v_state is MWh, the ratio is
    the storage's duration in hours, and energy is power times it.

    This is the alternative the report used to say did not exist. It looked at
    ``p_gn`` and ``p_unit`` for a second way to state a storage's size and,
    finding none, concluded there was none; the ratio was in ``p_gnu_io`` all
    along, on the input side of every discharge unit.

    The ratio is a per-grid constant rather than a per-area quantity -- one
    number for every battery in the build -- so the duration is reported once
    per grid and the energy per area is that duration times the area's power.
    """
    io = workbook.p_gnu_io
    facts: Dict = {"by_grid": {}, "total_TWh": 0.0, "unconvertible": []}
    needed = {"grid", "node", "capacity", "upperLimitCapacityRatio"}
    if io.empty or not needed <= set(io.columns):
        return pd.DataFrame(), facts

    active = col_or(io, "isActive", 1.0).fillna(1.0) == 1
    ratio = pd.to_numeric(io["upperLimitCapacityRatio"], errors="coerce")
    rows = io[active & ratio.notna() & (ratio > 0)].copy()
    if rows.empty:
        return pd.DataFrame(), facts
    rows["hours"] = ratio[rows.index]
    rows["power_MW"] = pd.to_numeric(rows["capacity"], errors="coerce").fillna(0.0)

    # v_state is only MWh when energyStoredPerUnitOfState says so. Where it is
    # absent or zero -- which this project reads as "not set" -- the ratio
    # cannot be turned into energy, and saying so is better than assuming 1.
    gn = workbook.p_gn
    factor = pd.Series(1.0, index=rows.index)
    if not gn.empty and {"grid", "node", "energyStoredPerUnitOfState"} <= set(gn.columns):
        lookup = (
            gn.assign(key=list(zip(gn["grid"].astype(str), gn["node"].astype(str))))
            .set_index("key")["energyStoredPerUnitOfState"]
        )
        lookup = pd.to_numeric(lookup, errors="coerce")
        lookup = lookup[~lookup.index.duplicated()]
        keys = list(zip(rows["grid"].astype(str), rows["node"].astype(str)))
        factor = pd.Series([lookup.get(k, np.nan) for k in keys], index=rows.index)

    convertible = factor.notna() & (factor > 0)
    facts["unconvertible"] = sorted(str(n) for n in rows.loc[~convertible, "node"])
    rows = rows[convertible]
    if rows.empty:
        return pd.DataFrame(), facts
    rows["MWh"] = rows["power_MW"] * rows["hours"] * factor[rows.index]
    rows["label"] = [storage_label(str(g)) for g in rows["grid"]]
    rows["area"] = [area_of(n, zones) for n in rows["node"]]

    for grid, part in rows.groupby(rows["grid"].astype(str), observed=True):
        hours = sorted({float(h) for h in part["hours"]})
        facts["by_grid"][grid] = {
            "hours": hours[0] if len(hours) == 1 else None,
            "hours_seen": hours,
            "power_GW": float(part["power_MW"].sum() * MW_TO_GW),
            "TWh": float(part["MWh"].sum() * MWH_TO_TWH),
            "nodes": int(len(part)),
        }
    facts["total_TWh"] = float(rows["MWh"].sum() * MWH_TO_TWH)
    return rows[["grid", "node", "label", "area", "power_MW", "hours", "MWh"]], facts


def explain_grids(columns: Sequence[str], ratio_facts: Optional[Dict]) -> str:
    """Define the raw identifiers a table uses as headers.

    ``to psClosed`` and ``to heatStorXL`` are GAMS set elements, not English.
    A reader who has not opened the workbook cannot know that one is pumped
    storage without inflow and the other a seasonal pit, and the difference
    between psOpen and psClosed is the whole Norwegian hydro fleet.

    The duration is derived rather than written down, so a scenario that
    changes a battery from two hours to four says so by itself.
    """
    durations = {grid: entry["hours"]
                 for grid, entry in (ratio_facts or {}).get("by_grid", {}).items()
                 if entry.get("hours")}
    parts = []
    for column in columns:
        grid = str(column)[3:] if str(column).startswith("to ") else str(column)
        hours = durations.get(grid)
        if grid in GRID_GLOSS:
            parts.append(f"`{grid}` is {GRID_GLOSS[grid]}")
        elif hours:
            parts.append(f"`{grid}` is a {_num(hours, 0)}-hour {storage_label(grid)}")
    if not parts:
        return ""
    return parts[0][0].upper() + parts[0][1:] + ("; " + "; ".join(parts[1:]) if parts[1:] else "") + "."


def duration_by_label(facts: Dict) -> Dict[str, float]:
    """``{'battery': 4.0}`` for the labels whose grids all share one duration.

    A label covering two grids of different durations gets no entry: the legend
    would then be claiming a number that is not true of half the bar.
    """
    by_label: Dict[str, set] = {}
    for grid, entry in facts.get("by_grid", {}).items():
        by_label.setdefault(storage_label(grid), set()).update(entry["hours_seen"])
    return {label: hours.pop() for label, hours in by_label.items() if len(hours) == 1}


def fuel_prices(workbook: Workbook) -> pd.DataFrame:
    """Per-fuel price, and whether it is the same in every zone."""
    gn = workbook.p_gn
    if gn.empty or "grid" not in gn.columns:
        return pd.DataFrame()
    priced = gn[col_or(gn, "usePrice", 0.0).fillna(0.0) == 1].copy()
    if priced.empty:
        return pd.DataFrame()
    priced["price"] = pd.to_numeric(col_or(priced, "price", np.nan), errors="coerce")
    out = priced.groupby("grid", observed=True)["price"].agg(
        price="median", distinct="nunique", nodes="size"
    ).reset_index()
    return out.sort_values("price")


def emission_factors(workbook: Workbook) -> pd.DataFrame:
    """Per-fuel emission intensity, collapsed over the zones that share it."""
    ne = workbook.n_emission
    if ne.empty or not {"node", "emission", "value"} <= set(ne.columns):
        return pd.DataFrame()
    work = ne.copy()
    work["fuel"] = [str(n).split("_", 1)[1] if "_" in str(n) else str(n) for n in work["node"]]
    return (
        work.groupby(["fuel", "emission"], observed=True)["value"]
        .agg(factor="median", distinct="nunique").reset_index().sort_values("factor", ascending=False)
    )


def co2_price(workbook: Workbook) -> Optional[float]:
    ep = workbook.emission_price
    if ep.empty or "value" not in ep.columns:
        return None
    vals = ep["value"].dropna()
    return float(vals.iloc[0]) if len(vals) else None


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


def investment_and_timing(workbook: Workbook) -> List[str]:
    """What lets the fleet change during a run, which this report does not follow."""
    def set_rows(frame: pd.DataFrame, column: str) -> int:
        if frame.empty or column not in frame.columns:
            return 0
        return int((pd.to_numeric(frame[column], errors="coerce").fillna(0) != 0).sum())

    found = []
    for frame, column, noun, what in (
            (workbook.p_gn, "maxInvest", "storage node", "may grow its storage"),
            (workbook.p_unit, "maxUnitCount", "unit", "may be invested in"),
            (workbook.p_gnn, "transferCapInvLimit", "corridor row", "may be invested in")):
        n = set_rows(frame, column)
        if n:
            found.append(f"{plural(n, noun)} {what} (`{column}`)")
    limits = workbook.availability_limits
    if not limits.empty:
        units = limits["unit"].nunique() if "unit" in limits.columns else len(limits)
        found.append(f"{plural(units, 'unit')} become available or unavailable during the run "
                     f"(`utAvailabilityLimits`)")
    return found


# ============================================================================
# Timeseries layer
# ============================================================================

@dataclass
class Timeseries:
    """Everything the GDX files contribute, already reduced to areas."""
    years: List[int] = field(default_factory=list)
    areas: List[str] = field(default_factory=list)
    hours_per_year: int = 0
    hourly: Dict[str, np.ndarray] = field(default_factory=dict)
    annual: pd.DataFrame = field(default_factory=pd.DataFrame)
    node_cf_mean: pd.DataFrame = field(default_factory=pd.DataFrame)
    storage_limit: pd.DataFrame = field(default_factory=pd.DataFrame)
    storage_limit_from: Optional[str] = None
    skipped: Optional[str] = None
    #: t labels per climate window: the build's window length in days times 24.
    #: ``hours_per_year`` is what the annual and hourly figures use -- the first
    #: 365 days of a longer window, so overlapping windows count each climate
    #: year once. The hydro checks run on the whole window.
    window_hours: int = 0
    #: Per-node hydro series over each whole window, for the hydro checks.
    hydro: Optional["HydroSeries"] = None
    #: carrier -> the nodes its demand series is non-zero on.
    demand_nodes: Dict[str, set] = field(default_factory=dict)
    #: Per-node EV series over each whole window, for the EV chapter and its check.
    ev: Optional["EVSeries"] = None
    #: Units whose consumption is in a demand series rather than among the consumers:
    #: the fixed EV chargers, once ``add_fixed_charging`` has put their draw in demand.
    units_in_demand: set = field(default_factory=set)

    @property
    def available(self) -> bool:
        return self.skipped is None and bool(self.years)


#: node -> area, filled once per run. Mapping is asked per GDX column, and there
#: are tens of thousands of columns across a sweep.
_AREA_CACHE: Dict[str, str] = {}


def open_gdx_backend():
    """(module, container) when GDX can be read here, else (None, reason).

    src/GDX_exchange.py imports gams.transfer at module scope, so a machine
    without gamsapi fails on the import rather than on a read -- which is why
    this import is here and not at the top of the file.
    """
    try:
        from src import GDX_exchange as gx
    except Exception as exc:
        return None, f"gamsapi is not importable ({type(exc).__name__})"
    try:
        container = gx.new_container()
    except Exception as exc:
        return None, f"no usable GAMS install ({type(exc).__name__}: {exc})"
    return (gx, container), None


def year_files(folder: Path, family: str) -> Dict[int, Path]:
    """{climate year: file} for one ts_* family, ignoring the forecast file."""
    found = {}
    for path in sorted(folder.glob(f"{family}_*.gdx")):
        stem = path.stem.rsplit("_", 1)[-1]
        if len(stem) == 4 and stem.isdigit():
            found[int(stem)] = path
    return found


def files_of_years(folder: Path, family: str, years: Sequence[int]) -> List[Path]:
    """The file each of ``years`` reads for one ts_* family, in their order.

    A year's own file where the family has one. A family that is the same every
    climate year is one file without a year in its name, and every year reads
    that. A path that does not exist stands for a year with neither.
    """
    own = year_files(folder, family)
    shared = folder / f"{family}.gdx"
    return [own.get(year, shared if shared.is_file() else folder / f"{family}_{year}.gdx")
            for year in years]


def _records(container, path: Optional[Path], parameter: str) -> Optional[pd.DataFrame]:
    """One file's records, or None.

    Existence is checked rather than caught: gams.transfer raises a bare
    Exception for a missing file, which cannot be told apart from a real read
    failure by catching a narrower type. A deterministic or single-climate-year
    build writes no forecast file at all, so a missing file is an ordinary
    state, not an error.
    """
    if path is None or not Path(path).is_file():
        return None
    try:
        container.read(str(path), [parameter])
    except Exception:
        return None
    records = None
    if parameter in container.data:
        found = container[parameter].records
        if found is not None and len(found):
            records = found.reset_index(drop=True)
        container.removeSymbols([parameter])
    return records


def data_length(folder: Path) -> Optional[int]:
    """Hours in a climate window: ``dataLength`` in the folder's scheduleInit.gms.

    The series are filled to it, because the records cannot say where their own
    range ends.
    """
    path = folder / "scheduleInit.gms"
    if not path.is_file():
        return None
    found = re.search(r"'dataLength'\)\s*=\s*(\d+)\s*;",
                      path.read_text(encoding="utf-8", errors="replace"))
    return int(found.group(1)) if found else None


def _collapse_to_areas(
    by_node: Optional[Tuple[List[str], np.ndarray]],
    areas: List[str],
    weight_by_node: Optional[Dict[str, float]] = None,
    sign: float = 1.0,
    ) -> Optional[np.ndarray]:
    """Per-node series, as ``values_over_t`` gives them, summed into an (hours x areas) array.

    `weight_by_node` turns a per-unit capacity factor into MW. A node with no
    weight contributes nothing, which is how a capacity-factor series for a node
    carrying no units of that flow is ignored rather than counted as 1 MW.
    """
    if by_node is None:
        return None
    names, matrix = by_node
    column_of = {area: i for i, area in enumerate(areas)}
    out = np.zeros((matrix.shape[0], len(areas)), dtype="float64")
    for j, node in enumerate(names):
        area = _AREA_CACHE.get(node)
        if area not in column_of:
            continue
        weight = 1.0 if weight_by_node is None else float(weight_by_node.get(node, 0.0))
        if weight:
            series = matrix[:, j]
            out[:, column_of[area]] += np.where(np.isnan(series), 0.0, series) * weight
    return out.astype("float32") * sign


@dataclass
class HydroSeries:
    """Per-node hydro series over each whole climate window.

    The rest of the timeseries layer collapses nodes into areas as it reads. The
    hydro checks cannot: a minimum binds one storage node, and two nodes summed
    can hold water neither of them has. Every array is (windows, hours), in the
    order of ``years``, float32, NaN where a window has no data for that node:
    no file, or a bound with no record of it.
    """
    years: List[int] = field(default_factory=list)
    hours: int = 0
    grid_of: Dict[str, str] = field(default_factory=dict)        # node -> grid, from ts_influx
    inflow: Dict[str, np.ndarray] = field(default_factory=dict)   # MWh/h
    upward: Dict[str, np.ndarray] = field(default_factory=dict)   # MWh, lowest forecast branch
    downward: Dict[str, np.ndarray] = field(default_factory=dict)  # MWh, 0 where none is written


@dataclass
class EVSeries:
    """Per EV node and per fleet charger, the series over each whole climate window.

    Kept per node rather than per area, like ``HydroSeries``: a fleet's battery
    binds one node, and two fleets added together can hold what neither has.
    Every array is (windows, hours) float32 in the order of ``years``, NaN where a
    window has no file.
    """
    years: List[int] = field(default_factory=list)
    hours: int = 0
    demand: Dict[str, np.ndarray] = field(default_factory=dict)     # node -> MWh/h the cars draw
    connected: Dict[str, np.ndarray] = field(default_factory=dict)  # unit -> share with a car


def _without_initial_step(records: pd.DataFrame) -> pd.DataFrame:
    """ts_node records without t000000, which is not an hour of the window.

    The build writes t000000 into ts_node as a copy of t000001, because Backbone
    reads a storage's starting state at that step. A mean over the records
    would count t000001 twice.
    """
    if "t" not in records.columns:
        return records
    return records[records["t"] != "t000000"]


def _stack_windows(
    per_window: Sequence[Optional[Tuple[List[str], np.ndarray]]],
    absent_node: float,
    ) -> Dict[str, np.ndarray]:
    """node -> (windows, hours) float32, one row per window in order.

    A window with no file stays NaN. A node missing from a window that does
    have a file is ``absent_node``: zero for inflow, which is what GAMS reads
    for a key with no record, and NaN for a storage bound, which cannot be read
    as a ceiling of zero.
    """
    present = [part for part in per_window if part is not None]
    if not present:
        return {}
    hours = max(matrix.shape[0] for _, matrix in present)
    nodes = sorted({node for names, _ in present for node in names})
    out = {node: np.full((len(per_window), hours), np.nan, dtype="float32") for node in nodes}
    for window, part in enumerate(per_window):
        if part is None:
            continue
        names, matrix = part
        length = matrix.shape[0]
        if not np.isnan(absent_node):
            for node in nodes:
                out[node][window, :length] = absent_node
        for column, node in enumerate(names):
            out[node][window, :length] = matrix[:, column]
    return out


def _read_storage_limit_series(
    gx, container, folder: Path, years: Sequence[int], t_labels: Sequence[str],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Per-node upward and downward limits for every climate window, hour by hour.

    ``_read_storage_limit`` reads one file for three aggregate measures. The
    hydro checks need the hours themselves, from the same window as the inflow
    they are set against, so this reads the file of every climate year on the
    lowest forecast branch, which is f00 there. Limits that are the same every
    year are one file, and it is read for each.
    """
    ordered = files_of_years(folder, "ts_node_hydro_storage_limits", years)
    if not any(path.is_file() for path in ordered):
        return {}, {}
    parts: Dict[str, List] = {"upwardLimit": [], "downwardLimit": []}

    def reduce_one(_gdx_file, records):
        usable = (records is not None and not records.empty
                  and "param_gnBoundaryTypes" in records.columns)
        if usable:
            records = _lowest_branch(records)
        for kind, collected in parts.items():
            part = records[records["param_gnBoundaryTypes"] == kind] if usable else None
            collected.append(gx.values_over_t(part, "node", t_labels))
        return None

    gx.read_gdx_parameter_over_files(
        ordered, "ts_node", reduce_one, container=container,
        progress_desc="ts_node_hydro_storage_limits" if sys.stdout.isatty() else None,
    )
    upward = _stack_windows(parts["upwardLimit"], absent_node=np.nan)
    downward = _stack_windows(parts["downwardLimit"], absent_node=np.nan)
    # A node bounded only from above has a floor of zero wherever it has a ceiling.
    for node, top in upward.items():
        floor = downward.get(node)
        if floor is None:
            floor = np.where(np.isnan(top), np.nan, 0.0)
        downward[node] = np.where(np.isnan(floor) & ~np.isnan(top), 0.0, floor).astype("float32")
    return upward, {n: a for n, a in downward.items() if n in upward}


def _lowest_branch(records: pd.DataFrame) -> pd.DataFrame:
    """The lowest forecast branch of a frame that carries ``f``: f00 in a per-year file."""
    if records is None or records.empty or "f" not in records.columns:
        return records
    branches = sorted(str(f) for f in records["f"].unique())
    if len(branches) == 1:
        return records
    return records[records["f"] == branches[0]]


def _read_ev_series(gx, container, folder: Path, years: Sequence[int],
                    t_labels: Sequence[str]) -> Optional[EVSeries]:
    """What the cars draw from each EV node, and each fleet charger's connected share.

    Every climate window whole, per node and per unit: the fleet check runs each
    fleet hour by hour through each window, as the hydro checks run a storage.
    None when the build writes no EV demand file.
    """
    if not year_files(folder, EV_DEMAND_FAMILY) or not years:
        return None

    def collect(family: str, parameter: str, index: str) -> Dict[str, np.ndarray]:
        available = year_files(folder, family)
        if not available:
            return {}
        ordered = [available.get(y, folder / f"{family}_{y}.gdx") for y in years]
        parts: List[Optional[Tuple[List[str], np.ndarray]]] = []

        def reduce_one(_gdx_file, records):
            records = _lowest_branch(records)
            if records is not None and "param_unit" in records.columns:
                records = records[records["param_unit"] == "availability"]
            parts.append(gx.values_over_t(records, index, t_labels))
            return None

        gx.read_gdx_parameter_over_files(
            ordered, parameter, reduce_one, container=container,
            progress_desc=family if sys.stdout.isatty() else None)
        return _stack_windows(parts, absent_node=0.0)

    # Demand is stored negative, the way Backbone consumes it.
    demand = {node: -array for node, array in collect(EV_DEMAND_FAMILY, "ts_influx", "node").items()}
    if not demand:
        return None
    return EVSeries(years=list(years), hours=len(t_labels), demand=demand,
                    connected=collect(EV_CONNECTED_FAMILY, "ts_unit", "unit"))


def _vre_capacity_by_node(workbook: Workbook) -> Dict[str, Dict[str, float]]:
    """{flow: {node: MW}} -- what a capacity factor has to be multiplied by."""
    io, fu = workbook.p_gnu_io, workbook.flow_unit
    if io.empty or fu.empty or not {"flow", "unit"} <= set(fu.columns):
        return {}
    active = col_or(io, "isActive", 1.0).fillna(1.0) == 1
    outputs = io[active & (io["input_output"].astype(str) == "output")]
    joined = outputs.merge(fu, on="unit", how="inner")
    if joined.empty:
        return {}
    joined["capacity"] = pd.to_numeric(joined["capacity"], errors="coerce").fillna(0.0)
    grouped = joined.groupby(["flow", "node"], observed=True)["capacity"].sum()
    out: Dict[str, Dict[str, float]] = {}
    for (flow, node), mw in grouped.items():
        out.setdefault(str(flow), {})[str(node)] = float(mw)
    return out


def read_timeseries(folder: Path, workbook: Workbook, zones: bool) -> Timeseries:
    """Read every per-year GDX family, reducing each file as it is read.

    One family at a time, all of its climate years on one container, through
    ``GDX_exchange.read_gdx_parameter_over_files``. Building a container binds
    gams.transfer to a GAMS install, and that binding -- not the GDX parse -- is
    what a read costs, which is why the write path already builds one per write
    and why this must not build one per file.

    Per-node rows, about 200k per file, are collapsed to per-area hours inside
    the loop and never accumulate. What is kept is one hourly column per area
    per family: the input the net-load curve needs, and the thing the annual
    figures are derived from, so the files are read once and not once per
    question.
    """
    backend, reason = open_gdx_backend()
    if backend is None:
        return Timeseries(skipped=reason)
    gx, container = backend
    gdx_folder = timeseries_folder(folder)

    years = sorted(set().union(*(
        set(year_files(gdx_folder, family)) for family in DEMAND_FAMILY.values()
    )) if DEMAND_FAMILY else set())
    if not years:
        return Timeseries(skipped="no per-climate-year ts_influx GDX file in this folder's "
                                  "timeseries/")
    window = data_length(folder)
    if not window:
        return Timeseries(years=years, skipped="scheduleInit.gms gives no `dataLength`, so "
                                               "the length of a climate window is unknown")
    if window < HOURS_PER_YEAR:
        return Timeseries(
            years=years, window_hours=window,
            skipped=(f"its climate windows are {window / 24:,.4g} days, shorter than a "
                     f"year, so they cover only part of the seasons and no annual "
                     f"figure can be made from them"),
        )
    t_labels = t_range(window)

    # Areas come from the nodes the workbook declares, so a node appearing only
    # in a GDX cannot silently invent a column.
    _AREA_CACHE.clear()
    _AREA_CACHE.update({str(n): area_of(str(n), zones) for n in workbook.nodes})
    areas = sorted(set(_AREA_CACHE.values()))
    vre_capacity = _vre_capacity_by_node(workbook)

    hourly_parts: Dict[str, List[Optional[np.ndarray]]] = {}
    cf_seen: Dict[Tuple[str, str], List[float]] = {}
    annual_parts: List[pd.DataFrame] = []
    hours = 0
    node_parts: List[Optional[Tuple[List[str], np.ndarray]]] = []
    grid_of: Dict[str, str] = {}
    demand_nodes: Dict[str, set] = {}

    def sweep(key, family, parameter, sign=1.0, weights=None, flow=None, keep_nodes=False):
        """One family, every climate year, reduced per file.

        A window longer than a year is cut to its first 365 days for everything
        but the hydro checks: the build starts a window in every climate year,
        so the rest of a long window is the next windows' start, and keeping it
        would count those hours again. ``keep_nodes`` keeps the per-node hours,
        whole, for the one family the hydro checks need them from -- without a
        second read of it.
        """
        nonlocal hours
        available = year_files(gdx_folder, family)
        if not available:
            return
        # A year with no file of this family still takes a slot, so a family
        # that starts late cannot shift every later year out of step with the
        # others. A path that does not exist yields an empty frame.
        ordered = [available.get(y, gdx_folder / f"{family}_{y}.gdx") for y in years]
        frames: List[Optional[np.ndarray]] = []

        def reduce_one(gdx_file, records):
            by_node = gx.values_over_t(records, "node", t_labels)
            array = _collapse_to_areas(by_node, areas, weight_by_node=weights, sign=sign)
            if array is not None:
                array = array[:HOURS_PER_YEAR]
            if key.startswith("demand_") and by_node is not None:
                names, matrix = by_node
                live = np.nansum(np.abs(matrix), axis=0) > 0
                demand_nodes.setdefault(key[len("demand_"):], set()).update(
                    name for name, on in zip(names, live) if on)
            frames.append(array)
            if keep_nodes:
                node_parts.append(by_node)
                if by_node is not None and "grid" in records.columns:
                    pairs = records[["grid", "node"]].drop_duplicates()
                    grid_of.update(zip(pairs["node"].astype(str), pairs["grid"].astype(str)))
            if flow is not None and by_node is not None:
                names, matrix = by_node
                for node, mean_cf in zip(names, np.nanmean(matrix[:HOURS_PER_YEAR], axis=0)):
                    cf_seen.setdefault((flow, node), []).append(float(mean_cf))
            if array is None:
                return None
            year = int(Path(gdx_file).stem.rsplit("_", 1)[-1])
            return pd.DataFrame({
                "key": key, "area": areas, "year": year,
                "TWh": array.sum(axis=0, dtype="float64") * MWH_TO_TWH * annualise(array.shape[0]),
            })

        annual = gx.read_gdx_parameter_over_files(
            ordered, parameter, reduce_one,
            container=container,
            progress_desc=family if sys.stdout.isatty() else None,
        )
        if not annual.empty:
            annual_parts.append(annual)
        hourly_parts.setdefault(key, []).extend(frames)
        for array in frames:
            if array is not None:
                hours = max(hours, array.shape[0])

    for carrier, family in DEMAND_FAMILY.items():
        # Demand is stored negative, the way Backbone consumes it.
        sweep(f"demand_{carrier}", family, "ts_influx", sign=-1.0)
    sweep("inflow_hydro", "ts_influx_hydro", "ts_influx", keep_nodes=True)
    for flow, (family, _) in VRE_FAMILIES.items():
        sweep(f"vre_{flow}", family, "ts_cf",
              weights=vre_capacity.get(flow, {}), flow=flow)

    hourly = _stack(hourly_parts, len(areas), hours)
    _combine_vre(hourly)

    annual = pd.concat(annual_parts, ignore_index=True) if annual_parts else pd.DataFrame()
    annual = _add_vre_annual(annual, hourly, areas, years, hours)

    cf_rows = [
        {"flow": flow, "node": node, "cf": float(np.mean(values))}
        for (flow, node), values in cf_seen.items()
    ]
    storage_limit, storage_limit_from = _read_storage_limit(container, gdx_folder)

    hydro = None
    inflow = _stack_windows(node_parts, absent_node=0.0)
    if inflow:
        upward, downward = _read_storage_limit_series(gx, container, gdx_folder, years, t_labels)
        hydro = HydroSeries(years=list(years), hours=window, grid_of=grid_of,
                            inflow=inflow, upward=upward, downward=downward)

    timeseries = Timeseries(
        years=years,
        areas=areas,
        hours_per_year=hours,
        hourly=hourly,
        annual=annual,
        node_cf_mean=pd.DataFrame(cf_rows),
        storage_limit=storage_limit,
        storage_limit_from=storage_limit_from,
        window_hours=window,
        hydro=hydro,
        demand_nodes=demand_nodes,
        ev=_read_ev_series(gx, container, gdx_folder, years, t_labels),
    )
    add_fixed_charging(timeseries, workbook, zones)
    return timeseries


def _combine_vre(hourly: Dict[str, np.ndarray]) -> None:
    """Wind and solar summed into the one series the net-load curve subtracts."""
    parts = [hourly.pop(f"vre_{flow}") for flow in VRE_FAMILIES if f"vre_{flow}" in hourly]
    if parts:
        total = parts[0].copy()
        for part in parts[1:]:
            total += part
        hourly["vre"] = total


def _add_vre_annual(annual, hourly, areas, years, hours) -> pd.DataFrame:
    """The combined VRE series needs its own annual rows; its parts had theirs."""
    if "vre" not in hourly or not hours:
        return annual[annual["key"].isin(
            {"demand_elec", "demand_dheat", "inflow_hydro"}
        )] if not annual.empty else annual
    rows = []
    for index, year in enumerate(years):
        block = hourly["vre"][index * hours:(index + 1) * hours, :]
        if not block.size:
            continue
        for area, value in zip(areas, block.sum(axis=0) * MWH_TO_TWH * annualise(hours)):
            rows.append({"key": "vre", "area": area, "year": year, "TWh": float(value)})
    keep = annual[~annual["key"].astype(str).str.startswith("vre_")] if not annual.empty else annual
    return pd.concat([keep, pd.DataFrame(rows)], ignore_index=True)


def _stack(stacks, n_areas: int, hours: int) -> Dict[str, np.ndarray]:
    """Years into one array per family, a missing year filled with zeros.

    A family present for some climate years and absent for others would
    otherwise shift every later year's hours out of step with the other
    families, and nothing downstream could detect it.
    """
    out = {}
    for key, per_year in stacks.items():
        if not any(a is not None for a in per_year):
            continue
        filled = []
        for arr in per_year:
            if arr is None:
                filled.append(np.zeros((hours, n_areas), dtype="float32"))
            elif arr.shape[0] < hours:
                filled.append(np.pad(arr, ((0, hours - arr.shape[0]), (0, 0))))
            else:
                filled.append(arr[:hours, :])
        out[key] = np.vstack(filled)
    return out


def _read_storage_limit(container, folder: Path) -> Tuple[pd.DataFrame, Optional[str]]:
    """How much energy each seasonally-bounded node can actually move.

    Three measures per (grid, node), because a reservoir whose bounds are a
    season-long shape has no single size:

      nameplate_MWh        max(upwardLimit)        -- the physical reservoir
      usable_mean_MWh      mean(up - down)         -- the room on an average hour
      usable_envelope_MWh  max(up) - min(down)     -- the widest swing the year allows

    Reading only the ceiling, and only its annual maximum, made the twelve
    seasonal nodes hold 149 TWh when the mean usable volume is 70. Both are
    true statements about the same data and only one of them is a storage size.

    One file and one forecast branch. The aggregates above agree across climate
    years and across forecast branches to within 0.01%, which is the checkable
    version of the claim this docstring used to make; the hourly values do not,
    differing by up to 113 GWh, so the branches are never blended. The forecast
    file is tried first because it is one file rather than 35 -- it carries
    the forecast branches and no f00, while a per-year file carries f00 alone,
    so the lowest label present is the branch either way. Limits that are the
    same every year are one file with no year in its name, f00 alone.
    """
    candidates = [folder / "ts_node_hydro_storage_limits_forecasts.gdx",
                  folder / "ts_node_hydro_storage_limits.gdx"]
    per_year = year_files(folder, "ts_node_hydro_storage_limits")
    if per_year:
        candidates.append(per_year[min(per_year)])
    for path in candidates:
        records = _records(container, path, "ts_node")
        if records is None or records.empty:
            continue
        if "param_gnBoundaryTypes" not in records.columns:
            continue
        table, branch = _storage_limit_measures(records)
        if table.empty:
            continue
        return table, f"{path.name}, branch {branch}" if branch else path.name
    return pd.DataFrame(), None


def _storage_limit_measures(records: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[str]]:
    """The three measures, from one ts_node frame, on one forecast branch.

    Split out from the read so the arithmetic can be tested without a GDX file.
    Every dimension column is cast to str first: gams.transfer returns
    categoricals, and a groupby over those builds the full cartesian product of
    grid and node -- which manufactures a psOpen row for every reservoir node
    and fills it with NaN.
    """
    work = _without_initial_step(records).copy()
    for column in ("grid", "node", "param_gnBoundaryTypes", "f"):
        if column in work.columns:
            work[column] = work[column].astype(str)

    branch = None
    if "f" in work.columns and len(work):
        branch = min(work["f"].unique())
        work = work[work["f"] == branch]

    work = work[work["param_gnBoundaryTypes"].isin(["upwardLimit", "downwardLimit"])]
    if work.empty or "upwardLimit" not in set(work["param_gnBoundaryTypes"]):
        return pd.DataFrame(), branch

    wide = work.pivot_table(
        index=["grid", "node", "t"], columns="param_gnBoundaryTypes",
        values="value", observed=True,
    ).reset_index()
    # A node bounded only from above has no floor, which is a zero floor.
    if "downwardLimit" not in wide.columns:
        wide["downwardLimit"] = 0.0
    wide["downwardLimit"] = wide["downwardLimit"].fillna(0.0)
    wide = wide[wide["upwardLimit"].notna()]
    if wide.empty:
        return pd.DataFrame(), branch

    wide["band"] = wide["upwardLimit"] - wide["downwardLimit"]
    grouped = wide.groupby(["grid", "node"], observed=True)
    table = pd.DataFrame({
        "nameplate_MWh": grouped["upwardLimit"].max(),
        "usable_mean_MWh": grouped["band"].mean(),
        "usable_envelope_MWh": grouped["upwardLimit"].max() - grouped["downwardLimit"].min(),
    }).reset_index()
    return table, branch


def roll_up_to_countries(timeseries: Timeseries) -> Timeseries:
    """The same series summed from bidding zones to countries.

    The GDX files are always read at zone level, because that is the finest
    grain the build writes and a country is exactly the sum of its zones. A
    country report rolls them up here rather than re-reading 35 climate years
    at the coarser grain, which also lets the maps stay per zone while the
    tables are per country.

    ``node_cf_mean``, ``storage_limit`` and ``hydro`` are keyed by node, not
    area, so they pass through untouched.
    """
    if not timeseries.areas:
        return timeseries
    countries = sorted({country_of(area) for area in timeseries.areas})
    index = {country: position for position, country in enumerate(countries)}

    hourly: Dict[str, np.ndarray] = {}
    for key, array in timeseries.hourly.items():
        rolled = np.zeros((array.shape[0], len(countries)), dtype=array.dtype)
        for column, area in enumerate(timeseries.areas):
            rolled[:, index[country_of(area)]] += array[:, column]
        hourly[key] = rolled

    annual = timeseries.annual
    if not annual.empty:
        annual = (annual.assign(area=[country_of(a) for a in annual["area"]])
                  .groupby(["key", "area", "year"], observed=True)["TWh"]
                  .sum().reset_index())

    return replace(timeseries, areas=countries, hourly=hourly, annual=annual)


def _hourly_balance(timeseries: Timeseries, subtract: Sequence[str]) -> Dict[str, np.ndarray]:
    """Electricity demand less the named hourly series, per area."""
    demand = timeseries.hourly.get("demand_elec")
    if demand is None:
        return {}
    net = demand
    for key in subtract:
        part = timeseries.hourly.get(key)
        if part is not None:
            net = net - part
    return {area: net[:, i] for i, area in enumerate(timeseries.areas)}


def netload_by_area(timeseries: Timeseries) -> Dict[str, np.ndarray]:
    """Demand minus wind and solar, per area, every climate year pooled.

    Hydro is not subtracted: reservoir hydro is dispatchable, so subtracting it
    would answer a different question than what firm capacity has to cover.
    """
    return _hourly_balance(timeseries, ("vre",))


def capacity_weighted_cf(timeseries: Timeseries, workbook: Workbook, zones: bool) -> pd.DataFrame:
    """Per-area capacity factor, weighted by each node's own installed capacity.

    An unweighted mean over a country's zones would let a 200 MW zone move the
    answer as much as a 12 GW one.
    """
    if timeseries.node_cf_mean.empty:
        return pd.DataFrame()
    capacity = _vre_capacity_by_node(workbook)
    rows = []
    for flow, group in timeseries.node_cf_mean.groupby("flow", observed=True):
        weights = capacity.get(str(flow), {})
        work = group.assign(
            area=[area_of(n, zones) for n in group["node"]],
            mw=[weights.get(str(n), 0.0) for n in group["node"]],
        )
        work = work[work["mw"] > 0]
        if work.empty:
            continue
        for area, part in work.groupby("area", observed=True):
            rows.append({
                "flow": str(flow),
                "area": area,
                "cf": float(np.average(part["cf"], weights=part["mw"])),
                "capacity_GW": float(part["mw"].sum() * MW_TO_GW),
            })
    return pd.DataFrame(rows)


def annual_range(timeseries: Timeseries, key: str) -> pd.DataFrame:
    """Per-area mean, minimum and maximum over the climate years, with the years."""
    if timeseries.annual.empty:
        return pd.DataFrame()
    part = timeseries.annual[timeseries.annual["key"] == key]
    if part.empty:
        return pd.DataFrame()
    rows = []
    for area, group in part.groupby("area", observed=True):
        if group["TWh"].abs().sum() == 0:
            continue
        low = group.loc[group["TWh"].idxmin()]
        high = group.loc[group["TWh"].idxmax()]
        rows.append({
            "area": area,
            "mean": float(group["TWh"].mean()),
            "min": float(low["TWh"]), "min_year": int(low["year"]),
            "max": float(high["TWh"]), "max_year": int(high["year"]),
        })
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


# ============================================================================
# Hydro
# ============================================================================

#: Row order for the hydro table, and nothing more: which grids are hydro is
#: read from the data, and a grid not named here follows these rather than
#: vanishing.
HYDRO_TYPE_ORDER = ("reservoir", "ror", "psOpen", "psClosed")

HOURS_PER_WEEK = 168

#: A storage node is close to its floor when it holds less than this many hours of its
#: own minimum-generation draw above it. A starting value to iterate on, with an
#: upper limit: the smallest run-of-river pond in the shipped scenarios holds
#: 18.8 hours of its draw in all, so a margin above that flags it in every
#: window whatever the water does.
MIN_GEN_MARGIN_HOURS = 12.0

#: Hours inside that margin, in any one window, before a storage node is worth watching.
MIN_GEN_WATCH_HOURS = 2


def hydro_grids(workbook: Workbook, inflow_grids: set) -> set:
    """The grids the hydro section reports: natural inflow, and pumped storage without it.

    Inflow is read from the data. Closed-loop pumped storage has none by
    definition, so it is found the way the storage tables find it, by the name
    of its grid.
    """
    pumped = {g for g in state_grids(workbook) if storage_label(g) == "pumped storage"}
    return set(inflow_grids) | pumped


def hydro_generation_by_node(workbook: Workbook, grids: set) -> pd.DataFrame:
    """Per hydro storage node: the minimum and the maximum its turbines generate.

    A turbine draws on the storage on its input row and generates on its output
    row. ``min_gen_MW`` is the ``minGen`` on those output rows and ``max_gen_MW``
    their capacity times the unit's ``availability``, both in MW of what the
    turbines make. ``timeseries_availability`` marks a storage node with a turbine that
    takes its availability from a timeseries, which this report does not read.
    A unit drawing on two storage nodes is counted on the first.
    """
    columns = ["node", "min_gen_MW", "max_gen_MW", "output_MW", "timeseries_availability"]
    io = workbook.p_gnu_io
    if io.empty or not {"grid", "node", "unit", "input_output"} <= set(io.columns):
        return pd.DataFrame(columns=columns)
    io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1].copy()
    for c in ("grid", "node", "unit", "input_output"):
        io[c] = io[c].astype(str)
    draws = io[(io["input_output"] == "input") & io["grid"].isin(set(grids))]
    if draws.empty:
        return pd.DataFrame(columns=columns)
    storage_of = draws.groupby("unit")["node"].agg(lambda s: sorted(set(s))[0]).to_dict()
    availability, _ = _unit_numbers(workbook)
    unit = workbook.p_unit
    from_series = set()
    if not unit.empty and "useTimeseriesAvailability" in unit.columns:
        flag = pd.to_numeric(unit["useTimeseriesAvailability"], errors="coerce").fillna(0) == 1
        from_series = set(unit.loc[flag, "unit"].astype(str))

    outputs = io[(io["input_output"] == "output") & io["unit"].isin(storage_of)
                 & ~io["grid"].isin(set(grids))]
    if outputs.empty:
        return pd.DataFrame(columns=columns)
    capacity = pd.to_numeric(outputs["capacity"], errors="coerce").fillna(0.0)
    min_gen = pd.to_numeric(col_or(outputs, "minGen", 0.0), errors="coerce").fillna(0.0)
    units = outputs["unit"]
    rows = pd.DataFrame({
        "node": [storage_of[u] for u in units],
        "min_gen_MW": min_gen.to_numpy(),
        "max_gen_MW": capacity.to_numpy() * np.array([availability.get(u, 0.0) for u in units]),
        "output_MW": capacity.to_numpy(),
        "timeseries_availability": [u in from_series for u in units],
    })
    return (rows.groupby("node", observed=True)
            .agg(min_gen_MW=("min_gen_MW", "sum"), max_gen_MW=("max_gen_MW", "sum"),
                 output_MW=("output_MW", "sum"),
                 timeseries_availability=("timeseries_availability", "any"))
            .reset_index())


def _sum_series(arrays: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """Node series added hour by hour; an hour is NaN only where every node's is."""
    if not arrays:
        return None
    stack = np.stack([np.asarray(a, dtype="float64") for a in arrays])
    total = np.nansum(stack, axis=0)
    total[np.all(np.isnan(stack), axis=0)] = np.nan
    return total


def hydro_characteristics(
    workbook: Workbook,
    inventory: Optional["StorageInventory"],
    timeseries: Timeseries,
    zones: bool,
    grids: set,
    ) -> pd.DataFrame:
    """Storage, turbine, generation limits, pump and inflow per area and hydro type.

    One row per (area, type) that has anything, so an area without hydro is
    silent. A country's inflow is its zones' series added hour by hour.
    """
    columns = ["area", "grid", "storage_MWh", "turbine_MW", "min_gen_MW", "max_gen_MW",
               "output_MW", "timeseries_availability", "pump_MW", "inflow_MWh_yr", "flh",
               "storage_weeks"]
    grids = set(grids)
    turbine = storage_side_power_by_node(workbook, grids, "input")
    pump = storage_side_power_by_node(workbook, grids, "output")
    generation = hydro_generation_by_node(workbook, grids).set_index("node")
    by_node = inventory.by_node if inventory is not None else pd.DataFrame()
    storage = (by_node[by_node["grid"].astype(str).isin(grids)]
               if len(by_node) and "usable_mean_MWh" in by_node.columns else pd.DataFrame())
    hydro = timeseries.hydro

    def per_node(frame: pd.DataFrame, column: str) -> Dict[str, float]:
        if not len(frame):
            return {}
        return dict(zip(frame["node"].astype(str), pd.to_numeric(frame[column], errors="coerce")))

    node_grid: Dict[str, str] = {}
    for frame in (turbine, pump, storage):
        if len(frame):
            node_grid.update(zip(frame["node"].astype(str), frame["grid"].astype(str)))
    if hydro is not None:
        node_grid.update({n: g for n, g in hydro.grid_of.items() if g in grids})
    turbine_mw, pump_mw = per_node(turbine, "power_MW"), per_node(pump, "power_MW")
    storage_mwh = per_node(storage, "usable_mean_MWh")

    members: Dict[Tuple[str, str], List[str]] = {}
    for node, grid in node_grid.items():
        members.setdefault((area_of(node, zones), grid), []).append(node)

    rows = []
    for (area, grid), nodes in members.items():
        sizes = [storage_mwh[n] for n in nodes if np.isfinite(storage_mwh.get(n, np.nan))]
        stored = float(sum(sizes)) if sizes else np.nan
        turbines = float(sum(turbine_mw.get(n, 0.0) for n in nodes))
        pumps = float(sum(pump_mw.get(n, 0.0) for n in nodes))
        made = generation.loc[generation.index.intersection(nodes)]
        inflow_yr = flh = weeks = np.nan
        if hydro is not None:
            series = _sum_series([hydro.inflow[n] for n in nodes if n in hydro.inflow])
            finite = series is not None and bool(np.isfinite(series).any())
            mean_hour = float(np.nanmean(series)) if finite else 0.0
            inflow_yr = mean_hour * HOURS_PER_YEAR
            if mean_hour > 0:
                flh = inflow_yr / turbines if turbines > 0 else np.nan
                weeks = stored / (mean_hour * HOURS_PER_WEEK) if np.isfinite(stored) else np.nan
            else:
                flh = 0.0
        if not (turbines or pumps or (np.isfinite(stored) and stored)
                or (np.isfinite(inflow_yr) and inflow_yr)):
            continue
        rows.append(dict(area=area, grid=grid, storage_MWh=stored, turbine_MW=turbines,
                         min_gen_MW=float(made["min_gen_MW"].sum()),
                         max_gen_MW=float(made["max_gen_MW"].sum()),
                         output_MW=float(made["output_MW"].sum()),
                         timeseries_availability=bool(made["timeseries_availability"].any()),
                         pump_MW=pumps, inflow_MWh_yr=inflow_yr, flh=flh, storage_weeks=weeks))
    if not rows:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(rows, columns=columns)
    order = {g: i for i, g in enumerate(HYDRO_TYPE_ORDER)}
    table["_order"] = [order.get(g, len(order)) for g in table["grid"]]
    return (table.sort_values(["area", "_order", "grid"]).drop(columns="_order")
            .reset_index(drop=True))


def run_storage(inflow, upward, downward, outflow, margin=None) -> Dict[str, np.ndarray]:
    """A storage node run hour by hour, each climate window on its own.

    ``inflow``, ``upward`` and ``downward`` are (windows, hours, nodes) in MWh
    per hour and MWh, and a constant bound may be anything that broadcasts to
    that; ``outflow`` and ``margin`` are per node. Each window is its own run
    because each climate window is its own run.

    Every hour the storage takes its inflow and gives its outflow. What rises
    above the ceiling is counted and spilled; what falls below the floor is
    counted and made good, so one short hour is not charged again in every hour
    after it. Both sides are kept because the two hydro checks ask opposite
    questions of the same arithmetic: with the minimum as the outflow, a
    shortfall is water the minimum cannot have; with everything turbines and
    spill can pass as the outflow, an overflow is water that cannot leave.

    The start is the middle of the first hour's range. Backbone starts
    elsewhere: a psOpen or reservoir storage at its ``relative`` share of the band
    on the starting date, any other storage at its ``reference``.

    An hour with a NaN in any input is not run, which keeps a missing climate
    year, or the hours past the end of a shorter window, out of the counts.

    Returns (windows, nodes) arrays: ``hours_run``, ``below_hours``,
    ``below_MWh``, ``above_hours``, ``above_MWh``, ``near_floor_hours`` (hours
    at most ``margin`` above the floor and not below it), and the closest the
    storage came to each bound, ``floor_gap`` and ``ceiling_gap`` -- negative when
    it crossed, NaN when nothing ran.
    """
    inflow = np.asarray(inflow, dtype="float32")
    windows, hours, nodes = inflow.shape
    upward = np.broadcast_to(np.asarray(upward, dtype="float32"), inflow.shape)
    downward = np.broadcast_to(np.asarray(downward, dtype="float32"), inflow.shape)
    pairs = (windows, nodes)
    outflow = np.broadcast_to(np.asarray(outflow, dtype="float64"), pairs)
    margin = np.broadcast_to(np.asarray(0.0 if margin is None else margin, dtype="float64"), pairs)

    top0 = upward[:, 0, :].astype("float64")
    bottom0 = downward[:, 0, :].astype("float64")
    with np.errstate(invalid="ignore"):
        level = np.where(np.isfinite(top0) & np.isfinite(bottom0), (top0 + bottom0) / 2.0,
                         np.where(np.isfinite(bottom0), bottom0,
                                  np.where(np.isfinite(top0), top0, 0.0)))

    counts = {k: np.zeros(pairs, dtype="int32")
              for k in ("hours_run", "below_hours", "above_hours", "near_floor_hours")}
    energy = {k: np.zeros(pairs) for k in ("below_MWh", "above_MWh")}
    floor_gap = np.full(pairs, np.inf)
    ceiling_gap = np.full(pairs, np.inf)

    with np.errstate(invalid="ignore"):
        for t in range(hours):
            water = inflow[:, t, :].astype("float64")
            top = upward[:, t, :].astype("float64")
            bottom = downward[:, t, :].astype("float64")
            valid = ~(np.isnan(water) | np.isnan(top) | np.isnan(bottom))
            if not valid.any():
                continue
            moved = level + np.where(valid, water - outflow, 0.0)
            above = np.where(valid, moved - top, -np.inf)
            below = np.where(valid, bottom - moved, -np.inf)
            over, short = above > 0, below > 0
            counts["hours_run"] += valid
            counts["above_hours"] += over
            counts["below_hours"] += short
            energy["above_MWh"] += np.where(over, above, 0.0)
            energy["below_MWh"] += np.where(short, below, 0.0)
            # Headroom over the floor after the spill, which is what is left to use.
            floor = np.where(valid, np.minimum(moved, top) - bottom, np.inf)
            counts["near_floor_hours"] += valid & (floor >= 0) & (floor < margin)
            np.minimum(floor_gap, floor, out=floor_gap)
            np.minimum(ceiling_gap, np.where(valid, top - moved, np.inf), out=ceiling_gap)
            level = np.where(valid, np.minimum(np.maximum(moved, bottom), top), level)

    ran = counts["hours_run"] > 0
    return {**counts, **energy,
            "floor_gap": np.where(ran, floor_gap, np.nan),
            "ceiling_gap": np.where(ran, ceiling_gap, np.nan)}


def _unit_numbers(workbook: Workbook) -> Tuple[Dict[str, float], Dict[str, float]]:
    """``({unit: availability}, {unit: best efficiency})`` from ``p_unit``.

    An availability that is not written is zero, the way Backbone reads it:
    the unit is deactivated. The efficiency is the largest ``eff*`` column,
    which is the slope Backbone converts output to input with when no unit has
    an efficiency curve.
    """
    unit = workbook.p_unit
    if unit.empty or "unit" not in unit.columns:
        return {}, {}
    names = unit["unit"].astype(str)
    availability = pd.to_numeric(col_or(unit, "availability", 0.0), errors="coerce").fillna(0.0)
    eff_columns = [c for c in unit.columns if str(c).startswith("eff") and str(c)[3:].isdigit()]
    if eff_columns:
        effs = unit[eff_columns].apply(pd.to_numeric, errors="coerce")
        best = effs.where(effs > 0).max(axis=1)
    else:
        best = pd.Series(np.nan, index=unit.index)
    return dict(zip(names, availability.astype(float))), dict(zip(names, best.astype(float)))


def _boundary_sources(workbook: Workbook) -> Dict[str, Dict[str, Tuple[str, float]]]:
    """``{node: {kind: ("constant", value) | ("timeseries", nan)}}`` from the boundary sheet."""
    boundary = workbook.boundary
    out: Dict[str, Dict[str, Tuple[str, float]]] = {}
    if boundary.empty or not {"node", "param_gnBoundaryTypes"} <= set(boundary.columns):
        return out
    use_ts = col_or(boundary, "useTimeseries", 0.0).fillna(0.0) == 1
    constants = pd.to_numeric(col_or(boundary, "constant", np.nan), errors="coerce")
    for node, kind, ts, value in zip(boundary["node"].astype(str),
                                     boundary["param_gnBoundaryTypes"].astype(str),
                                     use_ts, constants):
        if ts:
            out.setdefault(node, {})[kind] = ("timeseries", np.nan)
        elif pd.notna(value):
            out.setdefault(node, {})[kind] = ("constant", float(value))
    return out


def hydro_minimums(workbook: Workbook, grids: set) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    """``(minimums the check can simulate, [(unit, why not)])`` for hydro ``minGen``.

    A ``minGen`` row in ``p_gnu_io`` is about hydro when its unit draws on a
    hydro storage node, or when the row itself sits on a hydro grid. A minimum on the
    output of a unit drawing on one storage node is simulated. Anything else is named
    with the reason, because a minimum the check misread would be a verdict
    about data it never understood.

    ``draw_MWh`` is the least water that meets the minimum: ``minGen`` through
    the unit's efficiency. ``deliverable_MW`` is the most the row can give,
    capacity times availability. ``minGen`` itself is not scaled by
    availability: Backbone holds the whole value in every step where
    availability is above zero.
    """
    columns = ["unit", "node", "grid", "minimum_MW", "draw_MWh", "deliverable_MW"]
    io = workbook.p_gnu_io
    if io.empty or "minGen" not in io.columns:
        return pd.DataFrame(columns=columns), []

    io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1].copy()
    for c in ("grid", "node", "unit", "input_output"):
        io[c] = io[c].astype(str)
    io["capacity"] = pd.to_numeric(io["capacity"], errors="coerce").fillna(0.0)
    io["minGen"] = pd.to_numeric(io["minGen"], errors="coerce").fillna(0.0)
    coeff = pd.to_numeric(col_or(io, "conversionCoeff", 1.0), errors="coerce").fillna(1.0)
    io["conversionCoeff"] = coeff.replace(0.0, 1.0)
    draws = io[(io["input_output"] == "input") & io["grid"].isin(grids)]
    draws_from = draws.groupby("unit")["node"].agg(lambda s: sorted(set(s))).to_dict()
    availability, efficiency = _unit_numbers(workbook)

    rows, skipped = [], []
    for row in io[io["minGen"] > 0].itertuples(index=False):
        unit = row.unit
        if unit not in draws_from and row.grid not in grids:
            continue
        if row.grid in grids:
            reason = "on its storage side"
        elif row.input_output != "output":
            reason = "on an input"
        elif len(draws_from[unit]) > 1:
            reason = (f"draws on {len(draws_from[unit])} different storage nodes "
                      f"({summarise(draws_from[unit])})")
        elif (io.loc[io["unit"] == unit, "conversionCoeff"] != 1.0).any():
            reason = "a conversionCoeff other than 1"
        elif not np.isfinite(efficiency.get(unit, np.nan)):
            reason = "no efficiency in `p_unit`"
        else:
            reason = None
        if reason:
            skipped.append((unit, reason))
            continue
        node = draws_from[unit][0]
        rows.append(dict(unit=unit, node=node,
                         grid=str(draws.loc[draws["node"] == node, "grid"].iloc[0]),
                         minimum_MW=row.minGen, draw_MWh=row.minGen / efficiency[unit],
                         deliverable_MW=row.capacity * availability.get(unit, 0.0)))
    return pd.DataFrame(rows, columns=columns), skipped


def _closest(gap: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per node, the smallest gap over all windows and which window it was in.

    A node that ran in no window gets NaN, and window 0 as a placeholder.
    """
    filled = np.where(np.isnan(gap), np.inf, gap)
    window = filled.argmin(axis=0)
    smallest = filled.min(axis=0)
    return np.where(np.isinf(smallest) & (smallest > 0), np.nan, smallest), window


@dataclass
class HydroChecks:
    """The two hydro checks, per bidding-zone storage node."""
    minimum: pd.DataFrame = field(default_factory=pd.DataFrame)
    overflow: pd.DataFrame = field(default_factory=pd.DataFrame)
    not_simulated: List[Tuple[str, str]] = field(default_factory=list)
    minimums: int = 0
    windows: int = 0
    window_hours: int = 0
    skipped: Optional[str] = None


def hydro_checks(workbook: Workbook, timeseries: Timeseries, grids: set) -> HydroChecks:
    """Minimum generation against inflow, and overflow of a full storage.

    Always per bidding-zone storage node, whatever level the report is written at: a
    minimum binds one storage node, and two added together can hold water
    neither of them has.
    """
    grids = set(grids)
    minimums, not_simulated = hydro_minimums(workbook, grids)
    result = HydroChecks(not_simulated=list(not_simulated),
                         minimums=len(minimums) + len(not_simulated))
    availability, _ = _unit_numbers(workbook)

    minimum = minimums.copy()
    if len(minimum):
        minimum["beyond_turbines"] = minimum["minimum_MW"] > minimum["deliverable_MW"] + 1e-6
        minimum = (minimum.groupby("node", sort=True)
                   .agg(units=("unit", lambda s: ", ".join(s)), grid=("grid", "first"),
                        minimum_MW=("minimum_MW", "sum"), draw_MWh=("draw_MWh", "sum"),
                        deliverable_MW=("deliverable_MW", "sum"),
                        beyond_turbines=("beyond_turbines", "any"))
                   .reset_index())

    hydro = timeseries.hydro
    if hydro is None or not hydro.inflow:
        result.skipped = timeseries.skipped or "no `ts_influx_hydro_<year>.gdx` file was read"
        result.minimum = minimum
        return result

    windows, hours = len(hydro.years), hydro.hours
    result.windows, result.window_hours = windows, hours
    shape = (windows, hours)
    bounds = _boundary_sources(workbook)
    no_file = np.isnan(next(iter(hydro.inflow.values())))

    def inflow_of(node: str) -> np.ndarray:
        series = hydro.inflow.get(node)
        return series if series is not None else np.where(no_file, np.nan, 0.0).astype("float32")

    def bound_of(node: str, kind: str) -> Optional[np.ndarray]:
        source = bounds.get(node, {}).get(kind)
        if source is None:
            return np.full(shape, np.inf if kind == "upwardLimit" else -np.inf, dtype="float32")
        how, value = source
        if how == "timeseries":
            return (hydro.upward if kind == "upwardLimit" else hydro.downward).get(node)
        return np.full(shape, value, dtype="float32")

    io = workbook.p_gnu_io
    io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1] if not io.empty else io

    def side_water(node: str, side: str) -> float:
        """Capacity times availability on the storage's own row, for one side."""
        if io.empty:
            return 0.0
        rows = io[(io["node"].astype(str) == node) & (io["input_output"].astype(str) == side)]
        capacity = pd.to_numeric(rows["capacity"], errors="coerce").fillna(0.0)
        return float(sum(c * availability.get(str(u), 0.0) for u, c in zip(rows["unit"], capacity)))

    def series_for(nodes: List[str]):
        usable, missing = [], []
        for node in nodes:
            top, bottom = bound_of(node, "upwardLimit"), bound_of(node, "downwardLimit")
            if top is None or bottom is None:
                missing.append(node)
            else:
                usable.append((node, top, bottom))
        return usable, missing

    years = np.asarray(hydro.years)

    # ---- minimum generation ------------------------------------------------
    if len(minimum):
        usable, missing = series_for(list(minimum["node"]))
        for node in missing:
            not_simulated.append((node, "claims a timeseries bound and no series was read"))
        result.not_simulated = list(not_simulated)
        minimum = minimum[minimum["node"].isin([n for n, _, _ in usable])].reset_index(drop=True)
    if len(minimum):
        names = list(minimum["node"])
        draw = minimum["draw_MWh"].to_numpy(dtype="float64")
        water = np.stack([inflow_of(n) for n in names], axis=2)
        top = np.stack([t for _, t, _ in usable], axis=2)
        bottom = np.stack([b for _, _, b in usable], axis=2)
        run = run_storage(water, top, bottom, draw, margin=draw * MIN_GEN_MARGIN_HOURS)
        pumps = np.array([side_water(n, "output") for n in names])
        with_pumps = run["below_hours"].copy()
        pumped = np.flatnonzero((run["below_hours"].sum(axis=0) > 0) & (pumps > 0))
        if len(pumped):
            again = run_storage(water[:, :, pumped] + pumps[pumped].astype("float32"),
                              top[:, :, pumped], bottom[:, :, pumped], draw[pumped])
            with_pumps[:, pumped] = again["below_hours"]
        closest, closest_window = _closest(run["floor_gap"])
        minimum["pump_MW"] = pumps
        minimum["windows_run"] = (run["hours_run"] > 0).sum(axis=0)
        minimum["windows_short"] = (run["below_hours"] > 0).sum(axis=0)
        minimum["short_hours"] = run["below_hours"].sum(axis=0)
        minimum["short_GWh"] = run["below_MWh"].sum(axis=0) / 1e3
        minimum["short_with_pumps"] = with_pumps.sum(axis=0)
        minimum["closest_MWh"] = closest
        minimum["closest_hours"] = closest / draw
        minimum["closest_year"] = years[closest_window]
        minimum["near_hours_worst"] = run["near_floor_hours"].max(axis=0)
        states = []
        for row in minimum.itertuples():
            if row.beyond_turbines or row.short_with_pumps > 0:
                states.append(CHECK_ACT)
            elif row.short_hours > 0 or row.near_hours_worst >= MIN_GEN_WATCH_HOURS:
                states.append(CHECK_WATCH)
            else:
                states.append(CHECK_OK)
        minimum["state"] = states
    result.minimum = minimum

    # ---- overflow ------------------------------------------------------------
    flowing = [n for n in sorted(hydro.inflow)
               if hydro.grid_of.get(n) in grids and np.nanmax(hydro.inflow[n], initial=0.0) > 0]
    usable, _ = series_for(flowing)
    usable = [(n, t, b) for n, t, b in usable if np.isfinite(t).any()]
    if usable:
        names = [n for n, _, _ in usable]

        def spill_of(node: str) -> float:
            how, value = bounds.get(node, {}).get("maxSpill", ("constant", 0.0))
            return max(value, 0.0) if how == "constant" else 0.0

        spill = np.array([spill_of(n) for n in names])
        turbines = np.array([side_water(n, "input") for n in names])
        water = np.stack([inflow_of(n) for n in names], axis=2)
        run = run_storage(water, np.stack([t for _, t, _ in usable], axis=2),
                        np.stack([b for _, _, b in usable], axis=2), turbines + spill)
        spare, tightest = _closest(run["ceiling_gap"])
        overflow = pd.DataFrame({
            "node": names,
            "grid": [hydro.grid_of.get(n) for n in names],
            "turbine_MW": turbines,
            "spill_MW": spill,
            "peak_inflow_MW": [float(np.nanmax(hydro.inflow[n], initial=0.0)) for n in names],
            "windows_run": (run["hours_run"] > 0).sum(axis=0),
            "windows_over": (run["above_hours"] > 0).sum(axis=0),
            "over_hours": run["above_hours"].sum(axis=0),
            "over_GWh": run["above_MWh"].sum(axis=0) / 1e3,
            "spare_MW": spare,
            "tightest_year": years[tightest],
        })
        overflow["state"] = np.where(overflow["over_hours"] > 0, CHECK_ACT, CHECK_OK)
        # Tightness relative to what the storage can release: in MW alone the
        # smallest storage would always look tightest.
        release = overflow["turbine_MW"] + overflow["spill_MW"]
        overflow["spare_share"] = np.where(release > 0, overflow["spare_MW"] / release, np.nan)
        result.overflow = overflow.sort_values("spare_share").reset_index(drop=True)
    return result


# ============================================================================
# Electric vehicles
# ============================================================================

@dataclass
class EVLayout:
    """The build's electric vehicles as its workbook writes them.

    ``nodes``: node, zone and kind -- a fleet where the node holds a state, the
    fixed share where it does not, so a renamed node keeps its kind. ``chargers``:
    every unit that fills an EV node, with its output capacity on that node, its
    constant availability, and whether an availability series replaces it.
    ``batteries``: each fleet's ceiling and floor in MWh where the workbook writes
    them as constants. ``giving_back``: units that draw from an EV node.
    """
    nodes: pd.DataFrame
    chargers: pd.DataFrame
    batteries: pd.DataFrame
    giving_back: pd.DataFrame

    def of(self, kind: str) -> List[str]:
        if self.nodes.empty:
            return []
        return sorted(self.nodes.loc[self.nodes["kind"] == kind, "node"])


def ev_layout(workbook: Workbook) -> EVLayout:
    """Every node on the EV grid, the units on it, and each fleet's battery."""
    layout = EVLayout(
        nodes=pd.DataFrame(columns=["node", "zone", "kind"]),
        chargers=pd.DataFrame(columns=["unit", "node", "kind", "capacity_MW", "availability",
                                       "series"]),
        batteries=pd.DataFrame(columns=["node", "ceiling_MWh", "floor_MWh", "bounds"]),
        giving_back=pd.DataFrame(columns=["unit", "node", "capacity_MW"]))
    gn = workbook.p_gn
    if gn.empty or not {"grid", "node"} <= set(gn.columns):
        return layout
    rows = gn[(gn["grid"].astype(str) == EV_GRID) & (col_or(gn, "isActive", 1.0).fillna(1.0) == 1)]
    if rows.empty:
        return layout
    held = pd.to_numeric(col_or(rows, "energyStoredPerUnitOfState", 0.0),
                         errors="coerce").fillna(0.0) > 0
    nodes = pd.DataFrame({"node": rows["node"].astype(str).to_numpy(),
                          "kind": np.where(held.to_numpy(), EV_FLEET, EV_FIXED)})
    nodes["zone"] = [zone_of(n) for n in nodes["node"]]
    layout.nodes = nodes
    kind_of = dict(zip(nodes["node"], nodes["kind"]))

    io = workbook.p_gnu_io
    if not io.empty and {"node", "unit", "input_output", "capacity"} <= set(io.columns):
        io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1]
        on = io[io["node"].astype(str).isin(kind_of)]
        side = on["input_output"].astype(str).to_numpy()
        unit_names = on["unit"].astype(str).to_numpy()
        node_names = on["node"].astype(str).to_numpy()
        capacity = pd.to_numeric(on["capacity"], errors="coerce").fillna(0.0).to_numpy("float64")
        availability, _ = _unit_numbers(workbook)
        p_unit = workbook.p_unit
        series = (set(p_unit.loc[pd.to_numeric(col_or(p_unit, "useTimeseriesAvailability", 0.0),
                                               errors="coerce").fillna(0.0) == 1, "unit"].astype(str))
                  if not p_unit.empty and "unit" in p_unit.columns else set())
        filling, drawing = side == "output", side == "input"
        layout.chargers = pd.DataFrame({
            "unit": unit_names[filling], "node": node_names[filling],
            "kind": [kind_of[n] for n in node_names[filling]],
            "capacity_MW": capacity[filling],
            # A unit p_unit does not list has no availability to read; its chargers'
            # capacity is all there is to go on.
            "availability": [availability.get(u, 1.0) for u in unit_names[filling]],
            "series": [u in series for u in unit_names[filling]],
        })
        layout.giving_back = pd.DataFrame({"unit": unit_names[drawing], "node": node_names[drawing],
                                           "capacity_MW": capacity[drawing]})

    bounds = _boundary_sources(workbook)
    batteries = []
    for node in layout.of(EV_FLEET):
        found = bounds.get(node, {})
        top, bottom = found.get("upwardLimit"), found.get("downwardLimit", ("constant", 0.0))
        constant = top is not None and top[0] == "constant" and bottom[0] == "constant"
        batteries.append({"node": node,
                          "ceiling_MWh": top[1] if constant else np.nan,
                          "floor_MWh": bottom[1] if constant else np.nan,
                          "bounds": "constant" if constant else
                          ("timeseries" if top is not None else "none")})
    layout.batteries = pd.DataFrame(batteries, columns=layout.batteries.columns)
    return layout


def add_fixed_charging(timeseries: Timeseries, workbook: Workbook, zones: bool) -> None:
    """Fixed EV charging into electricity demand: by the hour, and per area and year.

    A fixed node holds no state, so its chargers draw in each hour what its cars
    draw then, over the chargers' efficiency: demand as fixed as any ts_influx.
    A fleet charges when the run chooses, and its chargers stay consumers. Only
    where electricity demand is read as series. ``hourly[EV_FIXED_KEY]`` keeps
    what was added, and ``units_in_demand`` the chargers, which leave the
    consumers so that no megawatt is counted twice.
    """
    demand, ev = timeseries.hourly.get("demand_elec"), timeseries.ev
    if demand is None or ev is None:
        return
    layout = ev_layout(workbook)
    _, efficiency = _unit_numbers(workbook)
    hours, years = timeseries.hours_per_year, timeseries.years
    column_of = {area: i for i, area in enumerate(timeseries.areas)}
    added = np.zeros(demand.shape, dtype="float64")
    units: set = set()
    for node in layout.of(EV_FIXED):
        need = ev.demand.get(node)
        area = _AREA_CACHE.get(node) or area_of(node, zones)
        chargers = layout.chargers[layout.chargers["node"] == node]
        capacity = chargers["capacity_MW"].astype("float64").to_numpy()
        if (need is None or area not in column_of or not capacity.sum() > 0
                or need.shape[0] * hours != demand.shape[0]):
            continue
        # Backbone shares a node's load between its chargers, so their efficiency
        # counts in proportion to their capacity.
        effs = np.array([efficiency.get(str(u), np.nan) for u in chargers["unit"]])
        effs = np.where(np.isfinite(effs) & (effs > 0), effs, 1.0)
        draw = np.nan_to_num(need[:, :hours].astype("float64")) * capacity.sum() / (capacity @ effs)
        added[:, column_of[area]] += draw.reshape(-1)
        units.update(str(u) for u in chargers["unit"])
    if not units:
        return
    timeseries.hourly["demand_elec"] = (demand + added).astype("float32")
    timeseries.hourly[EV_FIXED_KEY] = added.astype("float32")
    timeseries.units_in_demand = units

    # The annual rows of the years read, which a missing demand file leaves out.
    per_year = added.reshape(len(years), hours, -1).sum(axis=1) * MWH_TO_TWH * annualise(hours)
    annual = timeseries.annual.copy()
    is_demand = annual["key"] == "demand_elec"
    read = set(annual.loc[is_demand, "year"])
    extra = {(area, year): float(per_year[k, column_of[area]])
             for k, year in enumerate(years) if year in read
             for area in timeseries.areas if per_year[k, column_of[area]]}
    annual.loc[is_demand, "TWh"] = [twh + extra.pop((area, year), 0.0) for area, year, twh in
                                    zip(annual.loc[is_demand, "area"], annual.loc[is_demand, "year"],
                                        annual.loc[is_demand, "TWh"])]
    if extra:
        annual = pd.concat([annual, pd.DataFrame(
            [{"key": "demand_elec", "area": a, "year": y, "TWh": v} for (a, y), v in extra.items()])],
            ignore_index=True)
    timeseries.annual = annual


def ev_charging(layout: EVLayout, series: EVSeries, node: str) -> np.ndarray:
    """(windows, hours) MWh/h the chargers of one EV node can put into it.

    Capacity times availability, or times the share with a car connected where a
    series replaces the availability. A charger that claims a series the build
    did not write gives nothing, as it would in Backbone.
    """
    total = np.zeros((len(series.years), series.hours), dtype="float64")
    chargers = layout.chargers
    for on_node, unit, capacity, availability, on_series in zip(
            chargers["node"], chargers["unit"], chargers["capacity_MW"],
            chargers["availability"], chargers["series"]):
        if str(on_node) != node:
            continue
        if on_series:
            share = series.connected.get(str(unit))
            if share is not None:
                total += float(capacity) * np.nan_to_num(share.astype("float64"))
        else:
            total += float(capacity) * float(availability)
    return total


@dataclass
class EVChecks:
    """Whether each EV node's chargers can serve its cars, per bidding-zone node."""
    fixed: pd.DataFrame = field(default_factory=pd.DataFrame)
    fleets: pd.DataFrame = field(default_factory=pd.DataFrame)
    not_simulated: List[Tuple[str, str]] = field(default_factory=list)
    windows: int = 0
    skipped: Optional[str] = None


def ev_checks(layout: EVLayout, series: Optional[EVSeries],
              skipped: Optional[str] = None) -> EVChecks:
    """Fixed charging against its chargers, and each fleet run through every window.

    A fixed node holds nothing, so its chargers must give in every hour what its
    cars draw in that hour. A fleet is run hour by hour as a storage that charges
    at full whenever a car is connected and gives the cars their driving: charging
    at full is the most a fleet can have in every hour, so a fleet that still falls
    below its floor is short whatever Backbone decides. Each window starts in the
    middle of the band, as the hydro checks do.
    """
    result = EVChecks()
    if layout.nodes.empty:
        return result
    if series is None or not series.demand:
        result.skipped = skipped or f"no `{EV_DEMAND_FAMILY}_<year>.gdx` file was read"
        return result
    result.windows = len(series.years)
    no_file = np.isnan(next(iter(series.demand.values())))

    rows = []
    for node in layout.of(EV_FIXED):
        need = series.demand.get(node)
        if need is None or not np.nanmax(need, initial=0.0) > 0:
            continue
        gives = ev_charging(layout, series, node)
        over = np.nan_to_num(need.astype("float64")) > gives + 1e-3
        rows.append({"node": node, "peak_MW": float(np.nanmax(need)),
                     "charger_MW": float(layout.chargers.loc[layout.chargers["node"] == node,
                                                             "capacity_MW"].sum()),
                     "hours_over": int(over.sum()),
                     "windows_over": int(over.any(axis=1).sum())})
    fixed = pd.DataFrame(rows, columns=["node", "peak_MW", "charger_MW", "hours_over",
                                        "windows_over"])
    fixed["state"] = np.where(fixed["hours_over"] > 0, CHECK_ACT, CHECK_OK)
    result.fixed = fixed

    names, inflow, tops, bottoms = [], [], [], []
    for battery in layout.batteries.itertuples():
        if battery.bounds != "constant" or not np.isfinite(battery.ceiling_MWh):
            result.not_simulated.append(
                (battery.node, "its bounds are a series this report does not read"
                 if battery.bounds == "timeseries" else "no upwardLimit is written"))
            continue
        driving = series.demand.get(battery.node)
        driving = (np.where(no_file, np.nan, 0.0) if driving is None
                   else driving.astype("float64"))
        names.append(battery.node)
        inflow.append((ev_charging(layout, series, battery.node) - driving).astype("float32"))
        tops.append(battery.ceiling_MWh)
        bottoms.append(battery.floor_MWh)
    if names:
        run = run_storage(np.stack(inflow, axis=2), np.asarray(tops, dtype="float32"),
                          np.asarray(bottoms, dtype="float32"), 0.0)
        fleets = pd.DataFrame({
            "node": names,
            "windows_run": (run["hours_run"] > 0).sum(axis=0),
            "windows_short": (run["below_hours"] > 0).sum(axis=0),
            "short_hours": run["below_hours"].sum(axis=0),
            "short_GWh": run["below_MWh"].sum(axis=0) / 1e3,
        })
        fleets["state"] = np.where(fleets["short_hours"] > 0, CHECK_ACT, CHECK_OK)
        result.fleets = fleets
    return result


@dataclass
class EVReport:
    """The EV chapter's numbers at one level.

    ``by_area`` has, per area: ``fixed_TWh`` and ``fleet_TWh`` (what the cars draw
    from the fixed nodes, and what the fleets' cars drive), ``total_TWh``,
    ``elec_TWh`` (electricity demand, which holds the fixed share where
    ``in_demand``), ``fixed_peak_GW``
    (the area's highest hour of fixed charging), the chargers' GW by kind,
    ``connected_GW`` (fleet chargers times their mean share with a car),
    ``giving_back_GW``, and each fleet's battery: ``ceiling_GWh``,
    ``floor_GWh``, ``usable_GWh``, ``days`` of its mean driving the usable band
    holds and ``fill_hours`` at the mean connected charger. Energy is NaN when
    the series were not read. ``day`` is the whole system's mean day, MW by hour.
    """
    layout: EVLayout
    checks: EVChecks
    by_area: pd.DataFrame = field(default_factory=pd.DataFrame)
    day: pd.DataFrame = field(default_factory=pd.DataFrame)
    read: bool = False
    fixed_peak_MW: float = float("nan")
    #: Fixed charging is in electricity demand (``add_fixed_charging``), and so much
    #: of its highest hour and of net load's.
    in_demand: bool = False
    in_demand_TWh: float = float("nan")
    of_peak_MW: float = float("nan")
    of_netload_MW: float = float("nan")


def _year_blocks(array: np.ndarray, hours: int) -> np.ndarray:
    """The hours the annual figures count, as (windows with a file, hours)."""
    block = array[:, :hours].astype("float64")
    return block[~np.isnan(block).all(axis=1)]


def ev_report(layout: EVLayout, checks: EVChecks, timeseries: Timeseries,
              zones: bool) -> EVReport:
    """The cars per area and for the system, from the layout and the per-node series."""
    report = EVReport(layout=layout, checks=checks)
    if layout.nodes.empty:
        return report
    series = timeseries.ev
    year = timeseries.hours_per_year or HOURS_PER_YEAR
    report.read = series is not None and bool(series.demand)
    area_of_node = {n: area_of(n, zones) for n in layout.nodes["node"]}
    areas = sorted(set(area_of_node.values()))
    table = pd.DataFrame(index=pd.Index(areas, name="area"), dtype="float64")

    def per_area(frame: pd.DataFrame, value: str, kind: Optional[str] = None) -> pd.Series:
        part = frame if kind is None else frame[frame["kind"] == kind]
        if part.empty:
            return pd.Series(0.0, index=table.index)
        sums = part.assign(area=[area_of_node.get(str(n), area_of(str(n), zones))
                                 for n in part["node"]]).groupby("area")[value].sum()
        return sums.reindex(table.index).fillna(0.0).astype("float64")

    chargers = layout.chargers
    table["fixed_charger_GW"] = per_area(chargers, "capacity_MW", EV_FIXED) * MW_TO_GW
    table["fleet_charger_GW"] = per_area(chargers, "capacity_MW", EV_FLEET) * MW_TO_GW
    table["giving_back_GW"] = per_area(layout.giving_back, "capacity_MW") * MW_TO_GW
    batteries = layout.batteries
    table["ceiling_GWh"] = per_area(batteries, "ceiling_MWh") / 1e3
    table["floor_GWh"] = per_area(batteries, "floor_MWh") / 1e3
    table["usable_GWh"] = table["ceiling_GWh"] - table["floor_GWh"]

    demand = annual_range(timeseries, "demand_elec")
    table["elec_TWh"] = (demand.set_index("area")["mean"].reindex(table.index)
                         if not demand.empty else np.nan)
    for column in ("fixed_TWh", "fleet_TWh", "total_TWh", "fixed_peak_GW", "connected_GW"):
        table[column] = np.nan
    if report.read:
        fixed_sum = {a: None for a in areas}
        for kind, column in ((EV_FIXED, "fixed_TWh"), (EV_FLEET, "fleet_TWh")):
            values = pd.Series(0.0, index=table.index)
            for node in layout.of(kind):
                if node not in series.demand:
                    continue
                block = _year_blocks(series.demand[node], year)
                if not len(block):
                    continue
                area = area_of_node[node]
                values[area] += float(np.nansum(block, axis=1).mean()) * MWH_TO_TWH * annualise(
                    block.shape[1])
                if kind == EV_FIXED:
                    hourly = np.nan_to_num(block)
                    fixed_sum[area] = hourly if fixed_sum[area] is None else fixed_sum[area] + hourly
            table[column] = values
        table["total_TWh"] = table["fixed_TWh"] + table["fleet_TWh"]
        table["fixed_peak_GW"] = [float(fixed_sum[a].max()) * MW_TO_GW
                                  if fixed_sum[a] is not None else 0.0 for a in areas]
        connected = pd.Series(0.0, index=table.index)
        for row in chargers[chargers["kind"] == EV_FLEET].itertuples():
            share = series.connected.get(str(row.unit)) if row.series else None
            mean = (float(np.nanmean(_year_blocks(share, year))) if share is not None
                    else (0.0 if row.series else float(row.availability)))
            connected[area_of_node[str(row.node)]] += float(row.capacity_MW) * mean * MW_TO_GW
        table["connected_GW"] = connected
        report.day = _ev_day(layout, series, year)
        system = [s for s in fixed_sum.values() if s is not None]
        if system:
            fixed_system = np.sum(system, axis=0)
            report.fixed_peak_MW = float(fixed_system.max())
    added = timeseries.hourly.get(EV_FIXED_KEY)
    report.in_demand = added is not None
    if added is not None:
        # The electricity the chargers draw, a mean of the climate years with a file.
        sums = added.astype("float64").reshape(len(timeseries.years), year, -1).sum(axis=(1, 2))
        drawn = sums[sums > 0]
        report.in_demand_TWh = (float(drawn.mean()) * MWH_TO_TWH * annualise(year)
                                if len(drawn) else 0.0)
    report.of_peak_MW = _part_of_peak(timeseries)
    report.of_netload_MW = _part_of_peak(timeseries, ("vre",))

    driving_per_day = table["fleet_TWh"] * 1e3 / 365.0
    with np.errstate(divide="ignore", invalid="ignore"):
        table["days"] = np.where(driving_per_day > 0, table["usable_GWh"] / driving_per_day, np.nan)
        table["fill_hours"] = np.where(table["connected_GW"] > 0,
                                       table["usable_GWh"] / table["connected_GW"], np.nan)
    report.by_area = table
    return report


def _ev_day(layout: EVLayout, series: EVSeries, year: int) -> pd.DataFrame:
    """The system's mean day, MW by hour: fixed charging, fleet driving, chargers connected.

    Every day of every window counted, weekdays and weekends together. Hour 0 is
    the first hour of a window, which the build starts at midnight.
    """
    days = year // 24
    if not days:
        return pd.DataFrame()

    def mean_day(arrays: List[np.ndarray]) -> np.ndarray:
        blocks = [_year_blocks(a, days * 24) for a in arrays]
        blocks = [b for b in blocks if len(b)]
        if not blocks:
            return np.zeros(24)
        total = np.sum([np.nan_to_num(b) for b in blocks], axis=0)
        return total.reshape(total.shape[0], days, 24).mean(axis=(0, 1))

    day = pd.DataFrame(index=pd.RangeIndex(24, name="hour"))
    day["fixed"] = mean_day([series.demand[n] for n in layout.of(EV_FIXED) if n in series.demand])
    day["driving"] = mean_day([series.demand[n] for n in layout.of(EV_FLEET) if n in series.demand])
    day["connected"] = mean_day([ev_charging(layout, series, n) for n in layout.of(EV_FLEET)])
    return day


def _part_of_peak(timeseries: Timeseries, subtract: Sequence[str] = ()) -> float:
    """MW of the system's highest hour of electricity demand that fixed EV charging
    makes, or of demand less the ``subtract`` series: net load, with ``("vre",)``.

    The highest hour with it less the highest hour without it, so the fixed share
    counts where it falls, not at its own peak, and the peak may move.
    """
    demand, fixed = timeseries.hourly.get("demand_elec"), timeseries.hourly.get(EV_FIXED_KEY)
    if demand is None or fixed is None:
        return float("nan")
    system = demand.astype("float64").sum(axis=1)
    for key in subtract:
        part = timeseries.hourly.get(key)
        if part is not None:
            system = system - part.astype("float64").sum(axis=1)
    return float(system.max() - (system - fixed.astype("float64").sum(axis=1)).max())


def ev_check_rows(result: EVChecks, layout: EVLayout) -> List["Check"]:
    """The EV check as a row of the Checks table."""
    name = "Electric vehicles their chargers cannot serve"
    if layout.nodes.empty:
        return [Check(name, f"none: no node is on grid `{EV_GRID}`", CHECK_OK)]
    if result.skipped:
        return [Check(name, f"the EV series were not read: {result.skipped}", CHECK_NOT_RUN)]
    fixed, fleets = result.fixed, result.fleets
    over = fixed[fixed["state"] == CHECK_ACT] if len(fixed) else fixed
    short = fleets[fleets["state"] == CHECK_ACT] if len(fleets) else fleets
    parts = []
    if len(over):
        parts.append(f"fixed charging above its chargers on {plural(len(over), 'node')}: "
                     + summarise([f"{r.node} in {plural(r.hours_over, 'hour')}"
                                  for r in over.itertuples()]))
    if len(short):
        parts.append(f"{plural(len(short), 'fleet')} below {'its' if len(short) == 1 else 'their'} "
                     f"floor even charging at full whenever a car is connected: "
                     + summarise([f"{r.node} {_num(r.short_GWh)} GWh short"
                                  for r in short.itertuples()]))
    if parts:
        return [Check(name, "; ".join(parts), CHECK_ACT)]
    text = (f"none of {plural(len(fixed) + len(fleets), 'EV node')}: every fixed charger covers "
            f"its cars in every hour, and every fleet stays above its floor in "
            f"{plural(result.windows, 'climate window')}")
    if result.not_simulated:
        text += (f"; {plural(len(result.not_simulated), 'fleet')} not run: "
                 + summarise([f"{n} ({why})" for n, why in result.not_simulated], sep="; "))
    return [Check(name, text, CHECK_OK)]


# ============================================================================
# What no chapter shows
# ============================================================================

#: The check that reconciles the build with the chapters.
UNSHOWN_CHECK = "Input data no chapter shows"


@dataclass
class Unshown:
    """The build against what the chapters show: ``total - shown`` per kind, and the rest named.

    ``table``: what, unit, total, shown. ``units``: every unit with capacity and
    no row on a grid a chapter reads, with its grids and its capacity per side.
    ``constant``: grid -> TWh/yr of constant demand no chapter counts.
    ``families``: ts_influx families no chapter reads. ``transfer``: grid -> MW.
    ``unread``: the other timeseries families no chapter reads, which the build
    passes to Backbone as they are and which are not a gap.
    """
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    units: pd.DataFrame = field(default_factory=pd.DataFrame)
    constant: Dict[str, float] = field(default_factory=dict)
    families: List[str] = field(default_factory=list)
    transfer: Dict[str, float] = field(default_factory=dict)
    unread: List[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(len(self.units) or self.constant or self.families or self.transfer)


def chapter_grids(workbook: Workbook, inflow_grids: set) -> set:
    """Every grid whose unit rows some chapter reads.

    The carriers, the storage each carrier's chapter reports, hydro and the EV
    grid. A unit with a row on one of them is in the report, every row of it: its
    fuel through what it makes, what it makes through what it consumes.
    """
    grids = set(CARRIER_GRIDS) | hydro_grids(workbook, inflow_grids) | {EV_GRID}
    for carrier in CARRIER_GRIDS:
        grids |= set(storage_grids_serving(workbook, carrier, inflow_grids))
    return grids


def unshown_inputs(workbook: Workbook, inflow_grids: set, timeseries: Timeseries,
                   families: Sequence[str] = ()) -> Unshown:
    """Unit capacity, transfer capacity and demand in the build that no chapter shows.

    A chapter shows a unit when the unit has a row on a grid the chapter reads.
    The technology grouping is a separate question: a unit it has no group for is
    still in a table, as 'other', and the grouping's own check counts it.
    """
    result = Unshown()
    rows = []

    io = workbook.p_gnu_io
    if not io.empty and {"grid", "unit", "input_output", "capacity"} <= set(io.columns):
        io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1]
        work = pd.DataFrame({
            "grid": io["grid"].astype(str).to_numpy(), "unit": io["unit"].astype(str).to_numpy(),
            "side": io["input_output"].astype(str).to_numpy(),
            "MW": pd.to_numeric(io["capacity"], errors="coerce").fillna(0.0).to_numpy("float64")})
        shown_grids = chapter_grids(workbook, inflow_grids)
        seen = {u for u, grids in work.groupby("unit")["grid"] if set(grids) & shown_grids}
        work["shown"] = work["unit"].isin(seen)
        for side in ("output", "input"):
            part = work[work["side"] == side]
            rows.append({"what": f"unit capacity, {side} side (`p_gnu_io`)", "unit": "GW",
                         "total": float(part["MW"].sum()) * MW_TO_GW,
                         "shown": float(part.loc[part["shown"], "MW"].sum()) * MW_TO_GW})
        missing = work[~work["shown"]]
        units = []
        for unit, part in missing.groupby("unit", sort=True):
            if not part["MW"].sum() > 0:
                continue
            ins = sorted(set(part.loc[part["side"] == "input", "grid"]))
            outs = sorted(set(part.loc[part["side"] == "output", "grid"]))
            units.append({"unit": unit, "grids": f"{', '.join(ins) or 'nothing'} to "
                                                 f"{', '.join(outs) or 'nothing'}",
                          "output_MW": float(part.loc[part["side"] == "output", "MW"].sum()),
                          "input_MW": float(part.loc[part["side"] == "input", "MW"].sum())})
        result.units = pd.DataFrame(units, columns=["unit", "grids", "output_MW", "input_MW"])

    gnn = workbook.p_gnn
    if not gnn.empty and {"grid", "transferCap"} <= set(gnn.columns):
        capacity = pd.to_numeric(gnn["transferCap"], errors="coerce").fillna(0.0)
        grid = gnn["grid"].astype(str)
        shown = grid.isin(CARRIER_GRIDS)
        rows.append({"what": "transfer capacity, both directions (`p_gnn`)", "unit": "GW",
                     "total": float(capacity.sum()) * MW_TO_GW,
                     "shown": float(capacity[shown].sum()) * MW_TO_GW})
        result.transfer = {str(g): float(v) for g, v in
                           capacity[~shown].groupby(grid[~shown]).sum().items() if v > 0}

    # A constant counts where its chapter reads constants: a carrier whose demand is
    # read as a series counts only the series, and a node that has one ignores its
    # constant in Backbone too, which is its own check.
    gn = workbook.p_gn
    if not gn.empty and {"grid", "node", "influx"} <= set(gn.columns):
        influx = pd.to_numeric(gn["influx"], errors="coerce").fillna(0.0)
        demand = gn[influx < 0].assign(TWh=-influx[influx < 0] * HOURS_PER_YEAR * MWH_TO_TWH)
        total = shown_twh = 0.0
        for grid, node, twh in zip(demand["grid"].astype(str), demand["node"].astype(str),
                                   demand["TWh"]):
            by_series = grid in DEMAND_FAMILY and not annual_range(
                timeseries, f"demand_{grid}").empty
            if by_series and node in timeseries.demand_nodes.get(grid, set()):
                continue
            total += float(twh)
            if grid in CARRIER_GRIDS and not by_series:
                shown_twh += float(twh)
            else:
                result.constant[grid] = result.constant.get(grid, 0.0) + float(twh)
        if total:
            rows.append({"what": "constant demand (`p_gn` influx)", "unit": "TWh/yr",
                         "total": total, "shown": shown_twh})

    influx_families = [f for f in families if f.startswith("ts_influx_")]
    result.families = sorted(f for f in influx_families if f not in READ_FAMILIES)
    if influx_families:
        rows.append({"what": "demand and inflow series (`ts_influx` families)", "unit": "families",
                     "total": float(len(influx_families)),
                     "shown": float(len(influx_families) - len(result.families))})
    result.unread = sorted(f for f in families
                           if not f.startswith("ts_influx_") and f not in READ_FAMILIES)
    result.table = pd.DataFrame(rows, columns=["what", "unit", "total", "shown"])
    return result


def unshown_check_row(unshown: Unshown) -> "Check":
    """The reconciliation as a row of the Checks table: watched, since the data may be right."""
    if not unshown.found:
        return Check(UNSHOWN_CHECK, "none: every unit, corridor and demand of the build is in a "
                                    "chapter", CHECK_OK)
    parts = []
    units = unshown.units
    if len(units):
        gw = float(units[["output_MW", "input_MW"]].max(axis=1).sum()) * MW_TO_GW
        parts.append(f"{_num(gw)} GW on {plural(len(units), 'unit')} with no row on a grid any "
                     f"chapter reads: " + summarise([f"{r.unit} ({r.grids})"
                                                     for r in units.itertuples()], sep="; "))
    if unshown.constant:
        parts.append("constant demand " + summarise([f"on {g}, {_num(v)} TWh/yr"
                                                     for g, v in unshown.constant.items()]))
    if unshown.families:
        parts.append("`ts_influx` series no chapter reads: " + summarise(unshown.families))
    if unshown.transfer:
        parts.append("transfer capacity " + summarise([f"on {g}, {_num(v * MW_TO_GW)} GW"
                                                       for g, v in unshown.transfer.items()]))
    return Check(UNSHOWN_CHECK, "; ".join(parts) + ". No total in the report counts it",
                 CHECK_WATCH)


# ============================================================================
# Figures
# ============================================================================

@dataclass
class Chart:
    """One interactive figure, as the data the page's Plotly draws it from.

    ``views`` are the ways to show the same numbers -- GW or share, map or
    matrix -- each a dict of ``label``, ``data`` (Plotly traces) and ``layout``.
    Colours are tokens (``@c:hydro``, ``@ink``, ``@seq:0.4``) that the page
    turns into its theme's colours. A view's ``rows`` names the axis that lists
    the areas, so the page can drop the areas its reader did not pick; a
    trace's ``meta`` does the same for one area, or for one area per point.
    """
    name: str
    title: str
    views: List[Dict]
    note: str = ""
    caveat: Optional[str] = None

    @property
    def height(self) -> int:
        """The first view's height in px, before the page has drawn anything."""
        view = self.views[0]
        rows = view.get("rows") or {}
        if rows.get("px"):
            axis = view.get("layout", {}).get(f"{rows['axis']}axis", {})
            return int(rows["pad"] + rows["px"] * max(len(axis.get("categoryarray", [])), 1))
        return int(view.get("layout", {}).get("height", 420))


def _tok(label: str) -> str:
    """The colour token of a series label; a label with no colour of its own is 'other'."""
    return f"@c:{label if label in SERIES else OTHER_LABEL}"


def _fill(label: str) -> Dict:
    """A bar's fill: its colour, its pattern where the hue is shared, and a hairline of
    the surface colour that keeps touching segments apart."""
    marker: Dict = {"color": _tok(label), "line": {"color": "@surface", "width": 1}}
    pattern = SERIES.get(label, SERIES[OTHER_LABEL])[2]
    if pattern:
        marker["pattern"] = {"shape": pattern, "fillmode": "overlay", "fgcolor": "@surface",
                             "fgopacity": 0.6, "size": 6, "solidity": 0.3}
    return marker


def _values(values, digits: int = 3) -> List:
    """Numbers as the page carries them: rounded, and a gap where there is none."""
    out = []
    for value in np.asarray(values, dtype="float64").ravel().tolist():
        out.append(round(value, digits) if math.isfinite(value) else None)
    return out


def _rows_view(label: str, table: pd.DataFrame, series: Sequence[str], unit: str,
               zones: bool, *, digits: int = 1, tick: str = "", extra: Sequence[Dict] = (),
               barmode: str = "stack", legend: bool = True) -> Dict:
    """Horizontal bars, one row per area in ``table``'s order, one segment per series.

    ``extra`` are traces drawn over the bars on the same axis -- a demand peak
    beside the capacity that meets it -- with the area names as their ``y``.
    """
    names = [display_name(a, zones) for a in table.index]
    data = []
    for name in series:
        if name not in table.columns:
            continue
        values = table[name].to_numpy(dtype="float64")
        if not np.nansum(np.abs(values)) > 0:
            continue
        data.append({
            "type": "bar", "orientation": "h", "name": name, "y": names,
            "x": _values(values), "marker": _fill(name),
            "hovertemplate": f"<b>%{{x:,.{digits}f}}{tick}</b> {name}<br>%{{y}}<extra></extra>",
        })
    data += list(extra)
    return {
        "label": label, "data": data,
        "layout": {
            "barmode": barmode, "barcornerradius": 3,
            "xaxis": {"title": {"text": unit}, "ticksuffix": tick if tick == "%" else ""},
            "yaxis": {"autorange": "reversed", "categoryorder": "array", "categoryarray": names},
            "showlegend": legend and len(data) > 1,
        },
        "rows": {"axis": "y", "px": 22, "pad": 84},
    }


def _guides(ratios: Sequence[Tuple[float, str]], x_low: float, x_high: float, y_low: float,
            y_high: float) -> Tuple[List[Dict], List[Dict]]:
    """Lines of equal ``y / x`` across a log-log plot, each named where it leaves the plot.

    Returns the traces and the layout's annotations. A line that would cross
    less than a corner of the plot is left out.
    """
    traces, notes = [], []
    for ratio, name in ratios:
        left, right = max(x_low, y_low / ratio), min(x_high, y_high / ratio)
        if right <= left * 1.5:
            continue
        traces.append({"type": "scatter", "mode": "lines", "x": [left, right],
                       "y": [left * ratio, right * ratio],
                       "line": {"color": "@line2", "width": 1, "dash": "dot"},
                       "hoverinfo": "skip", "showlegend": False})
        at_top = right * ratio >= y_high * 0.999
        # Two lines that leave through the same corner would write over each other.
        spans = math.log10(x_high / x_low), math.log10(y_high / y_low)
        if any(abs(math.log10(right) - n["x"]) < 0.12 * spans[0]
               and abs(math.log10(right * ratio) - n["y"]) < 0.09 * spans[1] for n in notes):
            continue
        notes.append({"xref": "x", "yref": "y", "x": math.log10(right),
                      "y": math.log10(right * ratio), "text": name, "showarrow": False,
                      "xanchor": "left" if at_top else "right",
                      "yanchor": "top" if at_top else "bottom",
                      "xshift": 4 if at_top else -4, "yshift": -2 if at_top else 1,
                      "font": {"color": "@muted", "size": 11}})
    return traces, notes


def _tick_trace(name: str, areas: Sequence[str], values, zones: bool, unit: str,
                digits: int = 1) -> Dict:
    """A value marked across each row's bar: a thin upright tick, in ink."""
    return {
        "type": "scatter", "mode": "markers", "name": name,
        "y": [display_name(a, zones) for a in areas], "x": _values(values),
        "marker": {"symbol": "line-ns", "size": 15, "color": "@ink",
                   "line": {"width": 2.5, "color": "@ink"}},
        "hovertemplate": f"<b>%{{x:,.{digits}f}} {unit}</b> {name}<br>%{{y}}<extra></extra>",
    }


def carrier_demand(workbook: Workbook, timeseries: Timeseries, carrier: str,
                   zones: bool) -> Tuple[pd.DataFrame, bool]:
    """``(per-area annual demand, whether it is a constant)`` for one carrier.

    The two sources are never added. ``p_gn``'s constant is *overridden* by a
    timeseries wherever one exists -- Backbone gates it on
    ``not gn_influxTs(grid, node)`` in six places -- so summing them would
    double-count every node carrying both, in every table at once.

    The constant is a workbook fact, so it survives a run that could not read a
    single GDX file. That is why the two meet here rather than inside
    ``read_timeseries``.
    """
    hourly = annual_range(timeseries, f"demand_{carrier}")
    if not hourly.empty:
        return hourly, False
    return constant_demand(workbook, carrier, zones), True


def _project(lon, lat):
    """Lambert conformal conic, because Europe is tall.

    Plotted as raw degrees, Norway and Finland are stretched sideways by more
    than a factor of two against Spain -- the map would be legible but wrong in
    a way a reader would read as data. Standard parallels at 40N and 65N put the
    distortion where the model has least to say.
    """
    rad = math.pi / 180.0
    phi1, phi2, phi0 = 40.0 * rad, 65.0 * rad, 52.0 * rad
    lambda0 = 15.0 * rad
    n = (math.log(math.cos(phi1) / math.cos(phi2))
         / math.log(math.tan(math.pi / 4 + phi2 / 2) / math.tan(math.pi / 4 + phi1 / 2)))
    f = math.cos(phi1) * math.tan(math.pi / 4 + phi1 / 2) ** n / n

    lon = np.asarray(lon, dtype="float64") * rad
    lat = np.clip(np.asarray(lat, dtype="float64") * rad, -math.pi / 2 + 1e-9, math.pi / 2 - 1e-9)
    rho = f / np.tan(math.pi / 4 + lat / 2) ** n
    rho0 = f / math.tan(math.pi / 4 + phi0 / 2) ** n
    theta = n * (lon - lambda0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


@dataclass
class ZoneShapes:
    """The map asset, or the reason there is not one."""
    by_zone: Dict[str, List] = field(default_factory=dict)
    neighbours: List = field(default_factory=list)
    missing: str = ""

    @property
    def available(self) -> bool:
        return bool(self.by_zone)


def load_zone_shapes(path: Path = None) -> ZoneShapes:
    """The zone boundaries, or an empty result saying why there are none.

    A missing asset is documented degradation, not failure: the rest of the
    report is unaffected and the maps say what they wanted.
    """
    path = path or ZONE_ASSET
    if not path.exists():
        return ZoneShapes(missing=f"no map asset at {path.name}; run tools/prepare_zone_geometry.py")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        return ZoneShapes(missing=f"the map asset could not be read ({error})")

    by_zone: Dict[str, List] = {}
    neighbours: List = []
    for feature in data.get("features", []):
        properties = feature.get("properties", {})
        polygons = feature.get("geometry", {}).get("coordinates", [])
        if properties.get("role") == "model":
            by_zone.setdefault(str(properties.get("zone")), []).extend(polygons)
        else:
            neighbours.extend(polygons)
    if not by_zone:
        return ZoneShapes(missing="the map asset carries no model zones")
    return ZoneShapes(by_zone=by_zone, neighbours=neighbours)


def _ring_centroid(ring) -> Tuple[float, float, float]:
    """``(x, y, area)`` of one projected ring, by the shoelace formula.

    Area-weighted rather than a mean of vertices: a coastline carries far more
    vertices than an inland border, so a vertex mean drags every Nordic label
    out to sea.
    """
    x, y = _project([p[0] for p in ring], [p[1] for p in ring])
    if len(x) < 3:
        return 0.0, 0.0, 0.0
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = float(cross.sum()) / 2.0
    if abs(area) < 1e-12:
        return float(x.mean()), float(y.mean()), 0.0
    cx = float(((x[:-1] + x[1:]) * cross).sum() / (6.0 * area))
    cy = float(((y[:-1] + y[1:]) * cross).sum() / (6.0 * area))
    return cx, cy, abs(area)


def _polygons_centroid(polygons: List) -> Optional[Tuple[float, float]]:
    """The centroid of a zone, or of a whole country, weighted by area."""
    total = 0.0
    sx = sy = 0.0
    for polygon in polygons:
        if not polygon:
            continue
        cx, cy, area = _ring_centroid(polygon[0])
        sx += cx * area
        sy += cy * area
        total += area
    if total <= 0:
        return None
    return sx / total, sy / total


def context_polygons(shapes: ZoneShapes, drawn: Sequence[str], zones: bool) -> List:
    """Everything drawn in grey: the neighbour ring, and zones this run does not report.

    The asset carries every zone the crosswalk names, which is more than any one
    scenario builds. A zone that is in the asset but not in this build would
    otherwise be drawn neither as data nor as context, leaving a hole where
    Portugal is.
    """
    out = list(shapes.neighbours)
    for zone, polygons in shapes.by_zone.items():
        if (zone if zones else country_of(zone)) not in drawn:
            out.extend(polygons)
    return out


def shapes_for_areas(shapes: ZoneShapes, areas: Sequence[str], zones: bool) -> Dict[str, List]:
    """Geometry per reported area.

    Each level has its own asset, and the key in it -- ``SE01`` or ``SE`` -- is
    already the area this reports on, so the same lookup serves both: a
    two-letter country code is its own ``country_of``.
    """
    out: Dict[str, List] = {}
    for zone, polygons in shapes.by_zone.items():
        area = zone if zones else country_of(zone)
        if area in areas:
            out.setdefault(area, []).extend(polygons)
    return out


def carrier_presence(workbook: Workbook, timeseries: Timeseries, zones: bool) -> pd.DataFrame:
    """Per area and carrier: is there a node, and does anything demand it.

    Presence comes from ``p_gn``'s own ``grid`` column rather than from the node
    name: a Finnish district-heating node is ``FI00_dheat_HKI``, and splitting
    that on underscores gives ``dheat_HKI``, which is not a grid.
    """
    states = pd.DataFrame(
        PRESENCE_ABSENT,
        index=sorted({area_of(n, zones) for n in workbook.nodes}),
        columns=[grid for grid, _, _ in CARRIERS],
        dtype="object",
    )
    gn = workbook.p_gn
    if gn.empty or "grid" not in gn.columns or "node" not in gn.columns:
        return states

    demanded: Dict[str, set] = {}
    for carrier in states.columns:
        frame, _ = carrier_demand(workbook, timeseries, carrier, zones)
        if not frame.empty:
            demanded[carrier] = set(frame["area"].astype(str))

    for carrier in states.columns:
        # Unknown only where the answer was in a file that could not be read. A
        # carrier whose demand is a constant in the workbook is known either way,
        # and one with no demand anywhere is known to have none.
        unreadable = carrier in DEMAND_FAMILY and not timeseries.available
        nodes = gn.loc[gn["grid"].astype(str) == carrier, "node"].astype(str)
        for area in {area_of(n, zones) for n in nodes}:
            if area not in states.index:
                continue
            if area in demanded.get(carrier, set()):
                states.loc[area, carrier] = PRESENCE_DEMAND
            elif unreadable:
                states.loc[area, carrier] = PRESENCE_UNKNOWN
            else:
                states.loc[area, carrier] = PRESENCE_NODE
    return states


#: Strongest state first. A country is what its most-developed zone is: one
#: Finnish zone with district-heat demand makes Finland a district-heat country,
#: and the zones that do not have it are the --zones view's business.
PRESENCE_ORDER = [PRESENCE_DEMAND, PRESENCE_NODE, PRESENCE_UNKNOWN, PRESENCE_ABSENT]


def presence_by_country(zone_presence: pd.DataFrame) -> pd.DataFrame:
    """Zone-level presence rolled up, so both counts come from one frame.

    Counting countries from a separately-built country-level frame would be the
    same answer twice over, and the two could drift.
    """
    if zone_presence.empty:
        return zone_presence
    rows = {}
    for country, block in zone_presence.groupby(
            [country_of(z) for z in zone_presence.index], observed=True):
        rows[country] = {
            carrier: next(state for state in PRESENCE_ORDER
                          if (block[carrier] == state).any())
            for carrier in zone_presence.columns
        }
    return pd.DataFrame.from_dict(rows, orient="index")[list(zone_presence.columns)]


def _outline(polygons: Sequence) -> Tuple[List, List]:
    """An area's outer rings as one projected line, with a gap between its pieces."""
    xs: List = []
    ys: List = []
    for polygon in polygons:
        if not polygon or len(polygon[0]) < 3:
            continue
        ring = polygon[0]
        x, y = _project([p[0] for p in ring], [p[1] for p in ring])
        if xs:
            xs.append(None)
            ys.append(None)
        xs += [round(float(v), 4) for v in x]
        ys += [round(float(v), 4) for v in y]
    return xs, ys


def _legend_key(name: str, colour: str) -> Dict:
    """A legend entry for a fill that is not a trace of its own."""
    return {"type": "scatter", "mode": "markers", "x": [None], "y": [None], "name": name,
            "marker": {"symbol": "square", "size": 12, "color": colour}, "hoverinfo": "skip"}


def _scale_key(scale: str, low: float, high: float, title: str) -> Dict:
    """The colour bar of a fill that says how much."""
    return {"type": "scatter", "mode": "markers", "x": [None], "y": [None],
            "hoverinfo": "skip", "showlegend": False,
            "marker": {"color": [low], "cmin": low, "cmax": high, "colorscale": f"@scale:{scale}",
                       "showscale": True,
                       "colorbar": {"title": {"text": title, "side": "right"}, "thickness": 12,
                                    "len": 0.5, "x": 0.01, "xanchor": "left", "y": 0.98,
                                    "yanchor": "top", "outlinewidth": 0,
                                    "tickfont": {"color": "@muted", "size": 11}}}}


def _geo_key(kind: str, names: Sequence[str]) -> str:
    """A short name for one outline among those a page's maps share."""
    return f"{kind}:{zlib.crc32(','.join(sorted(names)).encode('utf-8')):08x}"


def _map_view(label: str, ctx: "ReportContext", fills: Dict[str, str], hover: Dict[str, str],
              keys: Sequence[Dict] = (), over: Sequence[Dict] = (),
              names: bool = True) -> Optional[Dict]:
    """A map of the report's areas, each a filled outline the reader can point at and pick.

    Drawn at the report's own level -- bidding zones with the country borders
    over them, or countries -- so an area on the map is an area in every table,
    and a click on it picks the same thing. ``over`` is drawn above the areas.

    The outlines are the view's ``geo``, named, and a trace's ``x`` and ``y``
    name the one they are: every map of the page draws the same coastlines, and
    the page carries them once.
    """
    zones = ctx.zones
    asset = ctx.shapes if zones else ctx.countries
    if asset is None or not asset.available or not fills:
        return None
    geometry = shapes_for_areas(asset, list(fills), zones)
    if not geometry:
        return None
    geo: Dict[str, Dict[str, List]] = {}

    def outline(key: str, polygons: Sequence) -> Optional[Dict]:
        x, y = _outline(polygons)
        if not x:
            return None
        geo[key] = {"x": x, "y": y}
        return {"x": f"@geo:x:{key}", "y": f"@geo:y:{key}"}

    data: List[Dict] = []
    grey = context_polygons(asset, list(fills), zones)
    if not ctx.neighbours:
        grey = grey[len(asset.neighbours):]
    line = outline(_geo_key("grey" if ctx.neighbours else "rest", list(geometry)), grey)
    if line:
        data.append({"type": "scatter", "mode": "lines", **line, "fill": "toself",
                     "fillcolor": "@line/0.55", "line": {"color": "@surface", "width": 0.6},
                     "hoverinfo": "skip", "showlegend": False})
    left = right = low = high = None
    for area, polygons in geometry.items():
        line = outline(f"area:{area}", polygons)
        if not line:
            continue
        x, y = geo[f"area:{area}"]["x"], geo[f"area:{area}"]["y"]
        xs, ys = [v for v in x if v is not None], [v for v in y if v is not None]
        left = min(xs) if left is None else min(left, min(xs))
        right = max(xs) if right is None else max(right, max(xs))
        low = min(ys) if low is None else min(low, min(ys))
        high = max(ys) if high is None else max(high, max(ys))
        data.append({"type": "scatter", "mode": "lines", **line, "fill": "toself",
                     "fillcolor": fills[area], "line": {"color": "@surface", "width": 0.8},
                     "hoveron": "fills", "hoverinfo": "text",
                     "text": hover.get(area, f"<b>{display_name(area, zones)}</b>"),
                     "name": display_name(area, zones), "showlegend": False,
                     "meta": {"area": area}})
    if left is None:
        return None
    if zones and ctx.countries is not None and ctx.countries.available:
        inside = sorted({country_of(a) for a in geometry})
        line = outline(_geo_key("borders", inside),
                       [p for country, polygons in ctx.countries.by_zone.items()
                        if country in set(inside) for p in polygons])
        if line:
            data.append({"type": "scatter", "mode": "lines", **line,
                         "line": {"color": "@ink2", "width": 1}, "hoverinfo": "skip",
                         "showlegend": False})
    data += list(over)
    if names:
        centres = {a: _polygons_centroid(p) for a, p in geometry.items()}
        placed = [a for a in centres if centres[a] is not None]
        data.append({"type": "scatter", "mode": "text",
                     "x": [round(centres[a][0], 4) for a in placed],
                     "y": [round(centres[a][1], 4) for a in placed], "text": placed,
                     "textfont": {"size": 10, "color": "@ink", "shadow": "auto"},
                     "hoverinfo": "skip", "showlegend": False})
    data += list(keys)
    pad_x, pad_y = (right - left) * 0.03, (high - low) * 0.03
    return {
        "label": label, "data": data, "map": True, "geo": geo,
        "layout": {
            "xaxis": {"visible": False, "range": [left - pad_x, right + pad_x]},
            "yaxis": {"visible": False, "range": [low - pad_y, high + pad_y],
                      "scaleanchor": "x", "scaleratio": 1},
            "margin": {"l": 0, "r": 0, "t": 30, "b": 0}, "height": 640, "dragmode": "pan",
            "showlegend": any(k.get("name") for k in keys),
            "legend": {"x": 0.01, "y": 0.985, "xanchor": "left", "yanchor": "top",
                       "bgcolor": "@surface/0.85"},
        },
    }


def chart_coverage_map(ctx: "ReportContext", presence: pd.DataFrame) -> Optional[Chart]:
    """Where the model is: which carriers each area models, then each carrier's demand.

    The first view fills an area by the set of carriers it models, where the
    build has three such sets or fewer, and by how many it models where it has
    more: a fill can keep three sets apart and no more. Each carrier the build
    has then gets a view of its own, filled by annual demand.
    """
    if presence.empty:
        return None
    zones = ctx.zones
    carriers = [c for c in presence.columns if (presence[c] != PRESENCE_ABSENT).any()]
    modelled = {area: tuple(c for c in carriers if presence.loc[area, c] != PRESENCE_ABSENT)
                for area in presence.index}
    demand = {}
    for carrier in carriers:
        frame = ctx.carriers[carrier]["demand"]
        demand[carrier] = (frame.set_index("area")["mean"] if not frame.empty
                           else pd.Series(dtype="float64"))

    def tip(area: str, lead: Optional[str] = None) -> str:
        lines = [f"<b>{display_name(area, zones)}</b>"]
        for carrier in modelled[area]:
            title = CARRIER_TITLES.get(carrier, carrier)
            twh = float(demand[carrier].get(area, 0.0))
            generated = ctx.carriers[carrier]["generation"]
            gw = float(generated.loc[area].sum()) if area in generated.index else 0.0
            parts = ([f"{_num(twh)} TWh/yr demand"] if twh else []) + (
                [f"{_num(gw)} GW generating"] if gw else [])
            lines.append(f"{title}: " + (", ".join(parts) if parts else "modelled"))
        return "<br>".join(lines)

    views = []
    sets = sorted({m for m in modelled.values() if m}, key=lambda m: (len(m), m))
    if len(sets) <= 3:
        colour = {m: f"@s:{i}" for i, m in enumerate(sets)}
        keys = [_legend_key(" + ".join(CARRIER_TITLES.get(c, c) for c in m), colour[m])
                for m in sets]
    else:
        most = max(len(m) for m in sets)
        shade = {n: f"@seq:{0.25 + 0.7 * (n - 1) / max(most - 1, 1):.2f}"
                 for n in range(1, most + 1)}
        colour = {m: shade[len(m)] for m in sets}
        keys = [_legend_key(plural(n, "carrier"), shade[n]) for n in sorted(shade)]
    view = _map_view("Carriers", ctx, {a: colour.get(m, "@line2") for a, m in modelled.items()},
                     {a: tip(a) for a in modelled}, keys)
    if view:
        views.append(view)
    for carrier in carriers:
        series = demand[carrier]
        top = float(series.max()) if len(series) else 0.0
        if top <= 0:
            continue
        fills = {}
        for area in presence.index:
            value = float(series.get(area, 0.0))
            fills[area] = (f"@seq:{value / top:.3f}" if value > 0 else
                           ("@line2" if carrier in modelled[area] else "@line"))
        view = _map_view(CARRIER_TITLES.get(carrier, carrier), ctx, fills,
                         {a: tip(a) for a in modelled},
                         [_scale_key("seq", 0.0, top, "demand, TWh/yr")])
        if view:
            views.append(view)
    if not views:
        return None
    return Chart("coverage-map", f"What each {level_header(zones)} models", views,
                 note="The first view is which carriers are modelled where; each carrier's own "
                      "view is its annual demand. Point at an area for its numbers; click it to "
                      "show only that area in every figure and table.")


def chart_capacity(data: Dict, zones: bool, years: Sequence[int] = ()) -> Optional[Chart]:
    """A carrier's generation capacity by technology, one row per area, largest first.

    In GW, with each area's highest demand hour marked on its bar, and as
    shares of the area's own total, where a small area reads as clearly as a
    large one.
    """
    generation = data["generation"]
    if generation is None or generation.empty:
        return None
    level, title = level_header(zones), data["title"]
    labels = [l for l in STACK_ORDER if l in generation.columns]
    labels += [c for c in generation.columns if c not in labels]
    order = generation.sum(axis=1).sort_values(ascending=False).index
    table = generation.reindex(order).fillna(0.0)
    extra = []
    peak = data["peak"] * MW_TO_GW if data.get("peak") is not None and len(data["peak"]) else None
    if peak is not None:
        marked = [a for a in order if a in peak.index and peak[a] > 0]
        if marked:
            extra.append(_tick_trace("highest demand hour", marked, [peak[a] for a in marked],
                                     zones, "GW"))
    views = [_rows_view("GW", table, labels, "installed capacity, GW", zones, tick=" GW",
                        extra=extra)]
    if len(labels) > 1:
        share = (table.div(table.sum(axis=1).replace(0.0, np.nan), axis=0) * 100.0).fillna(0.0)
        view = _rows_view("Share", share, labels, f"share of the {level}'s own capacity", zones,
                          digits=0, tick="%")
        view["layout"]["xaxis"]["range"] = [0, 100]
        views.append(view)
    return Chart(f"{data['slug']}-capacity",
                 f"{title} generation capacity by {level} and technology", views,
                 note=((f"The tick is the highest hour of demand"
                        + (f" in {years_text(years)}" if years else "") + ". ") if extra else "")
                      + "Click a technology in the legend to hide it, double-click to see it "
                        "alone.")


def years_text(years: Sequence[int]) -> str:
    """'46 climate years (1980-2025)': the years named, a run of consecutive ones as a range."""
    years = sorted({int(y) for y in years})
    if not years:
        return "no climate years"
    runs, start, last = [], years[0], years[0]
    for year in years[1:]:
        if year != last + 1:
            runs.append((start, last))
            start = year
        last = year
    runs.append((start, last))
    named = [str(a) if a == b else f"{a}-{b}" for a, b in runs]
    return f"{plural(len(years), 'climate year')} ({and_join(named)})"


def by_name(areas: Iterable[str], zones: bool) -> List[str]:
    """Areas in the order of the names the reader sees: the order to find one in."""
    return sorted(areas, key=lambda a: (display_name(a, zones).casefold(), a))


def chart_yield(factors: pd.DataFrame, zones: bool,
                years: Sequence[int] = ()) -> Optional[Chart]:
    """What wind and solar yield in each area: capacity factors, one dot per technology."""
    if factors is None or factors.empty:
        return None
    flows = [f for f in VRE_FAMILIES if f in set(factors["flow"])]
    cf = factors.pivot_table(index="area", columns="flow", values="cf", aggfunc="first") * 100.0
    cf = cf.reindex(by_name(cf.index, zones))
    names = [display_name(a, zones) for a in cf.index]
    symbols = {"onshore": "circle", "offshore": "diamond", "PV": "square", "CSP": "triangle-up"}
    data = []
    for flow in flows:
        label = VRE_FAMILIES[flow][1]
        data.append({
            "type": "scatter", "mode": "markers", "name": label, "y": names,
            "x": _values(cf[flow], 1),
            "marker": {"color": _tok(label), "size": 10, "symbol": symbols.get(flow, "circle"),
                       "line": {"color": "@surface", "width": 1.5}},
            "hovertemplate": "<b>%{x:.0f}%</b> " + label + "<br>%{y}<extra></extra>",
        })
    view = {
        "label": "%", "data": data,
        "layout": {"xaxis": {"title": {"text": "capacity factor"}, "ticksuffix": "%",
                             "rangemode": "tozero"},
                   "yaxis": {"autorange": "reversed", "categoryorder": "array",
                             "categoryarray": names}},
        "rows": {"axis": "y", "px": 20, "pad": 84},
    }
    return Chart("elec-yield", "What wind and solar yield", [view],
                 note=f"Capacity factor over {years_text(years) if years else 'the climate years'}"
                      f", each {level_header(zones)}'s fleet weighted by capacity.")


#: The colour of a unit that consumes one carrier to make another, by what it makes.
CONSUMER_COLOUR = {"EV": "@s:2", "H2": "@s:4", "dheat": "@s:1", "steam": "@s:7",
                   "elec": "@s:3", "SNG": "@s:6", "eLiquids": "@s:5"}


def chart_demand(data: Dict, zones: bool, years: Sequence[int] = ()) -> Optional[Chart]:
    """A carrier's demand by area, and the units that consume it beside the demand peak."""
    demand, consumers = data["demand"], data["consumers"]
    level, title = level_header(zones), data["title"]
    views = []
    by_demand = (demand.set_index("area")["mean"].sort_values(ascending=False)
                 if not demand.empty else pd.Series(dtype="float64"))
    if len(by_demand):
        names = [display_name(a, zones) for a in by_demand.index]
        views.append({
            "label": "Demand, TWh/yr",
            "data": [{"type": "bar", "orientation": "h", "name": "annual demand", "y": names,
                      "x": _values(by_demand),
                      "marker": {"color": "@s:0", "line": {"color": "@surface", "width": 1}},
                      "hovertemplate": "<b>%{x:,.1f} TWh/yr</b><br>%{y}<extra></extra>"}],
            "layout": {"barcornerradius": 3, "showlegend": False,
                       "xaxis": {"title": {"text": "annual demand, TWh/yr"}},
                       "yaxis": {"autorange": "reversed", "categoryorder": "array",
                                 "categoryarray": names}},
            "rows": {"axis": "y", "px": 22, "pad": 84},
        })
    if not consumers.empty:
        pivot = consumers.pivot_table(index="area", columns="label", values="capacity",
                                      aggfunc="sum", fill_value=0.0) * MW_TO_GW
        peak = data["peak"] * MW_TO_GW if len(data["peak"]) else pd.Series(dtype="float64")
        order = list(pivot.sum(axis=1).sort_values(ascending=False).index)
        order += [a for a in by_demand.index if a not in order and a in peak.index]
        table = pivot.reindex(order).fillna(0.0)
        names = [display_name(a, zones) for a in order]
        traces = []
        for label in table.columns:
            made = str(label).removeprefix("to ")
            traces.append({
                "type": "bar", "orientation": "h", "name": str(label), "y": names,
                "x": _values(table[label]),
                "marker": {"color": CONSUMER_COLOUR.get(made, "@c:other"),
                           "line": {"color": "@surface", "width": 1}},
                "hovertemplate": "<b>%{x:,.1f} GW</b> " + str(label) + "<br>%{y}<extra></extra>",
            })
        marked = [a for a in order if a in peak.index and peak[a] > 0]
        if marked:
            traces.append(_tick_trace("highest demand hour", marked, [peak[a] for a in marked],
                                      zones, "GW"))
        views.append({
            "label": "Consuming units, GW", "data": traces,
            "layout": {"barmode": "stack", "barcornerradius": 3,
                       "xaxis": {"title": {"text": "GW"}},
                       "yaxis": {"autorange": "reversed", "categoryorder": "array",
                                 "categoryarray": names}},
            "rows": {"axis": "y", "px": 22, "pad": 84},
        })
    if not views:
        return None
    return Chart(f"{data['slug']}-demand", f"{title} demand by {level}", views,
                 note=("A consuming unit is not demand: Backbone decides when it runs. "
                       if not consumers.empty else "")
                      + ("Demand is a constant rate, the same in every hour."
                         if data["demand_is_constant"] and len(by_demand) else
                         (f"Demand is the mean of {years_text(years)}."
                          if years and len(by_demand) else "")))


def chart_uses(data: Dict, zones: bool) -> Optional[Chart]:
    """Dispatchable capacity against everything that could take its output in one hour."""
    uses = data["against_uses"]
    if uses is None or uses.empty:
        return None
    order = uses.sort_values("production", ascending=False).index
    table = uses.reindex(order).rename(columns={
        "peak": "highest demand hour", "consumers": "consumers and charging",
        "exports": "export capacity"}).fillna(0.0)
    series = ["highest demand hour", "consumers and charging", "export capacity"]
    view = _rows_view("GW", table, series, "GW", zones, tick=" GW", extra=[
        _tick_trace("dispatchable capacity", list(order), table["production"], zones, "GW")])
    for trace, colour in zip([t for t in view["data"] if t["type"] == "bar"],
                             ("@s:0", "@s:1", "@s:2")):
        trace["marker"]["color"] = {"highest demand hour": "@s:0",
                                    "consumers and charging": "@s:1",
                                    "export capacity": "@s:2"}[trace["name"]]
        trace["marker"].pop("pattern", None)
    return Chart(f"{data['slug']}-uses",
                 f"Dispatchable {data['title'].lower()} capacity against every use", [view],
                 note="The bar is everything that could take output in the busiest hour; the "
                      "tick is the dispatchable capacity. A tick far beyond its bar is capacity "
                      "that can never all run.")


def chart_cover(cover: pd.DataFrame, zones: bool) -> Optional[Chart]:
    """What could cover each area's highest net-load hour, as a share of it and in GW."""
    if cover is None or cover.empty:
        return None
    level = level_header(zones)
    areas = cover.drop(index="system", errors="ignore").sort_values("left", na_position="last")
    table = areas.rename(columns={"firm": "firm capacity", "shifting": "storage and demand response",
                                  "imports": "import capacity"})
    series = ["firm capacity", "storage and demand response", "import capacity"]
    colours = {"firm capacity": "@s:0", "storage and demand response": "@s:2",
               "import capacity": "@s:1"}

    def paint(view: Dict) -> Dict:
        for trace in view["data"]:
            if trace["type"] == "bar":
                trace["marker"] = {"color": colours[trace["name"]],
                                   "line": {"color": "@surface", "width": 1}}
        return view

    share = table[series].div(table["peak"].where(table["peak"] > 0), axis=0) * 100.0
    relative = paint(_rows_view("Share of the peak", share.fillna(0.0), series,
                                f"share of the {level}'s highest net-load hour", zones,
                                digits=0, tick="%"))
    relative["layout"]["shapes"] = [{"type": "line", "xref": "x", "yref": "paper", "x0": 100,
                                     "x1": 100, "y0": 0, "y1": 1,
                                     "line": {"color": "@ink", "width": 1.5}}]
    absolute = paint(_rows_view("GW", table[series].fillna(0.0), series, "GW", zones, tick=" GW",
                                extra=[_tick_trace("highest net-load hour", list(table.index),
                                                   table["peak"], zones, "GW")]))
    return Chart("elec-cover", f"What can cover each {level}'s highest net-load hour",
                 [relative, absolute],
                 note=f"Net load is demand less wind and solar. A bar that stops short of the "
                      f"line is a {level} that cannot cover its worst hour even with every "
                      f"import corridor at full; the tightest come first.",
                 caveat="A screening of the input data, not a dispatch: plant at plate rating, "
                        "storage and demand response at full power, every neighbour with power "
                        "to spare.")


def chart_netload(curves: Dict[str, np.ndarray], zones: bool,
                  years: Sequence[int] = ()) -> Optional[Chart]:
    """Net-load duration curves: every hour of every climate year, sorted, one line per area."""
    if not curves:
        return None
    level = level_header(zones)
    share = np.concatenate([[0.0, 0.1, 0.25, 0.5], np.arange(1.0, 100.0, 1.0),
                            [99.5, 99.75, 99.9, 100.0]])
    series = {a: v.astype("float64") for a, v in curves.items()}
    system = np.sum(np.vstack(list(series.values())), axis=0) if len(series) > 1 else None

    def curve(values: np.ndarray) -> np.ndarray:
        return np.quantile(values, 1.0 - share / 100.0) * MW_TO_GW

    def traces(scaled: bool) -> List[Dict]:
        unit = "%" if scaled else " GW"
        fmt = "%{y:.0f}" if scaled else "%{y:,.1f}"
        out = []
        for area in by_name(series, zones):
            line = curve(series[area])
            top = float(line[0])
            out.append({
                "type": "scatter", "mode": "lines", "name": display_name(area, zones),
                "x": _values(share, 2),
                "y": _values(line / top * 100.0 if scaled and top > 0 else line, 2),
                "line": {"color": "@s:0/0.55", "width": 1.3}, "meta": {"area": area},
                "hovertemplate": "<b>" + fmt + unit + "</b> " + display_name(area, zones)
                                 + "<br>exceeded in %{x:.1f}% of hours<extra></extra>",
            })
        if system is not None:
            line = curve(system)
            top = float(line[0])
            out.append({
                "type": "scatter", "mode": "lines", "name": "the system", "legendrank": 1,
                "x": _values(share, 2),
                "y": _values(line / top * 100.0 if scaled and top > 0 else line, 2),
                "line": {"color": "@ink", "width": 2.5},
                "hovertemplate": "<b>" + fmt + unit + "</b> the system<br>exceeded in "
                                 "%{x:.1f}% of hours<extra></extra>",
            })
        return out

    def view(label: str, scaled: bool) -> Dict:
        return {"label": label, "data": traces(scaled),
                "layout": {"height": 460,
                           "xaxis": {"title": {"text": "share of all modelled hours"},
                                     "ticksuffix": "%", "range": [0, 100]},
                           "yaxis": {"title": {"text": "net load, % of its own highest hour"
                                               if scaled else "net load, GW"},
                                     "ticksuffix": "%" if scaled else "",
                                     "zerolinecolor": "@ink2", "zerolinewidth": 1.5}}}

    return Chart("elec-netload", f"Net-load duration curves by {level}",
                 [view("Share of own peak", True), view("GW", False)],
                 note=f"Demand less wind and solar for every hour of "
                      f"{years_text(years) if years else 'every climate year'}, sorted "
                      "highest first. The left edge is what firm capacity has to cover; below "
                      "zero, wind and solar alone exceed demand. Double-click a name in the "
                      "legend to see one curve alone.")


#: Storage durations worth a guide line, in hours of discharge at full power.
DURATION_GUIDES = ((1, "1 h"), (4, "4 h"), (24, "1 day"), (168, "1 week"), (730, "1 month"),
                   (8760, "1 year"))


def storage_points(workbook: Workbook, inventory: "StorageInventory", grids: Sequence[str],
                   zones: bool) -> pd.DataFrame:
    """Per area and storage technology: discharge GW and usable GWh, where both are stated."""
    grids = set(grids)
    nodes = inventory.by_node
    out = storage_side_power_by_node(workbook, grids, "input")
    if out.empty or not len(nodes):
        return pd.DataFrame(columns=["area", "label", "GW", "GWh"])

    def keyed(frame: pd.DataFrame, column: str, scale: float) -> pd.Series:
        work = frame.assign(area=[area_of(n, zones) for n in frame["node"]],
                            label=[storage_label(g) for g in frame["grid"].astype(str)])
        return work.groupby(["area", "label"], observed=True)[column].sum() * scale

    power = keyed(out, "power_MW", MW_TO_GW).rename("GW")
    energy = keyed(nodes[nodes["grid"].astype(str).isin(grids)], "usable_mean_MWh",
                   1e-3).rename("GWh")
    table = pd.concat([power, energy], axis=1).dropna().reset_index()
    return table[(table["GW"] > 0) & (table["GWh"] > 0)].reset_index(drop=True)


def _duration_text(hours: float) -> str:
    if hours < 48:
        return f"{_num(hours, 1 if hours < 10 else 0)} h"
    if hours < 24 * 60:
        return f"{_num(hours / 24, 0)} days"
    return f"{_num(hours / 730, 0)} months"


#: Inflow hydro that pumps, as the storage figures name it.
PUMPED_INFLOW = "pumped hydro with inflow"


def chart_storage(ctx: "ReportContext", carrier: str) -> Optional[Chart]:
    """Storage as power against energy on log axes, then each of the two by area.

    Power and energy are different facts, and a storage is its ratio: a battery
    sits on the hours lines, a reservoir on the months. Electricity's storage
    has pumped hydro with inflow beside it in every view, because it is charged
    from the power system like the rest. Reservoir and run-of-river hydro is
    in the first view alone, as the context it is: in a bar chart it would
    leave nothing else to see.
    """
    data, zones = ctx.carriers[carrier], ctx.zones
    level = level_header(zones)
    grids = set(data["storage_grids"])
    points = storage_points(ctx.workbook, ctx.inventory, grids, zones)
    series = []
    for label in [l for l in SERIES if l in set(points["label"])] + sorted(
            set(points["label"]) - set(SERIES)):
        part = points[points["label"] == label]
        series.append((label, _tok(label), "circle", part["area"].tolist(),
                       part["GW"].to_numpy(dtype="float64"),
                       part["GWh"].to_numpy(dtype="float64")))
    pumped = pd.DataFrame(columns=["turbine_MW", "storage_MWh"], dtype="float64")
    if carrier == "elec" and len(ctx.hydro_table):
        hydro = ctx.hydro_table[~ctx.hydro_table["grid"].astype(str).isin(grids)]
        pumps = hydro["pump_MW"].fillna(0.0) > 0

        def by_area(part: pd.DataFrame) -> pd.DataFrame:
            table = part.groupby("area", observed=True)[["turbine_MW", "storage_MWh"]].sum()
            return table[(table["turbine_MW"] > 0) & (table["storage_MWh"] > 0)]

        pumped = by_area(hydro[pumps])
        rest = by_area(hydro[~pumps & (hydro["inflow_MWh_yr"].fillna(0.0) > 0)])
        for label, colour, symbol, table in (
                (PUMPED_INFLOW, "@c:psOpen", "circle", pumped),
                ("reservoir and run-of-river hydro", "@ink2", "diamond-open", rest)):
            if len(table):
                series.append((label, colour, symbol, list(table.index),
                               table["turbine_MW"].to_numpy(dtype="float64") * MW_TO_GW,
                               table["storage_MWh"].to_numpy(dtype="float64") * 1e-3))
    views = []
    if series:
        gw = np.concatenate([s[4] for s in series])
        gwh = np.concatenate([s[5] for s in series])
        x_low, x_high = float(gw.min()) / 2.0, float(gw.max()) * 2.0
        y_low, y_high = float(gwh.min()) / 2.0, float(gwh.max()) * 2.0
        traces, notes = _guides(DURATION_GUIDES, x_low, x_high, y_low, y_high)
        # A technology sized as one duration everywhere says so beside its name.
        hours = duration_by_label(ctx.inventory.ratio_facts or {})
        for label, colour, symbol, areas, power, energy in series:
            traces.append({
                "type": "scatter", "mode": "markers",
                "name": f"{label}, {_num(hours[label], 0)} h" if label in hours else label,
                "x": _values(power, 4), "y": _values(energy, 4),
                "text": [f"<b>{display_name(a, zones)}</b> {label}<br>{_num(float(p), 2)} GW, "
                         f"{_num(float(e), 1 if e < 100 else 0)} GWh<br>"
                         f"{_duration_text(float(e / p))} at full power"
                         for a, p, e in zip(areas, power, energy)],
                "hoverinfo": "text", "meta": {"areas": list(areas)},
                "marker": {"color": colour, "symbol": symbol, "size": 11,
                           "line": {"color": colour if symbol.endswith("open") else "@surface",
                                    "width": 1.5}}})
        views.append({
            "label": "Power against energy", "data": traces,
            "layout": {"height": 480, "annotations": notes,
                       "xaxis": {"type": "log", "title": {"text": "discharge power, GW"},
                                 "range": [math.log10(x_low), math.log10(x_high)]},
                       "yaxis": {"type": "log", "title": {"text": "usable energy, GWh"},
                                 "range": [math.log10(y_low), math.log10(y_high)]}},
        })

    def by_technology(label: str, table: pd.DataFrame, title: str, tick: str,
                      digits: int) -> None:
        """One bar view: a row per area, a segment per technology, largest first."""
        table = table.fillna(0.0)
        table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
        table = table[table.sum(axis=1) > 0]
        if not len(table):
            return
        names = [l for l in SERIES if l in table.columns]
        names += [c for c in table.columns if c not in names]
        view = _rows_view(label, table, names, title, zones, digits=digits, tick=tick)
        for trace in view["data"]:
            if trace["name"] == PUMPED_INFLOW:
                trace["marker"] = {"color": "@c:psOpen",
                                   "line": {"color": "@surface", "width": 1}}
        views.append(view)

    table = data["storage"]
    stored = table is not None and not table.empty
    power = (table[[c for c in table.columns if c not in ("charge_GW", "energy_GWh")]]
             if stored else pd.DataFrame())
    nodes = ctx.inventory.by_node
    held = nodes[nodes["grid"].astype(str).isin(grids)] if len(nodes) else pd.DataFrame()
    energy = (held.assign(label=[storage_label(g) for g in held["grid"].astype(str)])
              .pivot_table(index="area", columns="label", values="usable_mean_MWh",
                           aggfunc="sum", fill_value=0.0) * 1e-3
              if len(held) else pd.DataFrame())
    if len(pumped):
        power = power.join((pumped["turbine_MW"] * MW_TO_GW).rename(PUMPED_INFLOW), how="outer")
        energy = energy.join((pumped["storage_MWh"] * 1e-3).rename(PUMPED_INFLOW), how="outer")
    if len(power):
        by_technology("Power, GW", power, "discharge power, GW", " GW", 1)
    if len(energy):
        by_technology("Energy, GWh", energy, "usable energy, GWh", " GWh", 0)
    if not views:
        return None
    note = ("Each dot is one technology in one " + level + ": how fast it can discharge against "
            "how much it holds. The dotted lines join storage of equal duration.")
    if any(s[2] == "diamond-open" for s in series):
        note += (" Reservoir and run-of-river hydro is in the first view only, as open diamonds, "
                 "its turbines against its usable volume: [Hydro](#hydro) has its full account.")
    return Chart(f"{data['slug']}-storage", f"{data['title']} storage by {level}", views,
                 note=note)


def chart_demand_response(ctx: "ReportContext") -> Optional[Chart]:
    """Demand response by area and tier, in GW and against the area's own peak."""
    table, zones = ctx.demand_response, ctx.zones
    if table is None or table.empty:
        return None
    level = level_header(zones)
    tiers = list(table.columns)
    order = table.sum(axis=1).sort_values(ascending=False).index
    table = table.reindex(order)

    def shade(view: Dict) -> Dict:
        for trace in view["data"]:
            place = tiers.index(trace["name"]) / max(len(tiers) - 1, 1)
            trace["marker"] = {"color": f"@seq:{0.3 + 0.65 * place:.2f}",
                               "line": {"color": "@surface", "width": 1}}
        return view

    views = [shade(_rows_view("GW", table, tiers, "demand response, GW", zones, tick=" GW"))]
    peak = ctx.peak
    if peak is not None and len(peak):
        whole = peak.reindex(table.index) * MW_TO_GW
        share = (table.div(whole.where(whole > 0), axis=0) * 100.0).dropna(how="all")
        if len(share):
            views.append(shade(_rows_view("Share of peak", share, tiers,
                                          f"share of the {level}'s highest demand hour", zones,
                                          tick="%")))
    return Chart("elec-demand-response", f"Demand response by {level} and tier", views,
                 note="Tiers from the cheapest, lightest, to the dearest.")


def _line_key(name: str, colour: str, width: float = 3) -> Dict:
    """A legend entry for a line that is not a trace of its own."""
    return {"type": "scatter", "mode": "lines", "x": [None], "y": [None], "name": name,
            "line": {"color": colour, "width": width}, "hoverinfo": "skip"}


def chart_transfer(ctx: "ReportContext", carrier: str) -> Optional[Chart]:
    """A carrier's corridors: on the map, as a matrix, and against each area's own peak.

    A corridor's capacity is the mean of its two directions. The map draws it
    as a line whose width is that capacity, between the centres of its two
    areas; the matrix has the same numbers to a decimal.
    """
    data = ctx.carriers[carrier]
    per_area, matrix, _ = data["transfer"]
    if matrix is None or matrix.empty:
        return None
    zones = ctx.zones
    level, title = level_header(zones), data["title"]
    areas = sorted(set(matrix.index) | set(matrix.columns))
    grid = matrix.reindex(index=areas, columns=areas).fillna(0.0) * MW_TO_GW
    views = []

    asset = ctx.shapes if zones else ctx.countries
    if asset is not None and asset.available:
        geometry = shapes_for_areas(asset, areas, zones)
        centres = {a: _polygons_centroid(p) for a, p in geometry.items()}
        largest = float(grid.to_numpy(dtype="float64").max())
        lines, xs, ys, texts, pairs = [], [], [], [], []
        inside = False
        for i, a in enumerate(areas):
            for b in areas[i + 1:]:
                capacity = float(grid.at[a, b])
                if capacity <= 0 or centres.get(a) is None or centres.get(b) is None:
                    continue
                internal = country_of(a) == country_of(b)
                inside = inside or internal
                (xa, ya), (xb, yb) = centres[a], centres[b]
                lines.append({
                    "type": "scatter", "mode": "lines", "x": [round(xa, 4), round(xb, 4)],
                    "y": [round(ya, 4), round(yb, 4)],
                    "line": {"color": "@s:1/0.9" if internal else "@s:0/0.85",
                             "width": round(1.2 + 7.0 * capacity / largest, 2)},
                    "hoverinfo": "skip", "showlegend": False, "meta": {"ends": [a, b]}})
                for part in (0.25, 0.5, 0.75):
                    xs.append(round(xa + (xb - xa) * part, 4))
                    ys.append(round(ya + (yb - ya) * part, 4))
                    texts.append(f"<b>{_num(capacity)} GW</b><br>{display_name(a, zones)} - "
                                 f"{display_name(b, zones)}")
                    pairs.append([a, b])
        over = lines + [{"type": "scatter", "mode": "markers", "x": xs, "y": ys, "text": texts,
                         "hoverinfo": "text", "showlegend": False,
                         "marker": {"size": 13, "color": "rgba(0,0,0,0)"},
                         "meta": {"pairs": pairs}}]
        keys = [_line_key(f"between {plurals(level)}" if not zones else "between countries",
                          "@s:0")]
        if inside:
            keys.append(_line_key("inside one country", "@s:1"))
        total = (per_area["cross_border_MW"] + per_area["inter_zonal_MW"]) * MW_TO_GW
        view = _map_view("Map", ctx, {a: "@accent/0.13" for a in areas},
                         {a: f"<b>{display_name(a, zones)}</b><br>"
                             f"{_num(float(total.get(a, 0.0)))} GW of {title.lower()} transfer "
                             f"capacity" for a in areas}, keys, over)
        if view:
            views.append(view)

    names = [display_name(a, zones) for a in areas]
    values = grid.to_numpy(dtype="float64")
    views.append({
        "label": "Matrix",
        "data": [{"type": "heatmap", "x": areas, "y": names,
                  "z": [[round(float(v), 2) if v > 0 else None for v in row] for row in values],
                  "colorscale": "@scale:seq", "xgap": 2, "ygap": 2, "hoverongaps": False,
                  "colorbar": {"title": {"text": "GW", "side": "right"}, "thickness": 12,
                               "outlinewidth": 0, "len": 0.6},
                  "hovertemplate": "<b>%{z:,.1f} GW</b><br>%{y} - %{x}<extra></extra>"}],
        "layout": {"xaxis": {"side": "top", "tickangle": -90, "showgrid": False,
                             "type": "category"},
                   "yaxis": {"autorange": "reversed", "categoryorder": "array",
                             "categoryarray": names, "type": "category"},
                   "margin": {"t": 70}},
        "rows": {"axis": "y", "px": 20, "pad": 110}, "cols": {"axis": "x"},
    })

    peak = ctx.peak if carrier == "elec" else data.get("peak")
    if peak is not None and len(peak) and per_area is not None and not per_area.empty:
        whole = peak.reindex(per_area.index)
        share = (per_area[["cross_border_MW", "inter_zonal_MW"]].div(whole.where(whole > 0), axis=0)
                 * 100.0).dropna(how="all").fillna(0.0)
        share = share.loc[share.sum(axis=1).sort_values(ascending=False).index].rename(columns={
            "cross_border_MW": f"to other {plurals(level)}", "inter_zonal_MW": f"inside the {level}"})
        if len(share):
            view = _rows_view("Share of peak", share, list(share.columns),
                              f"transfer capacity as a share of the {level}'s highest demand hour",
                              zones, digits=0, tick="%")
            for trace, colour in zip(view["data"], ("@s:0", "@s:1")):
                trace["marker"] = {"color": colour, "line": {"color": "@surface", "width": 1}}
            view["layout"]["shapes"] = [{"type": "line", "xref": "x", "yref": "paper", "x0": 100,
                                         "x1": 100, "y0": 0, "y1": 1,
                                         "line": {"color": "@ink", "width": 1.5}}]
            views.append(view)
    if not views:
        return None
    return Chart(f"{data['slug']}-transfer", f"{title} transfer capacity between {plurals(level)}",
                 views,
                 note="A corridor is the mean of its two directions, and on the map its width. "
                      "Beyond the line at 100% a " + level + " has more transfer capacity than "
                      "its own highest demand hour."
                      + ("" if zones else " Corridors inside a country show at the bidding-zone "
                                          "level."))


#: Hydro types as a reader names them.
HYDRO_NAMES = {"reservoir": "reservoir", "ror": "run of river", "psOpen": "pumped, with inflow",
               "psClosed": "pumped, closed loop"}


def chart_hydro(table: pd.DataFrame, zones: bool,
                years: Sequence[int] = ()) -> Optional[Chart]:
    """Each area's hydro by type: the water it receives, the storage, and one against the other.

    The third view is the one that says whether an area can carry water from
    one season to the next: storage against a year's inflow on log axes, with
    lines of equal weeks of inflow held.
    """
    if table.empty:
        return None
    level = level_header(zones)
    types = [g for g in HYDRO_TYPE_ORDER if g in set(table["grid"])]
    types += sorted(set(table["grid"]) - set(types))
    names = {g: HYDRO_NAMES.get(g, g) for g in types}

    def wide(column: str) -> pd.DataFrame:
        frame = (table.pivot_table(index="area", columns="grid", values=column, aggfunc="sum")
                 .reindex(columns=types).fillna(0.0) * MWH_TO_TWH)
        frame = frame.loc[frame.sum(axis=1).sort_values(ascending=False).index]
        return frame[frame.sum(axis=1) > 0].rename(columns=names)

    def rows(label: str, frame: pd.DataFrame, unit: str) -> Dict:
        view = _rows_view(label, frame, [names[g] for g in types], unit, zones, digits=2,
                          tick=" TWh")
        for trace in view["data"]:
            grid = next(g for g in types if names[g] == trace["name"])
            trace["marker"] = {"color": f"@c:{grid}" if grid in SERIES else "@c:other",
                               "line": {"color": "@surface", "width": 1}}
        return view

    views = []
    inflow, storage = wide("inflow_MWh_yr"), wide("storage_MWh")
    if len(inflow):
        views.append(rows("Inflow", inflow, "inflow in a mean climate year, TWh/yr"))
    if len(storage):
        views.append(rows("Storage", storage, "usable storage, TWh"))

    fed = table[(table["inflow_MWh_yr"].fillna(0.0) > 0) & (table["storage_MWh"].fillna(0.0) > 0)]
    if len(fed):
        x = fed["inflow_MWh_yr"].to_numpy(dtype="float64") * MWH_TO_TWH
        y = fed["storage_MWh"].to_numpy(dtype="float64") * MWH_TO_TWH
        x_low, x_high = float(x.min()) / 2.0, float(x.max()) * 2.0
        y_low, y_high = float(y.min()) / 2.0, float(y.max()) * 2.0
        traces, notes = _guides(
            [(weeks / 52.14, name) for weeks, name in ((1, "1 week"), (4.35, "1 month"),
                                                       (13, "3 months"), (52.14, "1 year"))],
            x_low, x_high, y_low, y_high)
        for grid in types:
            part = fed[fed["grid"] == grid]
            if part.empty:
                continue
            traces.append({
                "type": "scatter", "mode": "markers", "name": names[grid],
                "x": _values(part["inflow_MWh_yr"] * MWH_TO_TWH, 4),
                "y": _values(part["storage_MWh"] * MWH_TO_TWH, 5),
                "text": [f"<b>{display_name(r.area, zones)}</b> {names[grid]}<br>"
                         f"{_num(r.inflow_MWh_yr * MWH_TO_TWH, 1)} TWh/yr of inflow, "
                         f"{_num(r.storage_MWh * MWH_TO_TWH, 2)} TWh of storage<br>"
                         f"{_num(r.storage_weeks, 1 if r.storage_weeks < 10 else 0)} weeks of "
                         f"inflow held" for r in part.itertuples()],
                "hoverinfo": "text", "meta": {"areas": part["area"].tolist()},
                "marker": {"color": f"@c:{grid}" if grid in SERIES else "@c:other", "size": 11,
                           "line": {"color": "@surface", "width": 1.5}}})
        views.append({
            "label": "Storage against inflow", "data": traces,
            "layout": {"height": 480, "annotations": notes,
                       "xaxis": {"type": "log", "title": {"text": "inflow, TWh/yr"},
                                 "range": [math.log10(x_low), math.log10(x_high)]},
                       "yaxis": {"type": "log", "title": {"text": "usable storage, TWh"},
                                 "range": [math.log10(y_low), math.log10(y_high)]}},
        })
    if not views:
        return None
    return Chart("hydro-water", f"Hydro by {level} and type: inflow and storage", views,
                 note=(f"Inflow is the mean of {years_text(years)}. " if years else "")
                      + "Storage against inflow says who can carry water between seasons: below "
                      "the week line water passes on as it arrives, towards the year line it "
                      "can wait for winter.")


def chart_hydro_volume(hydro: pd.DataFrame, zones: bool) -> Optional[Chart]:
    """Hydro storage sized three ways, one inside the other: by type, by area, and by both."""
    if not len(hydro):
        return None
    level = level_header(zones)
    measures = (("nameplate_MWh", "nameplate", 0.12, 0.78),
                ("usable_envelope_MWh", "seasonal envelope", 0.5, 0.52),
                ("usable_mean_MWh", "usable", 0.95, 0.26))
    types = [g for g in HYDRO_TYPE_ORDER if g in set(hydro["grid"].astype(str))]
    types += sorted(set(hydro["grid"].astype(str)) - set(types))

    def nested(label: str, table: pd.DataFrame, names: List[str],
               rows: Optional[Dict] = None) -> Dict:
        data = []
        for column, name, shade, width in measures:
            data.append({
                "type": "bar", "orientation": "h", "name": name, "y": names,
                "x": _values(table[column] * MWH_TO_TWH), "width": width,
                "marker": {"color": f"@seq:{shade}", "line": {"color": "@surface", "width": 1}},
                "hovertemplate": "<b>%{x:,.2f} TWh</b> " + name + "<br>%{y}<extra></extra>"})
        view = {"label": label, "data": data,
                "layout": {"barmode": "overlay", "barcornerradius": 3,
                           "xaxis": {"title": {"text": "storage, TWh"}},
                           "yaxis": {"autorange": "reversed", "categoryorder": "array",
                                     "categoryarray": names, "showgrid": False}}}
        if rows is None:
            view["layout"]["height"] = 110 + 44 * len(names)
        else:
            view["rows"] = rows
        return view

    columns = [m[0] for m in measures]
    by_type = hydro.groupby(hydro["grid"].astype(str), observed=True)[columns].sum()
    by_type = by_type.reindex(types)
    views = [nested("By type", by_type, [HYDRO_NAMES.get(g, g) for g in types])]
    by_area = hydro.groupby("area", observed=True)[columns].sum()
    by_area = by_area.sort_values("usable_mean_MWh", ascending=False)
    if len(by_area) > 1:
        views.append(nested(f"By {level}", by_area,
                            [display_name(a, zones) for a in by_area.index],
                            {"axis": "y", "px": 28, "pad": 90}))
        both = hydro.groupby(["area", hydro["grid"].astype(str)], observed=True)[columns].sum()
        both = both[both["nameplate_MWh"] > 0]
        place = {a: i for i, a in enumerate(by_name(by_area.index, zones))}
        order = sorted(both.index, key=lambda key: (place[key[0]], types.index(key[1])))
        both = both.reindex(order)
        names = [f"{display_name(area, zones)}, {HYDRO_NAMES.get(grid, grid)}"
                 for area, grid in order]
        if len(names) > len(by_area):
            views.append(nested(f"By {level} and type", both, names,
                                {"axis": "y", "px": 28, "pad": 90, "fixed": True,
                                 "of": {name: area for name, (area, _) in zip(names, order)}}))
    return Chart("hydro-volume", "Hydro storage sized three ways", views,
                 note="Usable is the room to move on an average hour, the seasonal envelope the "
                      "widest swing the bounds permit across a year, the nameplate the ceiling on "
                      "its own."
                      + (f" The views by {level} show the ones picked in the top bar."
                         if len(views) > 1 else ""))


def chart_hydro_floor(minimum: pd.DataFrame, zones: bool) -> Optional[Chart]:
    """How close each storage with a minimum generation comes to its floor, on a log axis."""
    if not len(minimum) or "state" not in minimum.columns:
        return None
    severity = {CHECK_ACT: 0, CHECK_WATCH: 1, CHECK_OK: 2}
    table = minimum.assign(_s=minimum["state"].map(severity)).sort_values(["_s", "closest_hours"])
    hours = table["closest_hours"].to_numpy(dtype="float64")
    short = table["short_hours"].to_numpy(dtype="float64") > 0
    above = hours[np.isfinite(hours) & (hours > 0) & ~short]
    floor = 10.0 ** math.floor(math.log10(float(above.min()))) if len(above) else 1.0
    floor = min(floor, 1.0)
    top = float(above.max()) * 3.0 if len(above) else 100.0
    nodes = [str(n) for n in table["node"]]
    look = {CHECK_OK: ("@ok", "circle"), CHECK_WATCH: ("@warn", "diamond"),
            CHECK_ACT: ("@bad", "x")}
    data = []
    for state in (CHECK_ACT, CHECK_WATCH, CHECK_OK):
        part = table[table["state"] == state]
        if part.empty:
            continue
        xs, ys, texts = [], [], []
        for r in part.itertuples():
            below = r.short_hours > 0
            if not below and not (np.isfinite(r.closest_hours) and r.closest_hours > 0):
                continue
            xs.append(floor if below else float(r.closest_hours))
            ys.append(str(r.node))
            texts.append(f"<b>{r.node}</b>: {state}<br>"
                         + (f"below its floor in {r.windows_short} of "
                            f"{plural(r.windows_run, 'window')}, {_num(r.short_GWh, 1)} GWh short"
                            if below else
                            f"{_num(r.closest_hours, 0)} h of its minimum left at the closest, "
                            f"in {r.closest_year}")
                         + f"<br>minimum {_num(r.minimum_MW, 0)} MW")
        colour, symbol = look[state]
        data.append({"type": "scatter", "mode": "markers", "name": state, "x": _values(xs, 2),
                     "y": ys, "text": texts, "hoverinfo": "text",
                     "marker": {"color": colour, "symbol": symbol, "size": 11,
                                "line": {"color": "@surface", "width": 1.5}}})
    if not data:
        return None
    view = {
        "label": "hours", "data": data,
        "layout": {
            "shapes": [{"type": "line", "xref": "x", "yref": "paper",
                        "x0": MIN_GEN_MARGIN_HOURS, "x1": MIN_GEN_MARGIN_HOURS, "y0": 0, "y1": 1,
                        "line": {"color": "@ink2", "width": 1, "dash": "dot"}}],
            "xaxis": {"type": "log", "range": [math.log10(floor * 0.6), math.log10(top)],
                      "title": {"text": "least water left above the floor, in hours of the "
                                        "minimum generation"}},
            "yaxis": {"autorange": "reversed", "categoryorder": "array", "categoryarray": nodes},
        },
        "rows": {"axis": "y", "px": 20, "pad": 90,
                 "of": {str(n): area_of(str(n), zones) for n in nodes}},
    }
    return Chart("hydro-floor", "How close each storage comes to its floor", [view],
                 note=f"Each storage gives exactly its minimum through every climate window. Left "
                      f"of the dotted line it comes within {MIN_GEN_MARGIN_HOURS:g} hours of its "
                      f"floor; a cross at the left edge is a storage that runs short.")


def chart_inflow_weeks(ctx: "ReportContext") -> Optional[Chart]:
    """Inflow through the year: each area's mean week, and the system with its range of years."""
    hydro, zones = ctx.timeseries.hydro, ctx.zones
    if hydro is None or not hydro.inflow:
        return None
    weeks = min(int(hydro.hours) // HOURS_PER_WEEK, 52)
    if weeks < 8:
        return None
    sums: Dict[str, np.ndarray] = {}
    seen: Dict[str, np.ndarray] = {}
    for node, series in hydro.inflow.items():
        if hydro.grid_of.get(node) not in ctx.hydro_set:
            continue
        block = np.asarray(series, dtype="float64")[:, :weeks * HOURS_PER_WEEK]
        finite = np.isfinite(block).reshape(block.shape[0], weeks, HOURS_PER_WEEK)
        weekly = np.nan_to_num(block).reshape(block.shape[0], weeks, HOURS_PER_WEEK).sum(axis=2)
        count = finite.sum(axis=2)
        weekly = np.divide(weekly, count, out=np.zeros_like(weekly), where=count > 0) * MW_TO_GW
        area = area_of(node, zones)
        sums[area] = sums.get(area, 0.0) + weekly
        seen[area] = np.maximum(seen.get(area, 0), count > 0)
    areas = {a: np.where(seen[a] > 0, sums[a], np.nan) for a in sums
             if float(np.nansum(sums[a])) > 0}
    if not areas:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = {a: np.nanmean(v, axis=0) for a, v in areas.items()}
        system = np.nansum(np.stack(list(areas.values())), axis=0)
        system[~np.any(np.stack([seen[a] for a in areas]) > 0, axis=0)] = np.nan
        low, high = np.nanmin(system, axis=0), np.nanmax(system, axis=0)
        middle = np.nanmean(system, axis=0)
    x = list(range(1, weeks + 1))
    order = by_name(mean, zones)

    def view(label: str, scaled: bool) -> Dict:
        def shown(values: np.ndarray, whole: float) -> List:
            return _values(values / whole * 100.0 if scaled and whole > 0 else values, 3)

        whole = float(np.nanmean(middle))
        unit = "%" if scaled else " GW"
        fmt = "%{y:.0f}" if scaled else "%{y:,.2f}"
        traces = []
        if len(hydro.years) > 1:
            traces += [
                {"type": "scatter", "mode": "lines", "x": x, "y": shown(low, whole),
                 "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False},
                {"type": "scatter", "mode": "lines", "x": x, "y": shown(high, whole),
                 "line": {"width": 0}, "fill": "tonexty", "fillcolor": "@ink/0.10",
                 "name": "the system's lowest to highest year", "hoverinfo": "skip",
                 "legendrank": 2}]
        for area in order:
            traces.append({
                "type": "scatter", "mode": "lines", "name": display_name(area, zones),
                "x": x, "y": shown(mean[area], float(np.nanmean(mean[area]))),
                "line": {"color": "@c:hydro/0.55", "width": 1.3}, "meta": {"area": area},
                "hovertemplate": "<b>" + fmt + unit + "</b> " + display_name(area, zones)
                                 + "<br>week %{x}<extra></extra>"})
        traces.append({
            "type": "scatter", "mode": "lines", "name": "the system", "x": x,
            "legendrank": 1,
            "y": shown(middle, whole), "line": {"color": "@ink", "width": 2.5},
            "hovertemplate": "<b>" + fmt + unit + "</b> the system<br>week %{x}<extra></extra>"})
        return {"label": label, "data": traces,
                "layout": {"height": 440,
                           "xaxis": {"title": {"text": "week of the climate year"},
                                     "range": [1, weeks], "dtick": 4},
                           "yaxis": {"title": {"text": "inflow, % of its own mean week"
                                               if scaled else "inflow, GW"},
                                     "ticksuffix": "%" if scaled else "", "rangemode": "tozero"}}}

    return Chart("hydro-inflow-weeks", "Inflow through the year",
                 [view("Share of own mean", True), view("GW", False)],
                 note=f"The mean week over {years_text(hydro.years)}, one line "
                      f"per {level_header(zones)}. Double-click a name in the legend to see one "
                      f"alone.")


#: The colours of the EV chapter's series, which are roles rather than technologies.
EV_COLOUR = {"fixed charging": "@s:1", "fleet driving": "@s:2",
             "fleet chargers with a car connected": "@s:0"}


def _paint(view: Dict, colours: Dict[str, str]) -> Dict:
    """A view's bars in the colours of their roles, plain: no pattern."""
    for trace in view["data"]:
        if trace.get("type") == "bar" and trace.get("name") in colours:
            trace["marker"] = {"color": colours[trace["name"]],
                               "line": {"color": "@surface", "width": 1}}
    return view


def chart_ev_energy(table: pd.DataFrame, zones: bool, years: Sequence[int] = (),
                    in_demand: bool = False) -> Optional[Chart]:
    """What the cars draw per area, the fixed share and the fleets stacked: TWh/yr, and
    against the area's electricity demand, which holds the fixed share if ``in_demand``."""
    if table is None or table.empty or not (table["total_TWh"].fillna(0.0) > 0).any():
        return None
    level = level_header(zones)
    work = table.sort_values("total_TWh", ascending=False)
    energy = pd.DataFrame({"fixed charging": work["fixed_TWh"],
                           "fleet driving": work["fleet_TWh"]}).fillna(0.0)
    series = list(energy.columns)
    views = [_paint(_rows_view("TWh/yr", energy, series, "what the cars draw, TWh/yr", zones,
                               tick=" TWh"), EV_COLOUR)]
    elec = work["elec_TWh"]
    if elec.notna().any():
        share = energy.div(elec.where(elec > 0), axis=0).fillna(0.0) * 100.0
        views.append(_paint(_rows_view("Against electricity demand", share, series,
                                       f"share of the {level}'s electricity demand", zones,
                                       tick="%"), EV_COLOUR))
    return Chart("ev-energy", f"What electric vehicles draw by {level}", views,
                 note=f"The mean of {years_text(years) if years else 'the climate years'}. Fixed "
                      f"charging is bought in the hour the cars draw it, the fleets' driving when "
                      f"the run chooses. Electricity demand holds "
                      + ("the fixed share." if in_demand else "neither."))


def chart_ev_day(day: pd.DataFrame, years: Sequence[int] = ()) -> Optional[Chart]:
    """The system's mean day: fixed charging, the fleets' driving, and the chargers that
    can fill the fleets, hour by hour."""
    if day is None or day.empty:
        return None
    names = {"fixed": "fixed charging", "driving": "fleet driving",
             "connected": "fleet chargers with a car connected"}
    hours = list(range(24))
    data = []
    for column, name in names.items():
        if column not in day.columns or not day[column].abs().sum() > 0:
            continue
        data.append({
            "type": "scatter", "mode": "lines", "name": name, "x": hours,
            "y": _values(day[column].to_numpy() * MW_TO_GW, 2), "line": {"shape": "hv",
            "color": EV_COLOUR[name], "width": 2.5, "dash": "dot" if column == "connected" else
            "solid"},
            "hovertemplate": "<b>%{y:,.1f} GW</b> " + name + "<br>%{x}:00-%{x}:59<extra></extra>",
        })
    if not data:
        return None
    view = {"label": "GW", "data": data,
            "layout": {"height": 400,
                       "xaxis": {"title": {"text": "hour of the day"}, "range": [0, 23],
                                 "tickvals": list(range(0, 24, 3)),
                                 "ticktext": [f"{h:02d}:00" for h in range(0, 24, 3)]},
                       "yaxis": {"title": {"text": "GW, the mean of every day"},
                                 "rangemode": "tozero"}}}
    return Chart("ev-day", "A mean day of the cars", [view],
                 note=f"Every day of {years_text(years) if years else 'the climate years'} "
                      f"averaged, weekdays and weekends together, for the whole system: picking "
                      f"areas does not change it. Connected chargers are what the fleets can "
                      f"charge in that hour.")


def chart_ev_fleets(table: pd.DataFrame, zones: bool) -> Optional[Chart]:
    """How long each area's fleets last on their batteries, and how fast they refill."""
    if table is None or table.empty or not (table["usable_GWh"].fillna(0.0) > 0).any():
        return None
    work = table[table["usable_GWh"].fillna(0.0) > 0]
    work = work.reindex(by_name(work.index, zones))
    names = [display_name(a, zones) for a in work.index]

    def view(label: str, column: str, axis: str, unit: str, colour: str) -> Optional[Dict]:
        if not work[column].notna().any():
            return None
        return {
            "label": label,
            "data": [{"type": "scatter", "mode": "markers", "name": label, "y": names,
                      "x": _values(work[column], 2),
                      "customdata": [[_num(g, 0), _num(c)] for g, c in
                                     zip(work["usable_GWh"], work["connected_GW"])],
                      "marker": {"color": colour, "size": 11,
                                 "line": {"color": "@surface", "width": 1.5}},
                      "hovertemplate": f"<b>%{{x:,.1f}} {unit}</b><br>%{{y}}<br>%{{customdata[0]}} "
                                       f"GWh usable, %{{customdata[1]}} GW of chargers connected on "
                                       f"average<extra></extra>"}],
            "layout": {"showlegend": False,
                       "xaxis": {"title": {"text": axis}, "rangemode": "tozero"},
                       "yaxis": {"autorange": "reversed", "categoryorder": "array",
                                 "categoryarray": names}},
            "rows": {"axis": "y", "px": 22, "pad": 84},
        }

    views = [v for v in (
        view("Days of driving", "days", "days of the fleets' mean driving the usable band holds",
             "days", EV_COLOUR["fleet driving"]),
        view("Hours to fill", "fill_hours", "hours to fill the usable band at the mean connected "
                                            "charger", "h", EV_COLOUR["fleet chargers with a car "
                                                                     "connected"])) if v]
    if not views:
        return None
    return Chart("ev-fleets", f"What the fleets' batteries hold by {level_header(zones)}", views,
                 note="The usable band is the battery from its floor to full. Days are the band "
                      "over a mean day of the fleets' driving, hours to fill the band over the "
                      "chargers connected on average.")


def chart_fuel_costs(costs: pd.DataFrame, co2: Optional[float]) -> Optional[Chart]:
    """Each priced fuel's cost per MWh burned, its carbon stacked on its price, cheapest first."""
    shown = costs[np.isfinite(costs["price"])]
    if shown.empty:
        return None
    fuels = [str(f) for f in shown["fuel"]]
    price = shown["price"].to_numpy(dtype="float64")
    carbon = np.nan_to_num(shown["carbon"].to_numpy(dtype="float64"))
    total = price + carbon
    carbon_name = f"carbon at {co2:,.0f} EUR/t" if co2 is not None else "carbon"
    data = [{
        "type": "bar", "orientation": "h", "name": "fuel", "y": fuels, "x": _values(price, 2),
        "marker": {"color": "@s:0", "line": {"color": "@surface", "width": 1}},
        "hovertemplate": "<b>%{x:,.1f} EUR/MWh</b> fuel<br>%{y}<extra></extra>",
    }]
    if carbon.any():
        data.append({
            "type": "bar", "orientation": "h", "name": carbon_name, "y": fuels,
            "x": _values(carbon, 2),
            "marker": {"color": "@c:coal & lignite", "line": {"color": "@surface", "width": 1}},
            "hovertemplate": "<b>%{x:,.1f} EUR/MWh</b> carbon<br>%{y}<extra></extra>",
        })
    data.append({
        "type": "scatter", "mode": "text", "y": fuels, "x": _values(total, 2),
        "text": [f"  {v:,.0f}" for v in total], "textposition": "middle right",
        "textfont": {"color": "@ink2", "size": 11.5}, "cliponaxis": False,
        "hoverinfo": "skip", "showlegend": False,
    })
    view = {
        "label": "EUR/MWh", "data": data,
        "layout": {
            "barmode": "stack", "barcornerradius": 3,
            "xaxis": {"title": {"text": "EUR per MWh of fuel burned"},
                      "range": [0, float(total.max()) * 1.1]},
            "yaxis": {"autorange": "reversed", "categoryorder": "array", "categoryarray": fuels},
        },
        "rows": {"axis": "y", "px": 24, "pad": 84},
    }
    return Chart("fuel-costs", "What a MWh of each fuel costs with its carbon paid", [view],
                 note="Cheapest first: the order in which the fuels compete. It is an order of "
                      "fuels, not plants; each unit's efficiency can still reorder it.")


#: How each quantity that moves between climate years is drawn.
_VARYING_COLOUR = {"demand_elec": "@s:6", "demand_dheat": "@s:1", "vre": "@c:wind onshore",
                   "inflow_hydro": "@c:hydro"}


def chart_climate_years(timeseries: Timeseries, material: Sequence[str],
                        zones: bool) -> Optional[Chart]:
    """Each climate year against the mean: the system's four quantities, then each by area.

    Everything is a percentage of the area's own mean, which is what lets
    demand and inflow share a scale, and a small area sit beside a large one.
    """
    annual = timeseries.annual
    if annual.empty or len(timeseries.years) < 2:
        return None
    level = level_header(zones)
    labels = dict(_VARYING)
    keys = [k for k, _ in _VARYING if (annual["key"] == k).any()]
    views = []

    system = []
    for key in keys:
        part = annual[annual["key"] == key].groupby("year", observed=True)["TWh"].sum()
        mean = float(part.mean())
        if not mean > 0:
            continue
        system.append({
            "type": "scatter", "mode": "lines+markers", "name": labels[key],
            "x": [int(y) for y in part.index], "y": _values((part / mean - 1.0) * 100.0, 2),
            "customdata": _values(part, 1),
            "line": {"color": _VARYING_COLOUR[key], "width": 2}, "marker": {"size": 5},
            "hovertemplate": "<b>%{y:+.1f}%</b> " + labels[key]
                             + " in %{x}<br>%{customdata:,.1f} TWh<extra></extra>"})
    if system:
        views.append({"label": "System", "data": system,
                      "layout": {"height": 420, "hovermode": "x unified",
                                 "xaxis": {"title": {"text": "climate year"}},
                                 "yaxis": {"title": {"text": "difference from the mean of all "
                                                             "years"},
                                           "ticksuffix": "%", "zerolinecolor": "@ink2",
                                           "zerolinewidth": 1.5}}})
    for key in keys:
        part = annual[annual["key"] == key]
        wide = part.pivot_table(index="area", columns="year", values="TWh", aggfunc="sum")
        mean = wide.mean(axis=1)
        wide = wide[mean > 0]
        if key == "inflow_hydro" and material:
            wide = wide[wide.index.isin(set(material))]
        if wide.empty:
            continue
        wide = wide.reindex(by_name(wide.index, zones))
        mean = wide.mean(axis=1)
        anomaly = wide.div(mean, axis=0).sub(1.0).mul(100.0)
        finite = np.abs(anomaly.to_numpy(dtype="float64"))
        finite = finite[np.isfinite(finite)]
        if not len(finite):
            continue
        reach = max(1.0, float(np.ceil(np.percentile(finite, 98))))
        names = [display_name(a, zones) for a in wide.index]
        views.append({
            "label": _capitalised(labels[key]),
            "data": [{"type": "heatmap", "x": [int(y) for y in wide.columns], "y": names,
                      "z": [_values(row, 1) for row in anomaly.to_numpy(dtype="float64")],
                      "customdata": [_values(row, 2) for row in wide.to_numpy(dtype="float64")],
                      "colorscale": "@scale:div", "zmid": 0, "zmin": -reach, "zmax": reach,
                      "xgap": 1, "ygap": 1, "hoverongaps": False,
                      "colorbar": {"title": {"text": "% from own mean", "side": "right"},
                                   "ticksuffix": "%", "thickness": 12, "outlinewidth": 0,
                                   "len": 0.7},
                      "hovertemplate": "<b>%{z:+.1f}%</b> " + labels[key] + " in %{x}<br>%{y}: "
                                       "%{customdata:,.2f} TWh<extra></extra>"}],
            "layout": {"xaxis": {"title": {"text": "climate year"}, "showgrid": False,
                                 "dtick": 5 if len(wide.columns) > 15 else 1},
                       "yaxis": {"autorange": "reversed", "categoryorder": "array",
                                 "categoryarray": names, "type": "category"}},
            "rows": {"axis": "y", "px": 20, "pad": 100},
        })
    if not views:
        return None
    return Chart("climate-years", "Each climate year against the mean", views,
                 note=f"The system's quantities year by year, then each one by {level}: a cell "
                      f"is that {level}'s year as a difference from its own mean. The colour "
                      f"scale of each view ends where 98% of its cells do.")


def chart_correlations(correlations: pd.DataFrame, floor: Optional[float],
                       zones: bool) -> Optional[Chart]:
    """Does a poor year for the resource fall in a high-demand year, area by area.

    Negative is the harder side: the resource is low in the years demand is
    high, so the two bad years are one year. The axis says so at its ends.
    """
    if correlations is None or correlations.empty:
        return None
    names = [display_name(a, zones) for a in correlations["area"]]
    data = []
    for column, label, colour, symbol in (
            ("vre", "demand and wind and solar", "@c:wind onshore", "circle"),
            ("hydro", "demand and hydro inflow", "@c:hydro", "diamond")):
        if column not in correlations.columns or not correlations[column].notna().any():
            continue
        data.append({
            "type": "scatter", "mode": "markers", "name": label, "y": names,
            "x": _values(correlations[column], 2),
            "marker": {"color": colour, "symbol": symbol, "size": 10,
                       "line": {"color": "@surface", "width": 1.5}},
            "hovertemplate": "<b>r = %{x:+.2f}</b> " + label + "<br>%{y}<extra></extra>"})
    if not data:
        return None
    shapes = []
    if floor is not None:
        shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": -floor, "x1": floor,
                       "y0": 0, "y1": 1, "fillcolor": "@line/0.6", "line": {"width": 0},
                       "layer": "below"})
    view = {"label": "r", "data": data,
            "layout": {"shapes": shapes,
                       "xaxis": {"title": {"text": "correlation between the year's demand and "
                                                   "the year's resource"},
                                 "range": [-1.05, 1.05], "zerolinecolor": "@ink2",
                                 "tickvals": [-1, -0.5, 0, 0.5, 1],
                                 "ticktext": ["-1<br><b>harder</b>", "-0.5", "0", "0.5",
                                              "1<br><b>easier</b>"]},
                       "yaxis": {"autorange": "reversed", "categoryorder": "array",
                                 "categoryarray": names}},
            "rows": {"axis": "y", "px": 20, "pad": 100}}
    return Chart("climate-correlations",
                 "Does a poor year for the resource come with a high-demand year?", [view],
                 note="Negative makes the system **harder** to run: the resource is low in the "
                      "years demand is high, so the bad years arrive together. Positive makes it "
                      "**easier**: the resource rises with demand."
                      + (f" Inside the grey band, |r| below {_num(floor, 2)}, a correlation "
                         f"cannot be told from noise with this many years."
                         if floor is not None else ""))


# ============================================================================
# Checks
# ============================================================================

#: A check's state. Only one of them asks for anything, and the report says so
#: before the table, so a row that is not "ok" does not read as a failure.
CHECK_OK = "ok"
CHECK_WATCH = "watch"
CHECK_ACT = "act"
CHECK_NOT_RUN = "not run"

CHECK_MEANING = {
    CHECK_OK: "nothing found",
    CHECK_WATCH: "nothing in the data is wrong, but it is close to a limit or a known gap, "
                 "and worth knowing when reading a run",
    CHECK_ACT: "the data as written cannot do what it asks: a run will lean on penalties or "
               "dummy variables, or carry capacity that can never run -- follow it up before "
               "trusting one",
    CHECK_NOT_RUN: "the files this check needs were not read",
}


class Check(NamedTuple):
    name: str
    result: str
    state: str


def production_without_sink(workbook: Workbook, timeseries: Timeseries) -> Dict[str, Dict]:
    """Per carrier, the nodes whose production has nowhere to go.

    A node's output can go to demand on it (a ``ts_influx`` series or a negative
    constant ``influx``), to a unit that consumes it, to a price node's market,
    or over a corridor to a node that has one of those. Corridors are followed
    to the end, so a chain of nodes with one sink between them is served. A
    storage on the node is not a sink: it fills once and then the output stops.

    Returns ``{carrier: {"nodes": [(node, MW)], "unknown": bool}}``, largest
    first. ``unknown`` marks a carrier whose demand is in timeseries files that
    were not read, so its answer is not known.
    """
    io = workbook.p_gnu_io
    gn = workbook.p_gn
    if io.empty or not {"grid", "node", "input_output"} <= set(io.columns):
        return {}
    io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1]
    capacity = pd.to_numeric(io["capacity"], errors="coerce").fillna(0.0)
    side, grid, node = (io["input_output"].astype(str), io["grid"].astype(str),
                        io["node"].astype(str))

    sinks: set = set()
    sinks.update(node[(side == "input") & (capacity > 0)])
    if not gn.empty and {"grid", "node"} <= set(gn.columns):
        influx = col_or(gn, "influx", 0.0).fillna(0.0)
        priced = col_or(gn, "usePrice", 0.0).fillna(0.0) == 1
        sinks.update(gn.loc[(influx < 0) | priced, "node"].astype(str))
    for nodes in timeseries.demand_nodes.values():
        sinks.update(nodes)

    # Nodes joined by a corridor share their sinks.
    parent: Dict[str, str] = {}

    def root(n: str) -> str:
        while parent.get(n, n) != n:
            n = parent[n]
        return n

    gnn = workbook.p_gnn
    if not gnn.empty and {"from_node", "to_node"} <= set(gnn.columns):
        open_link = pd.to_numeric(col_or(gnn, "transferCap", 0.0), errors="coerce").fillna(0.0) > 0
        for a, b in zip(gnn.loc[open_link, "from_node"].astype(str),
                        gnn.loc[open_link, "to_node"].astype(str)):
            parent[root(a)] = root(b)
    served = {root(n) for n in sinks}

    out: Dict[str, Dict] = {}
    produced = io[(side == "output") & (capacity > 0)].assign(
        _cap=capacity, _grid=grid, _node=node)
    for carrier, _, _ in CARRIERS:
        part = produced[produced["_grid"] == carrier]
        if part.empty:
            continue
        if carrier in DEMAND_FAMILY and not timeseries.available:
            out[carrier] = {"nodes": [], "unknown": True}
            continue
        per_node = part.groupby("_node", observed=True)["_cap"].sum()
        stranded = [(n, float(mw)) for n, mw in per_node.sort_values(ascending=False).items()
                    if root(n) not in served]
        out[carrier] = {"nodes": stranded, "unknown": False}
    return out


def _peak_by_area(timeseries: Timeseries, workbook: Workbook, carrier: str,
                  zones: bool) -> pd.Series:
    """Each area's highest hour of demand for one carrier, MW.

    The hourly series where there is one, on the area's own coincident hours;
    otherwise the constant rate, which is its own peak. Never both: the
    constant is ignored wherever a series exists.
    """
    hourly = timeseries.hourly.get(f"demand_{carrier}")
    if hourly is not None and timeseries.areas and float(np.abs(hourly).sum()) > 0:
        peak = pd.Series(hourly.max(axis=0), index=timeseries.areas, dtype="float64")
        return peak[peak > 0]
    constant = constant_demand(workbook, carrier, zones)
    if constant.empty:
        return pd.Series(dtype="float64")
    return (constant.set_index("area")["mean"] / MWH_TO_TWH / HOURS_PER_YEAR).astype("float64")


def _exports_by_area(workbook: Workbook, carrier: str, zones: bool) -> pd.Series:
    """Transfer capacity out of each area for one carrier, MW, each direction on its own."""
    gnn = workbook.p_gnn
    if gnn.empty or not {"grid", "from_node", "to_node"} <= set(gnn.columns):
        return pd.Series(dtype="float64")
    rows = gnn[gnn["grid"].astype(str) == carrier]
    if rows.empty:
        return pd.Series(dtype="float64")
    frm = [area_of(n, zones) for n in rows["from_node"]]
    to = [area_of(n, zones) for n in rows["to_node"]]
    cap = pd.to_numeric(col_or(rows, "transferCap", 0.0), errors="coerce").fillna(0.0)
    leaving = pd.Series(cap.to_numpy(), index=frm)[[a != b for a, b in zip(frm, to)]]
    return leaving.groupby(level=0).sum().astype("float64")


def capacity_against_uses(workbook: Workbook, classification: Classification,
                          timeseries: Timeseries, carrier: str, zones: bool) -> pd.DataFrame:
    """Per area: dispatchable production capacity against everything that could take it.

    What could take a carrier's output in its busiest hour is the area's peak
    demand, the capacity of every unit that consumes the carrier, and the
    capacity to export it. Production beyond all three together can never run,
    whatever Backbone decides. Weather-driven output and storage are left out
    of production, since neither runs at nameplate against a peak.

    Columns, GW: production, peak, consumers, exports, uses (the last three
    summed with the peak), and ``ratio`` = production / uses, infinite where
    production has no use at all. ``timeseries`` must be at the report's level.
    Empty for a carrier whose demand is in series that were not read: its peak
    is not known, and a zero in its place would flag every area.
    """
    columns = ["production", "peak", "consumers", "exports", "uses", "ratio"]
    if carrier in DEMAND_FAMILY and not timeseries.available:
        return pd.DataFrame(columns=columns, dtype="float64")
    rows = classification.rows
    rows = rows[(rows["carrier"] == carrier)
                & ~rows["label"].isin(NOT_DISPATCHABLE.get(carrier, frozenset()))]
    production = (rows.assign(area=[area_of(n, zones) for n in rows["node"]])
                  .groupby("area", observed=True)["capacity"].sum()) if len(rows) else \
        pd.Series(dtype="float64")
    consumption = consumption_capacity(workbook, carrier, zones, timeseries.units_in_demand)
    consumers = (consumption.groupby("area", observed=True)["capacity"].sum()
                 if not consumption.empty else pd.Series(dtype="float64"))
    table = pd.DataFrame({
        "production": production,
        "peak": _peak_by_area(timeseries, workbook, carrier, zones),
        "consumers": consumers,
        "exports": _exports_by_area(workbook, carrier, zones),
    }).fillna(0.0) * MW_TO_GW
    table = table[(table["production"] > 0) | (table["peak"] > 0)]
    table["uses"] = table["peak"] + table["consumers"] + table["exports"]
    with np.errstate(divide="ignore", invalid="ignore"):
        table["ratio"] = np.where(table["uses"] > 0, table["production"] / table["uses"],
                                  np.where(table["production"] > 0, np.inf, np.nan))
    return table


def oversized(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``capacity_against_uses`` whose production can never all run.

    Largest stranded capacity first: 65 GW at 4.9x matters more than 0.7 GW at 8.6x.
    Production with no use at all is left to the nowhere-to-go check, which
    names its nodes, so the same capacity is not reported twice.
    """
    if table is None or table.empty:
        return pd.DataFrame()
    big = table[(table["ratio"] >= OVERSIZE_RATIO) & np.isfinite(table["ratio"])]
    stranded = (big["production"] - big["uses"]).clip(lower=0.0)
    return big.assign(stranded=stranded).sort_values("stranded", ascending=False)


def _ratio_text(ratio: float) -> str:
    return "no use" if np.isinf(ratio) else f"{ratio:.1f}x"


def run_checks(workbook: Workbook, classification: Classification, transfer: Dict,
               served_by_timeseries: Sequence[str] = ()) -> List[Check]:
    """Structurally impossible values, plus the known gaps worth watching.

    Nothing here is a judgement about whether a number is plausible. A check
    that fires on correct data every run is not strict, it is broken, so a
    capacity-to-peak ratio or a capacity-factor band -- both of which have
    defensible extremes in the shipped scenarios -- is shown sorted in a table
    instead of being judged here.
    """
    checks = []

    def add(name: str, result: str, ok: bool) -> None:
        checks.append(Check(name, result, CHECK_OK if ok else CHECK_ACT))


    negatives = []
    io = workbook.p_gnu_io
    if "capacity" in io.columns and (pd.to_numeric(io["capacity"], errors="coerce") < 0).any():
        negatives.append("capacity")
    gnn = workbook.p_gnn
    if "transferCap" in gnn.columns and (pd.to_numeric(gnn["transferCap"], errors="coerce") < 0).any():
        negatives.append("transferCap")
    ne = workbook.n_emission
    if "value" in ne.columns and (ne["value"] < 0).any():
        negatives.append("emission factor")
    add(
        "Negative capacity, transferCap or emission factor",
        "none" if not negatives else f"found in {', '.join(negatives)}",
        not negatives,
    )

    # A constant influx is overridden by a timeseries, never added to it -- the
    # Backbone gates it on `not gn_influxTs(grid, node)`. A node carrying both has a
    # number in the workbook that does nothing, and nothing would say so.
    gn = workbook.p_gn
    with_constant = set()
    if not gn.empty and "influx" in gn.columns and "grid" in gn.columns:
        live = col_or(gn, "influx", 0.0).fillna(0.0) != 0
        with_constant = {(str(g), str(n)) for g, n in zip(gn.loc[live, "grid"],
                                                          gn.loc[live, "node"])}
    overridden = sorted(f"{n}" for g, n in with_constant if g in served_by_timeseries)
    add(
        "Constant influx on a node that also has a timeseries",
        (f"none of {plural(len(with_constant), 'node')} with a constant influx" if not overridden
         else f"the constant is ignored on {summarise(overridden)}"),
        not overridden,
    )

    priced = gn[col_or(gn, "usePrice", 0.0).fillna(0.0) == 1] if not gn.empty else pd.DataFrame()
    bad_price = priced[pd.to_numeric(col_or(priced, "price", np.nan), errors="coerce").fillna(0) <= 0] \
        if not priced.empty else pd.DataFrame()
    add(
        "Price at or below zero on a priced node",
        f"none of {plural(len(priced), 'priced node')}" if bad_price.empty
        else f"{len(bad_price)}: {summarise(bad_price['node'].tolist())}",
        bad_price.empty,
    )

    add(
        "One-way transfer capacity (the other direction is zero)",
        f"none of {plural(transfer.get('pairs', 0), 'corridor')}" if not transfer.get("one_way")
        else plural(transfer["one_way"], "corridor"),
        not transfer.get("one_way"),
    )

    unlabelled = classification.unlabelled
    by_reason = {}
    if not unlabelled.empty:
        for reason, group in unlabelled.groupby("reason", observed=True):
            by_reason[str(reason)] = float(group["capacity"].sum() * MW_TO_GW)
    real = {r: gw for r, gw in by_reason.items() if gw > 0}
    add(
        "Unit capacity the technology grouping has no home for",
        "none -- every unit matched a group" if not real
        else "; ".join(f"{gw:,.1f} GW, {r}" for r, gw in sorted(real.items(), key=lambda x: -x[1])),
        not real,
    )

    boundary = workbook.boundary
    if boundary.empty or "param_gnBoundaryTypes" not in boundary.columns:
        add("Storage row claiming a constant but carrying none", "no storage rows", True)
    else:
        upward = boundary[boundary["param_gnBoundaryTypes"].astype(str) == "upwardLimit"]
        claims = upward[col_or(upward, "useConstant", 0.0).fillna(0.0) == 1]
        missing = claims[col_or(claims, "constant", np.nan).isna()]
        add(
            "Storage row claiming a constant but carrying none",
            f"none of {plural(len(claims), 'row')}" if missing.empty
            else f"{len(missing)}: {summarise(missing['node'].tolist())}",
            missing.empty,
        )

    # A flow unit generates its capacity times its ts_cf, so without a series it
    # never generates at all: capacity that can never run, like any other.
    flow_unit = workbook.flow_unit
    flows = set(str(f) for f in flow_unit.get("flow", pd.Series(dtype=str)).unique())
    without = sorted(flows - set(VRE_FAMILIES))
    parts = []
    for flow in without:
        units = set(flow_unit.loc[flow_unit["flow"].astype(str) == flow, "unit"].astype(str))
        rows = classification.rows[classification.rows["unit"].astype(str).isin(units)]
        parts.append(f"{flow}: {plural(len(units), 'unit')}, "
                     f"{_num(float(rows['capacity'].sum()) * MW_TO_GW)} GW")
    checks.append(Check(
        "Flow with units but no capacity-factor timeseries",
        "none" if not without
        else "; ".join(parts) + ". With no profile these units never generate",
        CHECK_ACT if without else CHECK_OK,
    ))
    return checks


def carrier_check_rows(stranded: Dict[str, Dict],
                       against_uses: Dict[str, pd.DataFrame]) -> List[Check]:
    """The two checks that set production against what could take it."""
    titles = {grid: title.lower() for grid, title, _ in CARRIERS}
    rows = []

    name = "Production with nowhere to go"
    found = [(c, v["nodes"]) for c, v in stranded.items() if v["nodes"]]
    unknown = [c for c, v in stranded.items() if v["unknown"]]
    if found:
        parts = []
        for carrier, nodes in found:
            gw = sum(mw for _, mw in nodes) * MW_TO_GW
            parts.append(f"{titles.get(carrier, carrier)}: {plural(len(nodes), 'node')}, "
                         f"{_num(gw)} GW -- {summarise([n for n, _ in nodes])}")
        text = "; ".join(parts) + ". No demand, consumer, price or corridor takes their output"
        if unknown:
            text += (f"; not known for {and_join([titles.get(c, c) for c in unknown])}, whose "
                     f"demand series were not read")
        rows.append(Check(name, text, CHECK_ACT))
    elif unknown:
        rows.append(Check(name, f"not known for {and_join([titles.get(c, c) for c in unknown])}, "
                                f"whose demand series were not read", CHECK_NOT_RUN))
    else:
        rows.append(Check(name, "none: every node that produces has something to take its "
                                "output", CHECK_OK))

    name = f"Production capacity at least {OVERSIZE_RATIO:g}x what can take it"
    parts = []
    for carrier, table in against_uses.items():
        big = oversized(table)
        if len(big):
            parts.append(f"{titles.get(carrier, carrier)} in "
                         + summarise([f"{a} ({_ratio_text(r)})"
                                      for a, r in zip(big.index, big["ratio"])]))
    if parts:
        rows.append(Check(name, "; ".join(parts) + ". See Consumption in each carrier's chapter",
                          CHECK_ACT))
    else:
        rows.append(Check(name, "none", CHECK_OK))
    return rows


def hydro_check_rows(result: "HydroChecks") -> List[Check]:
    """The hydro checks as rows of the Checks table.

    The minimum-generation check gets a row only when a storage node cannot carry its
    minimum. Storage nodes that come close are the ordinary state of run-of-river,
    and the Closest to floor table shows them.
    """
    rows = []
    minimum = result.minimum

    name = "Hydro minimum generation against inflow"
    act = (sorted(minimum.loc[minimum["state"] == CHECK_ACT, "node"])
           if len(minimum) and "state" in minimum.columns else [])
    beyond = (sorted(minimum.loc[minimum["beyond_turbines"], "node"])
              if len(minimum) and "beyond_turbines" in minimum.columns else [])
    if act:
        rows.append(Check(name, f"{plural(len(act), 'storage node')} cannot carry their minimum: "
                                f"{summarise(act)}", CHECK_ACT))
    elif result.skipped and beyond:
        rows.append(Check(name, f"{plural(len(beyond), 'storage node')} ask more than their turbines "
                                f"can give: {summarise(beyond)}", CHECK_ACT))

    name = "Hydro inflow a storage cannot pass with turbines and spill at full"
    overflow = result.overflow
    if result.skipped:
        rows.append(Check(name, f"inflow was not read: {result.skipped}", CHECK_NOT_RUN))
    elif not len(overflow):
        rows.append(Check(name, "no storage node with a ceiling receives inflow", CHECK_OK))
    else:
        over = list(overflow.loc[overflow["state"] == CHECK_ACT, "node"])
        if over:
            rows.append(Check(name, f"{plural(len(over), 'storage node')} overflow: {summarise(over)}",
                              CHECK_ACT))
        else:
            rows.append(Check(name, f"none of {plural(len(overflow), 'storage node')} overflows in "
                                    f"{plural(result.windows, 'climate window')}", CHECK_OK))
    return rows


# ============================================================================
# The report
# ============================================================================

def md_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    """A markdown table. Returns '' for no rows, so a caller can skip a section."""
    if not rows:
        return ""
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(out)


def _num(value, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{value:,.{digits}f}"


class Cell(NamedTuple):
    """A table cell with a mark: ``bad`` is a value the reader should look at."""
    text: str
    mark: str = ""


class Finding(NamedTuple):
    """One thing that stands out in a chapter: its essence first, then where the detail is."""
    title: str
    text: str
    #: ``warn`` asks the reader to look; ``ok`` says a question was asked and passed.
    state: str
    badge: str
    anchor: str
    where: str


@dataclass
class Report:
    """The report as blocks, written once and rendered twice.

    ``html()`` is the body of report.html, one file that opens anywhere with
    its styles, script, figures and their data inside it. ``text()`` is
    report.md, the numbers alone, for a diff and for a reader without a
    browser: a figure is there as its title and the table of its numbers, and a
    block markdown cannot show -- a fold, a strip of key numbers, the
    abstract's diagram -- as its plain content.
    """
    blocks: List[tuple] = field(default_factory=list)
    #: (level, title, anchor) of every heading, for the contents list.
    toc: List[Tuple[int, str, str]] = field(default_factory=list)

    def add(self, text: str = "") -> None:
        """A line of markdown. Blank lines separate paragraphs and lists."""
        self.blocks.append(("line", text))

    def heading(self, anchor: str, title: str, level: int = 2) -> None:
        self.blocks.append(("heading", level, title, anchor))
        self.toc.append((level, title, anchor))

    def table(self, headers, rows) -> None:
        if rows:
            self.blocks.append(("table", list(headers), [list(r) for r in rows]))

    def chart(self, chart: Optional[Chart]) -> bool:
        """A figure, where there is one to draw. Says whether there was."""
        if chart is None or not any(view.get("data") for view in chart.views):
            return False
        self.blocks.append(("chart", chart))
        return True

    def title(self, text: str) -> None:
        self.blocks.append(("title", text))

    def lede(self, text: str) -> None:
        self.blocks.append(("lede", text))

    def abstract(self, svg: str, file: str, alt: str,
                 key: Sequence[Tuple[str, str, str]]) -> None:
        """The graphical abstract: a diagram whose numbered badges are the key's items.

        ``svg`` is the diagram drawn into the page, ``file`` the same diagram
        beside report.md, and each key item ``(title, anchor, text)``.
        """
        self.blocks.append(("abstract", svg, file, alt, list(key)))

    def contents(self, toc: Sequence[Tuple[int, str, str]]) -> None:
        """The contents list of report.md. The page builds its own from its sections."""
        self.blocks.append(("contents", list(toc)))

    def footer(self, text: str) -> None:
        self.blocks.append(("footer", text))

    def strip(self, items: Sequence[Tuple[str, str]]) -> None:
        """Key numbers, each a label and a line."""
        if items:
            self.blocks.append(("strip", list(items)))

    def findings(self, items: Sequence[Finding]) -> None:
        if items:
            self.blocks.append(("findings", list(items)))

    def glance(self, items: Sequence[Tuple[str, str]]) -> None:
        """Terms and what each means: a table's columns, a check's states."""
        if items:
            self.blocks.append(("glance", list(items)))

    def meters(self, items: Sequence[Tuple[str, str, float, float, str]]) -> None:
        """Shares, each of its own whole: ``(name, where, part, whole, text)``."""
        if items:
            self.blocks.append(("meters", list(items)))

    def callout(self, text: str) -> None:
        self.blocks.append(("callout", text))

    @contextmanager
    def fold(self, summary: str):
        """Detail most readers skip: folded shut on the page, inline in markdown."""
        self.blocks.append(("fold", summary))
        try:
            yield
        finally:
            self.blocks.append(("/fold",))

    def text(self) -> str:
        return _render_markdown(self.blocks)

    def html(self) -> Tuple[str, str, str, Dict[str, Dict]]:
        """``(title, lede, body, figures)`` of the page; the figures by name, as data."""
        return _render_html(self.blocks)


def _md_cell(cell) -> str:
    if isinstance(cell, Cell):
        return f"**{cell.text}**" if cell.mark else cell.text
    return "" if cell is None else str(cell)


def _render_markdown(blocks: Sequence[tuple]) -> str:
    out: List[str] = []
    for block in blocks:
        kind = block[0]
        if kind == "line":
            out.append(block[1])
        elif kind == "heading":
            _, level, title, anchor = block
            out += [f'<a id="{anchor}"></a>', "", f"{'#' * level} {title}", ""]
        elif kind == "table":
            out += [md_table(block[1], [[_md_cell(c) for c in row] for row in block[2]]), ""]
        elif kind == "chart":
            chart = block[1]
            out += [f"*Figure in report.html: {chart.title}.*", ""]
        elif kind == "title":
            out += [f"# {block[1]}", ""]
        elif kind == "lede":
            out += [block[1], ""]
        elif kind == "abstract":
            _, _, name, alt, key = block
            out += [f"![{alt}]({name})", ""]
            out += [f"{i}. **[{title}](#{anchor})**: {text}"
                    for i, (title, anchor, text) in enumerate(key, 1)] + [""]
        elif kind == "contents":
            out += ["## Contents", ""]
            out += [("1. " if depth == 2 else "   - ") + f"[{title}](#{anchor})"
                    for depth, title, anchor in block[1]] + [""]
        elif kind == "footer":
            out += ["---", "", f"*{block[1]}*"]
        elif kind == "strip":
            out += [f"- **{label}**: {value}" for label, value in block[1]] + [""]
        elif kind == "findings":
            out += [f"- **{f.title}.** {f.text}" for f in block[1]] + [""]
        elif kind == "glance":
            out += [f"- **{term}**: {text}" for term, text in block[1]] + [""]
        elif kind == "meters":
            out += [f"- **{name}**: {text} ({where})" for name, where, _, _, text in block[1]] + [""]
        elif kind == "callout":
            out += [f"> {block[1]}", ""]
        elif kind == "fold":
            out += [f"**{block[1]}**", ""]
    return "\n".join(out).rstrip() + "\n"


# ---- the page --------------------------------------------------------------

#: The page's own styles and script, beside docs/assets/docs.css whose looks it
#: shares. All three are copied into every report.html, so the file needs nothing
#: beside it.
PAGE_ASSETS = Path(__file__).resolve().parent / "summary_page"
DOCS_CSS = _REPO_ROOT / "docs" / "assets" / "docs.css"

#: A first cell that names an area -- 'NOS1 (Norway)', 'DE (Germany)' -- or a
#: node in one, 'NOS1_psOpen'. Such a row answers the page's area filter.
_AREA_CELL = re.compile(r"^(?:([A-Z]{2}(?:[A-Z0-9]{2})?) \(([^)]*)\)|([A-Z]{2}[A-Z0-9]{2})_\S+)$")
_NUMBER = re.compile(r"^[-+−]?[\d,]*\.?\d+\s*(%|x|GW|MW|GWh|TWh)?$")
_TOTAL_ROWS = {"total", "system"}


def _inline(text) -> str:
    """The markdown this report writes inside a line, as HTML: code, bold, links,
    italics, and the plain-text dash `` -- `` set as a typeset one."""
    codes: List[str] = []

    def keep(match) -> str:
        codes.append(match.group(1))
        return f"\x00{len(codes) - 1}\x00"

    out = re.sub(r"`([^`]+)`", keep, str(text))
    out = html.escape(out, quote=False).replace(" -- ", " – ")
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"\[([^\]]+)\]\((#[^)\s]+)\)", r'<a href="\2">\1</a>', out)
    out = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)\*(?![\w*])", r"<em>\1</em>", out)
    return re.sub("\x00(\\d+)\x00",
                  lambda m: f"<code>{html.escape(codes[int(m.group(1))], quote=False)}</code>", out)


def _plain_cell(cell) -> str:
    text = cell.text if isinstance(cell, Cell) else ("" if cell is None else str(cell))
    return text.replace("**", "").strip()


def _html_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    """A table whose number columns align right, whose area rows answer the filter,
    and whose total row stays last when the reader sorts it."""
    body_rows = [r for r in rows if _plain_cell(r[0]).lower() not in _TOTAL_ROWS]
    numeric = [j > 0 and any(_NUMBER.match(_plain_cell(r[j])) for r in body_rows)
               and all(_NUMBER.match(_plain_cell(r[j])) or _plain_cell(r[j]) in ("-", "")
                       for r in body_rows)
               for j in range(len(headers))]
    head = "".join(f'<th{" class=n" if numeric[j] else ""}>{_inline(h)}</th>'
                   for j, h in enumerate(headers))
    out = []
    for row in rows:
        first = _plain_cell(row[0])
        attrs = ""
        if first.lower() in _TOTAL_ROWS:
            attrs = ' class="total"'
        else:
            match = _AREA_CELL.match(first)
            if match:
                code = match.group(1) or match.group(3)
                name = COUNTRY_NAMES.get(country_of(code), "")
                attrs = f' data-area="{html.escape(f"{code} {country_of(code)} {name}")}"'
        cells = []
        for j, cell in enumerate(row):
            classes = (["n"] if numeric[j] else []) + (
                ["bad"] if isinstance(cell, Cell) and cell.mark else [])
            cls = f' class="{" ".join(classes)}"' if classes else ""
            text = cell.text if isinstance(cell, Cell) else ("" if cell is None else str(cell))
            cells.append(f"<td{cls}>{_inline(text)}</td>")
        out.append(f"<tr{attrs}>{''.join(cells)}</tr>")
    wrap = "tw tall" if len(body_rows) > 12 else "tw"
    sort = " sortable" if len(body_rows) > 2 else ""
    return (f'<div class="{wrap}"><table class="data{sort}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(out)}</tbody></table></div>')


def _render_html(blocks: Sequence[tuple]) -> Tuple[str, str, str, Dict[str, Dict]]:
    title, lede, out = "", "", []
    charts: Dict[str, Dict] = {}
    open_levels: List[int] = []
    para: List[str] = []

    def flush() -> None:
        run: List[str] = []
        items: List[str] = []

        def end_run() -> None:
            if run:
                text = " ".join(run)
                formula = text.startswith("`") and text.endswith("`") and text.count("`") == 2
                out.append(f'<p{" class=formula" if formula else ""}>{_inline(text)}</p>')
                run.clear()

        def end_items() -> None:
            if items:
                out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>")
                items.clear()

        for line in para:
            if line.startswith("- "):
                end_run()
                items.append(line[2:])
            else:
                end_items()
                run.append(line.strip())
        end_run()
        end_items()
        para.clear()

    def close_to(level: int) -> None:
        while open_levels and open_levels[-1] >= level:
            out.append("</section>")
            open_levels.pop()

    def open_section(level: int, text: str, anchor: str) -> None:
        close_to(level)
        out.append(f'<section id="{anchor}"><h{level}>{_inline(text)}</h{level}>')
        open_levels.append(level)

    for block in blocks:
        kind = block[0]
        if kind == "line":
            if block[1].strip():
                para.append(block[1])
            else:
                flush()
            continue
        flush()
        if kind == "heading":
            open_section(block[1], block[2], block[3])
        elif kind == "title":
            title = block[1]
        elif kind == "lede":
            lede = block[1]
        elif kind == "abstract":
            _, svg, _, _, key = block
            items = "".join(f'<li><a href="#{html.escape(anchor)}">{html.escape(name)}</a>: '
                            f"{_inline(text)}</li>" for name, anchor, text in key)
            out.append(f'<section id="abstract" class="abstract"><div class="anatomy">'
                       f'<figure class="fig"><div class="fig-box">{svg}</div></figure>'
                       f'<ol class="key">{items}</ol></div></section>')
        elif kind == "table":
            out.append(_html_table(block[1], block[2]))
        elif kind == "chart":
            chart = block[1]
            # The outlines its maps draw go to the page once, whichever figures share them.
            charts[chart.name] = {"views": [{k: v for k, v in view.items() if k != "geo"}
                                            for view in chart.views]}
            for view in chart.views:
                charts.setdefault("@geo", {}).update(view.get("geo", {}))
            note = _inline(chart.note) if chart.note else ""
            if chart.caveat:
                note += f"<small>{_inline(chart.caveat)}</small>"
            out.append(
                f'<figure class="fig chart" id="fig-{html.escape(chart.name)}" '
                f'data-chart="{html.escape(chart.name)}"><div class="chart-head">'
                f"<h4>{_inline(chart.title)}</h4>"
                f'<div class="views order" role="group" aria-label="Order"></div>'
                f'<div class="views show" role="group" aria-label="Show as"></div></div>'
                f'<div class="fig-box"><div class="plot" style="height:{chart.height}px"></div></div>'
                + (f"<figcaption>{note}</figcaption>" if note else "") + "</figure>")
        elif kind == "footer":
            close_to(0)
            out.append(f'<footer class="foot"><p>{_inline(block[1])}</p></footer>')
        elif kind == "strip":
            out.append('<dl class="strip">' + "".join(
                f"<div><dt>{html.escape(label)}</dt><dd>{_inline(value)}</dd></div>"
                for label, value in block[1]) + "</dl>")
        elif kind == "findings":
            out.append('<ul class="rules findings">' + "".join(
                f'<li class="{f.state}"><strong>{_inline(f.title)}</strong><p>{_inline(f.text)}</p>'
                f'<p class="by"><span class="badge {f.state}">{html.escape(f.badge)}</span>'
                + (f'<a href="#{f.anchor}">{html.escape(f.where)}</a>' if f.anchor else "")
                + "</p></li>" for f in block[1]) + "</ul>")
        elif kind == "glance":
            out.append('<dl class="glance">' + "".join(
                f"<div><dt>{_inline(term)}</dt><dd>{_inline(text)}</dd></div>"
                for term, text in block[1]) + "</dl>")
        elif kind == "meters":
            out.append('<dl class="meters">' + "".join(
                f"<div><dt>{_inline(name)}<small>{_inline(where)}</small></dt>"
                f'<dd class="track"><i style="width:'
                f'{0 if not whole else max(0.0, min(100.0, 100.0 * part / whole)):.1f}%"></i></dd>'
                f"<dd>{_inline(text)}</dd></div>"
                for name, where, part, whole, text in block[1]) + "</dl>")
        elif kind == "callout":
            out.append(f'<div class="callout"><p>{_inline(block[1])}</p></div>')
        elif kind == "fold":
            out.append(f'<details class="fold"><summary>{_inline(block[1])}</summary>')
        elif kind == "/fold":
            out.append("</details>")
    flush()
    close_to(0)
    return title, lede, "\n".join(out), charts


def _script_json(value) -> str:
    """JSON that can sit inside a script element: no ``</`` to end it early."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


def html_page(pages: Dict[str, Tuple[str, str, str, Dict]], levels: Dict[str, Dict],
              start: str, folder: str) -> str:
    """The whole report.html: docs' looks, the page's own script, nothing linked.

    ``pages`` is what ``Report.html()`` gives for each level the page can show,
    and ``levels`` what the page says of each: its label and its areas. The
    starting level is written into the page; the others wait in a template
    each, and every level's figures as data beside them.
    """
    def asset(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def page(level: str) -> str:
        title, lede, body, _ = pages[level]
        return (f'<header class="page-head"><h1>{_inline(title)}</h1>\n'
                f'<p class="lede">{_inline(lede)}</p></header>\n{body}')

    css = asset(DOCS_CSS) + "\n" + asset(PAGE_ASSETS / "report.css")
    data = {"start": start, "levels": levels,
            "palette": {"series": {k: [v[0], v[1]] for k, v in SERIES.items()},
                        "slots": [list(s) for s in SLOTS], "seq": SEQUENTIAL, "div": DIVERGING}}
    others = "\n".join(f'<template data-level="{level}">{page(level)}</template>'
                       for level in pages if level != start)
    figures = "\n".join(f'<script type="application/json" id="charts-{level}">'
                        f"{_script_json(pages[level][3])}</script>" for level in pages)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(pages[start][0])}</title>
<!-- Written by tools/input_data_summary.py from {html.escape(folder)}/. One file: its styles,
     scripts, figures and their data are inside it, so it opens anywhere without anything beside it. -->
<script>document.documentElement.classList.add('js');try{{var t=localStorage.getItem('nem-docs-theme');if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<style>
{css}
</style>
</head>
<body data-toc-depth="3">
<header class="bar"><span class="brand">Input data summary <small>{html.escape(folder)}</small></span>
<span class="seg" id="level" role="group" aria-label="Report by"></span>
<button id="areas" type="button" aria-expanded="false" aria-controls="areas-panel">Areas</button>
<button class="menu" id="menu" type="button" aria-expanded="false" aria-controls="side">Menu</button>
<button class="theme" id="theme" type="button">Theme</button></header>
<div id="areas-panel" hidden></div>
<div class="layout">
<aside class="side" id="side"><nav class="nav" aria-label="Contents"><ul class="toc" id="toc"></ul></nav></aside>
<main id="main">
{page(start)}
</main></div>
{others}
<script type="application/json" id="report-data">{_script_json(data)}</script>
{figures}
<script>
{asset(PAGE_ASSETS / PLOTLY_BUNDLE)}
</script>
<script>
{asset(PAGE_ASSETS / "report.js")}
</script>
</body></html>
"""


@dataclass
class ReportContext:
    """What every chapter reads: the build, its series, and the per-carrier tables."""
    workbook: Workbook
    timeseries: Timeseries
    zones: bool
    carriers: Dict[str, Dict]
    inventory: StorageInventory
    hydro_set: set
    hydro_table: pd.DataFrame
    hydro_result: "HydroChecks"
    peak: Optional[pd.Series]
    shapes: ZoneShapes
    countries: ZoneShapes
    neighbours: bool
    demand_response: pd.DataFrame
    demand_response_costs: Dict[str, Tuple[float, float]]
    ev: EVReport
    unshown: Unshown


def build_report(
    workbook: Workbook,
    classification: Classification,
    timeseries: Timeseries,
    out_dir: Path,
    zones: bool,
    shapes: Optional[ZoneShapes] = None,
    countries: Optional[ZoneShapes] = None,
    neighbours: bool = True,
    record: Optional[BuildRecord] = None,
    ) -> "Report":
    """The whole report at one level: bidding zones, or the countries they roll up to."""
    record = record if record is not None else BuildRecord()
    # Both assets, whatever the report's level: a zone map has the country
    # borders over it.
    shapes = shapes if shapes is not None else load_zone_shapes(ZONE_ASSET)
    countries = countries if countries is not None else load_zone_shapes(COUNTRY_ASSET)
    # The files are read per zone; a country report is the roll-up of that. The
    # maps stay per zone either way, so they need the finer one.
    zone_timeseries = timeseries
    timeseries = timeseries if zones else roll_up_to_countries(timeseries)
    presence = carrier_presence(workbook, timeseries, zones)
    zone_presence = presence if zones else carrier_presence(workbook, zone_timeseries, True)

    inflow = classification.inflow_grids
    inventory = storage_inventory(workbook, timeseries, zones, inflow)
    hydro_set = hydro_grids(workbook, inflow)
    hydro_table = hydro_characteristics(workbook, inventory, timeseries, zones, hydro_set)
    # Per bidding-zone storage node whatever the level: the series are node-keyed and
    # pass through the country roll-up untouched.
    hydro_result = hydro_checks(workbook, zone_timeseries, hydro_set)
    capacity_factors = capacity_weighted_cf(timeseries, workbook, zones)
    # Any state that is not itself a carrier is storage, and what fills it is
    # charging it rather than consuming the carrier -- unless no unit can take
    # the energy out again, which makes it a demand and its feeder a consumer.
    storage = state_grids(workbook) - CARRIER_GRIDS - buffered_demand_grids(workbook)

    carrier_data: Dict[str, Dict] = {}
    for carrier, title, slug in CARRIERS:
        capacity = capacity_by_area(classification, carrier, zones)
        consumption = consumption_capacity(workbook, carrier, zones, timeseries.units_in_demand)
        consumers, charging = split_consumption(consumption, storage)
        storage_grids = storage_grids_serving(workbook, carrier, inflow)
        carrier_data[carrier] = {
            "title": title,
            "slug": slug,
            "capacity": capacity,
            "generation": generation_only(capacity, carrier),
            "consumption": consumption,
            "consumers": consumers,
            "charging": charging,
            **dict(zip(("demand", "demand_is_constant"),
                       carrier_demand(workbook, timeseries, carrier, zones))),
            "peak": _peak_by_area(timeseries, workbook, carrier, zones),
            "capacity_factor": capacity_factors if carrier == "elec" else pd.DataFrame(),
            "against_uses": capacity_against_uses(workbook, classification, timeseries,
                                                  carrier, zones),
            "transfer": transfer_by_area(workbook, zones, carrier),
            "storage_grids": storage_grids,
            "storage": storage_by_area(workbook, inventory, storage_grids, zones),
            "links": carrier_links(workbook, carrier),
        }

    corridors = [data["transfer"][2] for data in carrier_data.values() if data["transfer"][2]]
    checks = run_checks(workbook, classification,
                        {"pairs": sum(f["pairs"] for f in corridors),
                         "one_way": sum(f["one_way"] for f in corridors)},
                        [c for c in DEMAND_FAMILY if not annual_range(
                            timeseries, f"demand_{c}").empty])
    checks += carrier_check_rows(
        production_without_sink(workbook, timeseries),
        {carrier: data["against_uses"] for carrier, data in carrier_data.items()})
    checks += hydro_check_rows(hydro_result)
    # Per bidding-zone node whatever the level, as the hydro checks are: the EV series
    # are node-keyed and pass through the country roll-up untouched.
    layout = ev_layout(workbook)
    ev_result = ev_checks(layout, timeseries.ev, timeseries.skipped)
    checks += ev_check_rows(ev_result, layout)
    unshown = unshown_inputs(workbook, inflow, timeseries, record.families)
    checks.append(unshown_check_row(unshown))

    response, response_costs = demand_response(workbook, classification, zones)
    ctx = ReportContext(
        workbook=workbook, timeseries=timeseries, zones=zones,
        carriers=carrier_data, inventory=inventory, hydro_set=hydro_set,
        hydro_table=hydro_table, hydro_result=hydro_result, peak=_peak_demand(timeseries),
        shapes=shapes, countries=countries,
        neighbours=neighbours, demand_response=response, demand_response_costs=response_costs,
        ev=ev_report(layout, ev_result, timeseries, zones), unshown=unshown,
    )
    cover = peak_cover(ctx)

    # ---- the body, whose headings make the contents -----------------------
    body = Report()
    body.heading("build-settings", "Build settings")
    _build_section(body, record, workbook, timeseries)
    body.heading("where-the-model-is", "Where the model is")
    _coverage_section(body, ctx, presence, zone_presence)
    _electricity_chapter(body, ctx, cover)
    _hydro_chapter(body, ctx)
    _ev_chapter(body, ctx)
    for carrier, _, _ in CARRIERS:
        if carrier != "elec":
            _carrier_chapter(body, ctx, carrier)
    body.heading("what-varies-between-the-years", "What varies between the years")
    _variation_section(body, ctx)
    body.heading("fuel-co2-and-emissions", "Fuel, CO2 and emissions")
    _price_section(body, ctx)
    body.heading("what-backbone-may-do", "What Backbone may do")
    _permissions_section(body, model_permissions(workbook))
    body.heading("checks", "Checks")
    _checks_section(body, ctx, checks)
    body.heading("not-summarized", "Not summarized")
    _not_summarized(body, workbook, unshown)
    body.heading("what-this-cannot-see", "What this cannot see")
    _limits_section(body, workbook, timeseries, inventory, zones)
    body.footer(f"Written by `tools/input_data_summary.py` from "
                f"`{workbook.path.parent.name}/`. Each run rewrites report.html, report.md and "
                f"`{ABSTRACT_FILE}`; any other file in this folder is left as it is.")

    # ---- the head: what the build is, then the build in one diagram --------
    head = Report()
    head.title(f"Input data summary: {workbook.scenario}, {workbook.year}")
    head.lede(_lede(ctx, record, checks))
    svg, file_svg, key = _abstract(ctx, cover, checks)
    (out_dir / ABSTRACT_FILE).write_bytes(file_svg.encode("utf-8"))
    head.abstract(svg, ABSTRACT_FILE, ABSTRACT_ALT, key)
    head.contents(body.toc)
    return Report(head.blocks + body.blocks)


def _lede(ctx: ReportContext, record: BuildRecord, checks: Sequence[Check]) -> str:
    """What the build is and what it asks of its reader, in three or four lines."""
    workbook, timeseries = ctx.workbook, ctx.timeseries
    built = sorted({zone_of(n) for n in workbook.nodes})
    elec = ctx.carriers["elec"]
    text = (f"{workbook.scenario} for {workbook.year}"
            + (f", built by `{record.config_file}`" if record.config_file else "")
            + f": {plural(len({country_of(z) for z in built}), 'country')} in "
            f"{plural(len(built), 'bidding zone')}, {len(workbook.built_units()):,} units and "
            f"{_num(_total_gw(elec['generation']))} GW of electricity generation")
    if not elec["demand"].empty:
        text += (f" against {_num(float(elec['demand']['mean'].sum()), 0)} TWh/yr of "
                 f"electricity demand")
    text += "."
    if timeseries.years:
        text += (f" Every number is input data for a mean of "
                 f"{years_text(timeseries.years)}, before Backbone dispatches anything.")
    acting = [c.name for c in checks if c.state == CHECK_ACT]
    text += (" No check asks for action." if not acting else
             f" {plural(len(acting), 'check')} {'asks' if len(acting) == 1 else 'ask'} for "
             f"action: {summarise(acting)}.")
    return text


#: The graphical abstract, as a file beside report.md.
ABSTRACT_FILE = "fig_abstract.svg"
ABSTRACT_ALT = "The build at a glance"

#: Generation the abstract draws as fed by fuel: wind, solar and hydro have boxes
#: of their own, and hydrogen-fired plant is the arrow from hydrogen.
FUEL_LABELS = frozenset({"nuclear", "gas", "coal & lignite", "oil", "bio & waste",
                         "other thermal"})

#: The diagram's classes in docs/assets/docs.css's light theme, written into the
#: SVG file report.md shows, where no page supplies them. In report.html the
#: diagram takes the page's own classes and follows its theme.
_DIAGRAM_STYLE = (
    ".dg-box{fill:#ffffff;stroke:#cbcac2;stroke-width:1.1}"
    ".dg-ext{fill:none;stroke:#cbcac2;stroke-dasharray:4 3}"
    ".dg-store{fill:#f9f9f7;stroke:#cbcac2}"
    ".dg-cell-bad{fill:#fbecea;stroke:#c0392b;stroke-dasharray:3 2}"
    ".dg-l{fill:none;stroke:#7a7872;stroke-width:1.3}"
    ".dg-head{fill:#7a7872}"
    ".dg-h{font:600 10.5px system-ui,sans-serif;fill:#7a7872;letter-spacing:.07em}"
    ".dg-t{font:600 13px system-ui,sans-serif;fill:#0b0b0b}"
    ".dg-s{font:11.5px system-ui,sans-serif;fill:#4c4b48}"
    ".dg-m{font:11px ui-monospace,Consolas,monospace;fill:#4c4b48}"
    ".dg-a{font:500 11px system-ui,sans-serif;fill:#7a7872}"
    ".dg-mid{text-anchor:middle}.dg-end{text-anchor:end}"
    ".dg-badge circle{fill:#0b0b0b}"
    ".dg-badge text{font:600 10px system-ui,sans-serif;fill:#f9f9f7;text-anchor:middle}"
)


def _flow_gw(ctx: ReportContext, source: str, target: str) -> float:
    """GW of units that take ``source`` to make ``target``, on their input side."""
    consumers = ctx.carriers[source]["consumers"]
    if consumers is None or consumers.empty:
        return 0.0
    made = consumers["label"].astype(str) == f"to {target}"
    return float(consumers.loc[made, "capacity"].sum()) * MW_TO_GW


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _abstract(ctx: ReportContext, cover: pd.DataFrame, checks: Sequence[Check],
              ) -> Tuple[str, str, List[Tuple[str, str, str]]]:
    """The build in one diagram and its key: ``(page svg, file svg, key)``.

    What feeds electricity on the left, the power system in the middle, the
    carriers it trades energy with on the right, with the GW of units that turn
    one into the other on the arrows. Each numbered badge is a chapter, in the
    report's order, and the key item under its number is that chapter's headline.
    """
    level = level_header(ctx.zones)
    elec = ctx.carriers["elec"]
    generation = elec["generation"]

    def gw(labels) -> float:
        if generation.empty:
            return 0.0
        return float(generation[[c for c in generation.columns if c in labels]]
                     .to_numpy(dtype="float64").sum())

    total = _total_gw(generation)
    demand = float(elec["demand"]["mean"].sum()) if not elec["demand"].empty else 0.0
    share = potential_vre_share(elec["capacity_factor"], elec["demand"])
    vre_twh = float(share["system"]) / 100.0 * demand if "system" in share.index else None
    hourly = ctx.timeseries.hourly.get("demand_elec")
    highest = float(hourly.sum(axis=1).max()) * MW_TO_GW if hourly is not None else None
    hydro = ctx.hydro_table
    inflow = (float(hydro["inflow_MWh_yr"].sum()) * MWH_TO_TWH
              if len(hydro) and ctx.timeseries.hydro is not None else None)
    usable = float(hydro["storage_MWh"].sum()) * MWH_TO_TWH if len(hydro) else 0.0
    co2 = co2_price(ctx.workbook)
    acting = [c for c in checks if c.state == CHECK_ACT]
    watching = [c for c in checks if c.state == CHECK_WATCH]
    years = ctx.timeseries.years
    others = [(c, t, s) for c, t, s in CARRIERS if c != "elec"]

    # ---- the key, in the report's order: its numbers are the badges --------
    key: List[Tuple[str, str, str]] = []
    text = f"{_num(total)} GW of generation"
    if total:
        text += f", {_num(100.0 * gw(VRE_LABELS) / total, 0)}% of it wind and solar"
    if demand:
        text += f", against {_num(demand, 0)} TWh/yr of demand"
    lead = _elec_findings(ctx, cover)
    key.append(("Electricity", "elec", text + "." + (f" {lead[0].title}." if lead else "")))
    key.append(("Hydro", "hydro", _capitalised(_hydro_summary(ctx)) + "." if len(hydro)
                else "No hydro is built in this scenario."))
    for carrier, title, slug in others:
        key.append((title, slug, _capitalised(_carrier_summary(ctx, carrier)) + "."))
    spreads = year_spreads(ctx.timeseries)
    same = bool(spreads) and not years_differ(spreads)
    if same and years:
        key.append(("What varies between the years", "what-varies-between-the-years",
                    f"{years_text(years)}, with the "
                    f"same weather: no {level} moves by as much as half a per cent between them."))
    elif spreads and years:
        key.append(("What varies between the years", "what-varies-between-the-years",
                    f"{years_text(years)}. In a "
                    f"typical {level} a single year moves "
                    + and_join([f"{s['label']} {_spread_text(s['low'], s['high'])}"
                                for s in spreads]) + " from its mean."))
    else:
        key.append(("What varies between the years", "what-varies-between-the-years",
                    "The climate years were not read."))
    costs = fuel_costs(ctx.workbook)
    text = (f"CO2 at {_num(co2, 0)} EUR/t, one value for the run" if co2 is not None
            else "No CO2 price")
    named = [(f, float(costs.loc[costs["fuel"] == f, "total"].iloc[0])) for f in
             ("gas", "coal", "lignite") if f in set(costs["fuel"])
             and np.isfinite(costs.loc[costs["fuel"] == f, "total"].iloc[0])]
    if named and co2 is not None:
        text += ("; with its carbon paid, a MWh of "
                 + and_join([f"{f} costs {_num(v, 0)} EUR" for f, v in named]))
    key.append(("Fuel, CO2 and emissions", "fuel-co2-and-emissions", text + "."))
    text = ("No check asks for action." if not acting else
            f"{plural(len(acting), 'check')} {'asks' if len(acting) == 1 else 'ask'} for "
            f"action: {summarise([c.name for c in acting])}.")
    if watching:
        text += f" {len(watching)} worth watching."
    key.append(("Checks", "checks", text))
    badge_of = {anchor: i for i, (_, anchor, _) in enumerate(key, 1)}

    # ---- the diagram --------------------------------------------------------
    width, top, box_h, gap = 640, 26, 46, 12
    feed_x, feed_w, el_x, el_w, oth_x, oth_w = 0, 184, 236, 196, 488, 152
    rows_y = [top + i * (box_h + gap) for i in range(3)]
    bottom = rows_y[-1] + box_h
    band_y, band_h = bottom + 14, 28
    height = band_y + band_h + 2
    parts: List[str] = []

    def text_at(x: float, y: float, words: str, cls: str) -> None:
        parts.append(f'<text class="{cls}" x="{x:g}" y="{y:g}">{html.escape(words)}</text>')

    def badge(x: float, y: float, number: int) -> None:
        parts.append(f'<g class="dg-badge"><circle cx="{x:g}" cy="{y:g}" r="9"/>'
                     f'<text x="{x:g}" y="{y + 3.5:g}">{number}</text></g>')

    def arrow(x1: float, y: float, x2: float) -> None:
        parts.append(f'<path class="dg-l" d="M{x1:g} {y:g} L{x2:g} {y:g}" '
                     f'marker-end="url(#ah-build)"/>')

    def card(x: float, y: float, w: float, anchor: str, title: str, line: str,
             present: bool = True) -> None:
        parts.append(f'<a href="#{anchor}">')
        parts.append(f'<rect class="{"dg-box" if present else "dg-ext"}" x="{x:g}" y="{y:g}" '
                     f'width="{w:g}" height="{box_h}" rx="5"/>')
        text_at(x + 10, y + 19, title, "dg-t")
        text_at(x + 10, y + 37, line, "dg-s" if present else "dg-a")
        if anchor in badge_of:
            badge(x + w - 14, y + 14, badge_of[anchor])
        parts.append("</a>")

    text_at(feed_x, 13, "WHAT FEEDS IT", "dg-h")
    text_at(el_x, 13, "THE POWER SYSTEM", "dg-h")
    text_at(oth_x, 13, "BESIDE IT", "dg-h")

    feeds = [
        ("elec-generation", "Wind and solar",
         f"{_num(gw(VRE_LABELS), 0)} GW" + (f" · {_num(vre_twh, 0)} TWh/yr" if vre_twh else ""),
         bool(gw(VRE_LABELS))),
        ("hydro", "Hydro",
         (f"{_num(inflow, 0)} TWh/yr in · {_num(usable, 0)} TWh held" if inflow
          else f"{_num(usable, 0)} TWh held") if len(hydro) else "none in this build",
         bool(len(hydro))),
        ("fuel-co2-and-emissions", "Fuels and nuclear",
         f"{_num(gw(FUEL_LABELS), 0)} GW" + (f" · CO2 {_num(co2, 0)} EUR/t" if co2 is not None
                                              else ""),
         bool(gw(FUEL_LABELS))),
    ]
    for (anchor, title, line, present), y in zip(feeds, rows_y):
        card(feed_x, y, feed_w, anchor, title, line, present)
        if present:
            arrow(feed_x + feed_w + 2, y + box_h / 2, el_x - 3)

    rows = [("generation", f"{_num(total)} GW")]
    if demand:
        rows.append(("demand", f"{_num(demand, 0)} TWh/yr"))
    if highest:
        rows.append(("highest hour", f"{_num(highest, 0)} GW"))
    stored = float(storage_discharge(elec["storage"]).sum())
    if stored:
        rows.append(("storage", f"{_num(stored)} GW"))
    response = _total_gw(ctx.demand_response)
    if response:
        rows.append(("demand response", f"{_num(response)} GW"))
    corridors = elec["transfer"][2]
    if corridors:
        rows.append(("interconnection", f"{_num(corridors['total_GW'])} GW"))
    parts.append('<a href="#elec">')
    parts.append(f'<rect class="dg-box" x="{el_x}" y="{top}" width="{el_w}" '
                 f'height="{bottom - top}" rx="5"/>')
    text_at(el_x + 10, top + 19, "Electricity", "dg-t")
    badge(el_x + el_w - 14, top + 14, badge_of["elec"])
    for i, (label, value) in enumerate(rows[:6]):
        y = top + 44 + 19 * i
        text_at(el_x + 10, y, label, "dg-s")
        text_at(el_x + el_w - 10, y, value, "dg-m dg-end")
    parts.append("</a>")

    middle = (el_x + el_w + oth_x) / 2
    for (carrier, title, slug), y in zip(others, rows_y):
        data = ctx.carriers[carrier]
        made = _total_gw(data["generation"])
        wanted = float(data["demand"]["mean"].sum()) if not data["demand"].empty else 0.0
        present = bool(made or wanted or _capacity_gw(data["consumers"])
                       or _has_storage(data))
        line = (" · ".join(p for p in (f"{_num(made)} GW" if made else "",
                                       f"{_num(wanted, 0)} TWh/yr" if wanted else "") if p)
                or "built, nothing generates it") if present else "not in this build"
        card(oth_x, y, oth_w, slug, title, line, present)
        there, back = _flow_gw(ctx, "elec", carrier), _flow_gw(ctx, carrier, "elec")
        mid = y + box_h / 2
        both = there >= 0.05 and back >= 0.05
        if there >= 0.05:
            arrow(el_x + el_w + 2, mid - (7 if both else 0), oth_x - 3)
            parts.append(f'<text class="dg-a dg-mid" x="{middle:g}" y="{mid - (11 if both else 5):g}">'
                         f"{_num(there)} GW</text>")
        if back >= 0.05:
            arrow(oth_x - 2, mid + (7 if both else 0), el_x + el_w + 3)
            parts.append(f'<text class="dg-a dg-mid" x="{middle:g}" y="{mid + (19 if both else 13):g}">'
                         f"{_num(back)} GW</text>")

    parts.append('<a href="#what-varies-between-the-years">')
    parts.append(f'<rect class="dg-store" x="{feed_x}" y="{band_y}" width="{el_x + el_w - feed_x}" '
                 f'height="{band_h}" rx="5"/>')
    text_at(feed_x + 10, band_y + 18,
            (f"{plural(len(years), 'climate year')}, {min(years)}-{max(years)}: "
             + ("the same weather in each" if same else "every number is their mean"))
            if years else "No climate year was read", "dg-s")
    badge(el_x + el_w - 14, band_y + 14, badge_of["what-varies-between-the-years"])
    parts.append("</a>")
    parts.append('<a href="#checks">')
    parts.append(f'<rect class="{"dg-cell-bad" if acting else "dg-box"}" x="{oth_x}" y="{band_y}" '
                 f'width="{oth_w}" height="{band_h}" rx="5"/>')
    text_at(oth_x + 10, band_y + 18,
            f"Checks: {len(acting)} to act on" if acting else "Checks: none to act on", "dg-s")
    badge(oth_x + oth_w - 14, band_y + 14, badge_of["checks"])
    parts.append("</a>")

    marker = ('<defs><marker id="ah-build" viewBox="0 0 10 10" refX="9" refY="5" '
              'markerWidth="7" markerHeight="7" orient="auto">'
              '<path class="dg-head" d="M0 0 L10 5 L0 10 z"/></marker></defs>')
    label = html.escape(f"{ABSTRACT_ALT}: what feeds its electricity, the power system, the "
                        f"carriers beside it, its climate years and its checks, each numbered "
                        f"as its chapter")
    drawing = marker + "".join(parts)
    page = (f'<svg viewBox="0 0 {width} {height}" style="--min:560px; --max:760px" role="img" '
            f'aria-label="{label}">{drawing}</svg>')
    file = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{label}">'
            f"<style>{_DIAGRAM_STYLE}</style>"
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>{drawing}</svg>\n')
    return page, file, key


def _carrier_summary(ctx: ReportContext, carrier: str) -> str:
    """One carrier's line in the one-minute summary, each subsection's number once."""
    data = ctx.carriers[carrier]
    generated = _total_gw(data["generation"])
    consumed = _capacity_gw(data["consumers"])
    stored = storage_discharge(data["storage"])
    response = _total_gw(ctx.demand_response) if carrier == "elec" else 0.0
    corridors = data["transfer"][2]
    demand = float(data["demand"]["mean"].sum()) if not data["demand"].empty else 0.0
    if not (generated or consumed or demand or stored.sum()):
        return "nothing built in this scenario"
    parts = [f"{_num(generated)} GW generating"]
    if demand:
        parts.append(f"{_num(demand, 0)} TWh/yr demanded")
    elif carrier in DEMAND_FAMILY and not ctx.timeseries.available:
        parts.append("demand not read")
    else:
        parts.append("no demand built")
    if consumed:
        parts.append(f"{_num(consumed)} GW consuming")
    if stored.sum():
        energy = float(data["storage"]["energy_GWh"].sum())
        parts.append(f"{_num(float(stored.sum()))} GW of storage holding {_num(energy, 0)} GWh")
    if response:
        parts.append(f"{_num(response)} GW of demand response")
    if corridors:
        parts.append(f"{_num(corridors['total_GW'])} GW of interconnection")
    return ", ".join(parts)


def _hydro_summary(ctx: ReportContext) -> str:
    table = ctx.hydro_table
    text = f"{_num(float(table['storage_MWh'].sum()) * MWH_TO_TWH)} TWh of usable storage"
    if ctx.timeseries.hydro is not None:
        text += (f", {_num(float(table['inflow_MWh_yr'].sum()) * MWH_TO_TWH, 0)} TWh/yr of "
                 f"inflow in a mean year")
    return text


def _total_gw(capacity: pd.DataFrame) -> float:
    if capacity is None or capacity.empty:
        return 0.0
    return float(capacity.to_numpy(dtype="float64").sum())


def _capacity_gw(frame: pd.DataFrame) -> float:
    """The GW in a ``consumption_capacity``-shaped frame, which holds MW."""
    if frame is None or frame.empty:
        return 0.0
    return float(frame["capacity"].sum() * MW_TO_GW)


def _peak_demand(timeseries: Timeseries) -> Optional[pd.Series]:
    """Each area's highest single hour of electricity demand, in MW.

    Taken on the area's own coincident hours, not as the sum of its zones' separate
    maxima: a country does not hit every zone's peak in the same hour.
    """
    demand = timeseries.hourly.get("demand_elec")
    if demand is None or not timeseries.areas:
        return None
    return pd.Series(demand.max(axis=0), index=timeseries.areas, dtype="float64")


def window_caveat(timeseries: Timeseries) -> Optional[str]:
    """One sentence for a build whose climate windows are longer than a year.

    A shorter window never reaches here: the timeseries are not read for it.
    """
    hours = timeseries.window_hours
    if not timeseries.available or not hours or hours <= HOURS_PER_YEAR:
        return None
    return (f"Each climate window is {hours / 24:,.4g} days and one starts in every climate "
            f"year, so neighbouring windows overlap. The annual figures, the net load and the "
            f"climate-year comparison use the first 365 days of each window, which counts "
            f"each climate year once; the hydro checks run each window whole, as Backbone "
            f"runs it.")


def _material_hydro_areas(timeseries: Timeseries) -> List[str]:
    if timeseries.annual.empty:
        return []
    inflow = timeseries.annual[timeseries.annual["key"] == "inflow_hydro"]
    if inflow.empty:
        return []
    means = inflow.groupby("area", observed=True)["TWh"].mean()
    return means[means >= MATERIAL_HYDRO_TWH].sort_values(ascending=False).index.tolist()


def _electricity_chapter(report: Report, ctx: ReportContext, cover: pd.DataFrame) -> None:
    """Electricity: its key numbers, what stands out, then one figure per subsection.

    Every subsection is always there, saying so when it has nothing. ``cover``
    is ``peak_cover``.
    """
    data = ctx.carriers["elec"]
    report.heading("elec", "Electricity")
    if data["generation"].empty and data["demand"].empty and data["consumers"].empty:
        report.add("Nothing in this scenario produces, consumes or demands electricity.")
        report.add()
        return
    report.strip(_elec_strip(ctx))
    report.findings(_elec_findings(ctx, cover))
    report.heading("elec-generation", "Generation", 3)
    _generation_subsection(report, ctx, "elec")
    report.heading("elec-consumption", "Consumption", 3)
    _consumption_subsection(report, ctx, "elec")
    report.heading("elec-net-load", "Net load", 3)
    _netload_subsection(report, ctx, cover)
    report.heading("elec-interconnection", "Interconnection", 3)
    _transfer_subsection(report, ctx, "elec")
    report.heading("elec-storage", "Storage", 3)
    _elec_storage_subsection(report, ctx)
    report.heading("elec-demand-management", "Demand management", 3)
    _demand_management_subsection(report, ctx)


def peak_cover(ctx: ReportContext) -> pd.DataFrame:
    """Per area, and for the system: the net-load peak and what could cover it.

    Columns, GW unless named: ``peak``, ``p1`` (the first percentile),
    ``minimum``, ``surplus`` (% of hours below zero), ``vre`` (wind and solar
    energy as % of demand), ``firm``, ``shifting`` (storage and demand
    response), ``imports`` and ``left`` = firm + shifting + imports - peak,
    NaN where a term is unknown. The system row adds the areas hour by hour, so
    peaks that do not coincide are netted, and has no imports: trade between
    its members cancels. Empty without the hourly series.
    """
    elec = ctx.carriers["elec"]
    curves = netload_by_area(ctx.timeseries) if ctx.timeseries.available else {}
    if not curves:
        return pd.DataFrame()
    split = firm_and_shifting(elec["capacity"])
    transfer = elec["transfer"][0]
    imports = (transfer["cross_border_MW"] * MW_TO_GW if transfer is not None
               and not transfer.empty else pd.Series(dtype="float64"))
    vre = potential_vre_share(elec["capacity_factor"], elec["demand"])
    series = dict(curves)
    if len(curves) > 1:
        series["system"] = np.sum(np.vstack([v.astype("float64") for v in curves.values()]),
                                  axis=0)

    def part(area: str, column: str) -> float:
        if split.empty:
            return np.nan
        if area == "system":
            return float(split[column].sum())
        return float(split.loc[area, column]) if area in split.index else np.nan

    rows = {}
    for area, values in series.items():
        gw = values.astype("float64") * MW_TO_GW
        imported = 0.0 if area == "system" else (
            float(imports[area]) if area in imports.index else np.nan)
        rows[area] = {
            "peak": float(gw.max()), "p1": float(np.percentile(gw, 1)),
            "minimum": float(gw.min()), "surplus": 100.0 * float((gw < 0).mean()),
            "vre": float(vre[area]) if area in vre.index else np.nan,
            "firm": part(area, "firm_GW"), "shifting": part(area, "shifting_GW"),
            "imports": imported, "hours": len(gw),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["left"] = table["firm"] + table["shifting"] + table["imports"] - table["peak"]
    return table


def _elec_strip(ctx: ReportContext) -> List[Tuple[str, str]]:
    """The chapter's key numbers: one per subsection, the figure a reader quotes."""
    data, level = ctx.carriers["elec"], level_header(ctx.zones)
    items = []
    generation = data["generation"]
    total = _total_gw(generation)
    if total:
        vre = float(generation[[c for c in generation.columns if c in VRE_LABELS]]
                    .to_numpy(dtype="float64").sum())
        items.append(("Generation", f"{_num(total)} GW, {_num(100.0 * vre / total, 0)}% of it "
                                    f"wind and solar"))
    demand = data["demand"]
    if not demand.empty:
        text = f"{_num(float(demand['mean'].sum()), 0)} TWh/yr"
        hourly = ctx.timeseries.hourly.get("demand_elec")
        if hourly is not None:
            text += f", {_num(float(hourly.sum(axis=1).max()) * MW_TO_GW, 0)} GW in its highest hour"
        items.append(("Demand", text))
    share = potential_vre_share(data["capacity_factor"], data["demand"])
    if "system" in share.index:
        items.append(("Wind and solar energy", f"{_num(float(share['system']), 0)}% of demand "
                                               f"over a year, none of it curtailed"))
    table = data["storage"]
    if table is not None and not table.empty:
        text = (f"{_num(float(storage_discharge(table).sum()))} GW holding "
                f"{_num(float(table['energy_GWh'].sum()), 0)} GWh")
        groups = ctx.inventory.by_group
        widest = STORAGE_GROUPS[-1][0]
        if len(groups) and widest in groups.index:
            text += f"; {_num(float(groups.loc[widest, 'usable_mean_TWh']))} TWh with inflow hydro"
        items.append(("Storage", text))
    response = ctx.demand_response
    if response is not None and not response.empty:
        totals = response.sum(axis=1)
        items.append(("Demand response", f"{_num(float(totals.sum()))} GW in "
                                         f"{plural(int((totals > 0).sum()), level)}"))
    corridors = data["transfer"][2]
    if corridors:
        items.append(("Interconnection", f"{_num(corridors['total_GW'])} GW on "
                                         f"{plural(corridors['pairs'], 'corridor')}"))
    return items


def _elec_findings(ctx: ReportContext, cover: pd.DataFrame) -> List[Finding]:
    """What stands out, most weight first: the worst hour, energy, capacity that cannot run."""
    data, level = ctx.carriers["elec"], level_header(ctx.zones)
    out = []
    if not cover.empty:
        areas = cover.drop(index="system", errors="ignore")
        known = areas[areas["left"].notna()]
        short = known[known["left"] < 0].sort_values("left")
        spare = float(cover.loc["system", "left"]) if "system" in cover.index else np.nan
        system = (f" The system, its {plurals(level)} added hour by hour, has "
                  f"{_num(spare, 0)} GW to spare." if np.isfinite(spare) else "")
        if len(short):
            out.append(Finding(
                f"{plural(len(short), level)} cannot cover "
                f"{'its' if len(short) == 1 else 'their'} own worst hour",
                "Firm plant, storage, demand response and every import corridor at full fall short "
                "of the net-load peak in "
                + summarise([f"{a} by {_num(-v)} GW" for a, v in short["left"].items()])
                + "." + system,
                "warn", "screening", "elec-net-load", "Net load"))
        elif len(known):
            tightest = known["left"].idxmin()
            out.append(Finding(
                f"Every {level} can cover its own worst hour",
                f"From firm plant, storage, demand response and imports at full. The tightest is "
                f"{tightest}, with {_num(float(known.loc[tightest, 'left']))} GW to spare." + system,
                "ok", "screening", "elec-net-load", "Net load"))

    share = potential_vre_share(data["capacity_factor"], data["demand"])
    if "system" in share.index:
        areas = share.drop("system")
        parts = []
        over = areas[areas >= 100].sort_values(ascending=False)
        if len(over):
            parts.append(f"{plural(len(over), level)} could make {'its' if len(over) == 1 else 'their'} "
                         f"whole year from them, so the question there is timing: "
                         + summarise([f"{a} {_num(v, 0)}%" for a, v in over.items()]) + ".")
        if not cover.empty and "system" in cover.index:
            parts.append(f"Across the system they exceed demand in "
                         f"{_num(float(cover.loc['system', 'surplus']), 0)}% of hours.")
        out.append(Finding(
            f"Wind and solar could make {_num(float(share['system']), 0)}% of the year's demand",
            " ".join(parts) or "At the build's capacity factors, against mean demand.",
            "info", "energy", "elec-net-load", "Net load"))

    return out + _capacity_findings(data, "elec", ctx.zones)


def _carrier_chapter(report: Report, ctx: ReportContext, carrier: str) -> None:
    """District heat, steam or hydrogen in electricity's shape.

    Corridors and storage get a subsection only where the build has them.
    """
    data = ctx.carriers[carrier]
    slug, title = data["slug"], data["title"]
    report.heading(slug, title)
    if not _chapter_opening(report, ctx, carrier):
        return
    report.strip(_carrier_strip(ctx, carrier))
    report.findings(_carrier_findings(ctx, carrier))
    report.heading(f"{slug}-generation", "Generation", 3)
    _generation_subsection(report, ctx, carrier)
    report.heading(f"{slug}-consumption", "Consumption", 3)
    _consumption_subsection(report, ctx, carrier)
    if data["transfer"][2]:
        report.heading(f"{slug}-interconnection", "Interconnection", 3)
        _transfer_subsection(report, ctx, carrier)
    if _has_storage(data):
        report.heading(f"{slug}-storage", "Storage", 3)
        _carrier_storage_subsection(report, ctx, carrier)


def _carrier_strip(ctx: ReportContext, carrier: str) -> List[Tuple[str, str]]:
    """A carrier's key numbers, one per subsection."""
    data, level = ctx.carriers[carrier], level_header(ctx.zones)
    items = []
    generated = _total_gw(data["generation"])
    if generated:
        links = data["links"] or {}
        text = f"{_num(generated)} GW"
        made = links.get("from_elec_GW", 0.0)
        if made:
            text += f", {_num(100.0 * made / generated, 0)}% of it made from electricity"
        co = links.get("co_GW", 0.0)
        if co:
            text += f", {_num(100.0 * co / generated, 0)}% combined heat and power"
        items.append(("Generation", text))
    demand = data["demand"]
    if not demand.empty:
        text = f"{_num(float(demand['mean'].sum()), 0)} TWh/yr"
        if data["demand_is_constant"] and len(data["peak"]):
            text += f", {_num(float(data['peak'].sum()) * MW_TO_GW)} GW in every hour"
        items.append(("Demand", text))
    consumed = _capacity_gw(data["consumers"])
    if consumed:
        products = sorted({str(c).removeprefix("to ") for c in data["consumers"]["label"]})
        items.append(("Consumers", f"{_num(consumed)} GW making "
                                   + and_join([CARRIER_TITLES.get(p, p).lower()
                                               if p in CARRIER_TITLES else p for p in products])))
    if _has_storage(data):
        items.append(("Storage", f"{_num(float(storage_discharge(data['storage']).sum()))} GW "
                                 f"holding {_num(float(data['storage']['energy_GWh'].sum()), 0)} GWh"))
    corridors = data["transfer"][2]
    if corridors:
        items.append(("Interconnection", f"{_num(corridors['total_GW'])} GW on "
                                         f"{plural(corridors['pairs'], 'corridor')}"))
    return items


def _carrier_findings(ctx: ReportContext, carrier: str) -> List[Finding]:
    """What stands out for a carrier other than electricity, most weight first."""
    data, zones = ctx.carriers[carrier], ctx.zones
    level, title, slug = level_header(zones), data["title"].lower(), data["slug"]
    out = _capacity_findings(data, carrier, zones)
    demand, generation = data["demand"], data["generation"]
    if not demand.empty:
        by_demand = demand.set_index("area")["mean"].sort_values(ascending=False)
        making = (set(generation.index[generation.sum(axis=1) > 0])
                  if not generation.empty else set())
        without = [a for a in by_demand.index if a not in making and by_demand[a] > 0]
        if without:
            where = (f"{slug}-interconnection", "Interconnection") if data["transfer"][2] else (
                f"{slug}-consumption", "Consumption")
            out.append(Finding(
                f"{plural(len(without), level)} {'demands' if len(without) == 1 else 'demand'} "
                f"{title} but {'generates' if len(without) == 1 else 'generate'} none",
                "What they use has to come from elsewhere: "
                + summarise([f"{display_name(a, zones)} {_num(by_demand[a])} TWh/yr"
                             for a in without], sep="; ") + ".",
                "info", "screening", *where))
    elif not generation.empty and carrier not in DEMAND_FAMILY:
        out.append(Finding(
            f"Nothing demands {title} directly",
            f"Its only outlet is the units that consume it, and Backbone decides when they run.",
            "info", "demand", f"{slug}-consumption", "Consumption"))
    return out


def _capacity_findings(data: Dict, carrier: str, zones: bool) -> List[Finding]:
    """Production capacity that can never all run: far above every use, or with no use at all."""
    uses = data["against_uses"]
    if uses is None or uses.empty:
        return []
    level, title = level_header(zones), data["title"].lower()
    anchor = f"{data['slug']}-consumption"
    out = []
    big = oversized(uses)
    if len(big):
        out.append(Finding(
            f"Dispatchable {title} capacity is {OVERSIZE_RATIO:g} times every use or more in "
            f"{plural(len(big), level)}",
            "Largest excess first, with the GW that can never run: "
            + summarise([f"{a} {_ratio_text(r)}, {_num(s)} GW"
                         for a, r, s in zip(big.index, big["ratio"], big["stranded"])], sep="; ")
            + ". Capacity this far above every use usually means a capacity in the source data "
              "is wrong.",
            "warn", "check", anchor, "Consumption"))
    idle = uses[np.isinf(uses["ratio"])]
    if len(idle):
        out.append(Finding(
            f"{plural(len(idle), level)} {'produces' if len(idle) == 1 else 'produce'} {title} "
            f"with no use for it at all",
            summarise([f"{a} {_num(p)} GW" for a, p in
                       idle["production"].sort_values(ascending=False).items()])
            + ". No demand, consumer or corridor takes it.",
            "warn", "check", anchor, "Consumption"))
    return out


def _has_storage(data: Dict) -> bool:
    table = data["storage"]
    return bool(table is not None and not table.empty
                and (storage_discharge(table).sum() > 0 or table["energy_GWh"].sum() > 0))


def _chapter_opening(report: Report, ctx: ReportContext, carrier: str) -> bool:
    """The chapter's first paragraph, one number per subsection; False for an absent carrier."""
    data = ctx.carriers[carrier]
    title = data["title"].lower()
    generated = _total_gw(data["generation"])
    consumed = _capacity_gw(data["consumers"])
    stored = float(storage_discharge(data["storage"]).sum())
    demand = data["demand"]
    corridors = data["transfer"][2]
    response = _total_gw(ctx.demand_response) if carrier == "elec" else 0.0
    if not (generated or consumed or stored or not demand.empty):
        report.add(f"Nothing in this scenario produces, consumes or demands {title}.")
        report.add()
        return False

    text = f"{_num(generated)} GW of capacity generates {title}"
    if not demand.empty:
        text += f", against {_num(float(demand['mean'].sum()), 0)} TWh/yr of demand"
        if not data["demand_is_constant"]:
            text += " in a mean climate year"
    elif carrier in DEMAND_FAMILY:
        # A demand series is written for this carrier in a normal build, so its
        # absence here is about this folder, not about the carrier.
        text += ", and its demand series could not be read"
    else:
        text += ", and nothing demands it directly"
    text += "."
    beside = []
    if stored:
        beside.append(f"{_num(stored)} GW of storage")
    if response:
        beside.append(f"{_num(response)} GW of demand response")
    if corridors:
        beside.append(f"{_num(corridors['total_GW'])} GW of interconnection")
    if beside:
        text += f" Beside it {'is' if len(beside) == 1 else 'are'} {and_join(beside)}."
    if consumed:
        text += f" {_num(consumed)} GW of units consume {title} to make something else."
    if carrier != "elec":
        absent = [what for what, has in (("corridors", corridors), ("storage", stored))
                  if not has]
        if absent:
            text += f" It has no {' and no '.join(absent)} in this build."
    report.add(text)
    report.add()
    return True


def _generation_subsection(report: Report, ctx: ReportContext, carrier: str) -> None:
    """What a carrier is made with: capacity by technology, then what wind and solar yield."""
    data, zones = ctx.carriers[carrier], ctx.zones
    generation, title = data["generation"], data["title"]
    level = level_header(zones)
    if generation.empty:
        report.add(f"Nothing generates {title.lower()} in this scenario.")
        report.add()
        return
    drawn = report.chart(chart_capacity(
        data, zones, () if data["demand_is_constant"] else ctx.timeseries.years))
    labels = [l for l in STACK_ORDER if l in generation.columns]
    labels += [c for c in generation.columns if c not in labels]
    ordered = generation.sum(axis=1).sort_values(ascending=False)
    rows = [[display_name(area, zones)]
            + [_num(generation.loc[area, l]) if generation.loc[area, l] else "-" for l in labels]
            + [f"**{_num(ordered[area])}**"] for area in ordered.index]
    rows.append(["**total**"] + [f"**{_num(generation[l].sum())}**" for l in labels]
                + [f"**{_num(_total_gw(generation))}**"])
    links = _links_text(data, carrier)
    counted = ("Output capacity by technology, output side only: a unit that also consumes "
               "another carrier is counted once, here." + _moved_text(data)
               + (f" {links}" if links else ""))
    if carrier == "elec":
        counted += (" Technologies are grouped by the grids each unit connects, not by its unit "
                    "type's name: pumped hydro with natural inflow counts as hydro, closed-loop "
                    "pumped hydro as storage, and capacity that fits no group is counted under "
                    "Checks. Hydro is turbine capacity; what the water allows it is in "
                    "[Hydro](#hydro).")
    if drawn:
        with report.fold(f"Numbers: capacity by {level} and technology, GW"):
            report.table([level] + labels + ["total"], rows)
            report.add(counted)
            report.add()
    else:
        report.table([level] + labels + ["total"], rows)
        report.add(counted)
        report.add()

    factors = data["capacity_factor"]
    if factors.empty:
        return
    flows = [f for f in VRE_FAMILIES if f in set(factors["flow"])]
    cf = factors.pivot_table(index="area", columns="flow", values="cf", aggfunc="first")
    cf = cf.sort_values(flows[0], ascending=False, na_position="last")
    rows = [[display_name(area, zones)]
            + [f"{cf.loc[area, f]:.0%}" if f in cf.columns and pd.notna(cf.loc[area, f]) else "-"
               for f in flows]
            for area in cf.index]
    report.chart(chart_yield(factors, zones, ctx.timeseries.years))
    with report.fold("Numbers: what wind and solar yield"):
        report.table([level] + [VRE_FAMILIES[f][1] for f in flows], rows)
        report.add(f"Capacity factors over {years_text(ctx.timeseries.years)}, "
                   f"each {level}'s fleet weighted by capacity, so a 200 MW zone cannot count "
                   f"for as much as a 12 GW one: `capacity factor = sum over nodes(capacity x "
                   f"its own factor) / sum over nodes(capacity)`")
        report.add()


def _moved_text(data: Dict) -> str:
    """Which output capacity the generation table leaves out, and where it went."""
    capacity, generation = data["capacity"], data["generation"]
    if capacity is None or capacity.empty:
        return ""
    moved = [c for c in capacity.columns if c not in generation.columns and capacity[c].sum() > 0]
    stored = [c for c in moved if c in STORAGE_LABELS]
    parts = []
    if stored:
        parts.append(f"{and_join(stored)} {'is' if len(stored) == 1 else 'are'} under Storage")
    if DEMAND_RESPONSE in moved:
        parts.append(f"{DEMAND_RESPONSE} under Demand management")
    if not parts:
        return ""
    text = parts[0] if len(parts) == 1 else f"{parts[0]}, and {parts[1]}"
    return f" {text[0].upper()}{text[1:]}, so no megawatt is counted twice."


def _links_text(data: Dict, carrier: str) -> str:
    """How the carrier's generation is tied to electricity, in one or two sentences."""
    links = data["links"] or {}
    if carrier == "elec":
        co = links.get("co_by_carrier") or {}
        if not co:
            return ""
        named = and_join([f"{_num(gw)} GW is on units that also make "
                          f"{CARRIER_TITLES[other].lower()}" for other, gw in co.items()])
        return (f"Of this, {named}: combined heat and power, which makes both from one fuel. "
                f"Their chapters say how tightly the two outputs are tied.")
    produced = _total_gw(data["generation"])

    def share(gw: float) -> str:
        return "All of it" if gw >= produced - 0.05 else f"{_num(gw)} GW of it"

    sentences = []
    co = links.get("co_GW", 0.0)
    if co:
        flexible = links.get("flexible_GW", 0.0)
        split = []
        if co - flexible > 0.05:
            split.append(f"{_num(co - flexible)} GW at a fixed ratio between the two outputs "
                         f"(`cb`)")
        if flexible > 0.05:
            split.append(f"{_num(flexible)} GW free to move between limits (`cb` with `cv`)")
        sentences.append(f"{share(co)} is combined heat and power that also generates "
                         f"{_num(links.get('co_elec_GW', 0.0))} GW of electricity"
                         + (f": {and_join(split)}" if split else "") + ".")
    made = links.get("from_elec_GW", 0.0)
    if made:
        sentences.append(f"{share(made)} is made from electricity.")
    return " ".join(sentences)


def _consumption_subsection(report: Report, ctx: ReportContext, carrier: str) -> None:
    """Demand and the units that consume the carrier, then capacity against every use."""
    data = ctx.carriers[carrier]
    zones, timeseries = ctx.zones, ctx.timeseries
    title = data["title"].lower()
    demand, consumers = data["demand"], data["consumers"]

    if demand.empty and carrier in DEMAND_FAMILY and timeseries.skipped:
        report.add(f"Demand needs the timeseries files, which were not read: {timeseries.skipped}.")
        report.add()
    elif demand.empty and carrier in DEMAND_FAMILY:
        # The family exists for this carrier but no file of it was found, which
        # is different from a carrier that never has one.
        report.add(f"No `{DEMAND_FAMILY[carrier]}_<year>.gdx` file was found in this folder's "
                   f"`timeseries/`, so there is no demand to report.")
        report.add()
    elif demand.empty:
        # Both routes checked: no ts_influx family is written for this carrier,
        # and p_gn carries no constant influx for it either.
        report.add(f"Nothing demands {title} in this build, by either route -- there is no "
                   f"`ts_influx` series for it and no constant `influx` in `p_gn`"
                   + (", so the units that consume it are its only outlet."
                      if not consumers.empty else "."))
        report.add()

    if not demand.empty or not consumers.empty:
        pivot = (consumers.pivot_table(index="area", columns="label", values="capacity",
                                       aggfunc="sum", fill_value=0.0) * MW_TO_GW
                 if not consumers.empty else pd.DataFrame())
        by_demand = demand.set_index("area")["mean"] if not demand.empty else pd.Series(dtype="float64")
        peak = data["peak"] * MW_TO_GW
        areas = list(by_demand.sort_values(ascending=False).index)
        if not pivot.empty:
            areas += [a for a in pivot.sum(axis=1).sort_values(ascending=False).index
                      if a not in areas]
        demanded = not demand.empty
        rows = []
        for area in areas:
            row = [display_name(area, zones)]
            if demanded:
                row += [_num(by_demand[area]) if area in by_demand.index else "-",
                        _num(peak[area]) if area in peak.index else "-"]
            row += [_num(pivot.loc[area, c]) if area in pivot.index and pivot.loc[area, c] else "-"
                    for c in pivot.columns]
            rows.append(row)
        rows.append(["**total**"] + ([f"**{_num(float(by_demand.sum()))}**", ""] if demanded else [])
                    + [f"**{_num(float(pivot[c].sum()))}**" for c in pivot.columns])
        headers = ([level_header(zones)] + (["demand TWh/yr", "peak GW"] if demanded else [])
                   + [f"{c} GW" for c in pivot.columns])

        notes = []
        if demanded and data["demand_is_constant"]:
            notes.append("Demand is a constant hourly rate in `p_gn`'s `influx` column, the same "
                         "in every climate year, so its peak is that rate.")
        elif demanded:
            notes.append(f"Demand is the mean over {years_text(timeseries.years)} "
                         f"and its peak the highest hour in any of them; [What varies between the "
                         f"years](#what-varies-between-the-years) shows how far single years move.")
        in_demand = carrier == "elec" and ctx.ev.in_demand
        if demanded and in_demand:
            notes.append(f"It includes fixed EV charging, {_num(ctx.ev.in_demand_TWh)} TWh/yr: its "
                         f"chargers give the cars what they draw in the hour they draw it. "
                         f"[Electric vehicles](#ev) has the cars.")
        if not pivot.empty:
            made = [str(c).removeprefix("to ") for c in pivot.columns]
            others = [m for m in made if m != EV_GRID or in_demand]
            if others:
                notes.append(f"The units that consume {title} to make {and_join(others)} run "
                             f"when Backbone decides: they are consumers, not demand.")
            if EV_GRID in made and not in_demand:
                notes.append(f"The chargers that make `{EV_GRID}` fill the cars' nodes: a fixed "
                             f"one gives the cars what they draw in the hour they draw it, a "
                             f"fleet's charges when the run chooses. [Electric vehicles](#ev) has "
                             f"the cars.")
        gloss = explain_grids(list(pivot.columns), ctx.inventory.ratio_facts)
        if gloss:
            notes.append(gloss)
        if not data["charging"].empty:
            # No number: this is the carrier's side of the charger and Storage reads
            # the storage's side, and two totals for one unit would only disagree.
            notes.append(f"Units that charge storage with {title} are under Storage, beside the "
                         f"storage they fill.")
        if report.chart(chart_demand(data, zones, timeseries.years)):
            with report.fold(f"Numbers: demand and consuming units by {level_header(zones)}"):
                report.table(headers, rows)
                report.add(" ".join(notes))
                report.add()
        else:
            report.table(headers, rows)
            report.add(" ".join(notes))
            report.add()
    if data["against_uses"] is not None and not data["against_uses"].empty:
        with report.fold("Dispatchable capacity against every use in the busiest hour"):
            report.chart(chart_uses(data, zones))
            _uses_table(report, data, carrier, zones)


#: What "dispatchable" leaves out of generation, per carrier, said the way the
#: reader needs it. Storage and demand response are not generation to begin with.
_LEFT_OUT = {
    "elec": "wind and solar",
    "dheat": "solar heat",
}


def _uses_table(report: Report, data: Dict, carrier: str, zones: bool) -> None:
    """Dispatchable generation against everything that could take its output.

    What stands out in it is the chapter's findings, so the table says nothing more.
    """
    uses = data["against_uses"]
    if uses is None or uses.empty:
        return
    title = data["title"].lower()

    def cell(area, column):
        return _num(uses.loc[area, column]) if uses.loc[area, column] else "-"

    rows = []
    for area in uses.sort_values("production", ascending=False).index:
        ratio = uses.loc[area, "ratio"]
        shown = _ratio_text(ratio) if np.isfinite(ratio) or np.isinf(ratio) else "-"
        rows.append([display_name(area, zones), cell(area, "production"), cell(area, "peak"),
                     cell(area, "consumers"), cell(area, "exports"),
                     Cell(shown, "bad") if ratio >= OVERSIZE_RATIO else shown])
    rows.append(["**total**", f"**{_num(float(uses['production'].sum()))}**", "", "", "", ""])

    left_out = (f" Dispatchable generation leaves out {_LEFT_OUT[carrier]}, which never all run "
                f"at nameplate against a peak." if carrier in _LEFT_OUT else "")
    report.add(f"Dispatchable generation against everything that could take its output in the "
               f"busiest hour: the peak demand, the units that consume {title} or charge "
               f"storage with it, and the capacity to export it. The last column divides the "
               f"first by those three together.{left_out}")
    report.add()
    report.table([level_header(zones), "dispatchable GW", "peak GW", "consumers & charging GW",
                  "exports GW", "dispatchable / uses"], rows)


def _transfer_subsection(report: Report, ctx: ReportContext, carrier: str) -> None:
    """A carrier's corridors: the map and the matrix, then the numbers per area folded."""
    data = ctx.carriers[carrier]
    per_area, _, facts = data["transfer"]
    zones = ctx.zones
    level, title = level_header(zones), data["title"].lower()
    if per_area is None or per_area.empty:
        report.add(f"No {title} transfer capacity is written in this scenario.")
        report.add()
        return
    text = f"{plural(facts['pairs'], 'corridor')} carry {_num(facts['total_GW'])} GW of {title}."
    if facts["inside"]:
        text += (f" {facts['inside']} of them {'links' if facts['inside'] == 1 else 'link'} two "
                 f"nodes inside one {level}.")
    if facts["asymmetric"]:
        largest = ", ".join(f"{name} {_num(spread, 0)} MW"
                            for name, spread in facts["largest_asymmetries"])
        text += (f" {facts['asymmetric']} differ by direction, the most in {largest}.")
    if facts.get("transfer_loss") is not None:
        text += f" Every corridor loses {_num(100 * facts['transfer_loss'], 1)}% of what it carries."
    report.add(text)
    report.add()
    drawn = report.chart(chart_transfer(ctx, carrier))

    peak = ctx.peak if carrier == "elec" else None
    total = (per_area["cross_border_MW"] + per_area["inter_zonal_MW"]).sort_values(ascending=False)
    rows = []
    for area in total.index:
        row = [display_name(area, zones), _num(total[area] * MW_TO_GW),
               _num(per_area.loc[area, "cross_border_MW"] * MW_TO_GW)
               if per_area.loc[area, "cross_border_MW"] else "-",
               _num(per_area.loc[area, "inter_zonal_MW"] * MW_TO_GW)
               if per_area.loc[area, "inter_zonal_MW"] else "-"]
        if peak is not None:
            known = area in peak.index and peak[area] > 0
            row += [_num(peak[area] * MW_TO_GW) if area in peak.index else "-",
                    f"{_num(100.0 * total[area] / peak[area], 0)}%" if known else "-"]
        rows.append(row)
    headers = [level, "total GW", "cross-border GW", "internal GW"] + (
        ["peak demand GW", "capacity / peak"] if peak is not None else [])
    counted = (f"Each corridor is the mean of its two directions. Cross-border is capacity to "
               f"other {plurals(level)}; internal links two nodes inside one {level}.")
    if peak is not None:
        counted += (f" Peak demand is the highest single hour across every climate year, taken on "
                    f"the {level}'s own coincident hours, so above 100% is not an error: a small, "
                    f"well-connected {level} can have more transfer capacity than its own peak.")
    if drawn:
        with report.fold(f"Numbers: transfer capacity by {level}"):
            report.table(headers, rows)
            report.add(counted)
            report.add()
    else:
        report.table(headers, rows)
        report.add(counted)
        report.add()


def _duration_table(report: Report, ratio_facts: Dict, grids: Sequence[str], what: str) -> None:
    """The storage sized as hours of discharge power, one row per grid."""
    by_grid = {g: e for g, e in (ratio_facts or {}).get("by_grid", {}).items() if g in set(grids)}
    if not by_grid:
        return
    report.add(f"{what} sized as hours of discharge power (`upperLimitCapacityRatio` in "
               f"`p_gnu_io`), by grid:")
    report.add()
    rows = []
    for grid in sorted(by_grid, key=lambda g: -by_grid[g]["TWh"]):
        entry = by_grid[grid]
        hours = (_num(entry["hours"], 0) if entry["hours"] is not None
                 else summarise([_num(h, 0) for h in entry["hours_seen"]]))
        rows.append([f"`{grid}`", hours, _num(entry["power_GW"]),
                     _num(entry["TWh"] * 1000, 0), str(entry["nodes"])])
    if len(rows) > 1:
        rows.append(["**total**", "", "",
                     f"**{_num(sum(e['TWh'] for e in by_grid.values()) * 1000, 0)}**", ""])
    report.table(["grid", "hours", "power GW", "energy GWh", "nodes"], rows)


def _storage_gaps(report: Report, ctx: ReportContext, grids: Sequence[str]) -> None:
    """What the volumes above leave out, for these grids only."""
    facts, ratio_facts = ctx.inventory.facts, ctx.inventory.ratio_facts or {}
    grids = set(grids)
    io = ctx.workbook.p_gnu_io
    in_grids = (set(io.loc[io["grid"].astype(str).isin(grids), "node"].astype(str))
                if not io.empty and {"grid", "node"} <= set(io.columns) else set())
    unconvertible = [n for n in ratio_facts.get("unconvertible", []) if n in in_grids]
    if unconvertible:
        report.add(f"{plural(len(unconvertible), 'storage node')} state a duration but no "
                   f"`energyStoredPerUnitOfState`, so their energy is not known and is left out: "
                   f"{summarise(unconvertible)}.")
        report.add()
    empty = [g for g in facts.get("grids_without_energy", []) if g in grids]
    if empty:
        report.add(f"**{', '.join(empty)}** have discharge power but no stated energy -- no "
                   f"`upwardLimit` and no `upperLimitCapacityRatio` -- so their volume is not in "
                   f"the totals above.")
        report.add()
    both = [n for n in facts.get("both_routes", []) if n in in_grids]
    if both:
        report.add(f"{plural(len(both), 'storage node')} state a size both ways; each is counted once, "
                   f"by its `upwardLimit`: {summarise(both)}.")
        report.add()


def _carrier_storage_subsection(report: Report, ctx: ReportContext, carrier: str) -> None:
    """The storage a carrier other than electricity charges and discharges, by area."""
    data = ctx.carriers[carrier]
    zones = ctx.zones
    table, grids = data["storage"], data["storage_grids"]
    discharge = storage_discharge(table)
    report.add(f"{_num(float(table['energy_GWh'].sum()), 0)} GWh of storage in "
               f"{plural(int((discharge > 0).sum()), level_header(zones))}, with "
               f"{_num(float(discharge.sum()))} GW of discharge and "
               f"{_num(float(table['charge_GW'].sum()))} GW of charging.")
    report.add()
    drawn = report.chart(chart_storage(ctx, carrier))
    rows = [[display_name(area, zones), _num(discharge[area]),
             _num(table.loc[area, "charge_GW"]), _num(table.loc[area, "energy_GWh"], 0)]
            for area in table["energy_GWh"].sort_values(ascending=False).index]
    headers = [level_header(zones), "discharge GW", "charge GW", "energy GWh"]
    if drawn:
        with report.fold(f"Numbers: storage by {level_header(zones)}"):
            report.table(headers, rows)
            _duration_table(report, ctx.inventory.ratio_facts, grids, "Storage")
    else:
        report.table(headers, rows)
        _duration_table(report, ctx.inventory.ratio_facts, grids, "Storage")
    _storage_gaps(report, ctx, grids)


def _elec_storage_subsection(report: Report, ctx: ReportContext) -> None:
    """Electricity storage, the nested group with inflow hydro, and the pumps."""
    data = ctx.carriers["elec"]
    inventory, zones = ctx.inventory, ctx.zones
    level = level_header(zones)
    table, grids = data["storage"], data["storage_grids"]
    groups = inventory.by_group
    widest = [key for key, _, _ in STORAGE_GROUPS][-1]
    has_groups = len(groups) and float(groups["usable_mean_TWh"].max()) > 0
    if (table is None or table.empty) and not has_groups:
        report.add("No electricity storage is built in this scenario.")
        report.add()
        return

    labels = [c for c in (table.columns if table is not None else [])
              if c not in ("charge_GW", "energy_GWh")]
    discharge = storage_discharge(table)
    if table is not None and not table.empty:
        report.add(f"Electricity storage holds {_num(float(table['energy_GWh'].sum()), 0)} GWh, "
                   f"with {_num(float(discharge.sum()))} GW of discharge and "
                   f"{_num(float(table['charge_GW'].sum()))} GW of charging."
                   + (f" Counting the storage the weather fills as well, "
                      f"{_num(float(groups.loc[widest, 'usable_mean_TWh']))} TWh is usable."
                      if has_groups else ""))
        report.add()
    report.chart(chart_storage(ctx, "elec"))

    # Per area: the storage the power system fills, then the inflow hydro it
    # sits beside -- its volume and the pumps that put water back.
    hydro_pumps = storage_side_power_by_node(ctx.workbook, set(ctx.hydro_set) - set(grids),
                                             "output")
    pumps = (hydro_pumps.assign(area=[area_of(n, zones) for n in hydro_pumps["node"]])
             .groupby("area", observed=True)["power_MW"].sum() * MW_TO_GW
             if not hydro_pumps.empty else pd.Series(dtype="float64"))
    with_hydro = (inventory.by_area["usable_mean_TWh"].xs(widest, level="group") * 1000.0
                  if len(inventory.by_area) else pd.Series(dtype="float64"))
    base = table if table is not None and not table.empty else pd.DataFrame(
        columns=["charge_GW", "energy_GWh"], dtype="float64")
    areas = base.index.union(with_hydro[with_hydro > 0].index).union(pumps[pumps > 0].index)
    with report.fold(f"Numbers: storage by {level} and by group"):
        if len(areas):
            order = sorted(areas, key=lambda a: -(float(with_hydro.get(a, 0.0))
                                                  + float(base["energy_GWh"].get(a, 0.0))))
            rows = []
            for area in order:
                row = [display_name(area, zones)]
                row += [_num(base.loc[area, l]) if area in base.index and base.loc[area, l]
                        else "-" for l in labels]
                row += [_num(base.loc[area, "charge_GW"]) if area in base.index
                        and base.loc[area, "charge_GW"] else "-",
                        _num(base.loc[area, "energy_GWh"], 0) if area in base.index
                        and base.loc[area, "energy_GWh"] else "-",
                        _num(float(with_hydro.get(area, 0.0)), 0)
                        if with_hydro.get(area, 0.0) else "-",
                        _num(float(pumps.get(area, 0.0))) if pumps.get(area, 0.0) else "-"]
                rows.append(row)
            rows.append(["**total**"] + [f"**{_num(float(base[l].sum()))}**" for l in labels]
                        + [f"**{_num(float(base['charge_GW'].sum()))}**",
                           f"**{_num(float(base['energy_GWh'].sum()), 0)}**",
                           f"**{_num(float(with_hydro.sum()), 0)}**",
                           f"**{_num(float(pumps.sum()))}**"])
            report.table([level] + [f"{l} GW" for l in labels]
                         + ["charging GW", "storage GWh", "with inflow hydro GWh",
                            "inflow hydro pumps GW"], rows)
            report.add("Discharge and charging power are read on each storage's own rows; "
                       "energy is the usable volume. The last two columns are the inflow hydro "
                       "beside it: the usable volume with it added, and the pumps that put water "
                       "back.")
            report.add()
        if has_groups:
            rows = []
            for key, label, _ in STORAGE_GROUPS:
                if key not in groups.index:
                    continue
                row = groups.loc[key]
                rows.append([label, _num(row["usable_mean_TWh"]),
                             _num(row["usable_envelope_TWh"]), _num(row["nameplate_TWh"])])
            report.table(["group", "usable TWh", "seasonal envelope TWh", "nameplate TWh"], rows)
            report.add("; ".join(f"**{label}** is {GROUP_GLOSS[key]}"
                                 for key, label, _ in STORAGE_GROUPS if key in GROUP_GLOSS) + ". "
                       "The three measures differ only where the bounds follow the season; "
                       "[Storage volume](#hydro-volume) says how. Inflow hydro discharges "
                       "through its turbines, which are under Generation as hydro.")
            report.add()
    if has_groups and ctx.timeseries.skipped:
        report.add(f"Inflow hydro volumes need the timeseries, which were not read: "
                   f"{ctx.timeseries.skipped}. The totals with it are incomplete.")
        report.add()
    if any(g in (inventory.ratio_facts or {}).get("by_grid", {}) for g in grids):
        with report.fold("Storage sized as hours of discharge"):
            _duration_table(report, inventory.ratio_facts, grids, "Electricity storage")
    _storage_gaps(report, ctx, grids)


def _demand_management_subsection(report: Report, ctx: ReportContext) -> None:
    """Demand response by area and tier, against each area's own peak."""
    table, costs, zones = ctx.demand_response, ctx.demand_response_costs, ctx.zones
    if table is None or table.empty:
        report.add("No demand response is built in this scenario.")
        report.add()
        return

    def cost(tier: str) -> str:
        low, high = costs[tier]
        return (f"{_num(low, 0)} EUR/MWh" if round(high) - round(low) == 0
                else f"{_num(low, 0)}-{_num(high, 0)} EUR/MWh")

    total = table.sum(axis=1)
    tiers = list(table.columns)
    priced = [f"`{t}` at {cost(t)}" for t in tiers if t in costs]
    report.add(f"{_num(float(total.sum()))} GW of demand Backbone may leave unserved at a price"
               + (f": {and_join(priced)}." if priced else "."))
    report.add()
    drawn = report.chart(chart_demand_response(ctx))
    peak = ctx.peak
    rows = []
    for area in total.sort_values(ascending=False).index:
        share = (f"{_num(100.0 * total[area] / (peak[area] * MW_TO_GW), 0)}%"
                 if peak is not None and area in peak.index and peak[area] > 0 else "-")
        rows.append([display_name(area, zones)]
                    + [_num(table.loc[area, t]) if table.loc[area, t] else "-" for t in tiers]
                    + [f"**{_num(total[area])}**", share])
    rows.append(["**total**"] + [f"**{_num(float(table[t].sum()))}**" for t in tiers]
                + [f"**{_num(float(total.sum()))}**", ""])
    headers = ([level_header(zones)] + [f"`{t}` GW" for t in tiers]
               + ["total GW", "share of peak demand"])
    counted = ("Demand response is written as units that make electricity from nothing "
               "(`isSource` in `p_unit`), one per zone and tier, priced by each tier's "
               "`vomCosts`. `share of peak demand = demand response / the area's own highest "
               "hour of electricity demand`")
    if drawn:
        with report.fold(f"Numbers: demand response by {level_header(zones)} and tier"):
            report.table(headers, rows)
            report.add(counted)
            report.add()
    else:
        report.table(headers, rows)
        report.add(counted)
        report.add()


def level_header(zones: bool) -> str:
    return "zone" if zones else "country"


def _forecast_text(config: Dict, files: Sequence[str]) -> str:
    """The forecast branches as the build set them up, one clause per branch."""
    if not files:
        return "none written: every solve sees only the realised weather"
    quantiles = config.get("energy_quantiles") or {}
    weights = config.get("forecast_weights") or {}
    shapes = config.get("forecast_branches") or {}
    parts = []
    for label in sorted(quantiles):
        head = f"{label} at the {quantiles[label]:g} quantile, weight {weights.get(label, 0):g}"
        shape = shapes.get(label)
        if not isinstance(shape, dict):
            parts.append(f"{head}, the central branch to the horizon")
            continue
        end = str(shape.get("end", "cut"))
        then = {"cut": "then ends",
                "bound": "then ends at the central branch's storage levels",
                "continue": "then continues on the central branch's data"}.get(end, f"then {end}")
        blend = shape.get("blend_days") or 0
        if end == "continue" and blend:
            then += f", blending over {blend:g} days"
        parts.append(f"{head}, {shape.get('length_days', '?')} days, {then}")
    text = "; ".join(parts) if parts else "written, with no branch recorded"
    overrides = [f"{name} {', '.join(f'{k} at {v:g}' for k, v in spec['energy_quantiles'].items())}"
                 for name, spec in sorted((config.get("timeseries_specs") or {}).items())
                 if isinstance(spec, dict) and spec.get("energy_quantiles")]
    if overrides:
        text += ". Series with their own quantiles: " + "; ".join(overrides)
    return text


def _window_text(config: Dict, timeseries: Timeseries) -> str:
    """How many climate windows, how long, and where each starts."""
    years = timeseries.years
    hours = timeseries.window_hours or int(config.get("bb_timeseries_length") or 0) * 24
    if not years:
        return "no per-year timeseries file was found"
    start = config.get("bb_timeseries_start") or "01-01"
    text = (f"{plural(len(years), 'window')} of {hours / 24:,.4g} days, one starting on "
            f"{start} of each year {min(years)}-{max(years)}")
    if hours and hours < HOURS_PER_YEAR:
        text += (". **Shorter than a year, so the annual figures, net load and climate-year "
                 "comparison are left out of this report**")
    elif hours > HOURS_PER_YEAR:
        text += (". Longer than a year, so neighbouring windows overlap: the annual figures "
                 "use the first 365 days of each, and the hydro checks the whole window")
    return text


def _build_section(report, record: BuildRecord, workbook: Workbook,
                   timeseries: Timeseries) -> None:
    """Which config and variants built the folder, and the settings that shape the data."""
    config = record.config
    items = [("Config", f"`{record.config_file}`" if record.config_file else "not recorded"),
             ("Build", f"`{workbook.build}`" if workbook.build
              else "the default build, no variant suffix")]

    status = []
    if record.built_at:
        status.append(record.built_at)
    causes = record.flags.get("partial_causes") or []
    if causes:
        status.append(f"**PARTIAL**: {summarise(causes)}")
    elif record.flags.get("workflow_run_successfully") is False:
        status.append("**the build logged errors**")
    elif record.flags:
        status.append("complete")
    if record.warnings or record.errors:
        notes = [plural(record.warnings, "warning")] if record.warnings else []
        notes += [plural(record.errors, "error")] if record.errors else []
        status.append(f"{' and '.join(notes)} in `summary.log`")
    items.append(("Built", ", ".join(status) if status else "not recorded"))

    zones = sorted({zone_of(n) for n in workbook.nodes})
    where = (f"{plural(len(zones), 'bidding zone')} in "
             f"{plural(len({country_of(z) for z in zones}), 'country')}")
    excluded = [*(config.get("exclude_grids") or []), *(config.get("exclude_nodes") or [])]
    if excluded:
        where += f"; left out by the config: {summarise(excluded)}"
    items.append(("Areas", where))
    items.append(("Climate windows", _window_text(config, timeseries)))
    solves = []
    if config.get("bb_t_jump"):
        jump = config["bb_t_jump"]
        solves.append({24: "a day each", 168: "a week each"}.get(jump, f"{jump // 24} days each"))
    if config.get("bb_horizon_weeks"):
        solves.append(f"seeing {config['bb_horizon_weeks']} weeks ahead")
    if solves:
        items.append(("Solves", ", ".join(solves)))
    items.append(("Forecast branches", _forecast_text(config, record.forecast_files)))

    # A strip cell holds a line or two; a setting that needs a paragraph gets one.
    short = [(k, v) for k, v in items if len(v) <= 120]
    report.strip(short)
    for label, value in items:
        if (label, value) not in short:
            report.add(f"**{label}**: {value}.")
            report.add()

    if record.variant_lines:
        # "Variant 'dh-level': capitals in every country." -> "`dh-level`: capitals in every country"
        report.add("**Variants**" + ("" if config.get("variant_choice") else
                                    ", none of them chosen by this build, so each takes its "
                                    "default") + ":")
        report.add()
        for line in record.variant_lines:
            report.add("- " + re.sub(r"^Variant '([^']+)'", r"`\1`", line).rstrip("."))
        report.add()
    else:
        report.add("No variant is declared in the source data.")
        report.add()
    if not config:
        report.callout("`build_info.json` is missing, so the settings the build used are not "
                       "known beyond what the data shows. Every build writes it: run the build "
                       "on this folder again, which reuses its cache.")

    changing = investment_and_timing(workbook)
    if changing:
        report.callout(f"**This report does not handle investment or changing fleets yet.** In "
                       f"this build, {'; '.join(changing)}. Every capacity here is the starting "
                       f"fleet; what Backbone may add, and when units come and go, is not in "
                       f"these numbers.")


def _permissions_section(report, facts: Dict) -> None:
    """What a unit may do in this build. Counts, no interpretation."""
    units, rows, nodes = facts["units"], facts["rows"], facts["nodes"]
    series = facts.get("series_availability_units", 0)
    commitment = facts["commitment_rows"]
    report.meters([
        ("Units whose availability is below 1", "`p_unit` `availability`",
         facts["derated_units"], units, f"{facts['derated_units']} of {units}"),
        ("Units whose availability is a time series",
         "`p_unit` `useTimeseriesAvailability`, `ts_unit`", series, units,
         f"{series} of {units}"),
        ("Unit rows with a ramp limit", "`p_gnu_io` `maxRampUp`, `maxRampDown`",
         facts["ramp_limited_rows"], rows,
         f"{facts['ramp_limited_rows']} of {rows}" if facts["ramp_columns_present"]
         else f"0 of {rows}: the columns are not written"),
        ("Unit rows with a ramp cost", "`p_gnu_io` `rampUpCost`, `rampDownCost`",
         facts["ramp_cost_rows"], rows, f"{facts['ramp_cost_rows']} of {rows}"),
        ("Unit-commitment rows", "`effLevelGroupUnit`", commitment or 0, rows,
         "-" if commitment is None else str(commitment)),
        ("Nodes starting from a bound state", "`p_gn` `boundStart`, `boundStartRelative`",
         facts["bound_start_nodes"], nodes, f"{facts['bound_start_nodes']} of {nodes}"),
    ])
    meaning = []
    if not facts["ramp_limited_rows"]:
        meaning.append("with no ramp limit, any unit may go from nothing to full output in one "
                       "hour")
    else:
        meaning.append("a unit with no ramp limit may go from nothing to full output in one hour")
    if not facts["commitment_rows"]:
        meaning.append("with no unit-commitment rows, no unit has a minimum load or a start cost")
    if facts["derated_units"]:
        meaning.append(f"the capacity tables are plate ratings; "
                       f"{plural(facts['derated_units'], 'unit')} can deliver only part of theirs")
    else:
        meaning.append("with availability 1 everywhere, the capacity tables are plate ratings "
                       "with no outage derating")
    report.callout("These are counts, not findings: " + "; ".join(meaning) + ".")


def _coverage_section(report: Report, ctx: ReportContext, presence: pd.DataFrame,
                      zone_presence: pd.DataFrame) -> None:
    """What the build covers: one line, the map, and per carrier where it is and is not.

    Absence is not a defect here and nothing below calls it one: an area with no
    district heating is stating what the model contains, not a gap to fix.

    Both counts always, whatever level the report is written at. A country total
    with no zone total behind it hides that Finland's district heat is in four
    zones of five, and a zone total alone is not the number anyone quotes.
    """
    if presence.empty:
        report.add("No nodes are written in this scenario.")
        report.add()
        return
    zones = ctx.zones
    level = level_header(zones)
    by_country = presence_by_country(zone_presence) if not zone_presence.empty else presence
    countries, zone_areas = len(by_country), len(zone_presence)
    counts = {c: (int((by_country[c] != PRESENCE_ABSENT).sum()),
                  int((zone_presence[c] != PRESENCE_ABSENT).sum())) for c in presence.columns}

    def named(carriers: List[str]) -> str:
        return and_join([CARRIER_TITLES.get(c, c).lower() for c in carriers])

    everywhere = [c for c, (_, z) in counts.items() if z == zone_areas]
    partly = [c for c, (_, z) in counts.items() if 0 < z < zone_areas]
    nowhere = [c for c, (_, z) in counts.items() if z == 0]
    text = (f"{named(everywhere)} {'is' if len(everywhere) == 1 else 'are'} modelled in all "
            f"{zone_areas} bidding zones of the {plural(countries, 'country')}" if everywhere
            else f"The build covers {plural(countries, 'country')} in "
                 f"{plural(zone_areas, 'bidding zone')}")
    if partly:
        text += ", " + and_join([f"{CARRIER_TITLES.get(c, c).lower()} in {counts[c][1]}"
                                 for c in partly])
    if nowhere:
        text += f"; {named(nowhere)} in none"
    report.add(_capitalised(text) + ".")
    report.add()

    asset = ctx.shapes if zones else ctx.countries
    if asset is None or not asset.available:
        report.add(f"There is no map in this report: "
                   f"{asset.missing if asset is not None else 'no map asset'}.")
        report.add()
    report.chart(chart_coverage_map(ctx, presence))

    def listed(areas: list, out_of: int) -> str:
        """The areas, or the word for all of them. A list of sixteen is not a list."""
        if not areas:
            return "-"
        return f"every {level}" if len(areas) == out_of else summarise(areas)

    rows = []
    for carrier in presence.columns:
        column = presence[carrier]
        absent = sorted(column.index[column == PRESENCE_ABSENT])
        hollow = sorted(column.index[column == PRESENCE_NODE])
        unread = sorted(column.index[column == PRESENCE_UNKNOWN])
        cells = [listed(absent, len(column)), listed(hollow, len(column) - len(absent))]
        if unread:
            note = f"demand not read for {len(unread)}"
            cells[1] = note if cells[1] == "-" else f"{cells[1]}; {note}"
        rows.append([CARRIER_TITLES.get(carrier, carrier), f"{counts[carrier][0]} of {countries}",
                     f"{counts[carrier][1]} of {zone_areas}"] + cells)
    with report.fold("Numbers: each carrier by country and bidding zone"):
        report.table(["carrier", "countries", "bidding zones", f"not modelled ({level})",
                      "modelled, nothing demands it"], rows)


#: How each route states a storage's size, said for a reader.
_SIZED_BY = {
    "timeseries": "seasonal bounds",
    "workbook constant": "a constant ceiling",
    "duration in p_gnu_io": "hours of discharge power",
}


def _hydro_chapter(report: Report, ctx: ReportContext) -> None:
    """Hydro from the water's side: what each storage holds, receives, and must give."""
    report.heading("hydro", "Hydro")
    table, checks, timeseries, zones = (ctx.hydro_table, ctx.hydro_result, ctx.timeseries,
                                        ctx.zones)
    if table.empty:
        report.add("No hydro is built in this scenario.")
        report.add()
        return
    level = level_header(zones)
    read = timeseries.hydro is not None
    report.add("Hydro as water. The turbines are under Electricity as generation and the pumps "
               "under its Storage; this chapter is what the water allows them.")
    report.add()
    report.strip(_hydro_strip(ctx))
    report.findings(_hydro_findings(ctx))

    report.heading("hydro-storage", "Storage and inflow", 3)
    drawn = report.chart(chart_hydro(
        table, zones, timeseries.hydro.years if timeseries.hydro is not None else ()))
    report.chart(chart_inflow_weeks(ctx))
    derated = bool(((table["output_MW"] - table["max_gen_MW"]).abs() > 0.5).any()
                   or table["timeseries_availability"].any())
    headers = [level, "type", "storage GWh", "turbine MW", "min generation MW"]
    if derated:
        headers.append("max generation MW")
    headers += ["pump MW", "inflow TWh/yr", "full-load h", "storage weeks"]
    rows = []
    for r in table.itertuples():
        row = [display_name(r.area, zones), f"`{r.grid}`",
               _num(r.storage_MWh / 1e3, 0) if np.isfinite(r.storage_MWh) else "-",
               _num(r.turbine_MW, 0), _num(r.min_gen_MW, 0) if r.min_gen_MW else "-"]
        if derated:
            row.append("timeseries" if r.timeseries_availability else _num(r.max_gen_MW, 0))
        row += [_num(r.pump_MW, 0),
                _num(r.inflow_MWh_yr * MWH_TO_TWH, 2) if read else "-",
                _num(r.flh, 0) if np.isfinite(r.flh) else "-",
                (_num(r.storage_weeks, 1 if r.storage_weeks >= 1 else 2)
                 if np.isfinite(r.storage_weeks) else "-")]
        rows.append(row)
    terms = [
        ("storage GWh", "the usable volume, the mean of `upwardLimit` minus `downwardLimit` over "
                        "the year; [Storage volume](#hydro-volume) has the other two measures"),
        ("turbine MW, pump MW", "what the turbines can draw out of the storage and what the pumps "
                                "can put into it, in water, on the storage's own row"),
        ("min generation MW", "the `minGen` the turbines must keep generating, in MW of "
                              "electricity"),
    ]
    if derated:
        terms.append(("max generation MW", "the turbines' output capacity times their "
                                           "`availability`; 'timeseries' where it comes from a "
                                           "series this report does not read"))
    terms += [
        ("full-load h", "mean annual inflow over turbine MW: the hours the turbines would run at "
                        "full draw to pass one average year's water. Zero means no inflow"),
        ("storage weeks", "the usable volume over a mean week of inflow. Below 1 it is a pond "
                          "that passes its water on as it arrives; tens of weeks is a reservoir "
                          "that can carry water from one season into the next. '-' when no "
                          "water arrives"),
    ]
    if drawn:
        with report.fold(f"Numbers: every hydro type by {level}"):
            report.table(headers, rows)
            report.glance(terms)
    else:
        report.table(headers, rows)
        report.glance(terms)
    if not read:
        report.add(f"The inflow columns need the hydro timeseries, which were not read"
                   + (f": {timeseries.skipped}" if timeseries.skipped else "") + ".")
        report.add()

    report.heading("hydro-volume", "Storage volume", 3)
    _hydro_volume(report, ctx)

    report.heading("hydro-floor", "Closest to floor", 3)
    _hydro_floor(report, checks, zones)


def _hydro_storage_nodes(ctx: ReportContext) -> pd.DataFrame:
    nodes = ctx.inventory.by_node
    return nodes[nodes["grid"].astype(str).isin(ctx.hydro_set)] if len(nodes) else nodes


def _hydro_strip(ctx: ReportContext) -> List[Tuple[str, str]]:
    """Hydro's key numbers: the water, the machines on it, the storage nodes."""
    table, level = ctx.hydro_table, level_header(ctx.zones)
    nodes = _hydro_storage_nodes(ctx)
    usable = float(table["storage_MWh"].sum()) * MWH_TO_TWH
    ceiling = float(nodes["nameplate_MWh"].sum()) * MWH_TO_TWH if len(nodes) else 0.0
    items = [("Usable storage", f"{_num(usable)} TWh" + (
        f", {_num(ceiling)} TWh of nameplate" if ceiling > usable * 1.05 else ""))]
    if ctx.timeseries.hydro is not None:
        items.append(("Inflow", f"{_num(float(table['inflow_MWh_yr'].sum()) * MWH_TO_TWH, 0)} "
                                f"TWh/yr in a mean climate year"))
    items.append(("Turbines", f"{_num(float(table['turbine_MW'].sum()) * MW_TO_GW)} GW drawing "
                              f"from storage"))
    pumps = float(table["pump_MW"].sum()) * MW_TO_GW
    if pumps:
        items.append(("Pumps", f"{_num(pumps)} GW putting water back"))
    minimum = float(table["min_gen_MW"].sum()) * MW_TO_GW
    items.append(("Minimum generation", f"{_num(minimum)} GW" if minimum else "none"))
    if len(nodes):
        items.append(("Storage nodes", f"{len(nodes)} in "
                                       f"{plural(table['area'].nunique(), level)}"))
    return items


def _hydro_findings(ctx: ReportContext) -> List[Finding]:
    """What stands out about the water, the checks' failures first."""
    table, checks, zones = ctx.hydro_table, ctx.hydro_result, ctx.zones
    level = level_header(zones)
    warn, info, ok = [], [], []

    overflow = checks.overflow
    if not checks.skipped and len(overflow):
        over = overflow[overflow["state"] == CHECK_ACT]
        if len(over):
            warn.append(Finding(
                f"{plural(len(over), 'storage node')} cannot pass "
                f"{'its' if len(over) == 1 else 'their'} inflow",
                "Even with turbines and `maxSpill` at full: "
                + summarise([f"`{r.node}` {_num(r.over_GWh, 1)} GWh in "
                             f"{plural(r.windows_over, 'window')}" for r in over.itertuples()])
                + ". Water that cannot leave is met by a dummy variable or makes the problem "
                  "infeasible.",
                "warn", "check", "hydro-storage", "Storage and inflow"))
        else:
            ok.append(Finding(
                "Every storage can pass its inflow",
                f"Of the {plural(len(overflow), 'storage node')} receiving inflow, none "
                f"overflows in {plural(checks.windows, 'climate window')} with its turbines and "
                f"`maxSpill` at full.",
                "ok", "check", "hydro-storage", "Storage and inflow"))

    minimum = checks.minimum
    if checks.minimums and len(minimum) and "state" in minimum.columns:
        short = sorted(minimum.loc[minimum["state"] == CHECK_ACT, "node"])
        close = sorted(minimum.loc[minimum["state"] == CHECK_WATCH, "node"])
        if short:
            warn.append(Finding(
                f"{plural(len(short), 'storage node')} cannot carry "
                f"{'its' if len(short) == 1 else 'their'} minimum generation",
                f"{summarise(short)}. Backbone meets those hours only by paying `minGenPenalty`.",
                "warn", "check", "hydro-floor", "Closest to floor"))
        elif close:
            info.append(Finding(
                f"{plural(len(close), 'storage node')} {'comes' if len(close) == 1 else 'come'} "
                f"close to {'its' if len(close) == 1 else 'their'} floor",
                f"{summarise(close)}: near the floor for long stretches, or short only without "
                f"pumping.", "info", "watch", "hydro-floor", "Closest to floor"))
        else:
            ok.append(Finding(
                "Every minimum generation can be carried",
                f"All {plural(checks.minimums, 'storage node')} with a minimum keep above their "
                f"floor in every climate window.",
                "ok", "check", "hydro-floor", "Closest to floor"))

    by_area = (table.groupby("area", observed=True)["storage_MWh"].sum() * MWH_TO_TWH
               ).sort_values(ascending=False)
    total = float(by_area.sum())
    if total > 0 and len(by_area) > 3:
        count = int((by_area.cumsum() / total < 0.5).sum()) + 1
        text = (summarise([f"{display_name(a, zones)} {_num(v)} TWh"
                           for a, v in by_area.iloc[:count].items()], sep="; ")
                + f", of {_num(total)} TWh in {plural(len(by_area), level)}.")
        if ctx.timeseries.hydro is not None:
            water = (table.groupby("area", observed=True)["inflow_MWh_yr"].sum()
                     * MWH_TO_TWH).sort_values(ascending=False)
            if len(water) and water.iloc[0] > 0:
                text += (f" The most water arrives in {display_name(water.index[0], zones)}, "
                         f"{_num(float(water.iloc[0]), 0)} TWh/yr.")
        info.append(Finding(
            f"{plural(count, level)} {'holds' if count == 1 else 'hold'} half the storage",
            text, "info", "where", "hydro-storage", "Storage and inflow"))

    nodes = _hydro_storage_nodes(ctx)
    usable = float(nodes["usable_mean_MWh"].sum()) if len(nodes) else 0.0
    ceiling = float(nodes["nameplate_MWh"].sum()) if len(nodes) else 0.0
    if usable and ceiling > usable * 1.05:
        info.append(Finding(
            f"The nameplate is {_num(ceiling / usable)} times the usable volume",
            "It counts reservoir space that the seasonal floor never lets go of. Every volume "
            "here is the usable one, the mean room between the bounds.",
            "info", "measure", "hydro-volume", "Storage volume"))
    return warn + info + ok


def _hydro_volume(report: Report, ctx: ReportContext) -> None:
    """Each hydro type sized three ways, and which route states each size."""
    nodes = ctx.inventory.by_node
    facts = ctx.inventory.facts
    hydro = nodes[nodes["grid"].astype(str).isin(ctx.hydro_set)] if len(nodes) else nodes
    measures = ("Storage whose bounds follow the season has no single size, so each is measured "
                "three ways. **Usable** is the mean of `upwardLimit` minus `downwardLimit` over "
                "the year. The **seasonal envelope** is `max(upwardLimit)` minus "
                "`min(downwardLimit)`, and it is the one to hold against a seasonal demand. "
                "**Nameplate** is the ceiling on its own.")
    if len(hydro):
        drawn = report.chart(chart_hydro_volume(hydro, ctx.zones))
        rows = []
        for grid, part in sorted(hydro.groupby(hydro["grid"].astype(str), observed=True),
                                 key=lambda kv: -float(kv[1]["usable_mean_MWh"].sum())):
            sources = and_join([_SIZED_BY.get(str(s), str(s))
                                for s in sorted(part["source"].astype(str).unique())])
            rows.append([f"`{grid}`", str(len(part)),
                         _num(float(part["usable_mean_MWh"].sum()) * MWH_TO_TWH, 2),
                         _num(float(part["usable_envelope_MWh"].sum()) * MWH_TO_TWH, 2),
                         _num(float(part["nameplate_MWh"].sum()) * MWH_TO_TWH, 2), sources])
        rows.append(["**total**", f"**{len(hydro)}**",
                     f"**{_num(float(hydro['usable_mean_MWh'].sum()) * MWH_TO_TWH, 2)}**",
                     f"**{_num(float(hydro['usable_envelope_MWh'].sum()) * MWH_TO_TWH, 2)}**",
                     f"**{_num(float(hydro['nameplate_MWh'].sum()) * MWH_TO_TWH, 2)}**", ""])
        headers = ["type", "storage nodes", "usable TWh", "seasonal envelope TWh", "nameplate TWh",
                   "sized by"]
        seasonal = [n for n in facts.get("timeseries_nodes", [])
                    if n in set(hydro["node"].astype(str))]
        if seasonal:
            measures += (f" Seasonal bounds come from `ts_node_hydro_storage_limits`, for "
                         f"{plural(len(seasonal), 'storage node')}: {summarise(seasonal)}. A "
                         f"constant ceiling is `p_gnBoundaryPropertiesForStates`, with no floor.")
        if drawn:
            with report.fold("Numbers: storage volume by hydro type"):
                report.table(headers, rows)
                report.add(measures)
                report.add()
        else:
            report.table(headers, rows)
            report.add(measures)
            report.add()
    if ctx.timeseries.skipped:
        report.add(f"Storage energy could only be read from the workbook: "
                   f"{ctx.timeseries.skipped}. The numbers above are incomplete, not totals.")
        report.add()
    if facts.get("timeseries_missing"):
        report.add(f"{plural(len(facts['timeseries_missing']), 'storage node')} take their bounds from "
                   f"a timeseries that was not read, so they are missing from the totals above: "
                   f"{summarise(facts['timeseries_missing'])}.")
        report.add()


def _hydro_floor(report: Report, checks: "HydroChecks", zones: bool = True) -> None:
    """How close each storage node with a minimum generation comes to its floor."""
    if checks.minimums == 0:
        report.add("No hydro storage has a minimum generation in this scenario.")
        report.add()
        return
    if checks.skipped:
        report.add(f"The water could not be followed: {checks.skipped}.")
        report.add()

    minimum = checks.minimum
    if len(minimum) and "state" in minimum.columns:
        drawn = report.chart(chart_hydro_floor(minimum, zones))
        severity = {CHECK_ACT: 0, CHECK_WATCH: 1, CHECK_OK: 2}
        ordered = minimum.assign(_s=minimum["state"].map(severity)).sort_values(
            ["_s", "closest_hours"])
        rows = []
        for r in ordered.itertuples():
            short = r.short_hours > 0
            state = f"**{r.state}**" if r.state == CHECK_ACT else r.state
            pumps = _num(r.pump_MW, 0) if r.pump_MW else "-"
            if short and r.pump_MW:
                pumps += ", still short" if r.short_with_pumps else ", enough"
            rows.append([
                f"`{r.node}`", _num(r.minimum_MW, 0),
                f"**{_num(r.deliverable_MW, 0)}**" if r.beyond_turbines else _num(r.deliverable_MW, 0),
                "below the floor" if short else
                (f"{_num(r.closest_hours, 0)} h ({_num(r.closest_MWh / 1e3, 1)} GWh)"
                 if np.isfinite(r.closest_hours) else "-"),
                str(r.closest_year) if np.isfinite(r.closest_MWh) else "-",
                _num(r.near_hours_worst, 0),
                f"{r.windows_short} of {r.windows_run}", _num(r.short_GWh, 1),
                pumps, state,
            ])
        headers = ["storage node", "minimum MW", "turbines give MW", "closest to floor", "in",
                   f"hours within {MIN_GEN_MARGIN_HOURS:g} h of floor", "windows short",
                   "short GWh", "pumps MW", "state"]
        followed = (f"Each storage node with a minimum generation is followed hour by hour "
                    f"through every climate window: it gives exactly its minimum, at its "
                    f"turbines' efficiency, and spills whatever rises above its ceiling. "
                    f"**Closest to floor** is the least water it ever has left above its floor, "
                    f"in hours of that minimum; below the floor Backbone meets those hours only "
                    f"by paying `minGenPenalty`. A node is watched when it spends "
                    f"{MIN_GEN_WATCH_HOURS} or more hours of one window within "
                    f"{MIN_GEN_MARGIN_HOURS:g} hours of its floor, or runs short only without "
                    f"pumping; it is acted on when it runs short even with its pumps at full, or "
                    f"when its minimum is more than its turbines can give. **Turbines give** is "
                    f"their capacity times availability; **in** is the climate window where the "
                    f"storage came closest.")
        if drawn:
            with report.fold("Numbers: every storage node with a minimum generation"):
                report.table(headers, rows)
                report.add(followed)
                report.add()
        else:
            report.table(headers, rows)
            report.add(followed)
            report.add()
    if checks.not_simulated:
        report.add(f"{plural(len(checks.not_simulated), 'minimum')} cannot be followed this way "
                   f"and are left out: "
                   + summarise([f"`{name}` ({why})" for name, why in checks.not_simulated]) + ".")
        report.add()


def _ev_chapter(report: Report, ctx: ReportContext) -> None:
    """Electric vehicles from the cars' side: what they draw, when, and what the fleets hold."""
    report.heading("ev", "Electric vehicles")
    ev, zones = ctx.ev, ctx.zones
    if ev.layout.nodes.empty:
        report.add(f"No node in this build is on grid `{EV_GRID}`.")
        report.add()
        return
    fleets = ev.layout.of(EV_FLEET)
    if ev.in_demand:
        where = ("Fixed charging is in electricity demand"
                 + (", and the fleets' chargers are under Electricity as units that consume it, "
                    "since the run chooses when they charge" if fleets else "")
                 + " ([Consumption](#elec-consumption)).")
    else:
        where = ("Their chargers are under Electricity as units that consume it "
                 "([Consumption](#elec-consumption)), and none of this is in electricity demand.")
    text = ("The cars from their side: what they draw from their nodes, when, and what the "
            "fleets' batteries hold. " + where)
    if not fleets:
        text += " Every car charges on the fixed profile in this build: no EV node holds a state."
    report.add(text)
    report.add()
    report.strip(_ev_strip(ctx))
    report.findings(_ev_findings(ctx))

    level, table = level_header(zones), ev.by_area
    report.heading("ev-energy", "Energy and charging", 3)
    if not ev.read:
        report.add(f"What the cars draw needs the EV series, which were not read: "
                   f"{ev.checks.skipped or ctx.timeseries.skipped}.")
        report.add()
    drawn = report.chart(chart_ev_energy(table, zones, ctx.timeseries.years, ev.in_demand))
    report.chart(chart_ev_day(ev.day, ctx.timeseries.years))
    back = bool(table["giving_back_GW"].sum() > 0)
    headers = [level, "fixed charging TWh/yr", "fleet driving TWh/yr", "total TWh/yr",
               "against electricity demand", "fixed charging, highest hour GW",
               "fixed chargers GW", "fleet chargers GW", "connected on average GW"]
    headers += ["giving back GW"] if back else []

    def share(twh: float, elec: float) -> str:
        return f"{_num(100.0 * twh / elec)}%" if np.isfinite(twh) and elec and np.isfinite(elec) \
            else "-"

    rows = []
    for area in table.sort_values("total_TWh", ascending=False, na_position="last").index:
        r = table.loc[area]
        rows.append([display_name(area, zones), _num(r["fixed_TWh"]), _num(r["fleet_TWh"]),
                     _num(r["total_TWh"]), share(r["total_TWh"], r["elec_TWh"]),
                     _num(r["fixed_peak_GW"]), _num(r["fixed_charger_GW"]),
                     _num(r["fleet_charger_GW"]), _num(r["connected_GW"])]
                    + ([_num(r["giving_back_GW"])] if back else []))
    totals = table.sum(numeric_only=True, min_count=1)
    demand = ctx.carriers["elec"]["demand"]
    system = float(demand["mean"].sum()) if not demand.empty else float("nan")
    rows.append(["**total**", f"**{_num(totals['fixed_TWh'])}**", f"**{_num(totals['fleet_TWh'])}**",
                 f"**{_num(totals['total_TWh'])}**", f"**{share(totals['total_TWh'], system)}**",
                 f"**{_num(ev.fixed_peak_MW * MW_TO_GW)}**",
                 f"**{_num(totals['fixed_charger_GW'])}**", f"**{_num(totals['fleet_charger_GW'])}**",
                 f"**{_num(totals['connected_GW'])}**"]
                + ([f"**{_num(totals['giving_back_GW'])}**"] if back else []))
    terms = [
        ("fixed charging, fleet driving", f"what the cars draw from the fixed nodes and from the "
                                          f"fleets' batteries, a mean of "
                                          f"{years_text(ctx.timeseries.years)}"),
        ("against electricity demand", f"the cars' energy as a share of the {level}'s electricity "
                                       f"demand, which "
                                       + (("includes fixed charging"
                                           + (" and not the fleets'" if fleets else ""))
                                          if ev.in_demand else "does not include it")),
        ("fixed charging, highest hour", f"the {level}'s fixed nodes added hour by hour; the total "
                                         f"is the system's, so peaks that do not coincide are "
                                         f"netted"),
        ("connected on average", "fleet chargers times their mean share with a car connected"),
    ]
    if back:
        terms.append(("giving back", "units that draw from an EV node, at their capacity on it"))
    if drawn:
        with report.fold(f"Numbers: the cars by {level}"):
            report.table(headers, rows)
            report.glance(terms)
    else:
        report.table(headers, rows)
        report.glance(terms)

    if not fleets:
        return
    report.heading("ev-fleets", "Fleets", 3)
    drawn = report.chart(chart_ev_fleets(table, zones))
    rows = []
    for area in by_name(table.index[table["ceiling_GWh"] > 0], zones):
        r = table.loc[area]
        rows.append([display_name(area, zones), _num(r["ceiling_GWh"], 0),
                     f"{_num(100.0 * r['floor_GWh'] / r['ceiling_GWh'], 0)}%",
                     _num(r["usable_GWh"], 0), _num(r["days"]), _num(r["fill_hours"]),
                     _num(r["fleet_charger_GW"]), _num(r["connected_GW"])])
    headers = [level, "battery GWh", "floor", "usable GWh", "days of driving", "hours to fill",
               "fleet chargers GW", "connected on average GW"]
    terms = [("battery, floor", "the fleet node's `upwardLimit` and its `downwardLimit` as a share "
                                "of it"),
             ("days of driving", "the usable band over a mean day of the fleets' driving"),
             ("hours to fill", "the usable band over the chargers connected on average")]
    if drawn:
        with report.fold(f"Numbers: the fleets by {level}"):
            report.table(headers, rows)
            report.glance(terms)
    else:
        report.table(headers, rows)
        report.glance(terms)
    skipped = ev.checks.not_simulated
    if skipped:
        report.add(f"{plural(len(skipped), 'fleet')} {'is' if len(skipped) == 1 else 'are'} "
                   f"missing from the battery columns and the check: "
                   + summarise([f"`{n}` ({why})" for n, why in skipped], sep="; ") + ".")
        report.add()


def _ev_strip(ctx: ReportContext) -> List[Tuple[str, str]]:
    """The cars' key numbers: energy, the fixed share, the fleets, the chargers."""
    ev = ctx.ev
    table = ev.by_area
    items = []
    if ev.read:
        total = float(table["total_TWh"].sum())
        demand = ctx.carriers["elec"]["demand"]
        text = f"{_num(total, 0)} TWh/yr"
        if not demand.empty and float(demand["mean"].sum()) > 0:
            text += (f", {_num(100.0 * total / float(demand['mean'].sum()))}% "
                     + ("against" if ev.in_demand else "on top of") + " electricity demand")
        items.append(("Energy", text))
        fixed = float(table["fixed_TWh"].sum())
        if fixed > 0:
            items.append(("Fixed share", f"{_num(fixed, 0)} TWh/yr"
                                         + (" in electricity demand" if ev.in_demand else "")
                                         + f", {_num(ev.fixed_peak_MW * MW_TO_GW)} GW in its "
                                           f"highest hour"))
    if ev.layout.of(EV_FLEET):
        usable = f"{_num(float(table['usable_GWh'].sum()), 0)} GWh of usable battery"
        items.append(("Fleets", f"{_num(float(table['fleet_TWh'].sum()), 0)} TWh/yr of driving "
                                f"from {usable}" if ev.read else usable))
    parts = []
    fixed_chargers, fleet_chargers = (float(table["fixed_charger_GW"].sum()),
                                      float(table["fleet_charger_GW"].sum()))
    if fixed_chargers:
        parts.append(f"{_num(fixed_chargers)} GW fixed")
    if fleet_chargers:
        connected = float(table["connected_GW"].sum())
        parts.append(f"{_num(fleet_chargers)} GW for the fleets"
                     + (f", {_num(connected)} GW of it with a car connected on average"
                        if ev.read and connected > 0 else ""))
    if parts:
        items.append(("Chargers", "; ".join(parts)))
    back = float(table["giving_back_GW"].sum())
    if back > 0:
        items.append(("Giving back", f"{_num(back)} GW can draw from the cars"))
    return items


def _ev_findings(ctx: ReportContext) -> List[Finding]:
    """What stands out about the cars: chargers that cannot serve them first."""
    ev = ctx.ev
    checks = ev.checks
    fixed, fleets = checks.fixed, checks.fleets
    over = fixed[fixed["state"] == CHECK_ACT] if len(fixed) else fixed
    short = fleets[fleets["state"] == CHECK_ACT] if len(fleets) else fleets
    out = []
    if len(over):
        out.append(Finding(
            f"{plural(len(over), 'fixed EV node')} {'draws' if len(over) == 1 else 'draw'} more "
            f"than {'its' if len(over) == 1 else 'their'} chargers give",
            summarise([f"`{r.node}` in {plural(r.hours_over, 'hour')}, {_num(r.peak_MW, 0)} MW "
                       f"at most against {_num(r.charger_MW, 0)} MW of chargers"
                       for r in over.itertuples()], sep="; ")
            + ". Backbone meets those hours only with a dummy on the node.",
            "warn", "check", "ev-energy", "Energy and charging"))
    if len(short):
        out.append(Finding(
            f"{plural(len(short), 'fleet')} {'falls' if len(short) == 1 else 'fall'} below "
            f"{'its' if len(short) == 1 else 'their'} floor",
            "Even charging at full whenever a car is connected: "
            + summarise([f"`{r.node}` {_num(r.short_GWh)} GWh short in "
                         f"{plural(r.windows_short, 'climate window')}"
                         for r in short.itertuples()], sep="; ")
            + ". Backbone meets that driving only with a dummy.",
            "warn", "check", "ev-fleets", "Fleets"))
    if not checks.skipped and not len(over) and not len(short) and (len(fixed) or len(fleets)):
        out.append(Finding(
            "Every charger can serve its cars",
            f"Every fixed charger covers what its cars draw in every hour, and every fleet stays "
            f"above its floor in {plural(checks.windows, 'climate window')} charging at full "
            f"whenever a car is connected.",
            "ok", "check", "ev-energy", "Energy and charging"))
    part = ev.of_peak_MW
    if np.isfinite(part) and part > 0:
        fleet = float(ev.by_area["fleet_TWh"].sum())
        netload = ev.of_netload_MW
        out.append(Finding(
            f"Fixed EV charging is {_num(part * MW_TO_GW)} GW of electricity demand's highest hour",
            f"It is in electricity demand: {_num(ev.in_demand_TWh, 0)} TWh/yr, "
            f"{_num(ev.fixed_peak_MW * MW_TO_GW)} GW in its own highest hour"
            + (f", and {_num(netload * MW_TO_GW)} GW of net load's highest hour"
               if np.isfinite(netload) and netload > 0 else "") + "."
            + (f" The fleets' {_num(fleet, 0)} TWh/yr is not: the run chooses when they charge."
               if fleet > 0 else ""),
            "info", "demand", "elec-consumption", "Consumption"))
    return out


def _netload_subsection(report: Report, ctx: ReportContext, cover: pd.DataFrame) -> None:
    """Demand less wind and solar, hour by hour, and what is left to meet its peak."""
    timeseries, zones = ctx.timeseries, ctx.zones
    level = level_header(zones)
    if cover.empty:
        report.add(f"Net load needs the hourly timeseries, which were not read"
                   + (f": {timeseries.skipped}" if timeseries.skipped else "") + ".")
        report.add()
        return

    report.add(f"Net load is electricity demand minus wind and solar output, hour by hour over "
               f"{years_text(timeseries.years)}. Its highest hour is what the "
               f"rest has to cover: firm plant, storage and demand response, and imports.")
    report.add()
    drawn = report.chart(chart_cover(cover, zones))

    def row(area: str, label: str, bold: bool = False) -> List:
        values = cover.loc[area]

        def fmt(text: str):
            return f"**{text}**" if bold else text

        left = values["left"]
        left_text = _num(float(left)) if np.isfinite(left) else "-"
        return [
            label,
            fmt(left_text) if bold or not (np.isfinite(left) and left < 0) else Cell(left_text, "bad"),
            fmt(_num(values["peak"])), fmt(_num(values["firm"])), fmt(_num(values["shifting"])),
            fmt(_num(values["imports"])), fmt(f"{_num(values['surplus'], 1)}%"),
            fmt(f"{_num(values['vre'], 0)}%" if np.isfinite(values["vre"]) else "-"),
            fmt(_num(values["p1"])), fmt(_num(values["minimum"])),
        ]

    areas = cover.drop(index="system", errors="ignore").sort_values("left", na_position="last")
    rows = [row(area, display_name(area, zones)) for area in areas.index]
    if "system" in cover.index:
        rows.append(row("system", "**system**", bold=True))
    headers = [level, "left over GW", "net-load peak GW", "firm GW", "storage & DR GW",
               "imports GW", "hours in surplus", "VRE energy / demand", "1st pct GW",
               "minimum GW"]
    counted = (f"`left over = firm + storage and DR + imports - net-load peak`, over "
               f"{int(cover['hours'].iloc[0]):,} hours per {level}. The system row adds the "
               f"{plurals(level)} hour by hour, so peaks that do not coincide are netted "
               f"already, and its imports are zero because trade between its members cancels. "
               f"VRE energy over demand is a year of wind and solar at their own "
               f"capacity-weighted factors against mean demand: above 100% a {level} could make "
               f"its whole year from them, and its problem is timing.")
    if drawn:
        with report.fold(f"Numbers: what covers the net-load peak, by {level}"):
            report.table(headers, rows)
            report.add(counted)
            report.add()
    else:
        report.table(headers, rows)
        report.add(counted)
        report.add()
        report.callout(f"A screening of the input data, not a dispatch: whether a {level} covers "
                       f"its peak, only a run of Backbone can say.")

    elec = ctx.carriers["elec"]
    chp = sum((elec["links"] or {}).get("co_by_carrier", {}).values())
    derated = model_permissions(ctx.workbook)["derated_units"]
    with report.fold("What the left-over column leaves out"):
        report.add("Each of these is a reason the left-over column can be wrong, and none of them "
                   "is small:")
        report.add()
        report.add("- **Wind and solar** are capacity times the capacity factor in the build: "
                   "never curtailed, never out of service.")
        report.add("- **Firm capacity** is plate rating, with no outages"
                   + (f" and no derating, though {plural(derated, 'unit')} have availability "
                      f"below 1" if derated else "")
                   + ". Hydro counts at full turbine capacity whatever water it has.")
        if chp:
            report.add(f"- **Combined heat and power**, {_num(chp)} GW of the firm capacity, "
                       f"counts at full electrical output. What it can give in an hour depends on "
                       f"the heat or steam it must make then, and on how freely its two outputs "
                       f"may move apart.")
        report.add("- **Storage and demand response** count at full power, however empty the "
                   "storage or long the event.")
        report.add("- **Imports** count every corridor at full, as if every neighbour had power "
                   "to spare in the same hour.")
        ev = ctx.ev
        left_out = (float(ev.by_area["fleet_TWh" if ev.in_demand else "total_TWh"].sum())
                    if ev.read else 0.0)
        if left_out > 0:
            report.add((f"- **EV fleets** are not in the demand: {_num(left_out, 0)} TWh/yr of "
                        f"driving, charged when the run chooses. Fixed EV charging is."
                        if ev.in_demand else
                        f"- **Electric vehicles** are not in the demand: {_num(left_out, 0)} "
                        f"TWh/yr.") + " [Electric vehicles](#ev) has them.")
        report.add("- **Nothing is dispatched**: no ramp limits, no reserves, no forecast error.")
        report.add()
    report.chart(chart_netload(netload_by_area(timeseries), zones, timeseries.years))


#: The quantities that move between climate years, in the order the chapter
#: lists them.
_VARYING = (("demand_elec", "electricity demand"), ("demand_dheat", "district heat demand"),
            ("vre", "wind and solar output"), ("inflow_hydro", "hydro inflow"))


def _variation_section(report: Report, ctx: ReportContext) -> None:
    """How far single climate years move from the mean the rest of the report uses."""
    timeseries, zones = ctx.timeseries, ctx.zones
    level = level_header(zones)
    if not timeseries.available:
        report.add(f"The climate years were not read"
                   + (f": {timeseries.skipped}" if timeseries.skipped else "") + ".")
        report.add()
        return

    report.add(f"Every chapter above reports a mean climate year. This one is about the years "
               f"themselves: {years_text(timeseries.years)}, how far a single year moves "
               f"from that mean, and whether the bad ones arrive together.")
    report.add()
    spreads = year_spreads(timeseries)
    if spreads and not years_differ(spreads):
        report.add(f"These years carry the same weather: in no {level} does one of them move "
                   + and_join([s["label"] for s in spreads])
                   + " by as much as half a per cent from the mean, so there is nothing here to "
                     "compare.")
        report.add()
        note = window_caveat(timeseries)
        if note:
            report.callout(note)
        return
    items = [(_capitalised(s["label"]),
              f"{_spread_text(s['low'], s['high'])} in a typical {level}; widest "
              f"{s['widest']}, {_spread_text(s['widest_low'], s['widest_high'])}")
             for s in spreads]
    peak = _demand_peak_year(timeseries)
    if peak:
        year, agreeing, areas = peak
        items.append(("Highest-demand year", f"{year}, system-wide and in {agreeing} of "
                                             f"{plural(areas, level)}"))
    report.strip(items)
    report.findings(_variation_findings(timeseries, zones))

    material = _material_hydro_areas(timeseries)
    chart = chart_climate_years(timeseries, material, zones)
    if chart is not None:
        left_out = [a for a in timeseries.areas if a not in material]
        chart.caveat = ("Read from the realised climate years, not the forecast branches: those "
                        "are per-hour quantiles taken across the years, not alternative years of "
                        "their own.")
        if material and left_out:
            chart.caveat = (f"Hydro inflow shows the {plural(len(material), level)} with at least "
                            f"{_num(MATERIAL_HYDRO_TWH, 0)} TWh/yr of mean inflow; a large swing "
                            f"on a small inflow says more about the denominator than about the "
                            f"system. " + chart.caveat)
    report.chart(chart)
    note = window_caveat(timeseries)
    if note:
        report.callout(note)

    correlations = _correlations(timeseries)
    if not correlations.empty:
        drawn = report.chart(chart_correlations(correlations,
                                                significance_floor(len(timeseries.years)), zones))
        rows = [[display_name(r["area"], zones),
                 _num(r["hydro"], 2) if np.isfinite(r["hydro"]) else "-",
                 _num(r["vre"], 2) if np.isfinite(r["vre"]) else "-"]
                for _, r in correlations.iterrows()]
        headers = [level, "r(demand, hydro inflow)", "r(demand, wind and solar)"]
        if drawn:
            with report.fold(f"Numbers: correlation of annual anomalies by {level}"):
                report.table(headers, rows)
                report.add(f"Pearson correlation of each {level}'s annual anomalies over the "
                           f"climate years, lowest first.")
                report.add()
        else:
            report.table(headers, rows)


def _spread_text(low: float, high: float) -> str:
    return f"{_num(low, 0)}% / +{_num(high, 0)}%"


def years_differ(spreads: Sequence[Dict]) -> bool:
    """Whether any area's year moves any quantity by half a per cent, the least a % shows."""
    return any(max(abs(s["widest_low"]), abs(s["widest_high"])) >= 0.5 for s in spreads)


def year_spreads(timeseries: Timeseries) -> List[Dict]:
    """How far the lowest and highest climate year sit from each area's own mean.

    One entry per quantity the build has: the median across areas of the lowest
    and the highest year, in % of the area's mean, and the area whose range is
    widest.
    """
    if timeseries.annual.empty:
        return []
    out = []
    for key, label in _VARYING:
        part = timeseries.annual[timeseries.annual["key"] == key]
        spreads = []
        for area, group in part.groupby("area", observed=True):
            mean = group["TWh"].mean()
            if mean > 0:
                spreads.append((area, 100 * (group["TWh"].min() / mean - 1),
                                100 * (group["TWh"].max() / mean - 1)))
        if not spreads:
            continue
        widest = max(spreads, key=lambda s: s[2] - s[1])
        out.append(dict(key=key, label=label,
                        low=float(np.median([s[1] for s in spreads])),
                        high=float(np.median([s[2] for s in spreads])),
                        widest=widest[0], widest_low=widest[1], widest_high=widest[2]))
    return out


def _demand_peak_year(timeseries: Timeseries) -> Optional[Tuple[int, int, int]]:
    """The system's highest-demand year, and in how many areas it is the highest as well."""
    demand = timeseries.annual[timeseries.annual["key"] == "demand_elec"] if len(
        timeseries.annual) else pd.DataFrame()
    if demand.empty:
        return None
    year = int(demand.groupby("year", observed=True)["TWh"].sum().idxmax())
    groups = [g for _, g in demand.groupby("area", observed=True) if len(g)]
    agreeing = sum(1 for g in groups if int(g.loc[g["TWh"].idxmax(), "year"]) == year)
    return year, agreeing, len(groups)


def _variation_findings(timeseries: Timeseries, zones: bool) -> List[Finding]:
    """Whether a poor year for the resource is a high-demand year, where the years can say."""
    correlations = _correlations(timeseries)
    years = len(timeseries.years)
    floor = significance_floor(years)
    level = level_header(zones)
    if correlations.empty:
        return []
    if floor is None:
        return [Finding("Too few climate years to read a correlation",
                        f"With {plural(years, 'climate year')} no correlation below can be told "
                        f"apart from noise.", "info", "correlation", "", "")]
    out = []
    vre = correlations["vre"].dropna()
    if len(vre):
        low = int((vre <= -floor).sum())
        if low > len(vre) / 2:
            out.append(Finding(
                "A poor year for wind and solar tends to be a high-demand year",
                f"In {low} of {plural(len(vre), level)} the two correlate at or below "
                f"-{_num(floor, 2)}, the level that separates a correlation from noise with "
                f"{plural(years, 'climate year')}. The effect is barely resolved, so its size "
                f"should not be read off these numbers; when one climate year is picked to run, "
                f"it is the relationship to pick against.",
                "info", "correlation", "", ""))
        else:
            out.append(Finding(
                f"Wind and solar and demand vary independently in most {plurals(level)}",
                f"Only {low} of {plural(len(vre), level)} correlate at or below "
                f"-{_num(floor, 2)}, the level that separates a correlation from noise with "
                f"{plural(years, 'climate year')}.",
                "info", "correlation", "", ""))
    hydro = correlations["hydro"].dropna()
    if len(hydro):
        strong = int((hydro.abs() >= floor).sum())
        dry = int((hydro <= -floor).sum())
        out.append(Finding(
            f"Hydro inflow and demand move together in {strong} of {plural(len(hydro), level)}",
            f"Beyond noise at |r| of {_num(floor, 2)} or more; in {dry} of them a dry year is a "
            f"high-demand year.",
            "info", "correlation", "", ""))
    return out


def significance_floor(n_years: int) -> Optional[float]:
    """The smallest ``|r|`` that means anything at the usual 5% level, for ``n`` points.

    Thirty-five climate years is not many, and a threshold picked as a round
    number can sit below the level at which a correlation is distinguishable
    from noise -- 0.3 does, at n = 35, where the floor is 0.33.

    Fisher's z transform rather than the exact Student-t inverse: it needs only
    ``math``, and at n = 35 it gives 0.333 against the exact 0.334. scipy is
    installed on some machines here but is not in ``environment.yml``, so
    nothing in this tool may depend on it.
    """
    if n_years is None or n_years < 5:
        return None
    return float(np.tanh(1.959964 / math.sqrt(n_years - 3)))


def _correlations(timeseries: Timeseries) -> pd.DataFrame:
    """Per-area correlation of demand anomaly against resource anomaly."""
    annual = timeseries.annual
    if annual.empty:
        return pd.DataFrame()
    wide = annual.pivot_table(index=["area", "year"], columns="key", values="TWh").reset_index()
    if "demand_elec" not in wide.columns:
        return pd.DataFrame()
    rows = []
    for area, group in wide.groupby("area", observed=True):
        if len(group) < 3 or group["demand_elec"].std() == 0:
            continue
        entry = {"area": area}
        for key, name in (("inflow_hydro", "hydro"), ("vre", "vre")):
            if key in group.columns and group[key].std() > 0 and group[key].abs().sum() > 0:
                entry[name] = float(group["demand_elec"].corr(group[key]))
            else:
                entry[name] = float("nan")
        rows.append(entry)
    out = pd.DataFrame(rows)
    return out.sort_values("vre") if not out.empty else out


def _price_section(report: Report, ctx: ReportContext) -> None:
    """What fuel and carbon cost: the order the fuels compete in, before efficiency."""
    workbook = ctx.workbook
    prices = fuel_prices(workbook)
    price = co2_price(workbook)
    costs = fuel_costs(workbook)
    text = []
    if price is not None:
        text.append(f"CO2 costs {_num(price, 0)} EUR/t, one value for the whole run.")
    if not prices.empty:
        varying = prices[prices["distinct"] > 1]
        if varying.empty:
            text.append("Every fuel costs the same in every zone.")
        else:
            text.append(f"{len(varying)} of {plural(len(prices), 'fuel')} cost different amounts "
                        f"in different zones, and each is shown at its median: "
                        + summarise([str(g) for g in varying["grid"]]) + ".")
    if text:
        report.add(" ".join(text))
        report.add()
    if costs.empty:
        return

    chart = chart_fuel_costs(costs, price)
    unpriced = costs.loc[~np.isfinite(costs["price"]), "fuel"].tolist()
    if chart is not None and unpriced:
        chart.caveat = (f"Grids that carry carbon but no price are in the table only: "
                        f"{summarise(unpriced)}.")
    drawn = report.chart(chart)

    def cell(value: float, digits: int) -> str:
        return _num(value, digits) if np.isfinite(value) else "-"

    rows = [[r.fuel, cell(r.price, 1), cell(r.factor, 3), cell(r.carbon, 1), cell(r.total, 1)]
            for r in costs.itertuples()]
    headers = ["fuel", "fuel EUR/MWh", "t CO2/MWh", "carbon EUR/MWh",
               "fuel + carbon, EUR/MWh of fuel"]
    dash = ("A dash in the CO2 columns is a fuel this model charges no carbon for, not a gap "
            "in the data.")
    if drawn:
        with report.fold("Numbers: fuel and carbon cost by fuel"):
            report.table(headers, rows)
            report.add(dash)
            report.add()
    else:
        report.table(headers, rows)
        report.add(dash)
        report.add()


def fuel_costs(workbook: Workbook) -> pd.DataFrame:
    """Per fuel: price, CO2 factor, carbon cost at the run's CO2 price, and the two together.

    Every priced fuel and every fuel with a CO2 factor gets a row: a table that
    left out the fuels that emit nothing would read as if their data were
    missing. Cheapest first; a fuel with no price last.
    """
    prices, factors, price = fuel_prices(workbook), emission_factors(workbook), co2_price(workbook)
    by_factor = ({str(r["fuel"]): float(r["factor"]) for _, r in factors.iterrows()
                  if str(r["emission"]).lower() == "co2"} if not factors.empty else {})
    by_price = ({str(r["grid"]): float(r["price"]) for _, r in prices.iterrows()}
                if not prices.empty else {})
    rows = []
    for fuel in sorted(set(by_price) | set(by_factor)):
        cost, factor = by_price.get(fuel, np.nan), by_factor.get(fuel, np.nan)
        carbon = factor * price if price is not None and np.isfinite(factor) else np.nan
        total = cost + (carbon if np.isfinite(carbon) else 0.0) if np.isfinite(cost) else np.nan
        rows.append(dict(fuel=fuel, price=cost, factor=factor, carbon=carbon, total=total))
    table = pd.DataFrame(rows, columns=["fuel", "price", "factor", "carbon", "total"])
    return table.sort_values("total", na_position="last", kind="stable").reset_index(drop=True)


def _not_summarized(report, workbook, unshown: Unshown) -> None:
    """What the report reads and leaves uninterpreted, then the build against the chapters."""
    items = []
    uc = workbook.userconstraint
    if not uc.empty:
        groups = uc["group"].nunique() if "group" in uc.columns else 0
        items.append(f"{plural(groups, 'user constraint group')} over {plural(len(uc), 'row')} "
                     f"(`p_userconstraint`): scenario-specific shapes with nothing in common "
                     f"across builds, so they are counted and not interpreted.")
    if not workbook.p_unit.empty:
        items.append("Unit efficiency curves (`p_unit`): technology parameters rather than "
                     "facts about countries at annual level.")
    if not workbook.availability_limits.empty:
        items.append("When units become available or unavailable (`utAvailabilityLimits`): "
                     "every capacity here is counted as available for the whole run.")
    if unshown.unread:
        items.append(f"The timeseries {and_join([f'`{f}`' for f in unshown.unread])}: the build "
                     f"passes them to Backbone, and no number here reads them.")
    for item in items:
        report.add(f"- {item}")
    report.add()

    if not unshown.found:
        report.add("Every unit, corridor and demand of the build is in a chapter.")
        report.add()
    else:
        report.add("**Some of the build is in no chapter**, and no total in the report counts it.")
        report.add()
        if unshown.constant:
            report.add("- Constant demand: " + and_join(
                [f"{_num(v)} TWh/yr on `{g}`" for g, v in unshown.constant.items()]) + ".")
        if unshown.families:
            report.add("- Demand or inflow series no chapter reads: "
                       + and_join([f"`{f}`" for f in unshown.families]) + ".")
        if unshown.transfer:
            report.add("- Transfer capacity: " + and_join(
                [f"{_num(v * MW_TO_GW)} GW on `{g}`" for g, v in unshown.transfer.items()]) + ".")
        report.add()
        if len(unshown.units):
            report.table(["unit with no row on a grid a chapter reads", "from and to",
                          "output MW", "input MW"],
                         [[f"`{r.unit}`", r.grids, _num(r.output_MW, 0), _num(r.input_MW, 0)]
                          for r in unshown.units.itertuples()])
    if unshown.table.empty:
        return
    rows = []
    for r in unshown.table.itertuples():
        digits = 0 if r.unit == "families" else 1
        missing = r.total - r.shown
        text = _num(missing, digits)
        rows.append([f"{r.what}, {r.unit}", _num(r.total, digits), _num(r.shown, digits),
                     Cell(text, "bad") if missing > 1e-9 else text])
    with report.fold("Numbers: the build against what the chapters show"):
        report.table(["", "in the build", "in a chapter", "in none"], rows)
        report.add("A unit is in a chapter when it has a row on a grid a chapter reads: a carrier, "
                   "the storage a carrier's chapter reports, hydro, or `EV`. Its other rows come "
                   "with it, its fuel through what it makes. A unit the technology grouping has no "
                   "group for is still in a table, as other, and the grouping's own check counts "
                   "it. Constant demand on a node that also has a series is left out: Backbone "
                   "ignores it, and so does every chapter.")
        report.add()


#: Where each check's problem shows in the report, for its card under Checks.
_CHECK_HOME = {
    "Hydro minimum generation against inflow": ("hydro-floor", "Closest to floor"),
    "Hydro inflow a storage cannot pass with turbines and spill at full":
        ("hydro-storage", "Hydro: Storage and inflow"),
    "Production with nowhere to go": ("where-the-model-is", "Where the model is"),
    "Unit capacity the technology grouping has no home for":
        ("elec-generation", "Electricity: Generation"),
    "Flow with units but no capacity-factor timeseries":
        ("elec-generation", "Electricity: Generation"),
    "One-way transfer capacity (the other direction is zero)":
        ("elec-interconnection", "Electricity: Interconnection"),
    "Storage row claiming a constant but carrying none": ("elec-storage", "Electricity: Storage"),
    "Constant influx on a node that also has a timeseries":
        ("elec-consumption", "Electricity: Consumption"),
    "Price at or below zero on a priced node":
        ("fuel-co2-and-emissions", "Fuel, CO2 and emissions"),
    "Electric vehicles their chargers cannot serve": ("ev", "Electric vehicles"),
    UNSHOWN_CHECK: ("not-summarized", "Not summarized"),
}


def _check_home(ctx: ReportContext, check: Check) -> Tuple[str, str]:
    """The section a check's finding sends its reader to, or none."""
    if check.name.startswith("Production capacity at least"):
        for carrier, title, slug in CARRIERS:
            if len(oversized(ctx.carriers[carrier]["against_uses"])):
                return f"{slug}-consumption", f"{title}: Consumption"
    return _CHECK_HOME.get(check.name, ("", ""))


def _checks_section(report: Report, ctx: ReportContext, checks: Sequence[Check]) -> None:
    """What the checks found, as cards for the ones that ask something, then all of them."""
    report.add("Values that cannot be what was meant, capacity that can never run, known gaps, "
               "and hydro storage that cannot do what the data asks of it.")
    report.add()
    cards = []
    for check in checks:
        if check.state == CHECK_OK:
            continue
        anchor, where = _check_home(ctx, check)
        result = _capitalised(check.result)
        cards.append(Finding(check.name, result if result.endswith(".") else result + ".",
                             "warn" if check.state == CHECK_ACT else "info", check.state,
                             anchor, where))
    if not cards:
        cards.append(Finding(f"None of {plural(len(checks), 'check')} finds anything",
                             "No value in this build is one the checks know to be wrong.",
                             "ok", CHECK_OK, "", ""))
    report.findings(cards)
    with report.fold(f"All {plural(len(checks), 'check')} and what each found"):
        report.table(["check", "state", "result"],
                     [[c.name, Cell(c.state, "bad") if c.state == CHECK_ACT else c.state, c.result]
                      for c in checks])
        report.glance([(state, _capitalised(CHECK_MEANING[state]) + ".")
                       for state in (CHECK_OK, CHECK_WATCH, CHECK_ACT, CHECK_NOT_RUN)])


def _limits_section(report, workbook, timeseries, inventory, zones) -> None:
    """The limits that apply to the whole report.

    A caveat about one figure sits in small type under that figure, where the
    reader looking at the picture sees it; this section holds the rest.
    """
    report.add("There is no figure or table below zone level, at any flag setting, other than "
               "the hydro checks, which are per storage node because a minimum binds one. There "
               "is no \"Nordics\" or \"CWE\" grouping, because nothing in the tracked source data "
               "defines one. The maps inherit that: a zone's whole fleet sits at one point. "
               "They are always drawn per bidding zone whatever level the tables use, with "
               "country borders over them.")
    report.add()
    if not timeseries.available:
        report.add(f"**The timeseries sections are missing from this report**: "
                   f"{timeseries.skipped}. Annual demand, hydro inflow, net load, peak demand, the "
                   f"climate-year comparison, and every hydro storage volume with a seasonal "
                   f"bound all need those files. Everything read from `inputData.xlsx` -- capacity, "
                   f"interconnection capacity, prices, emissions and the structural checks -- is "
                   f"unaffected.")
        report.add()
    report.add("Nothing here comes from a Backbone run. [Net load](#elec-net-load) lists what its "
               "simple balance leaves out, and capacity times hours is never converted into "
               "energy for dispatchable plant, because the input data cannot support that claim.")
    report.add()
    report.add("The hydro checks see the realised climate years only. Backbone also solves "
               "forecast branches -- per-hour quantiles of inflow, down to a dry one whose "
               "floor `changes.inc` raises by 10 % -- and that is where minimum generation runs "
               "short first, so a storage node this report finds sufficient can still pay a penalty "
               "there. The checks also start each window from the middle of its range, where "
               "Backbone starts a reservoir or psOpen storage at its `relative` share of the band "
               "and any other at its `reference`; they run hour by hour where Backbone may "
               "aggregate hours and take the tightest bound within each step; and they ignore "
               "ramp limits.")
    report.add()


# ============================================================================
# Entry point
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    # The docstring's first line is 'input_data_summary.py -- what it does'. The
    # filename half is already in the usage line above the description, and it is
    # the wrong filename when this is reached through build_input_summary.py.
    headline = __doc__.splitlines()[1].strip().split(' -- ', 1)[-1]
    parser = argparse.ArgumentParser(description=headline)
    parser.add_argument(
        "built_folder", type=Path,
        help="a folder build_input_data.py wrote, e.g. input-ERA5_NationalTrends2026_2030",
    )
    parser.add_argument(
        "--zones", action="store_true",
        help="write report.md by bidding zone and open report.html on the bidding zones, "
             "instead of on the countries they roll up to",
    )
    parser.add_argument(
        "--no-neighbours", action="store_true",
        help="draw only the modelled areas on the maps, without the grey ring of "
             "countries around them",
    )
    parser.add_argument(
        "--out-subdir", default="summary", metavar="NAME",
        help="subfolder of built_folder for report.html and report.md "
             "(default: summary). Each run rewrites those files and leaves any other alone",
    )
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    folder: Path = args.built_folder
    xlsx_path = folder / "inputData.xlsx"

    if not folder.is_dir():
        print(f"No such folder: {folder}")
        return 2
    if not xlsx_path.is_file():
        print(f"No such file: {xlsx_path}")
        return 2

    print(f"Reading {xlsx_path} ...")
    try:
        workbook = load_workbook(xlsx_path)
    except Exception as exc:
        print(f"Could not read {xlsx_path}: {type(exc).__name__}: {exc}")
        return 1

    try:
        # Always the finest grain the build writes; build_report rolls it up.
        timeseries = read_timeseries(folder, workbook, True)
    except Exception as exc:
        # A mid-sweep failure degrades the same way a missing GAMS install does.
        # The workbook half of the report is still worth writing.
        timeseries = Timeseries(skipped=f"the timeseries read failed "
                                        f"({type(exc).__name__}: {exc})")
    if timeseries.skipped:
        print(f"Timeseries sections skipped: {timeseries.skipped}")

    classification = classify_capacity(workbook, _inflow_grids_from_data(timeseries))

    shapes = load_zone_shapes(ZONE_ASSET)
    countries = load_zone_shapes(COUNTRY_ASSET)
    if not shapes.available:
        print(f"Maps skipped: {shapes.missing}")
    if not (PAGE_ASSETS / PLOTLY_BUNDLE).is_file():
        print(f"Figures skipped: no {PLOTLY_BUNDLE} in {PAGE_ASSETS}")

    out_dir = folder / args.out_subdir
    record = read_build_record(folder)
    start = "zones" if args.zones else "countries"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        # The page carries both levels and its reader picks; report.md is one of
        # them, and the abstract beside it is that level's, so it is built last.
        reports = {}
        for level in sorted(LEVELS, key=lambda name: name == start):
            reports[level] = build_report(workbook, classification, timeseries, out_dir,
                                          level == "zones", shapes, countries,
                                          not args.no_neighbours, record)
        (out_dir / "report.md").write_text(reports[start].text(), encoding="utf-8")
        pages = {level: reports[level].html() for level in LEVELS}
        (out_dir / "report.html").write_text(
            html_page(pages, page_levels(workbook), start, folder.name), encoding="utf-8")
    except OSError as exc:
        print(f"Could not write the report into {out_dir}: {exc}")
        return 1

    print(f"{plural(sum(1 for name in pages[start][3] if not name.startswith('@')), 'figure')} in the page")
    print(f"Report written: {out_dir / 'report.html'} and report.md beside it")
    return 0


def page_levels(workbook: Workbook) -> Dict[str, Dict]:
    """What the page says of each level it can show: its label and its areas."""
    zones = sorted({zone_of(n) for n in workbook.nodes})
    out = {}
    for level, (label, plural_noun) in LEVELS.items():
        codes = zones if level == "zones" else sorted({country_of(z) for z in zones})
        out[level] = {"label": label, "plural": plural_noun,
                      "areas": [{"code": code, "name": display_name(code, level == "zones"),
                                 "country": country_of(code)} for code in codes]}
    return out


def _inflow_grids_from_data(timeseries: Timeseries) -> set:
    """Which storage grids actually receive inflow, read from the build.

    Taken from the data rather than from a list of grid names: the scenario
    families do not agree on those names, and a literal set written against one
    of them drops the other's capacity into "no technology group". The inflow
    sweep already saw every grid it carries, so nothing is read twice.
    """
    grids = set(timeseries.hydro.grid_of.values()) if timeseries.hydro is not None else set()
    return grids or set(HYDRO_INFLOW_GRIDS_FALLBACK)


if __name__ == "__main__":
    sys.exit(main())
