"""A Backbone run read into a digest: everything the results summary shows of one run.

A digest is one JSON file. It holds the run's own record, the numbers the checks
judge, and for every carrier and bidding zone the energy that was made, drawn, moved
and left unserved, by day; and the same of the water of the hydro storages, of the
energy in the vehicles and of the fuel. The page is drawn from digests alone. So a
digest stands in for a run that is no longer on disk, and results that are not a run
of this model can be written in the same form, with the parts they have: ``kind``
says which it is.

Reading a run needs its results.gdx, its debug.gdx and the input folder it ran. The
labels of the units are the input summary's, told from that folder's workbook, so the
folder has to be the one the run read: ``find_input_folder`` tests that.

Every series is in MW, the mean over its step, and positive. What it does to a zone's
balance is in ``SIGNS``.
"""

import base64
import json
import re
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .built_folder import Workbook, col_or, load_workbook, read_build_record, zone_of
from .classify import (
    CARRIERS, CARRIER_GRIDS, CARRIER_TITLES, ENERGY_BUDGET_GRID_LABELS, EV_GRID,
    FUEL_GRID_LABELS, HYDRO_NAMES, OTHER_LABEL, STORAGE_LABELS, Classification,
    buffered_demand_grids, classify_capacity, hydro_grids, storage_grids_serving, storage_label,
)
from .gdx import _records
from .palette import STACK_ORDER


# ============================================================================
# Constants
# ============================================================================

#: The digest's layout. Raise it when a key changes meaning; adding a key does not.
#: ``carriers`` holds a balance a carrier; ``chapters`` holds the balances that are no
#: carrier's, in the same form, each with its ``kind``.
FORMAT = 1

#: A run of this model, or results from elsewhere written in a digest's form. A
#: reference has no run, build, solves, storage or costs. It says what it is in
#: ``what``, where it is from in ``source``, and in ``notes``, a list of sentences, how
#: it was made to stand beside a run. Under a carrier it holds each zone's ``energy``
#: at least; ``price``, ``daily`` and the borders are shown where it has them.
KIND_RUN, KIND_REFERENCE = "run", "reference"

DIGEST_NAME = "digest.json"

#: The tables read, with their columns by position. A results file stores its
#: domains relaxed, so the names a table was declared with are not in it.
COLUMNS = {
    "r_gen_gnuft": ("grid", "node", "unit", "f", "t"),
    "r_transfer_gnnft": ("grid", "from", "to", "f", "t"),
    "r_transferRightward_gnnft": ("grid", "from", "to", "f", "t"),
    "r_transferLeftward_gnnft": ("grid", "from", "to", "f", "t"),
    "r_balance_marginalValue_gnft": ("grid", "node", "f", "t"),
    "r_qGen_gnft": ("inc_dec", "grid", "node", "f", "t"),
    "r_curtailments_gnft": ("grid", "node", "f", "t"),
    "r_spill_gnft": ("grid", "node", "f", "t"),
    "r_state_gnft": ("grid", "node", "f", "t"),
    "r_emission_nu": ("node", "unit", "emission"),
    "r_info_solveStatus": ("t", "info"),
    "r_info_mSettings": ("setting",),
    "r_info_metadata": ("key", "text"),
    "r_info_t_realized": ("t",),
    "r_info_removedEquations": ("equation", "source"),
    "gn": ("grid", "node"),
    "gn_state": ("grid", "node"),
    "gn_influx": ("grid", "node"),
    "gn_influxTs": ("grid", "node"),
    "p_gn": ("grid", "node", "param"),
    "p_gnn": ("grid", "from", "to", "param"),
    "ts_influx": ("grid", "node", "f", "t"),
    "mf_realization": ("m", "f"),
    "s_realized": ("s",),
    "p_stepLengthNoReset": ("t",),
    "PENALTY": (),
    "PENALTY_BALANCE": ("grid", "node"),
    "unit": ("unit",),
    "p_gnBoundaryPropertiesForStates": ("grid", "node", "type", "param"),
    "ts_node": ("grid", "node", "type", "f", "t"),
    "p_nEmission": ("node", "emission"),
    "p_emissionPrice": ("emission", "group", "param"),
    "p_price": ("node", "param"),
    "gnGroup": ("grid", "node", "group"),
}

#: What each series does to a zone's balance. Curtailment is energy that was never
#: made, so it is in no balance.
SIGNS = {
    "made": 1, "drawn": -1, "demand": -1, "inflow": 1, "import": 1, "export": -1,
    "loss": -1, "unserved": 1, "surplus": -1, "spill": -1, "stored": -1, "curtailed": 0,
}

#: The series that are one line a zone, in the order a table lists them.
PLAIN_SERIES = ("demand", "inflow", "import", "export", "loss", "unserved", "surplus",
                "spill", "stored", "curtailed")

#: Labels that say what a unit is. A unit drawing a carrier is listed under one of
#: these when it has one, and under what it makes otherwise: a label taken from a
#: unit's fuel says nothing in a list of what draws that fuel.
UNIT_KIND_LABELS = STORAGE_LABELS | {"electrolyser", "electric heat"}

VEHICLES = "electric vehicles"

#: The chapters beside the carriers', each a balance of its own kind: the water of the
#: hydro grids, the energy in the vehicles' batteries, and the fuel the units bought
#: with the CO2 it made. ``kind`` tells the page which figures and words fit.
KIND_CARRIER, KIND_WATER, KIND_VEHICLES, KIND_FUEL = "carrier", "water", "vehicles", "fuel"
HYDRO, FUEL = "hydro", "fuel"
CHAPTER_TITLES = {HYDRO: "Hydro", EV_GRID: "Electric vehicles", FUEL: "Fuel and CO2"}

#: What the units on the hydro grids and on the vehicles' grid are called there.
PUMPING, CHARGING, TO_GRID, FLEET_BATTERIES = "pumping", "charging", "to the grid", "fleet batteries"

#: The parts Backbone's realized cost is the sum of, and what each is called.
COST_PARTS = {
    "r_cost_unitFuelEmissionCost_u": "fuel and emissions",
    "r_cost_unitVOMCost_gnu": "variable O&M",
    "r_cost_unitStartupCost_u": "start-ups",
    "r_cost_unitShutdownCost_u": "shutdowns",
    "r_cost_unitRampCost_gnu": "ramping",
    "r_cost_unitFOMCost_gnu": "fixed O&M",
    "r_cost_unitInvestmentCost_gnu": "unit investment",
    "r_cost_unitCapacityEmissionCost_nu": "capacity emissions",
    "r_cost_linkVOMCost_gnn": "transfer",
    "r_cost_linkNodeCost_gnn": "transfers to price nodes",
    "r_cost_linkInvestmentCost_gnn": "transfer investment",
    "r_cost_stateInvestmentCost_gn": "storage investment",
    "r_cost_stateSlackCost_gn": "storage slack",
    "r_cost_reserveMarkets": "reserve markets",
    "r_cost_userconstraint": "user constraints",
}

#: Every dummy total other than the energy balance's, and what gave way when it is used.
DUMMY_TOTALS = {
    "r_qGenRamp_gnu": "ramp limit",
    "r_qMinGen_gnu": "minimum generation",
    "r_qStateFixed_gn": "fixed storage level",
    "r_qReserveDemand": "reserve demand",
    "r_qReserveMissing": "reserve after commitment",
    "r_qCapacity_ft": "capacity margin",
    "r_qUnitConstraint_u": "unit constraint",
    "r_qUserconstraint": "user constraint",
}

#: A price this close to a node's balance penalty is the penalty.
AT_PENALTY = 0.999

#: A flow this close to a border's capacity fills it.
AT_CAPACITY = 0.999

MWH_TO_TWH = 1e-6
HOURS_PER_DAY = 24

#: The zone that is every zone together, in the hours a digest carries.
ALL_ZONES = "all"

#: How a zone's hours are packed: see ``pack_steps``. A megawatt and a cent are what a
#: figure of hours can show, and whole megawatts pack to two thirds of tenths.
PACKING = "int32-delta-deflate-base64"
MW_SCALE, PRICE_SCALE = 1, 100

#: Left out of a zone's hours: its net import from each neighbour says the same.
NOT_BY_HOUR = frozenset({"import", "export"})

#: A row of a zone's days and hours that is no part of its balance: what a kind of
#: storage held, in MWh, and the CO2 a fuel made, in tonnes an hour.
LEVEL, CO2_ROW = "level:", "co2:"
TONNES_SCALE = 1


class DigestError(Exception):
    """A run that cannot be read into a digest. The message says what is missing."""


# ============================================================================
# The run's tables
# ============================================================================

def _named(name: str, records: Optional[pd.DataFrame]) -> pd.DataFrame:
    """A table under the column names this module uses, empty when the run has none."""
    names = COLUMNS.get(name)
    if records is None or len(records) == 0:
        return pd.DataFrame(columns=list(names or ()) + ["value"])
    if names is None:
        return records
    frame = records.copy()
    frame.columns = list(names) + list(frame.columns[len(names):])
    return frame


class RunTables:
    """A run's tables by symbol name, each read when it is first asked for.

    A name that starts with ``r_`` is read from results.gdx, any other from
    debug.gdx. ``frames`` stands in for both files, which is how the tests feed it.
    """

    def __init__(self, results: Optional[Path] = None, debug: Optional[Path] = None,
                 container=None, frames: Optional[Dict[str, pd.DataFrame]] = None):
        self.results, self.debug, self.container = results, debug, container
        self._frames = {name: _named(name, frame) for name, frame in (frames or {}).items()}

    def get(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            path = self.results if name.startswith("r_") else self.debug
            # "is not None": an empty container is false, and it is empty between reads.
            records = (_records(self.container, path, name)
                       if self.container is not None else None)
            self._frames[name] = _named(name, records)
        return self._frames[name]

    def drop(self, *names: str) -> None:
        """Forget tables that are large and will not be asked for again."""
        for name in names:
            self._frames.pop(name, None)

    def total(self, name: str) -> float:
        frame = self.get(name)
        return float(frame["value"].sum()) if len(frame) else 0.0


def _of_grid(frame: pd.DataFrame, grid) -> pd.DataFrame:
    """The records of one grid, or of several."""
    if not len(frame):
        return frame
    if isinstance(grid, str):
        return frame[frame["grid"] == grid]
    return frame[frame["grid"].isin(list(grid))]


def _ordinal(label: str) -> int:
    """'t000168' -> 168."""
    return int(str(label)[1:])


# ============================================================================
# The time axis
# ============================================================================

@dataclass
class TimeAxis:
    """The run's realized steps, in order, and each one's length in hours.

    A step is named by its first hour, so a run solved in steps of eight hours has
    t000001, t000009 and so on. ``base`` is the length of the steps the labels
    count, which is the resolution of the input time series.
    """
    labels: List[str]
    hours: np.ndarray
    base: float = 1.0

    def __post_init__(self):
        self._index = pd.Index(self.labels)
        self.ordinals = np.array([_ordinal(label) for label in self.labels], dtype=np.int64)
        self.width = len(self.labels[0]) - 1 if self.labels else 6

    def __len__(self) -> int:
        return len(self.labels)

    def label(self, ordinal: int) -> str:
        return f"t{ordinal:0{self.width}d}"

    def rows(self, column: pd.Series, labels: Optional[Sequence[str]] = None) -> np.ndarray:
        """Each record's row, -1 for a step that is not among the labels."""
        index = self._index if labels is None else pd.Index(list(labels))
        codes, uniques = pd.factorize(column)
        if not len(uniques):
            return np.full(len(column), -1, dtype=np.int64)
        position = index.get_indexer([str(u) for u in uniques])
        return np.where(codes >= 0, position[np.maximum(codes, 0)], -1)

    def days(self) -> np.ndarray:
        """Each step's day, counted from the first step."""
        return (self.ordinals - self.ordinals[0]) // HOURS_PER_DAY

    def daily(self, values: np.ndarray, weighted: bool = True) -> np.ndarray:
        """A series' mean over each day, along its first axis.

        Weighted by the steps' hours, which leaves the day's energy right when the
        steps are not of one length. A price is a mean over time all the same.
        """
        day = self.days()
        count = int(day.max()) + 1 if len(day) else 0
        weights = self.hours if weighted else np.ones(len(self.hours))
        shape = (count,) + values.shape[1:]
        flat = values.reshape(len(day), -1)
        out = np.zeros((count, flat.shape[1]))
        np.add.at(out, day, flat * weights[:, None])
        total = np.bincount(day, weights=weights, minlength=count)
        return (out / np.maximum(total, 1e-12)[:, None]).reshape(shape)

    def energy(self, values: np.ndarray) -> np.ndarray:
        """A series in MW summed over the run, in TWh."""
        return np.tensordot(self.hours, values, axes=(0, 0)) * MWH_TO_TWH


def read_axis(tables: RunTables, settings: Dict[str, float]) -> TimeAxis:
    realized = tables.get("r_info_t_realized")
    labels = sorted((str(t) for t in realized["t"]), key=_ordinal)
    if not labels:
        raise DigestError("The results hold no realized time step: the run did not "
                          "reach its results.")
    length = tables.get("p_stepLengthNoReset")
    by_label = dict(zip(length["t"].astype(str), length["value"].astype(float)))
    hours = np.array([by_label.get(label, 1.0) for label in labels], dtype=float)
    return TimeAxis(labels, hours, float(settings.get("stepLengthInHours", 1.0)) or 1.0)


def _cells(rows: np.ndarray, cols: np.ndarray, values: np.ndarray,
           height: int, width: int) -> np.ndarray:
    """Records added into a matrix of ``height`` steps and ``width`` columns."""
    keep = (rows >= 0) & (cols >= 0)
    cells = np.bincount(rows[keep] * width + cols[keep], weights=values[keep],
                        minlength=height * width)
    return cells.reshape(height, width)


def _codes(column: pd.Series, code_of: Callable[[str], int]) -> np.ndarray:
    """Each record's column number, from its label: -1 leaves the record out."""
    codes, uniques = pd.factorize(column)
    if not len(uniques):
        return np.full(len(column), -1, dtype=np.int64)
    table = np.array([code_of(str(u)) for u in uniques], dtype=np.int64)
    return np.where(codes >= 0, table[np.maximum(codes, 0)], -1)


# ============================================================================
# What the run's own data says of its structure
# ============================================================================

@dataclass
class Model:
    """The parts of the model a zone's balance is made from."""
    grid_of: Dict[str, str]                      # node -> grid
    influx_series: set                           # nodes whose influx is a time series
    influx_constant: Dict[str, float]            # the other nodes with an influx, MWh/h
    stored_per_state: Dict[str, float]           # a state node's MWh per unit of state
    self_discharge: Dict[str, float]             # the share of a state lost in an hour
    loss: Dict[Tuple[str, str], float]           # (from, to) -> the share lost on the way
    link_capacity: Dict[Tuple[str, str], float]  # (from, to) -> MW
    realized_forecast: str
    data_length: int
    penalty: float
    balance_penalty: Dict[str, float]            # node -> EUR/MWh
    priced: set = field(default_factory=set)     # nodes that buy or sell at a price
    price: Dict[str, float] = field(default_factory=dict)   # their constant price, EUR/MWh

    def nodes(self, grid) -> List[str]:
        grids = {grid} if isinstance(grid, str) else set(grid)
        return sorted(node for node, g in self.grid_of.items() if g in grids)


def read_model(tables: RunTables, settings: Dict[str, float]) -> Model:
    gn = tables.get("gn")
    grid_of = dict(zip(gn["node"].astype(str), gn["grid"].astype(str)))

    p_gn = tables.get("p_gn")
    node_param = {(str(n), str(p)): float(v)
                  for n, p, v in zip(p_gn["node"], p_gn["param"], p_gn["value"])}
    series_nodes = set(tables.get("gn_influxTs")["node"].astype(str))
    influx_nodes = set(tables.get("gn_influx")["node"].astype(str))
    constant = {node: node_param.get((node, "influx"), 0.0)
                for node in influx_nodes - series_nodes}
    states = set(tables.get("gn_state")["node"].astype(str))

    p_gnn = tables.get("p_gnn")
    link_param = {(str(a), str(b), str(p)): float(v)
                  for a, b, p, v in zip(p_gnn["from"], p_gnn["to"], p_gnn["param"],
                                        p_gnn["value"])}
    pairs = {(a, b) for a, b, _ in link_param}

    realization = tables.get("mf_realization")
    penalty = tables.get("PENALTY")
    balance = tables.get("PENALTY_BALANCE")
    p_price = tables.get("p_price")
    price = {str(n): float(v) for n, p, v in zip(p_price["node"], p_price["param"],
                                                 p_price["value"]) if str(p) == "price"}
    return Model(
        priced={node for node in grid_of if node_param.get((node, "usePrice"))},
        price=price,
        grid_of=grid_of,
        influx_series=series_nodes,
        influx_constant={n: v for n, v in constant.items() if v},
        stored_per_state={n: node_param.get((n, "energyStoredPerUnitOfState"), 1.0)
                          for n in states},
        self_discharge={n: node_param[(n, "selfDischargeLoss")] for n in states
                        if node_param.get((n, "selfDischargeLoss"))},
        loss={(a, b): link_param[(a, b, "transferLoss")] for a, b in pairs
              if link_param.get((a, b, "transferLoss"))},
        link_capacity={(a, b): link_param.get((a, b, "transferCap"), 0.0)
                       * link_param.get((a, b, "availability"), 1.0) for a, b in pairs},
        realized_forecast=str(realization["f"].iloc[0]) if len(realization) else "f00",
        data_length=int(settings.get("dataLength", 0)),
        penalty=float(penalty["value"].iloc[0]) if len(penalty) else 0.0,
        balance_penalty=dict(zip(balance["node"].astype(str), balance["value"].astype(float))),
    )


def inflow_grids_of(tables: RunTables, model: Model) -> set:
    """The grids whose nodes receive energy from outside by the hour: hydro.

    Read from the run, as the input summary reads it from the build's inflow files:
    the scenario families do not agree on the names of these grids. A carrier's own
    series is its demand, and so is the vehicles'.
    """
    influx = tables.get("ts_influx")
    if not len(influx):
        return set()
    total = influx.groupby("grid", observed=True)["value"].sum()
    return {str(grid) for grid, value in total.items()
            if value > 0 and str(grid) not in CARRIER_GRIDS}


# ============================================================================
# The labels of the units
# ============================================================================

@dataclass
class Labels:
    """What each unit is called where it makes a carrier, and where it draws one."""
    made: Dict[Tuple[str, str], str]              # (unit, carrier) -> label
    drawn: Dict[str, str]                         # unit -> label
    draws: set                                    # (unit, carrier) with an input there
    made_capacity: pd.DataFrame                   # carrier, zone, label, capacity
    drawn_capacity: pd.DataFrame                  # carrier, zone, label, capacity


def _made_into(grids: Sequence[str]) -> str:
    """'to hydrogen', 'to eLiquids': what a unit makes of the carrier it draws."""
    names = [CARRIER_TITLES[g].lower() if g in CARRIER_TITLES else str(g) for g in sorted(grids)]
    return "to " + ", ".join(names) if names else "to nothing"


def unit_labels(workbook: Workbook, classification: Classification) -> Labels:
    """The input summary's label for what a unit makes, and one for what it draws.

    A unit that draws a carrier is called what it is where the classification says
    that -- a battery, an electrolyser -- and what it makes otherwise. A charger of
    the vehicles' batteries is neither a storage nor demand response: what it draws
    is the cars' consumption.
    """
    rows = classification.rows
    made = {(str(u), str(c)): str(label)
            for u, c, label in zip(rows["unit"], rows["carrier"], rows["label"])}
    made_capacity = rows.assign(zone=[zone_of(n) for n in rows["node"]]).groupby(
        ["carrier", "zone", "label"], observed=True)["capacity"].sum().reset_index()

    io = workbook.p_gnu_io
    empty = pd.DataFrame(columns=["carrier", "zone", "label", "capacity"])
    if io.empty or "input_output" not in io.columns:
        return Labels(made, {}, set(), made_capacity, empty)
    io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1]
    side = io["input_output"].astype(str)
    outputs, inputs = io[side == "output"], io[side == "input"]
    makes = outputs.groupby("unit", observed=True)["grid"].agg(
        lambda s: frozenset(str(v) for v in s)).to_dict()
    kinds = rows.groupby("unit", observed=True)["label"].agg(
        lambda s: frozenset(str(v) for v in s)).to_dict()
    buffered = buffered_demand_grids(workbook)

    drawn = {}
    for unit in inputs["unit"].astype(str).unique():
        out_grids = makes.get(unit, frozenset())
        kind = kinds.get(unit, frozenset())
        if out_grids and out_grids <= buffered:
            drawn[unit] = VEHICLES if out_grids == {EV_GRID} else _made_into(out_grids)
        elif len(kind) == 1 and next(iter(kind)) in UNIT_KIND_LABELS:
            drawn[unit] = next(iter(kind))
        else:
            drawn[unit] = _made_into(out_grids)

    draws = inputs[inputs["grid"].astype(str).isin(CARRIER_GRIDS)]
    drawn_capacity = pd.DataFrame({
        "carrier": draws["grid"].astype(str),
        "zone": [zone_of(n) for n in draws["node"]],
        "label": [drawn[str(u)] for u in draws["unit"]],
        "capacity": pd.to_numeric(draws["capacity"], errors="coerce").fillna(0.0),
    }).groupby(["carrier", "zone", "label"], observed=True)["capacity"].sum().reset_index()
    return Labels(made, drawn, set(zip(inputs["unit"].astype(str), inputs["grid"].astype(str))),
                  made_capacity, drawn_capacity)


def _series_order(names: Sequence[str]) -> List[str]:
    """Made and drawn series in the order of a stack, the rest as PLAIN_SERIES has them."""
    rank = {label: i for i, label in enumerate(STACK_ORDER)}

    def key(name: str):
        group, _, label = name.partition(":")
        if group == "made":
            return (0, rank.get(label, len(rank)), label)
        if group == "drawn":
            return (1, rank.get(label, len(rank)), label)
        return (2, PLAIN_SERIES.index(group) if group in PLAIN_SERIES else len(PLAIN_SERIES), "")
    return sorted(names, key=key)


# ============================================================================
# One carrier, by zone and by hour
# ============================================================================

@dataclass
class CarrierSeries:
    """A carrier's balance in every zone, at every realized step."""
    carrier: str
    zones: List[str]
    names: List[str]                      # the series
    values: np.ndarray                    # steps x zones x series, MW
    price: np.ndarray                     # steps x zones, EUR/MWh
    penalty: np.ndarray                   # zones: the lowest balance penalty of its nodes
    borders: List[Tuple[str, str]]        # (from zone, to zone), one a direction
    flows: np.ndarray                     # steps x borders, MW sent
    border_capacity: List[float]          # MW
    made_by_other: Dict[str, float] = field(default_factory=dict)   # unit -> TWh, no label

    def series(self, name: str) -> np.ndarray:
        return self.values[:, :, self.names.index(name)]

    def group(self, group: str) -> np.ndarray:
        """The sum of a group's series: every 'made:' one, or the plain one of that name."""
        picked = [i for i, name in enumerate(self.names) if name.partition(":")[0] == group]
        if not picked:
            return np.zeros(self.values.shape[:2])
        return self.values[:, :, picked].sum(axis=2)

    def residual(self) -> np.ndarray:
        """What is left of each zone's balance at each step: zero when all of it is read."""
        signs = np.array([SIGNS[name.partition(":")[0]] for name in self.names], dtype=float)
        return self.values @ signs


def _series_over_data(tables: RunTables, axis: TimeAxis, model: Model, name: str,
                      grid, nodes: Sequence[str],
                      frame: Optional[pd.DataFrame] = None) -> np.ndarray:
    """An input time series at the run's steps, a column a node. ``frame`` stands in
    for the table's records of the grid where they are already picked.

    A step longer than the data's takes the mean of the data it covers, as Backbone
    gives it. A run longer than its data reads the data again from its start, so a
    step past the data's length takes the values of the steps it wraps onto.
    """
    frame = _of_grid(tables.get(name), grid) if frame is None else frame
    frame = frame[frame["f"] == model.realized_forecast]
    covers = np.maximum(np.rint(axis.hours / axis.base).astype(np.int64), 1)
    starts = np.concatenate([[0], np.cumsum(covers)[:-1]])
    data = np.repeat(axis.ordinals, covers) + (np.arange(covers.sum()) - np.repeat(starts, covers))
    if model.data_length:
        data = (data - 1) % model.data_length + 1
    unique, inverse = np.unique(data, return_inverse=True)
    labels = [axis.label(int(o)) for o in unique]
    position = {node: i for i, node in enumerate(nodes)}
    matrix = _cells(axis.rows(frame["t"], labels),
                    _codes(frame["node"], lambda n: position.get(n, -1)),
                    frame["value"].to_numpy(float), len(labels), len(nodes))
    return np.add.reduceat(matrix[inverse], starts, axis=0) / covers[:, None]


def _node_matrix(frame: pd.DataFrame, axis: TimeAxis, nodes: Sequence[str]) -> np.ndarray:
    position = {node: i for i, node in enumerate(nodes)}
    return _cells(axis.rows(frame["t"]), _codes(frame["node"], lambda n: position.get(n, -1)),
                  frame["value"].to_numpy(float), len(axis), len(nodes))


@dataclass
class Sides:
    """How the units on some grids are named there, and which side each is on.

    Every one takes a unit and the grid of the node it is at.
    """
    made: Callable[[str, str], str]              # the label of what it makes there
    drawn: Callable[[str, str], str]             # the label of what it draws there
    makes: Callable[[str, str], bool]            # it has an output there
    draws: Callable[[str, str], bool]            # it has an input there


def carrier_sides(labels: Labels) -> Sides:
    """A carrier's units under the input summary's labels."""
    return Sides(made=lambda unit, grid: labels.made.get((unit, grid), OTHER_LABEL),
                 drawn=lambda unit, grid: labels.drawn.get(unit, OTHER_LABEL),
                 makes=lambda unit, grid: (unit, grid) in labels.made,
                 draws=lambda unit, grid: (unit, grid) in labels.draws)


def named_sides(labels: Labels, made: Callable[[str], str], drawn: Callable[[str], str]) -> Sides:
    """Units named by the grid they are at: a pump, a turbine of a reservoir, a charger."""
    return Sides(made=lambda unit, grid: made(grid), drawn=lambda unit, grid: drawn(grid),
                 makes=lambda unit, grid: (unit, grid) in labels.made,
                 draws=lambda unit, grid: (unit, grid) in labels.draws)


def carrier_series(tables: RunTables, axis: TimeAxis, model: Model, labels: Labels,
                   carrier: str) -> Optional[CarrierSeries]:
    """One carrier's balance by zone, or None when the run has no node on it."""
    return balance_series(tables, axis, model, carrier, carrier, carrier_sides(labels))


def balance_series(tables: RunTables, axis: TimeAxis, model: Model, key: str, grids,
                   sides: Sides, weights: Optional[Dict[str, float]] = None
                   ) -> Optional[CarrierSeries]:
    """The balance of the nodes of one grid or of several, by zone, or None without a node.

    ``weights``: what each node's price weighs in its zone's; its demand when None.
    """
    carrier = grids
    nodes = model.nodes(grids)
    if not nodes:
        return None
    zones = sorted({zone_of(n) for n in nodes})
    zone_index = {zone: i for i, zone in enumerate(zones)}
    node_zone = np.array([zone_index[zone_of(n)] for n in nodes])
    height, width = len(axis), len(zones)
    #: nodes x zones, to add a column a node into a column a zone
    to_zone = np.zeros((len(nodes), width))
    to_zone[np.arange(len(nodes)), node_zone] = 1.0
    zone_code = lambda node: zone_index.get(zone_of(node), -1)      # noqa: E731
    parts: Dict[str, np.ndarray] = {}

    # --- what the units made and drew
    gen = _of_grid(tables.get("r_gen_gnuft"), carrier)
    value = gen["value"].to_numpy(float)
    # A unit at a grid is one thing to name: a unit at two of the grids is two.
    first_code, first = pd.factorize(gen["unit"])
    grid_code, grid_names = pd.factorize(gen["grid"])
    pairs, unit_code = np.unique(first_code.astype(np.int64) * max(len(grid_names), 1) + grid_code,
                                 return_inverse=True)
    at = [(str(first[c // len(grid_names)]), str(grid_names[c % len(grid_names)])) for c in pairs]
    units = [unit for unit, _ in at]
    made_of = ["made:" + sides.made(u, g) for u, g in at]
    drawn_of = ["drawn:" + sides.drawn(u, g) for u, g in at]
    names = sorted(set(made_of) | set(drawn_of))
    name_index = {name: i for i, name in enumerate(names)}
    made_by_other = {}
    if len(units):
        # A unit's side is its role on the carrier. Only one with both an input and
        # an output there, or with neither in the workbook, is told by the sign: a
        # rounding residue of the wrong sign is not a unit changing sides.
        makes = np.array([sides.makes(u, g) for u, g in at])
        draws = np.array([sides.draws(u, g) for u, g in at])
        by_role = (makes != draws)[unit_code]
        is_made = np.where(by_role, makes[unit_code], value > 0)
        made_code = np.array([name_index[n] for n in made_of])[unit_code]
        drawn_code = np.array([name_index[n] for n in drawn_of])[unit_code]
        rows = axis.rows(gen["t"])
        block = _cells(rows, _codes(gen["node"], zone_code) * len(names)
                       + np.where(is_made, made_code, drawn_code),
                       np.where(is_made, value, -value), height,
                       width * len(names)).reshape(height, width, len(names))
        for i, name in enumerate(names):
            if block[:, :, i].any():
                parts[name] = block[:, :, i]
        unlabelled = is_made & (made_code == name_index.get("made:" + OTHER_LABEL, -1)) & (rows >= 0)
        if unlabelled.any():
            energy = value[unlabelled] * axis.hours[rows[unlabelled]] * MWH_TO_TWH
            made_by_other = pd.Series(energy).groupby(
                np.array(units, dtype=object)[unit_code[unlabelled]]).sum().to_dict()
            made_by_other = {u: twh for u, twh in made_by_other.items() if twh >= 1e-6}

    # --- demand and inflow: a node's time series, or its constant, never both
    influx = np.zeros((height, len(nodes)))
    if any(n in model.influx_series for n in nodes):
        influx += _series_over_data(tables, axis, model, "ts_influx", carrier,
                                    [n if n in model.influx_series else "" for n in nodes])
    for i, node in enumerate(nodes):
        if node in model.influx_constant:
            influx[:, i] = model.influx_constant[node]
    parts["demand"] = np.clip(-influx, 0.0, None) @ to_zone
    parts["inflow"] = np.clip(influx, 0.0, None) @ to_zone

    # --- dummies, spill and curtailment
    dummy = _of_grid(tables.get("r_qGen_gnft"), carrier)
    parts["unserved"] = _node_matrix(dummy[dummy["inc_dec"] == "increase"], axis, nodes) @ to_zone
    parts["surplus"] = _node_matrix(dummy[dummy["inc_dec"] == "decrease"], axis, nodes) @ to_zone
    spill = _node_matrix(_of_grid(tables.get("r_spill_gnft"), carrier), axis, nodes)
    parts["spill"] = (spill / axis.hours[:, None]) @ to_zone
    parts["curtailed"] = _node_matrix(
        _of_grid(tables.get("r_curtailments_gnft"), carrier), axis, nodes) @ to_zone

    # --- what a node of the carrier holds itself
    parts["loss"] = np.zeros((height, width))
    holding = [n for n in nodes if n in model.stored_per_state]
    if holding:
        state = _of_grid(tables.get("r_state_gnft"), carrier)
        before = axis.label(int(axis.ordinals[0]) - 1)
        position = {node: i for i, node in enumerate(nodes)}
        level = _cells(axis.rows(state["t"], [before] + axis.labels),
                       _codes(state["node"], lambda n: position.get(n, -1)),
                       state["value"].to_numpy(float), height + 1, len(nodes))
        per_state = np.array([model.stored_per_state.get(n, 0.0) for n in nodes])
        leak = np.array([model.self_discharge.get(n, 0.0) for n in nodes])
        parts["stored"] = (np.diff(level, axis=0) * per_state / axis.hours[:, None]) @ to_zone
        parts["loss"] += (level[1:] * leak) @ to_zone

    # --- transfers: sent whole, received less what was lost on the way
    parts["import"] = np.zeros((height, width))
    parts["export"] = np.zeros((height, width))
    rightward = _of_grid(tables.get("r_transferRightward_gnnft"), carrier)
    leftward = _of_grid(tables.get("r_transferLeftward_gnnft"), carrier)
    if not len(rightward) and not len(leftward):
        # A Backbone that writes only the net: rightward where it is positive.
        net = _of_grid(tables.get("r_transfer_gnnft"), carrier)
        rightward = net[net["value"] > 0]
        leftward = net[net["value"] < 0].assign(value=lambda d: -d["value"])
    flows: Dict[Tuple[str, str], np.ndarray] = {}
    capacity: Dict[Tuple[str, str], float] = {}
    for frame, reverse in ((rightward, False), (leftward, True)):
        if not len(frame):
            continue
        pair_code, pairs = pd.factorize(pd.MultiIndex.from_arrays(
            [frame["from"].astype(str), frame["to"].astype(str)]))
        sent = _cells(axis.rows(frame["t"]), pair_code, frame["value"].to_numpy(float),
                      height, len(pairs))
        for i, (first, second) in enumerate(pairs):
            source, target = (second, first) if reverse else (first, second)
            a, b = zone_of(source), zone_of(target)
            if a not in zone_index or b not in zone_index:
                continue
            lost = sent[:, i] * model.loss.get((source, target), 0.0)
            parts["loss"][:, zone_index[b]] += lost
            if a == b:
                continue
            parts["export"][:, zone_index[a]] += sent[:, i]
            parts["import"][:, zone_index[b]] += sent[:, i]
            flows[(a, b)] = flows.get((a, b), 0.0) + sent[:, i]
            capacity[(a, b)] = capacity.get((a, b), 0.0) + model.link_capacity.get(
                (source, target), 0.0)

    # --- price: the balance's marginal value, turned to read positive
    marginal = _node_matrix(_of_grid(tables.get("r_balance_marginalValue_gnft"), carrier),
                            axis, nodes)
    weight = (np.maximum(-influx, 0.0).sum(axis=0) if weights is None
              else np.array([max(weights.get(n, 0.0), 0.0) for n in nodes]))
    share = np.zeros((len(nodes), width))
    for z in range(width):
        members = node_zone == z
        w = weight * members
        w = w if w.sum() > 0 else members.astype(float)
        share[:, z] = w / w.sum()
    price = -marginal @ share
    penalty = np.array([min(model.balance_penalty.get(n, model.penalty)
                            for n, z in zip(nodes, node_zone) if z == i) for i in range(width)])

    kept = _series_order([name for name, block in parts.items()
                          if block.any() or name == "demand"])
    borders = sorted(flows)
    return CarrierSeries(
        carrier=key, zones=zones, names=kept,
        values=np.stack([parts[name] for name in kept], axis=2),
        price=price, penalty=penalty, borders=borders,
        flows=(np.stack([flows[b] for b in borders], axis=1) if borders
               else np.zeros((height, 0))),
        border_capacity=[capacity[b] for b in borders],
        made_by_other=made_by_other,
    )


# ============================================================================
# The run's own record
# ============================================================================

def read_settings(tables: RunTables) -> Dict[str, float]:
    frame = tables.get("r_info_mSettings")
    return dict(zip(frame["setting"].astype(str), frame["value"].astype(float)))


def read_metadata(tables: RunTables) -> Dict[str, str]:
    frame = tables.get("r_info_metadata")
    return dict(zip(frame["key"].astype(str), frame["text"].astype(str)))


def _started(metadata: Dict[str, str]) -> Optional[datetime]:
    """When the run started, from GAMS' own date and time: '12/10/26', '12:42:35'."""
    try:
        return datetime.strptime(f"{metadata['date']} {metadata['time']}", "%m/%d/%y %H:%M:%S")
    except (KeyError, ValueError):
        return None


def climate_year_of(run_folder: Path) -> Optional[int]:
    """The climate year a run read, from the first time series file its log names."""
    try:
        with open(run_folder / "backbone.log", encoding="utf-8", errors="replace") as log:
            for _, line in zip(range(400), log):
                found = re.search(r"GDXin=.*[\\/]ts_\w+_(\d{4})\.gdx", line)
                if found:
                    return int(found.group(1))
    except OSError:
        pass
    return None


def backbone_warnings(run_folder: Path) -> Optional[List[str]]:
    """The warnings of the run's warnings.log, a line each, or None with no such file."""
    try:
        text = (run_folder / "warnings.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return [line.split("Warning:", 1)[1].strip() for line in text.splitlines()
            if line.lstrip().startswith("!!!") and "Warning:" in line]


def solve_record(tables: RunTables) -> Dict:
    """How the solves ended: how many, which failed, which stopped at a limit."""
    status = tables.get("r_info_solveStatus")
    if not len(status):
        return {"count": 0}
    table = status.assign(t=status["t"].astype(str), info=status["info"].astype(str)).pivot_table(
        index="t", columns="info", values="value", aggfunc="first")
    table = table.loc[sorted(table.index, key=_ordinal)]
    nan = pd.Series(np.nan, index=table.index)
    model_stat, solve_stat = table.get("modelStat", nan), table.get("solveStat", nan)
    # Backbone's own test, with 15 and 16 for the LP solvers that report them.
    failed = (solve_stat > 3) | ~model_stat.isin([1, 8, 15, 16])
    limited = ~failed & solve_stat.isin([2, 3])
    gap = 0.0
    if "objEst" in table and "objVal" in table:
        gap = float(((table["objVal"] - table["objEst"]).abs()
                     / table["objVal"].abs().clip(lower=1e-9)).fillna(0.0).max())
    rows = lambda mask: [{"t": t, "modelStat": int(model_stat[t]), "solveStat": int(solve_stat[t])}  # noqa: E731
                         for t in table.index[mask]]
    return {
        "count": int(len(table)),
        "failed": rows(failed),
        "limited": rows(limited),
        "seconds": round(float(table.get("totalTime", nan).fillna(0.0).sum()), 1),
        "within_gap": int((model_stat == 8).sum()),
        "largest_gap": gap,
    }


def storage_record(tables: RunTables, axis: TimeAxis, model: Model) -> List[Dict]:
    """Every node that holds energy: where it starts, where it ends, the most it held.

    In MWh. A level the results have no record for is zero, as GAMS writes none.
    """
    state = tables.get("r_state_gnft")
    if not len(state) or not model.stored_per_state:
        return []
    nodes = sorted(model.stored_per_state)
    position = {node: i for i, node in enumerate(nodes)}
    before = axis.label(int(axis.ordinals[0]) - 1)
    ends = _cells(axis.rows(state["t"], [before, axis.labels[-1]]),
                  _codes(state["node"], lambda n: position.get(n, -1)),
                  state["value"].to_numpy(float), 2, len(nodes))
    peak = state.assign(node=state["node"].astype(str)).groupby("node")["value"].agg(
        lambda v: float(np.abs(v).max())).to_dict()
    rows = []
    for i, node in enumerate(nodes):
        k = model.stored_per_state[node]
        rows.append({
            "grid": model.grid_of.get(node, ""), "node": node, "zone": zone_of(node),
            "start": float(ends[0, i] * k), "end": float(ends[1, i] * k),
            "peak": float(max(peak.get(node, 0.0), abs(ends[0, i]), abs(ends[1, i])) * abs(k)),
        })
    return rows


def removed_equations(tables: RunTables, metadata: Dict[str, str]) -> List[Dict]:
    """The equations a remove_constraints.inc left out of the problem, and whose it was."""
    removed = tables.get("r_info_removedEquations")
    rows = []
    for equation, source in zip(removed["equation"].astype(str), removed["source"].astype(str)):
        by = "the input folder" if source == "input_dir" else (
            Path(metadata.get(source, "")).name or source)
        rows.append({"equation": equation, "by": by})
    return sorted(rows, key=lambda row: (row["by"], row["equation"]))


def other_dummies(tables: RunTables) -> List[Dict]:
    """The dummies in use other than the energy balance's: which limit, how much, where."""
    rows = []
    for symbol, what in DUMMY_TOTALS.items():
        frame = tables.get(symbol)
        if not len(frame):
            continue
        keys = [c for c in frame.columns if c not in ("value", "element_text")]
        where = frame.assign(_size=frame["value"].abs())
        where = where.sort_values("_size", ascending=False)
        rows.append({
            "symbol": symbol, "what": what, "total": float(where["_size"].sum()),
            "largest": float(where["_size"].iloc[0]),
            "places": [" / ".join(str(v) for v in row) for row in
                       where[keys].astype(str).drop_duplicates().head(4).itertuples(index=False)],
            "count": int(len(where)),
        })
    return rows


# ============================================================================
# The input folder the run read
# ============================================================================

def find_input_folder(metadata: Dict[str, str], repo_root: Path,
                      named: Optional[Path] = None) -> Path:
    """The built folder the run read, where it is now.

    A run records its input folder relative to the Backbone checkout it ran in. It is
    looked for there, and then by its name beside this model's code, where a run
    brought from another machine has it.
    """
    if named is not None:
        if not (named / "inputData.xlsx").is_file():
            raise DigestError(f"No inputData.xlsx in {named}.")
        return named
    recorded = metadata.get("input_dir", "")
    if not recorded:
        raise DigestError("The run does not say which input folder it read. Name it with --input.")
    candidates = [Path(metadata.get("work_dir", "")) / recorded, repo_root / Path(recorded).name]
    for candidate in candidates:
        if (candidate / "inputData.xlsx").is_file():
            return candidate
    raise DigestError(
        f"The run read {recorded}, and no folder of that name with an inputData.xlsx is "
        f"here. Name the folder with --input.")


def folder_built_at(folder: Path, record) -> Optional[datetime]:
    """When the folder was built: its own record, or its workbook's time on disk."""
    if record.built_at:
        try:
            return datetime.strptime(record.built_at, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp((folder / "inputData.xlsx").stat().st_mtime)
    except OSError:
        return None


def check_folder_matches(folder: Path, workbook: Workbook, record, tables: RunTables,
                         started: Optional[datetime], named: bool) -> None:
    """Stop when the folder is not the build the run read.

    Two tests. The folder was built before the run started: a folder built since
    holds another build under the same name. ``named``, the folder given with
    --input, is the caller's word that it is the right one, and leaves this test
    out. And the run's units are the workbook's, which no word replaces: the labels
    of the units are read from the workbook.
    """
    built = folder_built_at(folder, record)
    if not named and built and started and built > started + timedelta(minutes=1):
        raise DigestError(
            f"{folder.name} was built at {built:%Y-%m-%d %H:%M}, after the run started "
            f"({started:%Y-%m-%d %H:%M}): it is not the build the run read. Give the "
            f"folder that is with --input, or this one if nothing in it changed.")
    ran = set(tables.get("unit")["unit"].astype(str))
    built_units = set(workbook.built_units())
    if ran != built_units:
        only_run, only_folder = sorted(ran - built_units), sorted(built_units - ran)
        parts = []
        if only_run:
            parts.append(f"{len(only_run)} of the run's units are not in the workbook "
                         f"(the first: {', '.join(only_run[:3])})")
        if only_folder:
            parts.append(f"{len(only_folder)} of the workbook's units are not in the run "
                         f"(the first: {', '.join(only_folder[:3])})")
        raise DigestError(f"{folder.name} is not the build the run read: {'; '.join(parts)}.")


# ============================================================================
# The digest
# ============================================================================

def _round(values, digits: int) -> List[float]:
    return [round(float(v), digits) for v in values]


# ============================================================================
# What the storages held
# ============================================================================

@dataclass
class Levels:
    """What some storages held at every step, by zone and by kind of storage, in MWh."""
    zones: List[str]
    labels: List[str]
    level: np.ndarray                     # steps x zones x labels, at the end of each step
    start: np.ndarray                     # zones x labels, before the first step
    volume: np.ndarray                    # zones x labels: the most the storages may hold
    floor: np.ndarray                     # steps x zones x labels
    ceiling: np.ndarray                   # steps x zones x labels
    unstated: np.ndarray                  # zones x labels: volume read off the run's highest level
    node_volume: Dict[str, float]


def _state_limit(tables: RunTables, axis: TimeAxis, model: Model, nodes: Sequence[str],
                 kind: str) -> Tuple[np.ndarray, np.ndarray]:
    """(a limit of each node's state at every step, which nodes state one).

    A limit is a constant or a time series, as the node's boundary says, times its
    multiplier. In the state's own unit.
    """
    bounds = tables.get("p_gnBoundaryPropertiesForStates")
    bounds = bounds[bounds["type"] == kind]
    given = {(str(n), str(p)): float(v)
             for n, p, v in zip(bounds["node"], bounds["param"], bounds["value"])}
    out = np.zeros((len(axis), len(nodes)))
    stated = np.zeros(len(nodes), dtype=bool)
    by_series = [n if given.get((n, "useTimeseries")) else "" for n in nodes]
    if any(by_series):
        series = tables.get("ts_node")
        out += _series_over_data(tables, axis, model, "ts_node", None, by_series,
                                 frame=series[series["type"] == kind])
    for i, node in enumerate(nodes):
        multiplier = given.get((node, "multiplier")) or 1.0
        if by_series[i]:
            out[:, i] *= multiplier
            stated[i] = True
        elif given.get((node, "useConstant")):
            out[:, i] = given.get((node, "constant"), 0.0) * multiplier
            stated[i] = True
    return out, stated


def _volume_by_ratio(workbook: Workbook, nodes: Sequence[str]) -> np.ndarray:
    """Each node's upper limit where units set it: their capacity times
    ``upperLimitCapacityRatio``, as a battery's hours of storage are given."""
    io = workbook.p_gnu_io
    out = dict.fromkeys(nodes, 0.0)
    if not io.empty and {"node", "capacity", "upperLimitCapacityRatio"} <= set(io.columns):
        io = io[col_or(io, "isActive", 1.0).fillna(1.0) == 1]
        size = (pd.to_numeric(io["capacity"], errors="coerce").fillna(0.0)
                * pd.to_numeric(io["upperLimitCapacityRatio"], errors="coerce").fillna(0.0))
        for node, held in size.groupby(io["node"].astype(str)).sum().items():
            if node in out:
                out[node] = float(held)
    return np.array([out[n] for n in nodes])


def storage_levels(tables: RunTables, axis: TimeAxis, model: Model, workbook: Workbook,
                   label_of: Dict[str, str]) -> Optional[Levels]:
    """What the nodes of some grids held, or None when none of them holds energy.

    ``label_of``: grid -> what its storages are called. A node's volume is the highest
    its upper limit goes. One that states no limit, by a boundary or through its
    units, is given the highest level the run reached, and ``unstated`` says so.
    """
    nodes = sorted(n for n in model.stored_per_state if model.grid_of.get(n) in label_of)
    if not nodes:
        return None
    per_state = np.array([model.stored_per_state[n] for n in nodes])
    state = _of_grid(tables.get("r_state_gnft"), list(label_of))
    before = axis.label(int(axis.ordinals[0]) - 1)
    position = {node: i for i, node in enumerate(nodes)}
    level = _cells(axis.rows(state["t"], [before] + axis.labels),
                   _codes(state["node"], lambda n: position.get(n, -1)),
                   state["value"].to_numpy(float), len(axis) + 1, len(nodes)) * per_state
    ceiling, stated = _state_limit(tables, axis, model, nodes, "upwardLimit")
    floor, _ = _state_limit(tables, axis, model, nodes, "downwardLimit")
    ceiling, floor = ceiling * per_state, floor * per_state
    ratio = _volume_by_ratio(workbook, nodes) * per_state
    by_ratio = ~stated & (ratio > 0)
    ceiling[:, by_ratio] = ratio[by_ratio]
    unstated = ~stated & ~by_ratio
    ceiling[:, unstated] = level.max(axis=0)[unstated]
    volume = ceiling.max(axis=0)

    zones = sorted({zone_of(n) for n in nodes})
    labels = sorted({label_of[model.grid_of[n]] for n in nodes})
    cell = np.zeros((len(nodes), len(zones) * len(labels)))
    for i, node in enumerate(nodes):
        cell[i, zones.index(zone_of(node)) * len(labels)
             + labels.index(label_of[model.grid_of[node]])] = 1.0

    def by(matrix: np.ndarray) -> np.ndarray:
        return (matrix @ cell).reshape(matrix.shape[:-1] + (len(zones), len(labels)))
    return Levels(zones, labels, by(level[1:]), by(level[0]), by(volume), by(floor), by(ceiling),
                  by(np.where(unstated, volume, 0.0)), dict(zip(nodes, volume.tolist())))


def _levels_digest(levels: Levels, axis: TimeAxis) -> Dict:
    """Storage levels as a chapter holds them: a zone's kinds of storage, each with its
    volume, the mean level of each day, and its floor and ceiling where they are not
    simply zero and the volume. ``low`` is the step it came closest to its floor."""
    daily, floor, ceiling = (axis.daily(m) for m in (levels.level, levels.floor, levels.ceiling))
    margin = levels.level - levels.floor
    days = axis.days()
    zones: Dict[str, Dict] = {}
    for z, zone in enumerate(levels.zones):
        for i, label in enumerate(levels.labels):
            volume = float(levels.volume[z, i])
            if volume <= 0:
                continue
            digits = 0 if volume >= 1e4 else 1
            lowest = int(np.argmin(margin[:, z, i]))
            entry = {
                "volume": round(volume, 1),
                "start": round(float(levels.start[z, i]), 1),
                "end": round(float(levels.level[-1, z, i]), 1),
                "low": {"above_floor": round(float(margin[lowest, z, i]), 1),
                        "day": int(days[lowest])},
                "daily": _round(daily[:, z, i], digits),
            }
            if levels.floor[:, z, i].any():
                entry["floor"] = _round(floor[:, z, i], digits)
            if (levels.ceiling[:, z, i] < volume * (1 - 1e-9)).any():
                entry["ceiling"] = _round(ceiling[:, z, i], digits)
            if levels.unstated[z, i] > 0:
                entry["unstated"] = round(float(levels.unstated[z, i]), 1)
            zones.setdefault(zone, {})[label] = entry
    return {"labels": list(levels.labels), "zones": zones}


def _level_rows(levels: Optional[Levels], zones: Sequence[str]) -> Dict[str, List[Tuple]]:
    """The rows a zone's hours carry of its storages, and those of all zones together."""
    if levels is None:
        return {}
    out: Dict[str, List[Tuple]] = {}
    for z, zone in enumerate(levels.zones):
        if zone in zones:
            out[zone] = [(LEVEL + label, levels.level[:, z, i], MW_SCALE)
                         for i, label in enumerate(levels.labels) if levels.volume[z, i] > 0]
    out[ALL_ZONES] = [(LEVEL + label, levels.level[:, :, i].sum(axis=1), MW_SCALE)
                      for i, label in enumerate(levels.labels)]
    return out


def pack_steps(rows: np.ndarray, scales: Sequence[int]) -> str:
    """Series at every step, packed into text a page can carry and a browser can unpack.

    A row a series. Each value times its row's scale, as a whole number; then each
    row as its first value and the steps from one value to the next, which are small
    and repeat; little-endian 32-bit, deflated, base64. Undone by ``unpack_steps``, and
    in the page by DecompressionStream and a running sum.
    """
    whole = np.rint(np.asarray(rows, dtype=float) * np.asarray(scales, dtype=float)[:, None])
    steps = np.diff(whole, axis=1, prepend=0.0).astype("<i4")
    return base64.b64encode(zlib.compress(steps.tobytes(), 9)).decode("ascii")


def unpack_steps(packed: str, scales: Sequence[int]) -> np.ndarray:
    """What ``pack_steps`` packed, to the precision of its scales."""
    steps = np.frombuffer(zlib.decompress(base64.b64decode(packed)), dtype="<i4")
    whole = np.cumsum(steps.reshape(len(scales), -1), axis=1)
    return whole / np.asarray(scales, dtype=float)[:, None]


def _hours_digest(series: CarrierSeries, zones: Sequence[str],
                  more: Optional[Dict[str, List[Tuple]]] = None) -> Dict:
    """The steps of the chosen zones, and of all zones together, packed a zone each.

    A zone's rows are its series, its price, and its net import from each neighbour.
    All zones together have every series summed and the price weighted by demand.
    ``more``: rows of a zone that are no part of its balance, as its storage levels.
    """
    more = more or {}
    names = list(series.names)
    demand = series.series("demand")
    out = {"packing": PACKING, "zones": {}}

    def add(zone: str, rows: List[Tuple[str, np.ndarray, int]]) -> None:
        out["zones"][zone] = {
            "rows": [name for name, _, _ in rows],
            "scales": [scale for _, _, scale in rows],
            "packed": pack_steps(np.stack([values for _, values, _ in rows]),
                                 [scale for _, _, scale in rows]),
        }

    for zone in zones:
        z = series.zones.index(zone)
        rows = [(name, series.values[:, z, i], MW_SCALE) for i, name in enumerate(names)
                if name not in NOT_BY_HOUR and (series.values[:, z, i].any() or name == "demand")]
        rows.append(("price", series.price[:, z], PRICE_SCALE))
        net: Dict[str, np.ndarray] = {}
        for b, (a, to) in enumerate(series.borders):
            if to == zone:
                net[a] = net.get(a, 0.0) + series.flows[:, b]
            elif a == zone:
                net[to] = net.get(to, 0.0) - series.flows[:, b]
        rows += [(f"from:{other}", net[other], MW_SCALE) for other in sorted(net)]
        add(zone, rows + more.get(zone, []))
    if zones:
        total = series.values.sum(axis=1)
        weight = demand.sum(axis=1)
        price = np.divide((series.price * demand).sum(axis=1), weight,
                          out=series.price.mean(axis=1), where=weight > 0)
        add(ALL_ZONES, [(name, total[:, i], MW_SCALE) for i, name in enumerate(names)
                        if name not in NOT_BY_HOUR] + [("price", price, PRICE_SCALE)]
            + more.get(ALL_ZONES, []))
    return out


def _carrier_digest(series: CarrierSeries, axis: TimeAxis, labels: Labels,
                    hourly: Optional[Sequence[str]] = None, title: Optional[str] = None,
                    kind: str = KIND_CARRIER, levels: Optional[Levels] = None,
                    made_as: Optional[str] = None) -> Dict:
    """One balance as the digest holds it: totals, a few facts and days, zone by zone.

    ``hourly``: the zones whose every step is carried too, all of them when None.
    ``levels``: what the storages of this chapter held. ``made_as``: the one name the
    chapter gives everything that feeds it, as the vehicles' chapter calls it charging.
    """
    energy = axis.energy(series.values)                     # zones x series, TWh
    daily = axis.daily(series.values)                       # days x zones x series
    daily_price = axis.daily(series.price, weighted=False)
    residual = series.residual()
    demand = series.series("demand")
    unserved = series.group("unserved")
    made_cap = labels.made_capacity[labels.made_capacity["carrier"] == series.carrier]
    drawn_cap = labels.drawn_capacity[labels.drawn_capacity["carrier"] == series.carrier]

    zones = {}
    for z, zone in enumerate(series.zones):
        price = series.price[:, z]
        at_penalty = np.abs(price) >= AT_PENALTY * series.penalty[z]
        hours = axis.hours
        load = demand[:, z] * hours
        capacity = {f"made:{label}": round(float(mw), 1) for label, mw in zip(
            made_cap.loc[made_cap["zone"] == zone, "label"],
            made_cap.loc[made_cap["zone"] == zone, "capacity"]) if mw}
        capacity.update({f"drawn:{label}": round(float(mw), 1) for label, mw in zip(
            drawn_cap.loc[drawn_cap["zone"] == zone, "label"],
            drawn_cap.loc[drawn_cap["zone"] == zone, "capacity"]) if mw})
        if made_as and capacity:
            capacity = {f"made:{made_as}": round(sum(
                mw for name, mw in capacity.items() if name.startswith("made:")), 1)}
        live = [i for i, name in enumerate(series.names)
                if energy[z, i] != 0 or name == "demand"]
        zones[zone] = {
            "energy": {series.names[i]: round(float(energy[z, i]), 6) for i in live},
            "capacity": capacity,
            "peak": {"demand": round(float(demand[:, z].max()), 1),
                     "unserved": round(float(unserved[:, z].max()), 1)},
            "price": {
                "mean": round(float(np.average(price, weights=hours)), 3),
                "weighted": (round(float((price * load).sum() / load.sum()), 3)
                             if load.sum() > 0 else None),
                "lowest": round(float(price.min()), 3),
                "highest": round(float(price.max()), 3),
                "hours_at_penalty": float(hours[at_penalty].sum()),
                "hours_at_zero": float(hours[price <= 1e-6].sum()),
            },
            "unserved_hours": float(hours[unserved[:, z] > 0].sum()),
            "residual": {"largest": round(float(np.abs(residual[:, z]).max()), 3),
                         "hours": float(hours[np.abs(residual[:, z]) > 1.0].sum()),
                         "energy": round(float((residual[:, z] * hours).sum() * MWH_TO_TWH), 6)},
            "daily": {**{series.names[i]: _round(daily[:, z, i], 1) for i in live},
                      "price": _round(daily_price[:, z], 2)},
        }

    borders = []
    flow_energy = axis.energy(series.flows) if series.borders else []
    flow_daily = axis.daily(series.flows) if series.borders else None
    for b, (a, to) in enumerate(series.borders):
        capacity = series.border_capacity[b]
        full = series.flows[:, b] >= AT_CAPACITY * capacity if capacity > 0 else np.zeros(
            len(axis), dtype=bool)
        borders.append({
            "from": a, "to": to, "energy": round(float(flow_energy[b]), 6),
            "capacity": round(float(capacity), 1),
            "hours_full": float(axis.hours[full].sum()),
            "daily": _round(flow_daily[:, b], 1),
        })
    wanted = series.zones if hourly is None else [z for z in series.zones if z in set(hourly)]
    out = {
        "title": title or CARRIER_TITLES[series.carrier],
        "kind": kind,
        "series": list(series.names),
        "zones": zones,
        "borders": borders,
        "hours": _hours_digest(series, wanted, _level_rows(levels, wanted)),
        "made_by_other": {unit: round(twh, 6) for unit, twh in sorted(
            series.made_by_other.items(), key=lambda item: -item[1])},
    }
    if levels is not None:
        out["storage"] = _levels_digest(levels, axis)
    return out


# ============================================================================
# The chapters beside the carriers'
# ============================================================================

def hydro_chapter(tables: RunTables, axis: TimeAxis, model: Model, workbook: Workbook,
                  labels: Labels, inflow: set, hourly: Optional[Sequence[str]]) -> Optional[Dict]:
    """The water's balance by zone: inflow and pumping in; the turbines' draw by kind of
    plant, spill and what stayed in storage out. In MW of the water's energy, as the
    hydro grids count it. The price is the water's value, each storage weighing by its
    volume."""
    grids = sorted(g for g in hydro_grids(workbook, inflow) if g in set(model.grid_of.values()))
    if not grids:
        return None

    def name(grid: str) -> str:
        return HYDRO_NAMES.get(grid, grid)
    levels = storage_levels(tables, axis, model, workbook, {g: name(g) for g in grids})
    series = balance_series(tables, axis, model, HYDRO, grids,
                            named_sides(labels, lambda grid: PUMPING, name),
                            weights=levels.node_volume if levels else None)
    if series is None:
        return None
    return _carrier_digest(series, axis, labels, hourly, CHAPTER_TITLES[HYDRO], KIND_WATER, levels)


def vehicles_chapter(tables: RunTables, axis: TimeAxis, model: Model, workbook: Workbook,
                     labels: Labels, hourly: Optional[Sequence[str]]) -> Optional[Dict]:
    """The vehicles' batteries by zone: driving is the demand, charging met it, and a
    fleet's battery held the difference. A dummy here is charging that was shed."""
    series = balance_series(tables, axis, model, EV_GRID, EV_GRID,
                            named_sides(labels, lambda grid: CHARGING, lambda grid: TO_GRID))
    if series is None:
        return None
    levels = storage_levels(tables, axis, model, workbook, {EV_GRID: FLEET_BATTERIES})
    return _carrier_digest(series, axis, labels, hourly, CHAPTER_TITLES[EV_GRID], KIND_VEHICLES,
                           levels, made_as=CHARGING)


def fuel_label(grid: str) -> str:
    """What a fuel grid is listed under: the input summary's label, or its own name."""
    return FUEL_GRID_LABELS.get(grid) or ENERGY_BUDGET_GRID_LABELS.get(grid) or grid


def fuel_chapter(tables: RunTables, axis: TimeAxis, model: Model,
                 hourly: Optional[Sequence[str]]) -> Optional[Dict]:
    """Fuel and CO2 by zone and fuel: what the units drew from the nodes that sell at a
    price or carry an emission factor, what they sold into such a node, the CO2 of
    it, and what both cost.

    Fuel is in MW of its own energy. The CO2 of a day is the fuel burnt times the
    node's factor; the sums by zone are Backbone's own ``r_emission_nu``.
    """
    factors = tables.get("p_nEmission")
    factor: Dict[str, Dict[str, float]] = {}
    for node, emission, value in zip(factors["node"].astype(str), factors["emission"].astype(str),
                                     factors["value"].astype(float)):
        factor.setdefault(emission, {})[node] = value
    emitting = {node for of in factor.values() for node in of}
    nodes = sorted(n for n, g in model.grid_of.items()
                   if g not in CARRIER_GRIDS and (n in model.priced or n in emitting))
    grids = sorted({model.grid_of[n] for n in nodes})
    gen = _of_grid(tables.get("r_gen_gnuft"), grids)
    if not nodes or not len(gen):
        return None
    position = {node: i for i, node in enumerate(nodes)}
    value = gen["value"].to_numpy(float)
    rows = axis.rows(gen["t"])
    cols = _codes(gen["node"], lambda n: position.get(n, -1))
    burnt = _cells(rows, cols, np.clip(-value, 0.0, None), len(axis), len(nodes))
    sold = _cells(rows, cols, np.clip(value, 0.0, None), len(axis), len(nodes))

    zones = sorted({zone_of(n) for n in nodes})
    names = sorted({fuel_label(model.grid_of[n]) for n in nodes})
    place = [(zones.index(zone_of(n)), names.index(fuel_label(model.grid_of[n]))) for n in nodes]
    cell = np.zeros((len(nodes), len(zones) * len(names)))
    for i, (z, f) in enumerate(place):
        cell[i, z * len(names) + f] = 1.0
    shape = (len(zones), len(names))

    def by(matrix: np.ndarray) -> np.ndarray:
        return (matrix @ cell).reshape(matrix.shape[:-1] + shape)
    co2_factor = np.array([factor.get("CO2", {}).get(n, 0.0) for n in nodes])
    parts = {"drawn": by(burnt), "made": by(sold), "co2": by(burnt * co2_factor)}
    energy = {group: axis.energy(parts[group]) for group in ("drawn", "made")}
    daily = {group: axis.daily(block) for group, block in parts.items()}

    # --- Backbone's own emissions, and what the fuel and the emissions cost
    price_of = {}
    prices = tables.get("p_emissionPrice")
    for emission, group, param, amount in zip(prices["emission"].astype(str),
                                              prices["group"].astype(str),
                                              prices["param"].astype(str), prices["value"]):
        if param == "price":
            price_of[(emission, group)] = float(amount)
    groups = tables.get("gnGroup")
    groups_of: Dict[str, List[str]] = {}
    for node, group in zip(groups["node"].astype(str), groups["group"].astype(str)):
        groups_of.setdefault(node, []).append(group)
    emitted: Dict[str, np.ndarray] = {}
    emission_cost = np.zeros(shape)
    record = tables.get("r_emission_nu")
    for node, emission, tonnes in zip(record["node"].astype(str), record["emission"].astype(str),
                                      record["value"].astype(float)):
        if node not in position:
            continue
        z, f = place[position[node]]
        emitted.setdefault(emission, np.zeros(shape))[z, f] += tonnes * 1e-6
        emission_cost[z, f] += tonnes * 1e-6 * sum(
            price_of.get((emission, group), 0.0) for group in groups_of.get(node, []))
    bought = axis.hours @ (burnt - sold)                                  # MWh a node
    fuel_cost = by(bought * np.array([model.price.get(n, 0.0) for n in nodes]) * 1e-6)

    out_zones: Dict[str, Dict] = {}
    more: Dict[str, List[Tuple]] = {}
    wanted = zones if hourly is None else [z for z in zones if z in set(hourly)]
    for z, zone in enumerate(zones):
        entry: Dict = {"energy": {}, "daily": {}, "emissions": {}, "cost": {"fuel": {}, "CO2": {}}}
        rows_of = []
        for group in ("drawn", "made"):
            for f, name in enumerate(names):
                twh = round(float(energy[group][z, f]), 6)
                if twh > 0:                       # a megawatt-hour at least
                    key = f"{group}:{name}"
                    entry["energy"][key] = twh
                    entry["daily"][key] = _round(daily[group][:, z, f], 1)
                    rows_of.append((key, parts[group][:, z, f], MW_SCALE))
        for f, name in enumerate(names):
            if parts["co2"][:, z, f].any():
                entry["daily"][CO2_ROW + name] = _round(daily["co2"][:, z, f], 1)
                rows_of.append((CO2_ROW + name, parts["co2"][:, z, f], TONNES_SCALE))
            for emission, block in emitted.items():
                if block[z, f]:
                    entry["emissions"].setdefault(emission, {})[name] = round(float(block[z, f]), 6)
            if abs(fuel_cost[z, f]) >= 5e-7:
                entry["cost"]["fuel"][name] = round(float(fuel_cost[z, f]), 6)
            if emission_cost[z, f] >= 5e-7:
                entry["cost"]["CO2"][name] = round(float(emission_cost[z, f]), 6)
        if not entry["energy"] and not entry["emissions"]:
            continue
        out_zones[zone] = entry
        if zone in wanted:
            more[zone] = rows_of
    if not out_zones:
        return None
    series = _series_order(sorted({name for entry in out_zones.values() for name in entry["energy"]}))
    total = {group: parts[group].sum(axis=1) for group in parts}
    all_rows = [(f"{group}:{name}", total[group][:, f], MW_SCALE)
                for group in ("drawn", "made") for f, name in enumerate(names)
                if f"{group}:{name}" in series]
    all_rows += [(CO2_ROW + name, total["co2"][:, f], TONNES_SCALE)
                 for f, name in enumerate(names) if total["co2"][:, f].any()]
    hours = {"packing": PACKING, "zones": {}}
    for zone, rows_of in {**more, **({ALL_ZONES: all_rows} if more else {})}.items():
        if rows_of:
            hours["zones"][zone] = {
                "rows": [name for name, _, _ in rows_of],
                "scales": [scale for _, _, scale in rows_of],
                "packed": pack_steps(np.stack([v for _, v, _ in rows_of]),
                                     [scale for _, _, scale in rows_of]),
            }
    from_fuel = float((axis.hours @ (burnt * co2_factor)).sum()) * 1e-6
    return {
        "title": CHAPTER_TITLES[FUEL],
        "kind": KIND_FUEL,
        "series": series,
        "zones": out_zones,
        "borders": [],
        "hours": hours,
        "emission_price": {emission: price for (emission, _), price in sorted(price_of.items())},
        "priced_at_a_series": sorted(n for n in nodes if n in model.priced and n not in model.price),
        "co2_from_fuel": round(from_fuel, 6),
        "co2_recorded": round(float(emitted["CO2"].sum()) if "CO2" in emitted else 0.0, 6),
    }


def _emissions(tables: RunTables, labels: Labels) -> Dict:
    """Emissions by zone and by the label of the unit that made them, in Mt."""
    frame = tables.get("r_emission_nu")
    out = {}
    if not len(frame):
        return out
    kind_of = {}
    for (unit, _), label in labels.made.items():
        kind_of.setdefault(unit, label)
    work = pd.DataFrame({
        "emission": frame["emission"].astype(str),
        "zone": [zone_of(n) for n in frame["node"].astype(str)],
        "label": [kind_of.get(str(u), OTHER_LABEL) for u in frame["unit"]],
        "Mt": frame["value"].astype(float) * 1e-6,
    })
    for emission, part in work.groupby("emission"):
        zones = {}
        for (zone, label), value in part.groupby(["zone", "label"])["Mt"].sum().items():
            zones.setdefault(zone, {})[label] = round(float(value), 6)
        out[emission] = {"total": round(float(part["Mt"].sum()), 6), "zones": zones}
    return out


def run_digest(run_folder: Path, tables: RunTables, repo_root: Path,
               input_folder: Optional[Path] = None, label: Optional[str] = None,
               note: Callable[[str], None] = lambda text: None,
               hourly: Optional[Sequence[str]] = None) -> Dict:
    """One run as a digest. ``note`` is told what is being read, a line a part.

    ``hourly``: the zones whose every step the digest carries, all of them when None
    and none when empty. Every zone's days are carried whatever it says.
    """
    metadata = read_metadata(tables)
    settings = read_settings(tables)
    if len(tables.get("s_realized")) > 1:
        raise DigestError("The run realizes several samples, as an investment run does. "
                          "The summary reads a run of one sample.")
    axis = read_axis(tables, settings)
    started = _started(metadata)

    folder = find_input_folder(metadata, repo_root, input_folder)
    note(f"Reading {folder / 'inputData.xlsx'} ...")
    workbook = load_workbook(folder / "inputData.xlsx")
    record = read_build_record(folder)
    check_folder_matches(folder, workbook, record, tables, started, input_folder is not None)

    note("Reading the run's model data ...")
    model = read_model(tables, settings)
    inflow = inflow_grids_of(tables, model)
    classification = classify_capacity(workbook, inflow or None)
    labels = unit_labels(workbook, classification)

    carriers = {}
    for carrier, title, _ in CARRIERS:
        note(f"Reading {title.lower()} ...")
        series = carrier_series(tables, axis, model, labels, carrier)
        if series is not None:
            # A storage is in the chapter of the carrier it gives its energy back to.
            levels = storage_levels(tables, axis, model, workbook, {
                grid: storage_label(grid)
                for grid in storage_grids_serving(workbook, carrier, classification.inflow_grids)})
            carriers[carrier] = _carrier_digest(series, axis, labels, hourly, levels=levels)
    note("Reading hydro, vehicles and fuel ...")
    chapters = {
        HYDRO: hydro_chapter(tables, axis, model, workbook, labels,
                             classification.inflow_grids, hourly),
        EV_GRID: vehicles_chapter(tables, axis, model, workbook, labels, hourly),
        FUEL: fuel_chapter(tables, axis, model, hourly),
    }
    chapters = {key: chapter for key, chapter in chapters.items() if chapter}
    if EV_GRID in chapters and "elec" in carriers:
        # What the chargers took from the grid, beside what reached the batteries.
        for zone, entry in chapters[EV_GRID]["zones"].items():
            taken = carriers["elec"]["zones"].get(zone, {}).get("energy", {}).get(f"drawn:{VEHICLES}")
            if taken:
                entry["intake"] = taken
    tables.drop("r_gen_gnuft", "ts_influx", "r_balance_marginalValue_gnft", "ts_node",
                "r_state_gnft", "r_transferRightward_gnnft", "r_transferLeftward_gnnft",
                "r_transfer_gnnft")

    note("Reading storage, costs and emissions ...")
    climate_year = climate_year_of(run_folder)
    first_day = None
    start = record.config.get("bb_timeseries_start")
    if climate_year and isinstance(start, str) and re.fullmatch(r"\d\d-\d\d", start):
        first = datetime.strptime(f"{climate_year}-{start}", "%Y-%m-%d") + timedelta(
            hours=int(axis.ordinals[0]) - 1)
        first_day = f"{first:%Y-%m-%d}"
    mods = [Path(metadata[key]).name for key in sorted(metadata)
            if re.fullmatch(r"mod\d+_dir", key) and metadata[key] != "not set"]
    expected = settings.get("t_end", 0) - settings.get("t_start", 1) + 1

    return {
        "format": FORMAT,
        "kind": KIND_RUN,
        "name": run_folder.name,
        "label": label or run_folder.name,
        "run": {
            "started": f"{started:%Y-%m-%d %H:%M}" if started else None,
            "backbone_version": metadata.get("backbone_version"),
            "backbone_commit": metadata.get("git_version"),
            "gams_version": metadata.get("gams_version"),
            "solver": metadata.get("solver_name"),
            "init_file": metadata.get("init_file"),
            "mods": mods,
            "removed_equations": removed_equations(tables, metadata),
            "climate_year": climate_year,
            "settings": {key: settings[key] for key in sorted(settings)},
            "penalty": model.penalty,
        },
        "build": {
            "folder": folder.name,
            "scenario": workbook.scenario, "year": workbook.year, "build": workbook.build,
            "config_file": record.config_file,
            "built_at": record.built_at,
        },
        "time": {
            "steps": len(axis),
            "hours": float(axis.hours.sum()),
            "hours_expected": float(expected),
            "first": axis.labels[0], "last": axis.labels[-1],
            "step_hours": sorted({float(h) for h in axis.hours}),
            "days": int(axis.days().max()) + 1,
            "first_day": first_day,
        },
        "solves": solve_record(tables),
        "warnings": backbone_warnings(run_folder),
        "carriers": carriers,
        "chapters": chapters,
        "storage": storage_record(tables, axis, model),
        "dummies": other_dummies(tables),
        "costs": {
            "realized": round(tables.total("r_cost_realizedCost"), 6),
            "penalty": round(tables.total("r_cost_penalty"), 6),
            "parts": {title: round(tables.total(symbol), 6)
                      for symbol, title in COST_PARTS.items() if tables.total(symbol)},
        },
        "emissions": _emissions(tables, labels),
    }


def read_run(run_folder: Path, backend, repo_root: Path, input_folder: Optional[Path] = None,
             label: Optional[str] = None,
             note: Callable[[str], None] = lambda text: None,
             hourly: Optional[Sequence[str]] = None) -> Dict:
    """The digest of the run in ``run_folder``, read with the GDX ``backend``."""
    results, debug = run_folder / "results.gdx", run_folder / "debug.gdx"
    if not results.is_file():
        raise DigestError(f"No results.gdx in {run_folder}.")
    if not debug.is_file():
        raise DigestError(
            f"No debug.gdx in {run_folder}. The summary reads the run's own model data "
            f"from it; run_model.py writes one unless --debug=0 is given.")
    _, container = backend
    return run_digest(run_folder, RunTables(results, debug, container), repo_root,
                      input_folder, label, note, hourly)


def chapters_of(digest: Dict) -> Dict[str, Dict]:
    """Every balance a digest holds, in the order of the page: electricity, hydro and
    the vehicles after it as in the input summary, the other carriers, then fuel."""
    carriers, others = digest.get("carriers") or {}, digest.get("chapters") or {}
    out: Dict[str, Dict] = {}
    for key, carrier in carriers.items():
        out[key] = carrier
        if key == "elec":
            out.update({k: others[k] for k in (HYDRO, EV_GRID) if k in others})
    for key, chapter in others.items():
        out.setdefault(key, chapter)
    return out


def write_digest(digest: Dict, path: Path) -> None:
    path.write_text(json.dumps(digest, separators=(",", ":")), encoding="utf-8")


def read_digest(path: Path) -> Dict:
    digest = json.loads(path.read_text(encoding="utf-8"))
    if digest.get("format") != FORMAT:
        raise DigestError(f"{path} is a digest of format {digest.get('format')}; this "
                          f"tool reads format {FORMAT}. Make it again from the run.")
    return digest
