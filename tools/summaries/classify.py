"""What a unit is, told from the grids it touches, and the words the summaries use for it.

The carriers a summary has a chapter for, the technology labels, and the rule that
gives every unit's output its label. The rule reads which grids a unit connects, never
the unit type's name.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .built_folder import col_or, Workbook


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

#: flow -> (gdx family, capacity label). 'solar thermal' has units but no
#: ts_cf family, so it is not here.
VRE_FAMILIES = {
    "onshore": ("ts_cf_wind_onshore", "wind onshore"),
    "offshore": ("ts_cf_wind_offshore", "wind offshore"),
    "PV": ("ts_cf_PV", "solar"),
    "CSP": ("ts_cf_CSP", "solar thermal"),
}

OTHER_LABEL = "other"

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

#: The grid of the electric vehicles' nodes.
EV_GRID = "EV"

#: Hydro types as a reader names them.
HYDRO_NAMES = {"reservoir": "reservoir", "ror": "run of river", "psOpen": "pumped, with inflow",
               "psClosed": "pumped, closed loop"}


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


def hydro_grids(workbook: Workbook, inflow_grids: set) -> set:
    """The grids the hydro section reports: natural inflow, and pumped storage without it.

    Inflow is read from the data. Closed-loop pumped storage has none by
    definition, so it is found the way the storage tables find it, by the name
    of its grid.
    """
    pumped = {g for g in state_grids(workbook) if storage_label(g) == "pumped storage"}
    return set(inflow_grids) | pumped
