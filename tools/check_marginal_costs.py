"""Do two unit types share a marginal cost in a built input folder?

An LP with two plant types at the same cost has no reason to prefer either, and
the solver spends its time on a choice that changes nothing. So the unit type
table is built to one rule: no two unit types have the same marginal cost. This
reads a folder ``build_input_data.py`` wrote and lists every pair of unit types
closer than a set gap, with the prices that build carries.

Marginal cost, EUR per MWh of output, for a unit with one priced input:

    (fuel price + CO2 price x CO2 factor + vomCosts of the input) / efficiency
        + vomCosts of the output

- **fuel price** is ``p_gn`` ``price`` of the input node;
- **CO2** counts where the input node is in an emission group (``gnGroup``) that
  ``ts_emissionPriceChange`` prices, at the node's factor in ``p_nEmission``;
- **efficiency** is ``eff01``, the full-load value, or ``eff00`` where there is no
  second point;
- a unit with no input -- wind, solar, a demand response tier -- costs its output
  ``vomCosts``;
- a unit with **two priced inputs tied by** ``cb`` -- a plant burning two fuels in
  a fixed ratio -- costs the mix: the input carrying ``cb`` takes ``cb`` parts for
  each part of the other, and each part is priced as above. Its fuel is listed as
  both, ``coal+biomass``.

Two unit types are compared only when they make the same thing: both have one
output, on the same grid. A heat-only boiler and a power plant on the same fuel
are not a choice between equals.

What it cannot see
------------------
A unit fed from a balance node -- a hydro turbine, a battery, a heat pump, an
electrolyser -- has no marginal cost in the data: it is the value the run puts on
its input. Those unit types are counted and left out. So is a unit with several
inputs that no ``cb`` ties, or with more than two: which of them it burns is the
run's choice.

A unit with several outputs is costed on its fuel as written above, which ignores
what its second output is worth, so it is listed with ``--all`` and compared only
with ``--several-outputs``. Two combined heat and power types that tie there can
still differ in a run, through ``cb`` and ``cv``.

Zones are compared together: a tie between a type in Finland and one in Spain is
listed. Each line says in how many zones a type sits at that cost.

Usage:
    python tools/check_marginal_costs.py <built_folder> [--gap 0.1] [--all]
                                         [--several-outputs]

Exit 0 when no pair is closer than the gap, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

#: Sheets written with a second header row that repeats the parameter names.
TWO_ROW_HEADERS = ("p_unit", "p_gnu_io", "p_gn")


def read_sheet(workbook: pd.ExcelFile, name: str) -> pd.DataFrame:
    """One sheet of inputData.xlsx as a plain frame, or an empty one."""
    if name not in workbook.sheet_names:
        return pd.DataFrame()
    frame = workbook.parse(name)
    if name in TWO_ROW_HEADERS:
        frame = frame.iloc[1:]
    frame = frame.loc[:, [c for c in frame.columns if not str(c).startswith("Unnamed")
                          and not str(c).startswith("The ")]]
    return frame.dropna(how="all").reset_index(drop=True)


def number(frame: pd.DataFrame, column: str) -> pd.Series:
    """A parameter column as numbers; zero where the build dropped the column."""
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def marginal_costs(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    """One row per unit that has a marginal cost in the data, and the unit types
    that have none."""
    workbook = pd.ExcelFile(folder / "inputData.xlsx")
    units = read_sheet(workbook, "p_unit")
    io = read_sheet(workbook, "p_gnu_io")
    gn = read_sheet(workbook, "p_gn")
    types = read_sheet(workbook, "unitUnittype")
    factors = read_sheet(workbook, "p_nEmission")
    emission_prices = read_sheet(workbook, "ts_emissionPriceChange")
    groups = read_sheet(workbook, "gnGroup")

    efficiency = {}
    for unit, eff00, eff01 in zip(units["unit"], number(units, "eff00"), number(units, "eff01")):
        efficiency[unit] = eff01 if eff01 > 0 else (eff00 if eff00 > 0 else 1.0)

    gn = gn.assign(price=number(gn, "price"), usePrice=number(gn, "usePrice"))
    price_of = {node: price for node, price, use in zip(gn["node"], gn["price"], gn["usePrice"])
                if use == 1}

    # EUR per MWh of fuel that leaving a node costs in CO2 and its like.
    price_per_emission = defaultdict(float)
    if not emission_prices.empty:
        for emission, group, value in zip(emission_prices["emission"], emission_prices["group"],
                                          number(emission_prices, "value")):
            price_per_emission[(str(emission).lower(), str(group))] = value
    groups_of = defaultdict(set)
    if not groups.empty:
        for node, group in zip(groups["node"], groups["group"]):
            groups_of[node].add(str(group))
    emission_cost = defaultdict(float)
    if not factors.empty:
        for node, emission, value in zip(factors["node"], factors["emission"],
                                         number(factors, "value")):
            for group in groups_of.get(node, ()):
                emission_cost[node] += value * price_per_emission[(str(emission).lower(), group)]

    io = io.assign(vom=number(io, "vomCosts"), cb=number(io, "cb"))
    type_of = dict(zip(types["unit"], types["unittype"]))
    rows, unpriced = [], set()
    for unit, part in io.groupby("unit", sort=False):
        unittype = type_of.get(unit)
        if unittype is None:
            continue
        inputs = part[part["input_output"] == "input"]
        outputs = part[part["input_output"] == "output"]
        if outputs.empty:
            continue
        output_vom = float(outputs["vom"].iloc[0])
        makes = "+".join(sorted(str(grid) for grid in outputs["grid"]))
        if inputs.empty:
            rows.append({"unittype": unittype, "unit": unit, "fuel": "-", "makes": makes,
                         "cost": output_vom, "outputs": len(outputs)})
            continue
        mix = fuel_mix(inputs)
        if mix is None or any(node not in price_of for node, _ in mix):
            unpriced.add(unittype)
            continue
        per_fuel = sum(share * (price_of[node] + emission_cost[node] + vom)
                       for (node, share), vom in zip(mix, inputs["vom"]))
        rows.append({"unittype": unittype, "unit": unit,
                     "fuel": "+".join(str(grid) for grid in inputs["grid"]),
                     "makes": makes,
                     "cost": per_fuel / efficiency.get(unit, 1.0) + output_vom,
                     "outputs": len(outputs)})
    return pd.DataFrame(rows), sorted(unpriced)


def fuel_mix(inputs: pd.DataFrame) -> list[tuple[str, float]] | None:
    """Each input node of a unit with its share of the fuel, in the rows' order.

    One input is the whole of it. Two inputs have shares when exactly one of them
    carries ``cb``: Backbone holds that input at cb times the other. Anything else
    has no fixed mix, and the answer is None.
    """
    nodes = list(inputs["node"])
    if len(nodes) == 1:
        return [(nodes[0], 1.0)]
    ratios = [float(value) for value in inputs["cb"]]
    if len(nodes) != 2 or sum(ratio > 0 for ratio in ratios) != 1:
        return None
    cb = max(ratios)
    shares = [cb / (1 + cb) if ratio > 0 else 1 / (1 + cb) for ratio in ratios]
    return list(zip(nodes, shares))


def by_type(costs: pd.DataFrame) -> pd.DataFrame:
    """Each distinct cost a unit type has, with how many units sit at it."""
    costs = costs.assign(cost=costs["cost"].round(3))
    table = (costs.groupby(["unittype", "fuel", "makes", "cost"], as_index=False)
             .agg(units=("unit", "size"), outputs=("outputs", "max")))
    return table.sort_values(["cost", "unittype"]).reset_index(drop=True)


def close_pairs(table: pd.DataFrame, gap: float, several_outputs: bool = False) -> list[tuple]:
    """Every pair of rows of different unit types that make the same thing and are
    closer than `gap`. Units with several outputs only on request."""
    if not several_outputs:
        table = table[table["outputs"] == 1]
    ordered = table.sort_values("cost").to_dict("records")
    pairs = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            if second["cost"] - first["cost"] >= gap:
                break
            if second["unittype"] != first["unittype"] and second["makes"] == first["makes"]:
                pairs.append((first, second))
    return pairs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="List the unit types of a built input folder that share a marginal cost.")
    parser.add_argument("built_folder", help="a folder build_input_data.py wrote")
    parser.add_argument("--gap", type=float, default=0.1,
                        help="pairs closer than this many EUR/MWh are listed (default 0.1)")
    parser.add_argument("--all", action="store_true",
                        help="print every unit type's marginal cost, not only the close pairs")
    parser.add_argument("--several-outputs", action="store_true",
                        help="compare units with several outputs too, costed on their fuel")
    args = parser.parse_args(argv)

    folder = Path(args.built_folder)
    if not (folder / "inputData.xlsx").is_file():
        parser.error(f"{folder} holds no inputData.xlsx: it is not a built input folder")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    costs, unpriced = marginal_costs(folder)
    table = by_type(costs)
    pairs = close_pairs(table, args.gap, args.several_outputs)

    print(f"{folder.name}: {table['unittype'].nunique()} unit type(s) with a marginal cost "
          f"in the data, {len(unpriced)} without one (fed from a balance node).")
    if args.all:
        print()
        print(f"{'unit type':<28}{'fuel':<14}{'makes':<14}{'EUR/MWh':>10}{'units':>7}")
        for row in table.to_dict("records"):
            print(f"{row['unittype']:<28}{row['fuel']:<14}{row['makes']:<14}"
                  f"{row['cost']:>10.2f}{row['units']:>7}")
        print()
    if not pairs:
        print(f"No two unit types that make the same thing are closer than "
              f"{args.gap:g} EUR/MWh.")
        return 0
    print(f"{len(pairs)} pair(s) of unit types that make the same thing and are closer "
          f"than {args.gap:g} EUR/MWh:")
    for first, second in pairs:
        print(f"  {first['cost']:>9.3f}  {first['unittype']} ({first['fuel']}, "
              f"{first['units']} unit(s))  ~  {second['cost']:.3f}  {second['unittype']} "
              f"({second['fuel']}, {second['units']} unit(s))")
    return 1


if __name__ == "__main__":
    sys.exit(main())
