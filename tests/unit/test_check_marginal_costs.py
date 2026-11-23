"""tools/check_marginal_costs.py -- what a unit costs to run, from a built folder.

The tool's answer is a number nobody recomputes by hand, and unit types are
nudged apart on the strength of it. So the costing is pinned on a workbook small
enough to do in the head: one fuel, then two fuels in a fixed ratio, which is
the case a wrong weighting would hide in.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import check_marginal_costs as costs  # noqa: E402

CO2_PRICE = 100.0


def _folder(tmp_path, gnu_rows, unit_types, efficiencies):
    """A built folder holding only the sheets the tool reads.

    Coal costs 10 EUR/MWh and carries 0.3 t CO2/MWh in a priced group, so 40 with
    CO2. Biomass costs 10 and carries none. p_unit, p_gnu_io and p_gn get the
    second header row the builder writes, which the tool skips.
    """
    def two_row(frame):
        return pd.concat([pd.DataFrame([{c: c for c in frame.columns}]), frame], ignore_index=True)

    sheets = {
        "p_unit": two_row(pd.DataFrame([{"unit": u, "eff00": e, "eff01": 0} for u, e in efficiencies.items()])),
        "p_gnu_io": two_row(pd.DataFrame(gnu_rows)),
        "p_gn": two_row(pd.DataFrame([
            {"grid": "coal", "node": "FI_coal", "price": 10, "usePrice": 1},
            {"grid": "biomass", "node": "FI_biomass", "price": 10, "usePrice": 1},
            {"grid": "elec", "node": "FI_elec", "price": 0, "usePrice": 0},
        ])),
        "unitUnittype": pd.DataFrame([{"unit": u, "unittype": t} for u, t in unit_types.items()]),
        "p_nEmission": pd.DataFrame([{"node": "FI_coal", "emission": "CO2", "value": 0.3}]),
        "ts_emissionPriceChange": pd.DataFrame([{"emission": "CO2", "group": "ETS", "value": CO2_PRICE}]),
        "gnGroup": pd.DataFrame([{"grid": "coal", "node": "FI_coal", "group": "ETS"}]),
    }
    with pd.ExcelWriter(tmp_path / "inputData.xlsx") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return tmp_path


def _gnu(unit, grid, io, *, cb=0, vom=0):
    return {"grid": grid, "node": f"FI_{grid}", "unit": unit, "input_output": io,
            "capacity": 100, "vomCosts": vom, "cb": cb}


def _cost(table, unit):
    return float(table.loc[table["unit"] == unit, "cost"].iloc[0])


class TestOneFuel:
    def test_fuel_and_co2_over_the_efficiency_plus_the_output_cost(self, tmp_path):
        folder = _folder(
            tmp_path,
            [_gnu("coaler", "coal", "input"), _gnu("coaler", "elec", "output", vom=3)],
            {"coaler": "coalOld"}, {"coaler": 0.4})
        table, unpriced = costs.marginal_costs(folder)
        assert _cost(table, "coaler") == pytest.approx((10 + 0.3 * CO2_PRICE) / 0.4 + 3)
        assert unpriced == []


class TestTwoFuelsInAFixedRatio:
    """``cb`` on one input: that input takes cb parts for each part of the other."""

    def _table(self, tmp_path, *, cb_on="biomass", cb=0.25):
        rows = [
            _gnu("cofirer", "coal", "input", cb=cb if cb_on == "coal" else 0),
            _gnu("cofirer", "biomass", "input", cb=cb if cb_on == "biomass" else 0),
            _gnu("cofirer", "elec", "output", vom=3),
        ]
        folder = _folder(tmp_path, rows, {"cofirer": "coalOldCofire"}, {"cofirer": 0.4})
        return costs.marginal_costs(folder)

    def test_the_mix_is_weighted_by_the_ratio(self, tmp_path):
        # Biomass a quarter of coal: a fifth of the fuel at 10, four fifths at 40.
        table, unpriced = self._table(tmp_path)
        assert _cost(table, "cofirer") == pytest.approx((0.2 * 10 + 0.8 * 40) / 0.4 + 3)
        assert unpriced == []

    def test_the_ratio_belongs_to_the_input_that_carries_it(self, tmp_path):
        # The same number on the coal row says coal is a quarter of biomass.
        table, _ = self._table(tmp_path, cb_on="coal")
        assert _cost(table, "cofirer") == pytest.approx((0.8 * 10 + 0.2 * 40) / 0.4 + 3)

    def test_the_fuel_is_listed_as_both(self, tmp_path):
        table, _ = self._table(tmp_path)
        assert table.loc[table["unit"] == "cofirer", "fuel"].iloc[0] == "coal+biomass"

    def test_two_inputs_free_to_mix_have_no_cost_in_the_data(self, tmp_path):
        # Which fuel such a unit burns is the run's choice, not the data's.
        table, unpriced = self._table(tmp_path, cb=0)
        assert table.empty
        assert unpriced == ["coalOldCofire"]


class TestFuelMix:
    def _inputs(self, *ratios):
        return pd.DataFrame({"node": [f"n{i}" for i in range(len(ratios))], "cb": list(ratios)})

    def test_one_input_is_the_whole_of_it(self):
        assert costs.fuel_mix(self._inputs(0)) == [("n0", 1.0)]

    def test_shares_add_up_to_one(self):
        mix = costs.fuel_mix(self._inputs(0, 0.1233))
        assert mix[0][1] + mix[1][1] == pytest.approx(1.0)
        assert mix[1][1] == pytest.approx(0.1233 / 1.1233)

    @pytest.mark.parametrize("ratios", [(0, 0), (0.5, 0.5), (0.5, 0, 0)])
    def test_no_fixed_mix_is_none(self, ratios):
        assert costs.fuel_mix(self._inputs(*ratios)) is None
