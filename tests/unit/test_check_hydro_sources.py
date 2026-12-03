"""tools/check_hydro_sources.py -- do the fleet, the water and the limits fit each other?

The tool's findings decide which hydro data set a scenario is built on, and nobody
recomputes a storage run by hand. So every check is pinned on a set small enough
to do in the head, and every reader on a file of a few lines in the layout its
source really has.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import check_hydro_sources as hs  # noqa: E402


def _set(capacities=(), inflow=(), limits=()):
    """A hydro set from rows. ``inflow`` rows are (zone, kind, year, [MWh per step]) of weekly steps."""
    cap = pd.DataFrame(list(capacities)).reindex(columns=["zone", "kind"] + hs.CAPACITY_COLUMNS)
    water = [{"zone": z, "kind": k, "year": y, "step": i + 1, "hours": 168.0, "mwh": v}
             for z, k, y, values in inflow for i, v in enumerate(values) if v is not None]
    lim = [{"zone": z, "kind": k, "step": i + 1, "hours": 168.0, **step}
           for z, k, steps in limits for i, step in enumerate(steps)]
    hydro = hs.HydroSet(cap, pd.DataFrame(water, columns=hs.empty_inflow().columns),
                        pd.DataFrame(lim).reindex(columns=hs.empty_limits().columns))
    hydro.limits = hs.levels_in_mwh(hydro.limits, hydro.capacities)
    return hydro


def _found(findings, state=None, check=None):
    return [f for f in findings if (state is None or f.state == state) and (check is None or f.check == check)]


RESERVOIR = {"zone": "AA00", "kind": "reservoir", "turbine_mw": 10.0, "storage_mwh": 1000.0}


class TestRunBand:
    def test_a_storage_inside_its_band_is_neither_short_nor_spilled(self):
        short, spilled = hs.run_band([[100.0, 100.0]], [100.0, 100.0], [0.0, 0.0], [500.0, 500.0], 250.0)
        assert short.tolist() == [0.0] and spilled.tolist() == [0.0]

    def test_what_rises_above_the_ceiling_is_spilled_once(self):
        # 400 + 300 = 700 against a ceiling of 500: 200 spilled, then level 500 + 0 stays.
        short, spilled = hs.run_band([[300.0, 0.0]], [0.0, 0.0], [0.0, 0.0], [500.0, 500.0], 400.0)
        assert spilled.tolist() == [200.0] and short.tolist() == [0.0]

    def test_what_falls_below_the_floor_is_counted_and_made_good(self):
        # 100 - 150 = -50 against a floor of 0: short 50, level back at 0, then 0 - 150: short 150.
        short, _ = hs.run_band([[0.0, 0.0]], [150.0, 150.0], [0.0, 0.0], [500.0, 500.0], 100.0)
        assert short.tolist() == [200.0]

    def test_the_level_after_a_step_is_held_against_the_next_steps_band(self):
        # The floor of step 2 is 300; the level after step 1 is 200 + 50: short 50 there.
        short, _ = hs.run_band([[50.0, 500.0]], [0.0, 0.0], [0.0, 300.0], [900.0, 900.0], 200.0)
        assert short.tolist() == [50.0]

    def test_the_last_step_is_held_against_the_first_steps_band(self):
        short, _ = hs.run_band([[0.0, 0.0]], [0.0, 100.0], [200.0, 0.0], [900.0, 900.0], 250.0)
        assert short.tolist() == [50.0]

    def test_each_climate_year_is_its_own_run(self):
        short, _ = hs.run_band([[0.0], [100.0]], [100.0], [0.0], [500.0], 0.0)
        assert short.tolist() == [100.0, 0.0]


class TestCoverage:
    def test_water_without_turbines_is_to_act_on(self):
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [100.0, 100.0]), ("AA00", "ror", "y1", [50.0, 50.0])])
        _, findings = hs.check(hydro)
        assert [f.kind for f in _found(findings, "act", "coverage")] == ["ror"]

    def test_a_reservoir_fleet_without_water_is_to_act_on(self):
        _, findings = hs.check(_set([RESERVOIR]))
        assert "turbines without water" in _found(findings, "act", "coverage")[0].text

    def test_open_loop_pumped_storage_without_water_is_only_watched(self):
        _, findings = hs.check(_set([dict(RESERVOIR, kind="psOpen", pump_mw=10.0)]))
        assert [f.state for f in _found(findings, check="coverage") if "without water" in f.text] == ["watch"]

    def test_closed_loop_pumped_storage_needs_no_water(self):
        _, findings = hs.check(_set([dict(RESERVOIR, kind="psClosed", pump_mw=10.0)]))
        assert not _found(findings, "act") and not _found(findings, "watch")

    def test_storage_without_a_turbine_is_watched(self):
        _, findings = hs.check(_set([{"zone": "AA00", "kind": "psOpen", "storage_mwh": 5000.0}]))
        assert "storage without a turbine" in _found(findings, "watch")[0].text

    def test_a_storage_on_a_flat_bound_is_a_note(self):
        _, findings = hs.check(_set([RESERVOIR], [("AA00", "reservoir", "y1", [100.0, 100.0])]))
        assert [f.check for f in _found(findings, "note")] == ["coverage"]

    def test_the_fleet_says_which_zones_are_looked_at(self):
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [1.0]), ("ZZ00", "reservoir", "y1", [1.0])])
        assert set(hs.only_zones(hydro, None).inflow["zone"]) == {"AA00"}
        assert set(hs.only_zones(hydro, ["ZZ00"]).inflow["zone"]) == {"ZZ00"}


class TestGaps:
    def test_a_step_missing_from_one_year_is_to_act_on(self):
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [100.0, 100.0, 100.0]),
                                   ("AA00", "reservoir", "y2", [100.0, None, 100.0])])
        _, findings = hs.check(hydro)
        assert "1 step(s) missing" in _found(findings, "act", "gaps")[0].text

    def test_a_year_one_step_shorter_than_another_has_no_gap(self):
        # Years of 52 and of 53 weeks side by side: the 53rd step of most years is not missing,
        # and their minimum generation is not asked of a step they do not have.
        river = {"zone": "AA00", "kind": "ror", "turbine_mw": 10.0, "min_mw": 1.0}
        hydro = _set([river], [("AA00", "ror", "y1", [500.0, 500.0]), ("AA00", "ror", "y2", [500.0, 500.0]),
                               ("AA00", "ror", "y3", [500.0, 500.0, 500.0])])
        table, findings = hs.check(hydro)
        assert not _found(findings, check="gaps") and table.loc[0, "short_years"] == 0

    def test_a_year_that_stops_early_has_a_gap(self):
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [100.0, 100.0, 100.0]),
                                   ("AA00", "reservoir", "y2", [100.0, 100.0, 100.0]),
                                   ("AA00", "reservoir", "y3", [100.0, 100.0])])
        _, findings = hs.check(hydro)
        assert "1 step(s) missing" in _found(findings, "act", "gaps")[0].text

    def test_zero_steps_are_watched_with_their_longest_run(self):
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [100.0, 0.0, 0.0, 100.0, 0.0])])
        _, findings = hs.check(hydro)
        text = _found(findings, "watch", "gaps")[0].text
        assert "3 step(s) of exactly zero" in text and "longest run 2" in text


class TestFullLoadHours:
    def test_more_water_than_the_turbines_pass_in_a_year_is_to_act_on(self):
        hydro = _set([dict(RESERVOIR, turbine_mw=1.0)], [("AA00", "reservoir", "y1", [5000.0, 5000.0])])
        table, findings = hs.check(hydro)
        assert table.loc[0, "full_load_h"] == pytest.approx(10000.0)
        assert _found(findings, "act", "full-load hours")

    def test_only_the_wettest_year_above_a_year_of_hours_is_watched(self):
        hydro = _set([dict(RESERVOIR, turbine_mw=1.0)], [("AA00", "reservoir", "dry", [1000.0, 1000.0]),
                                                         ("AA00", "reservoir", "wet", [5000.0, 5000.0])])
        _, findings = hs.check(hydro)
        assert "wet" in _found(findings, "watch", "full-load hours")[0].text
        assert not _found(findings, "act", "full-load hours")


class TestBand:
    WATER = [("AA00", "reservoir", "y1", [100.0, 100.0])]

    def test_a_floor_above_the_ceiling_is_to_act_on(self):
        limits = [("AA00", "reservoir", [{"floor": 0.6, "ceiling": 0.5}, {"floor": 0.1, "ceiling": 0.9}])]
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert "above the ceiling in 1 of 2" in _found(findings, "act", "band")[0].text

    def test_a_band_without_room_is_to_act_on(self):
        limits = [("AA00", "reservoir", [{"floor": 0.5, "ceiling": 0.5}] * 2)]
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert "without room" in _found(findings, "act", "band")[0].text

    def test_a_share_outside_zero_to_one_is_to_act_on(self):
        limits = [("AA00", "reservoir", [{"floor": 0.1, "ceiling": 1.2}] * 2)]
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert "ceiling outside 0 to 1" in _found(findings, "act", "band")[0].text

    def test_level_limits_without_a_storage_size_are_to_act_on(self):
        limits = [("AA00", "reservoir", [{"floor": 0.1, "ceiling": 0.9}] * 2)]
        _, findings = hs.check(_set([dict(RESERVOIR, storage_mwh=None)], self.WATER, limits))
        assert "no storage size to hold them against" in _found(findings, "act", "band")[0].text

    def test_shares_become_mwh_of_the_storage_size(self):
        limits = [("AA00", "reservoir", [{"floor": 0.1, "ceiling": 0.9}])]
        frame = _set([RESERVOIR], self.WATER, limits).limits
        assert frame.loc[0, ["floor", "ceiling"]].tolist() == [100.0, 900.0]


class TestHoldingBack:
    def test_a_floor_that_rises_faster_than_the_water_arrives_is_to_act_on(self):
        # Full at 500 of 1000, 100 arrives, and the next floor is 700: 100 short.
        limits = [("AA00", "reservoir", [{"floor": 0.0, "ceiling": 0.5}, {"floor": 0.7, "ceiling": 1.0}])]
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [100.0, 0.0])], limits)
        table, findings = hs.check(hydro)
        assert table.loc[0, "short_years"] == 1 and table.loc[0, "short_max_mwh"] == pytest.approx(100.0)
        assert "short in 1 of 1 climate years" in _found(findings, "act", "holding back")[0].text

    def test_pumps_that_can_make_it_good_leave_it_watched(self):
        limits = [("AA00", "psOpen", [{"floor": 0.0, "ceiling": 0.5}, {"floor": 0.7, "ceiling": 1.0}])]
        hydro = _set([dict(RESERVOIR, kind="psOpen", pump_mw=1.0)], [("AA00", "psOpen", "y1", [100.0, 0.0])], limits)
        _, findings = hs.check(hydro)
        assert [f.state for f in _found(findings, check="holding back")] == ["watch"]

    def test_a_minimum_generation_above_a_rivers_water_is_to_act_on(self):
        river = {"zone": "AA00", "kind": "ror", "turbine_mw": 10.0, "min_mw": 2.0}
        hydro = _set([river], [("AA00", "ror", "y1", [1000.0, 100.0])])     # the minimum is 336 MWh a week
        table, findings = hs.check(hydro)
        assert table.loc[0, "short_max_mwh"] == pytest.approx(236.0)
        assert _found(findings, "act", "holding back")

    def test_a_storage_carries_its_minimum_over_a_dry_step(self):
        hydro = _set([dict(RESERVOIR, min_mw=2.0)], [("AA00", "reservoir", "y1", [1000.0, 100.0])])
        _, findings = hs.check(hydro)
        assert not _found(findings, check="holding back")


class TestDrawingDown:
    def test_a_rivers_water_above_its_turbines_is_spilled(self):
        river = {"zone": "AA00", "kind": "ror", "turbine_mw": 1.0}
        hydro = _set([river], [("AA00", "ror", "y1", [168.0, 336.0])])      # 168 of 504 cannot pass
        table, findings = hs.check(hydro)
        assert table.loc[0, "spill_share"] == pytest.approx(1 / 3)
        assert "33% of the inflow" in _found(findings, "act", "drawing down")[0].text

    def test_an_availability_below_one_spills_more(self):
        river = {"zone": "AA00", "kind": "ror", "turbine_mw": 2.0, "max_mw": 1.0}
        table, _ = hs.check(_set([river], [("AA00", "ror", "y1", [168.0, 336.0])]))
        assert table.loc[0, "spill_share"] == pytest.approx(1 / 3)

    def test_a_storage_takes_what_the_turbines_cannot(self):
        hydro = _set([dict(RESERVOIR, turbine_mw=1.0)], [("AA00", "reservoir", "y1", [168.0, 336.0])])
        table, findings = hs.check(hydro)
        assert table.loc[0, "spill_share"] == 0.0 and not _found(findings, check="drawing down")

    def test_daily_limits_that_state_nothing_limit_nothing_on_weekly_water(self):
        # Daily limit rows whose power and energy are all left out, beside weekly inflow: summed
        # to weeks they must stay unstated. As zeros they would stop the turbines and spill it all.
        river = {"zone": "AA00", "kind": "ror", "turbine_mw": 10.0}
        hydro = _set([river], [("AA00", "ror", "y1", [1000.0, 1000.0])])
        days = pd.DataFrame({"zone": "AA00", "kind": "ror", "step": range(1, 15), "hours": 24.0})
        hydro.limits = days.reindex(columns=hs.empty_limits().columns)
        table, findings = hs.check(hydro)
        assert table.loc[0, "spill_share"] == 0.0 and not _found(findings, check="drawing down")

    def test_a_small_spill_is_watched(self):
        river = {"zone": "AA00", "kind": "ror", "turbine_mw": 1.0}
        hydro = _set([river], [("AA00", "ror", "y1", [160.0] * 20 + [240.0])])    # 72 of 3440
        _, findings = hs.check(hydro)
        assert [f.state for f in _found(findings, check="drawing down")] == ["watch"]


class TestLimits:
    WATER = [("AA00", "reservoir", "y1", [1000.0, 1000.0])]

    def test_a_minimum_above_the_maximum_is_to_act_on(self):
        limits = [("AA00", "reservoir", [{"min_mw": 8.0, "max_mw": 5.0}, {"min_mw": 1.0, "max_mw": 5.0}])]
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert "above the maximum in 1 step(s)" in _found(findings, "act", "limits")[0].text

    def test_a_limit_above_the_installed_power_is_watched(self):
        limits = [("AA00", "reservoir", [{"max_mw": 12.0}, {"max_mw": 9.0}])]
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert "12 MW, above the 10 MW installed" in _found(findings, "watch", "limits")[0].text

    def test_a_minimum_energy_above_full_power_is_to_act_on(self):
        limits = [("AA00", "reservoir", [{"min_mwh": 2000.0}, {"min_mwh": 100.0}])]    # 10 MW gives 1680
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert any("more than the turbines give at full power" in f.text for f in _found(findings, "act", "limits"))

    def test_a_years_minimum_above_a_mean_years_water_is_to_act_on(self):
        limits = [("AA00", "reservoir", [{"min_mwh": 1500.0}] * 2)]
        _, findings = hs.check(_set([RESERVOIR], self.WATER, limits))
        assert any("more than a mean year's inflow" in f.text for f in _found(findings, "act", "limits"))

    def test_a_maximum_energy_caps_what_the_turbines_draw(self):
        # 10 MW could pass 1,680 a week; a limit of 500 leaves 500 of each 1,000 for the storage,
        # which has room for 1,000: nothing is spilled in two steps, 400 would be in a third.
        limits = [("AA00", "reservoir", [{"max_mwh": 500.0}] * 3)]
        hydro = _set([RESERVOIR], [("AA00", "reservoir", "y1", [1000.0, 1000.0, 900.0])], limits)
        table, _ = hs.check(hydro)
        assert table.loc[0, "spill_share"] == pytest.approx(400.0 / 2900.0)


class TestFold:
    def test_zones_folded_into_one_add_up_in_every_part(self):
        hydro = _set(
            [dict(RESERVOIR, zone="NO01"), dict(RESERVOIR, zone="NO02", storage_mwh=3000.0)],
            [("NO01", "reservoir", "y1", [100.0]), ("NO02", "reservoir", "y1", [50.0])],
            [("NO01", "reservoir", [{"floor": 0.1, "ceiling": 1.0}]), ("NO02", "reservoir", [{"floor": 0.5, "ceiling": 0.9}])])
        folded = hs.fold(hydro, hs.parse_folds(["NO00=NO01+NO02"]))
        assert folded.capacities.loc[0, ["zone", "turbine_mw", "storage_mwh"]].tolist() == ["NO00", 20.0, 4000.0]
        assert folded.inflow["mwh"].tolist() == [150.0]
        assert folded.limits.loc[0, ["floor", "ceiling"]].tolist() == [1600.0, 3700.0]

    def test_a_member_that_states_no_limit_counts_with_what_its_silence_means(self):
        # NO01 states a maximum of 4 MW and a floor; NO02 has 10 MW and 3,000 MWh and states nothing:
        # the whole is 4 + 10 MW, a floor of 100 + 0 and a ceiling of 1,000 + 3,000.
        hydro = _set(
            [dict(RESERVOIR, zone="NO01"), dict(RESERVOIR, zone="NO02", storage_mwh=3000.0)],
            [("NO01", "reservoir", "y1", [100.0]), ("NO02", "reservoir", "y1", [50.0])],
            [("NO01", "reservoir", [{"floor": 0.1, "ceiling": 1.0, "max_mw": 4.0}])])
        folded = hs.fold(hydro, hs.parse_folds(["NO00=NO01+NO02"])).limits
        assert folded.loc[0, ["floor", "ceiling", "max_mw"]].tolist() == [100.0, 4000.0, 14.0]
        assert folded[["min_mw", "min_mwh", "max_mwh"]].isna().all().all()       # stated by no member

    def test_a_member_without_a_fleet_of_the_kind_adds_nothing(self):
        hydro = _set([dict(RESERVOIR, zone="NO01"), dict(RESERVOIR, zone="NO02", kind="ror", storage_mwh=None)],
                     limits=[("NO01", "reservoir", [{"max_mw": 4.0}])])
        folded = hs.fold(hydro, hs.parse_folds(["NO00=NO01+NO02"])).limits
        assert folded["max_mw"].tolist() == [4.0]

    def test_a_fold_written_wrong_is_refused(self):
        with pytest.raises(hs.SourceError):
            hs.parse_folds(["NO00"])


class TestCompareInflow:
    def test_means_and_shared_years(self):
        first = _set(inflow=[("AA00", "reservoir", "2001", [100.0]), ("AA00", "reservoir", "2002", [200.0]),
                             ("AA00", "reservoir", "2003", [300.0])]).inflow
        second = _set(inflow=[("AA00", "reservoir", "2002", [100.0]), ("AA00", "reservoir", "2003", [150.0]),
                              ("AA00", "reservoir", "2004", [500.0])]).inflow
        row = hs.compare_inflow(first, second).iloc[0]
        assert row["first_mean_mwh"] == 200.0 and row["second_mean_mwh"] == 250.0 and row["ratio"] == 1.25
        assert row["shared_years"] == 2 and row["shared_ratio"] == pytest.approx(0.5)

    def test_water_booked_under_another_kind_agrees_in_the_zones_total(self):
        first = _set(inflow=[("AA00", "reservoir", "2001", [100.0])]).inflow
        second = _set(inflow=[("AA00", "ror", "2001", [40.0]), ("AA00", "psOpen", "2001", [60.0])]).inflow
        table = hs.compare_inflow(first, second).set_index("kind")
        assert list(table.index) == ["reservoir", "ror", "psOpen", "all"]
        assert table.loc[["reservoir", "ror", "psOpen"], "shared_years"].tolist() == [0, 0, 0]
        assert table.loc["all", ["shared_years", "ratio"]].tolist() == [1, 1.0]

    def test_a_zone_of_one_kind_has_no_row_for_all(self):
        first = _set(inflow=[("AA00", "reservoir", "2001", [100.0])]).inflow
        assert hs.compare_inflow(first, first)["kind"].tolist() == ["reservoir"]


# ---------------------------------------------------------------------------
# Readers, each on a file of a few lines in its source's layout
# ---------------------------------------------------------------------------

def _tyndp_package(root):
    inflows = root / "Hydro-Inflow" / "Hydro Inflows" / "2030"
    limits = root / "Hydro-Inflow" / "Hydro Constraints" / "2030"
    pemmdb = root / "PEMMDB_2.X" / "2030"
    for folder in (inflows, limits, pemmdb):
        folder.mkdir(parents=True)
    weeks = "\n".join(f"{w},700.0,1400.0" for w in range(1, 54))
    (inflows / "AA00_Hydro_Inflows_HRI_2030.csv").write_text("WEEK,WS001,WS002\n" + weeks + "\n")
    days = "\n".join(f"{d},10.0,20.0,,," for d in range(1, 366))
    (inflows / "AA00_Hydro_Inflows_HRR_2030.csv").write_text("DAY,WS001,WS002,,,\n" + days + "\n")
    (inflows / "AA00_Hydro_Inflows_HPI_2030.csv").write_text("DAY,WS001,WS002\n" + "\n".join(
        f"{d},1.0,2.0" for d in range(1, 366)) + "\n")
    (limits / "AA00_Hydro_Constraints_HRI_2030.csv").write_text(
        "WEEK,MAX_TURB_EN,MAX_TURB,MAX_RES,MIN_TURB_EN,MIN_TURB,MIN_RES\n" + "\n".join(
            f"{w},1.4,0.01,0.9,0.07,0.001,0.2" for w in range(1, 54)) + "\n")
    import openpyxl
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Hydro"
    for label, value in [("ENTSO-E Market Modelling Database: Hydro", None), ("Market Node:", "AA00"),
                         ("Run of River - Total turbining capacity (MW)", 5.0),
                         ("Pondage - Total reservoir capacity (GWh)", 0.5),
                         ("Pondage - Total turbining capacity (MW)", 1.0),
                         ("Reservoir - Total reservoir capacity (GWh)", 2.0),
                         ("Reservoir - Total turbining capacity (MW)", 10.0),
                         ("Pure Pump Storage (closed loop, no natural inflows) - Total pumping capacity (MW)", 0)]:
        sheet.append([label, value])
    book.save(pemmdb / "PEMMDB_AA00_NationalTrends_2030.xlsx")
    macos = root / "__MACOSX" / "PEMMDB_2.X" / "2030"
    macos.mkdir(parents=True)
    (macos / "._PEMMDB_AA00_NationalTrends_2030.xlsx").write_bytes(b"not a workbook")
    return root


class TestTyndp2026:
    def test_the_fleet_in_mw_and_mwh_with_pondage_counted_as_run_of_river(self, tmp_path):
        fleet = hs.read_tyndp2026_capacities(_tyndp_package(tmp_path), 2030).set_index("kind")
        assert fleet.loc["reservoir", ["turbine_mw", "storage_mwh"]].tolist() == [10.0, 2000.0]
        assert fleet.loc["ror", ["turbine_mw", "storage_mwh"]].tolist() == [6.0, 500.0]
        assert list(fleet.index) == ["reservoir", "ror"]      # nothing for a kind of zeros

    def test_week_53_is_one_day_of_a_weeks_value(self, tmp_path):
        inflow = hs.read_tyndp2026_inflow(_tyndp_package(tmp_path), 2030)
        weekly = inflow[(inflow["kind"] == "reservoir") & (inflow["year"] == "WS001")].set_index("step")
        assert weekly.loc[52, ["hours", "mwh"]].tolist() == [168.0, 700.0]
        assert weekly.loc[53, ["hours", "mwh"]].tolist() == [24.0, 100.0]
        assert weekly["hours"].sum() == 8760.0

    def test_run_of_river_and_pondage_add_up_and_empty_columns_are_dropped(self, tmp_path):
        inflow = hs.read_tyndp2026_inflow(_tyndp_package(tmp_path), 2030)
        river = inflow[inflow["kind"] == "ror"]
        assert sorted(river["year"].unique()) == ["WS001", "WS002"]
        assert river[river["year"] == "WS002"]["mwh"].tolist() == [22.0] * 365

    def test_limits_come_in_mw_mwh_and_shares(self, tmp_path):
        limits = hs.read_tyndp2026_limits(_tyndp_package(tmp_path), 2030).set_index("step")
        assert limits.loc[1, ["floor", "ceiling", "min_mw", "max_mw", "min_mwh", "max_mwh"]].tolist() == [
            0.2, 0.9, 1.0, 10.0, 70.0, 1400.0]
        assert limits.loc[53, ["min_mwh", "max_mwh"]].tolist() == pytest.approx([10.0, 200.0])

    def test_a_year_the_package_lacks_says_so(self, tmp_path):
        with pytest.raises(hs.SourceError, match="2035"):
            hs.read_tyndp2026_inflow(_tyndp_package(tmp_path), 2035)

    def test_the_whole_tool_on_the_package(self, tmp_path, capsys):
        root = _tyndp_package(tmp_path)
        code = hs.main(["--capacities", "tyndp2026", "--inflow", "tyndp2026", "--limits", "tyndp2026",
                        "--year", "2030", "--tyndp2026", str(root), "--csv", str(tmp_path / "out")])
        printed = capsys.readouterr().out
        assert "AA00  FWLG       FW.." in printed
        assert (tmp_path / "out" / "hydro_sources_table.csv").is_file()
        # 6 MW of run-of-river turbines pass 144 MWh a day; WS002 brings 22: nothing to act on there.
        table = pd.read_csv(tmp_path / "out" / "hydro_sources_table.csv").set_index("kind")
        assert table.loc["ror", "inflow_mean_mwh"] == pytest.approx(365 * 16.5)
        assert code in (0, 1)


class TestMaf2019:
    @pytest.fixture
    def folder(self, tmp_path):
        weeks = [("AA00", w, y, 1.0, 0.0) for y in (1990, 1991) for w in range(1, 54)]
        weeks += [("BB00", w, 1990, 2.0, 0.5) for w in range(1, 54)]
        pd.DataFrame(weeks, columns=["zone", "week", "year", "Cumulated inflow into reservoirs per week in GWh",
                                     "Cumulated NATURAL inflow into the pump-storage reservoirs per week in GWh"]
                     ).to_csv(tmp_path / "PECD-hydro-weekly-inflows.csv", index=False)
        days = [("AA00", d, d, 1990, 0.1) for d in range(1, 367)]
        pd.DataFrame(days, columns=["zone", "Day", "week", "year", "Run of River Hydro Generation in GWh per day"]
                     ).to_csv(tmp_path / "PECD-hydro-daily-ror-generation.csv", index=False)
        levels = [("AA00", w, y, 0.2, 0.8, "NA") for y in (1990, 1991) for w in range(1, 54)]
        pd.DataFrame(levels, columns=["zone", "week", "year", "Minimum Reservoir levels", "Maximum Reservoir level",
                                      "Reservoir levels"]).to_csv(tmp_path / "PECD-hydro-weekly-reservoir-levels.csv",
                                                                  index=False)
        return tmp_path

    def test_weeks_1_to_52_and_days_1_to_365_in_mwh(self, folder):
        inflow = hs.read_maf2019_inflow(folder)
        one = inflow[(inflow["zone"] == "AA00") & (inflow["year"] == "1990")]
        assert one[one["kind"] == "reservoir"]["mwh"].tolist() == [1000.0] * 52
        assert one[one["kind"] == "ror"]["mwh"].tolist() == pytest.approx([100.0] * 365)

    def test_a_kind_of_zeros_is_a_plant_that_is_not_there(self, folder):
        inflow = hs.read_maf2019_inflow(folder)
        assert set(inflow[inflow["zone"] == "AA00"]["kind"]) == {"reservoir", "ror"}
        assert set(inflow[inflow["zone"] == "BB00"]["kind"]) == {"reservoir", "psOpen"}

    def test_the_level_pattern_is_read_once(self, folder):
        limits = hs.read_maf2019_limits(folder)
        assert len(limits) == 52 and limits[["floor", "ceiling"]].drop_duplicates().values.tolist() == [[0.2, 0.8]]

    def test_a_missing_file_says_which(self, tmp_path):
        with pytest.raises(hs.SourceError, match="PECD-hydro-weekly-inflows.csv"):
            hs.read_maf2019_inflow(tmp_path)


class TestPecd42:
    def test_a_weekly_file_with_its_metadata_lines(self, tmp_path):
        name = "H_ERA5_ECMW_T639_HRI_0000m_Pecd_SZON_S198912250000_E199012240000_NRG_TIM_07d_NA-_noc_org_NA_NA---_NA---_StRnF_PECD4.2_fv1.csv"
        rows = pd.date_range("1989-12-25", periods=53, freq="7D").strftime("%Y-%m-%d")
        (tmp_path / name).write_text("# General\n## Unit\n### MWh\n#\nDate,AA00,BB00\n" + "\n".join(
            f"{d},100.0,0.0" for d in rows) + "\n")
        inflow = hs.read_pecd42_inflow(tmp_path)
        assert set(inflow["zone"]) == {"AA00"}                      # BB00 is all zero: no plant
        assert inflow["year"].unique().tolist() == ["1990"] and inflow["kind"].unique().tolist() == ["reservoir"]
        assert inflow["mwh"].sum() == 5300.0 and inflow["hours"].unique().tolist() == [168.0]

    def test_a_folder_without_hydro_files_says_so(self, tmp_path):
        with pytest.raises(hs.SourceError, match="no PECD 4.2 hydro"):
            hs.read_pecd42_inflow(tmp_path)


class TestWorkbook:
    @pytest.fixture
    def workbook(self, tmp_path):
        units = pd.DataFrame([
            {"Country": "AA00", "unittype": "reservoirTurbine", "Scenario": "all", "Year": 1,
             "capacity_output1": 100.0, "minGen": 10.0, "availability": 0.8, "##": "a note"},
            {"Country": "AA00", "unittype": "psOpenTurbine", "Scenario": "all", "Year": 1, "capacity_output1": 50.0},
            {"Country": "AA00", "unittype": "psOpenPump", "Scenario": "all", "Year": 1, "capacity_output1": 40.0},
            {"Country": "AA00", "unittype": "windOnshore", "Scenario": "all", "Year": 1, "capacity_output1": 999.0},
            {"Country": "AA00", "unittype": "reservoirTurbine", "Scenario": "other", "Year": 2040,
             "capacity_output1": 500.0},
        ])
        nodes = pd.DataFrame([
            {"Country": "AA00", "Grid": "reservoir", "Scenario": "all", "Year": 1, "upwardLimit": 7000.0},
            {"Country": "AA00", "Grid": "psOpen", "Scenario": "all", "Year": 1, "upwardLimit": 300.0},
            {"Country": "AA00", "Grid": "elec", "Scenario": "all", "Year": 1, "upwardLimit": 1.0},
        ])
        path = tmp_path / "hydro.xlsx"
        with pd.ExcelWriter(path) as writer:
            units.to_excel(writer, sheet_name="unitdata", index=False)
            nodes.to_excel(writer, sheet_name="nodedata", index=False)
        return path

    def test_the_fleet_with_mingen_and_availability_as_limits(self, workbook):
        fleet = hs.read_workbook_capacities(workbook).set_index("kind")
        assert fleet.loc["reservoir", ["turbine_mw", "storage_mwh", "min_mw", "max_mw"]].tolist() == [
            100.0, 7000.0, 10.0, 80.0]
        assert fleet.loc["psOpen", ["turbine_mw", "pump_mw", "storage_mwh", "max_mw"]].tolist() == [50.0, 40.0, 300.0, 50.0]
        assert sorted(fleet.index) == ["psOpen", "reservoir"]        # no row for wind or the elec node

    def test_a_named_scenario_and_year_take_their_own_row(self, workbook):
        fleet = hs.read_workbook_capacities(workbook, scenario="other", year=2040).set_index("kind")
        assert fleet.loc["reservoir", "turbine_mw"] == 500.0
        assert hs.read_workbook_capacities(workbook, scenario="other", year=2030).set_index("kind").loc[
            "reservoir", "turbine_mw"] == 100.0


class TestTable:
    def test_a_fleet_from_a_table(self, tmp_path):
        path = tmp_path / "fleet.csv"
        path.write_text("zone,kind,turbine_mw,storage_mwh\nAA00,reservoir,100,7000\nAA00,ror,20,\n")
        fleet = hs.read_table_capacities(path).set_index("kind")
        assert fleet.loc["reservoir", ["turbine_mw", "storage_mwh"]].tolist() == [100.0, 7000.0]
        assert pd.isna(fleet.loc["ror", "storage_mwh"]) and pd.isna(fleet.loc["ror", "pump_mw"])

    @pytest.mark.parametrize("text, said", [
        ("zone,turbine_mw\nAA00,1\n", "no column kind"),
        ("zone,kind,turbine_mw\nAA00,pondage,1\n", "pondage is not one of"),
        ("zone,kind,turbine_mw\nAA00,ror,1\nAA00,ror,2\n", "there twice"),
    ])
    def test_a_table_that_cannot_be_a_fleet_says_why(self, tmp_path, text, said):
        path = tmp_path / "fleet.csv"
        path.write_text(text)
        with pytest.raises(hs.SourceError, match=said):
            hs.read_table_capacities(path)


class TestSkipLimits:
    LIMITS = pd.DataFrame([{"zone": "AA00", "kind": "reservoir", "step": 1, "hours": 168.0, "floor": 0.1,
                            "ceiling": 0.9, "min_mw": 1.0, "max_mw": 9.0, "min_mwh": 50.0, "max_mwh": 900.0}])

    def test_a_group_of_limits_is_left_out(self):
        kept = hs.without_limits(self.LIMITS, "energy")
        assert kept[["min_mwh", "max_mwh"]].isna().all().all()
        assert kept.loc[0, ["floor", "ceiling", "min_mw", "max_mw"]].tolist() == [0.1, 0.9, 1.0, 9.0]
        assert self.LIMITS["min_mwh"].tolist() == [50.0]             # the frame given is not touched

    def test_several_groups_and_none(self):
        assert hs.without_limits(self.LIMITS, "power, levels")[["floor", "max_mw"]].isna().all().all()
        assert hs.without_limits(self.LIMITS, None).equals(self.LIMITS)

    def test_a_group_that_is_not_one_is_refused(self):
        with pytest.raises(hs.SourceError, match="levels, power, energy"):
            hs.without_limits(self.LIMITS, "ramps")


class TestCommandLine:
    def test_a_fleet_table_on_the_packages_water(self, tmp_path, capsys):
        root = _tyndp_package(tmp_path)
        fleet = tmp_path / "fleet.csv"
        fleet.write_text("zone,kind,turbine_mw,storage_mwh\nAA00,reservoir,10,2000\nAA00,ror,6,\n")
        code = hs.main(["--capacities", "table", "--table", str(fleet), "--inflow", "tyndp2026", "--limits",
                        "tyndp2026", "--skip-limits", "energy", "--year", "2030", "--tyndp2026", str(root)])
        assert code in (0, 1) and "fleet from table" in capsys.readouterr().out

    def test_a_source_that_is_not_one_stops_with_2(self, capsys):
        assert hs.main(["--capacities", "workbook", "--inflow", "nowhere"]) == 2
        assert "is not an inflow source" in capsys.readouterr().err

    def test_a_source_without_its_folder_says_which_option(self, capsys):
        assert hs.main(["--capacities", "tyndp2026", "--inflow", "tyndp2026", "--year", "2030"]) == 2
        assert "--tyndp2026 DIR" in capsys.readouterr().err

    def test_findings_to_act_on_exit_1(self, tmp_path, capsys):
        root = _tyndp_package(tmp_path)
        inflows = root / "Hydro-Inflow" / "Hydro Inflows" / "2030"
        (inflows / "AA00_Hydro_Inflows_HOL_2030.csv").write_text(
            "WEEK,WS001,WS002\n" + "\n".join(f"{w},5.0,5.0" for w in range(1, 54)) + "\n")
        code = hs.main(["--capacities", "tyndp2026", "--inflow", "tyndp2026", "--year", "2030",
                        "--tyndp2026", str(root)])
        assert code == 1 and "AA00 psOpen: water without turbines" in capsys.readouterr().out
