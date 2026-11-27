"""A zone's electric vehicles as a fixed share and a flexible fleet.

Two processors share one week table. `EV_fleet_demand` writes what the cars need: a
fixed profile's charging in the zone's own shape, and a fleet's driving in the week's.
`EV_fleet_availability` writes the share of a fleet's chargers that have a car
connected. What can go quietly wrong:

- a node has to be told apart by its name, or a fleet's driving is written on a zone
  that has no fleet, and a zone's plain EV node is built twice;
- the energy in the model has to be the demand table's, whatever unit the shapes are in;
- a weekend has to fall on the same days in the driving and in the connection, and on
  a Monday-first year when the series say so, whatever the climate year's label;
- the workbook has to be told which units got an availability series, or Backbone
  never looks at it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.timeseries.processors.EV_charging_TYNDP2026 import EV_charging_TYNDP2026
from src.timeseries.processors.EV_fleet_availability import EV_fleet_availability
from src.timeseries.processors.EV_fleet_demand import EV_fleet_demand
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HOURS = 8760


def write_week(folder: Path, *, weekday_drive=None, weekend_drive=None,
               weekday_connected=None, weekend_connected=None) -> Path:
    """A week table. Driving defaults to a commute at 08 on weekdays and a little at
    noon at weekends; the connection to half the chargers at night, a tenth by day."""
    drive_wd = np.zeros(24) if weekday_drive is None else np.asarray(weekday_drive, float)
    drive_we = np.zeros(24) if weekend_drive is None else np.asarray(weekend_drive, float)
    if weekday_drive is None:
        drive_wd[7] = 0.15
    if weekend_drive is None:
        drive_we[12] = 0.125
    night = np.array([0.5] * 6 + [0.1] * 10 + [0.5] * 8)
    frame = pd.DataFrame({
        "hour": range(1, 25), "driving_weekday": drive_wd, "driving_weekend": drive_we,
        "connected_weekday": night if weekday_connected is None else weekday_connected,
        "connected_weekend": np.full(24, 0.4) if weekend_connected is None else weekend_connected,
    })
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / EV_fleet_demand.WEEK_FILE, index=False)
    return folder


def write_fixed(folder: Path, zones: dict, year=None) -> Path:
    """A fixed charging file: {zone: 8760 values}, with a `year` column when given."""
    frame = pd.DataFrame(zones)
    frame.insert(0, "hour", range(1, HOURS + 1))
    if year is not None:
        frame.insert(0, "year", year)
    path = folder / EV_fleet_demand.FIXED_FILE
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)
    return folder


def evening_shape() -> np.ndarray:
    day = np.full(24, 1.0)
    day[17:21] = 6.0
    return np.tile(day, 365)


def demands(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["country", "node", "twh/year"])


def run_demand(folder, df, *, start=2014, end=2014, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = EV_fleet_demand(
        input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=start, end_year=end,
        scenario_year=2030, df_annual_demands=df, demand_grid="EV", logger=logger, **extra,
    )
    return processor.run_processor(), logger


def of_node(result: pd.DataFrame, node: str) -> np.ndarray:
    return result[result["node"] == node].sort_values("time")["value"].to_numpy()


class TestANodeIsToldApartByItsName:
    def test_a_fleet_node_gets_the_weeks_driving_and_a_fixed_node_the_zones_shape(self, tmp_path):
        folder = write_fixed(write_week(tmp_path), {"XX00": evening_shape()})
        out, _ = run_demand(folder, demands([("XX00", "XX00_EV_fixed", 2.0),
                                             ("XX00", "XX00_EV_fleet", 1.0)]))
        fixed, fleet = -of_node(out.main_result, "XX00_EV_fixed"), -of_node(out.main_result, "XX00_EV_fleet")
        assert fixed / fixed.sum() == pytest.approx(evening_shape() / evening_shape().sum())
        # 2014 starts on a Wednesday: its first day drives at 08, and at no other hour.
        assert fleet[7] > 0 and fleet[:7].sum() == 0 and fleet[8:24].sum() == 0

    def test_the_zones_plain_node_is_left_alone(self, tmp_path):
        folder = write_fixed(write_week(tmp_path), {"XX00": evening_shape()})
        out, _ = run_demand(folder, demands([("XX00", "XX00_EV", 5.0), ("XX00", "XX00_EV_fleet", 1.0)]))
        assert set(out.main_result["node"]) == {"XX00_EV_fleet"}

    def test_a_table_without_fleets_is_nothing_to_build_and_no_warning(self, tmp_path):
        out, logger = run_demand(write_week(tmp_path), demands([("XX00", "XX00_EV", 5.0)]))
        assert out.main_result.empty and out.nothing_to_build
        logger.assert_logged("Nothing to build", level="info")
        assert not logger.warnings

    def test_the_charging_profile_processor_leaves_a_fleets_nodes_alone(self, tmp_path):
        frame = pd.DataFrame({"XX00": evening_shape(), "YY00": evening_shape()})
        frame.insert(0, "hour", range(1, HOURS + 1))
        frame.insert(0, "weather_scenario", "WS003")
        frame.insert(0, "target_year", 2030)
        frame.to_csv(tmp_path / EV_charging_TYNDP2026.PROFILE_FILE, index=False)
        rows = demands([("XX00", "XX00_EV_fixed", 2.0), ("XX00", "XX00_EV_fleet", 1.0),
                        ("YY00", "YY00_EV", 3.0)])
        processor = EV_charging_TYNDP2026(
            input_folder=str(tmp_path), country_codes=["XX00", "YY00"], start_year=2014,
            end_year=2014, scenario_year=2030, df_annual_demands=rows, demand_grid="EV",
            logger=FakeLogger())
        assert set(processor.run_processor().main_result["node"]) == {"YY00_EV"}

    def test_the_charging_profile_processor_has_nothing_to_do_when_every_zone_is_a_fleet(self, tmp_path):
        logger = FakeLogger()
        processor = EV_charging_TYNDP2026(
            input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2014,
            scenario_year=2030, demand_grid="EV", logger=logger,
            df_annual_demands=demands([("XX00", "XX00_EV_fixed", 2.0), ("XX00", "XX00_EV_fleet", 1.0)]))
        out = processor.run_processor()
        assert out.main_result.empty and out.nothing_to_build
        assert not logger.warnings


class TestTheEnergyIsTheDemandTables:
    def test_each_node_sums_to_its_twh_per_year(self, tmp_path):
        folder = write_fixed(write_week(tmp_path), {"XX00": evening_shape() * 123.0})
        out, _ = run_demand(folder, demands([("XX00", "XX00_EV_fixed", 2.5),
                                             ("XX00", "XX00_EV_fleet", 0.75)]))
        assert of_node(out.main_result, "XX00_EV_fixed").sum() == pytest.approx(-2.5e6)
        assert of_node(out.main_result, "XX00_EV_fleet").sum() == pytest.approx(-0.75e6)

    def test_the_mean_year_of_several_carries_the_energy(self, tmp_path):
        folder = write_fixed(write_week(tmp_path), {"XX00": evening_shape()})
        out, _ = run_demand(folder, demands([("XX00", "XX00_EV_fixed", 1.0),
                                             ("XX00", "XX00_EV_fleet", 1.0)]), start=2015, end=2016)
        for node in ("XX00_EV_fixed", "XX00_EV_fleet"):
            assert of_node(out.main_result, node).sum() == pytest.approx(-2.0e6)

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        folder = write_fixed(write_week(tmp_path), {"XX00": evening_shape(), "YY00": evening_shape()})
        assert_processor_conforms(
            EV_fleet_demand, dimensions=["grid", "node", "f", "t"],
            input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=2014,
            end_year=2016, scenario_year=2030, demand_grid="EV",
            df_annual_demands=demands([("XX00", "XX00_EV_fixed", 1.0), ("XX00", "XX00_EV_fleet", 2.0),
                                       ("YY00", "YY00_EV_fixed", 3.0)]),
        )


class TestTheFixedShape:
    def test_a_block_of_the_builds_year_is_read_when_the_file_has_years(self, tmp_path):
        other = evening_shape()[::-1].copy()
        folder = write_fixed(write_week(tmp_path), {"XX00": other}, year=2040)
        folder = write_fixed(folder, {"XX00": evening_shape()}, year=2030)
        out, _ = run_demand(folder, demands([("XX00", "XX00_EV_fixed", 1.0)]))
        values = -of_node(out.main_result, "XX00_EV_fixed")
        assert values / values.sum() == pytest.approx(evening_shape() / evening_shape().sum())

    def test_a_leap_year_takes_the_last_day_twice(self, tmp_path):
        shape = evening_shape()
        shape[-24:] = 9.0
        folder = write_fixed(write_week(tmp_path), {"XX00": shape})
        out, _ = run_demand(folder, demands([("XX00", "XX00_EV_fixed", 1.0)]), start=2016, end=2016)
        values = -of_node(out.main_result, "XX00_EV_fixed")
        assert len(values) == HOURS + 24
        assert values[-24:] == pytest.approx(values[-48:-24])

    def test_a_zone_without_a_column_is_named(self, tmp_path):
        folder = write_fixed(write_week(tmp_path), {"XX00": evening_shape()})
        out, logger = run_demand(folder, demands([("XX00", "XX00_EV_fixed", 1.0),
                                                  ("YY00", "YY00_EV_fixed", 1.0)]))
        assert set(out.main_result["node"]) == {"XX00_EV_fixed"}
        logger.assert_logged("YY00_EV_fixed", level="warn")


class TestTheWeek:
    def test_a_day_is_what_its_date_is_in_the_calendar(self, tmp_path):
        out, _ = run_demand(write_week(tmp_path), demands([("XX00", "XX00_EV_fleet", 1.0)]))
        values = -of_node(out.main_result, "XX00_EV_fleet")
        # 1 January 2014 is a Wednesday, so its fourth and fifth day are a weekend.
        assert values[7] > 0 and values[3 * 24 + 7] == 0 and values[3 * 24 + 12] > 0

    def test_first_weekday_starts_every_climate_year_on_that_day(self, tmp_path):
        out, _ = run_demand(write_week(tmp_path), demands([("XX00", "XX00_EV_fleet", 1.0)]),
                            start=2014, end=2015, first_weekday="monday")
        values = -of_node(out.main_result, "XX00_EV_fleet")
        for first in (0, HOURS):
            assert values[first + 7] > 0                      # Monday commutes
            assert values[first + 5 * 24 + 7] == 0            # the sixth day is a Saturday
            assert values[first + 5 * 24 + 12] > 0

    def test_first_weekday_must_be_a_weekday(self, tmp_path):
        with pytest.raises(ValueError, match="first_weekday"):
            run_demand(write_week(tmp_path), demands([("XX00", "XX00_EV_fleet", 1.0)]),
                       first_weekday="noday")


def unitdata(*units) -> pd.DataFrame:
    """Each unit is (name, country, node it feeds, node it draws from)."""
    return pd.DataFrame({"unit": [u[0] for u in units], "country": [u[1] for u in units],
                         "node_output1": [u[2] for u in units], "node_input1": [u[3] for u in units]})


CHARGER = ("XX00_EVfleetCharger", "XX00", "XX00_EV_fleet", "XX00_elec")


def run_availability(folder, units, *, start=2014, end=2014, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = EV_fleet_availability(
        input_folder=str(folder), country_codes=["XX00"], start_year=start, end_year=end,
        df_unitdata=unitdata(*units), logger=logger, **extra)
    return processor.run_processor(), logger


class TestTheShareConnected:
    def test_a_fleets_charger_gets_the_weeks_connected_share(self, tmp_path):
        out, _ = run_availability(write_week(tmp_path), [CHARGER], first_weekday="monday")
        values = out.main_result.sort_values("time")["value"].to_numpy()
        assert set(out.main_result["unit"]) == {"XX00_EVfleetCharger"}
        assert set(out.main_result["param_unit"]) == {"availability"}
        assert values[0] == pytest.approx(0.5) and values[10] == pytest.approx(0.1)
        assert values[5 * 24:7 * 24] == pytest.approx(0.4)   # the weekend

    def test_a_unit_that_draws_from_the_fleet_gets_it_too_and_others_none(self, tmp_path):
        units = [CHARGER, ("XX00_EVfleetV2G", "XX00", "XX00_elec", "XX00_EV_fleet"),
                 ("XX00_EVcharger", "XX00", "XX00_EV_fixed", "XX00_elec"),
                 ("XX00_BatteryCharger", "XX00", "XX00_battery", "XX00_elec"),
                 ("ZZ00_EVfleetCharger", "ZZ00", "ZZ00_EV_fleet", "ZZ00_elec")]
        out, _ = run_availability(write_week(tmp_path), units)
        assert set(out.main_result["unit"]) == {"XX00_EVfleetCharger", "XX00_EVfleetV2G"}

    def test_the_workbook_is_told_which_units_read_the_series(self, tmp_path):
        out, _ = run_availability(write_week(tmp_path), [CHARGER])
        told = out.frames["unitdata"]
        assert list(told["unit"]) == ["XX00_EVfleetCharger"]
        assert list(told["usetimeseriesavailability"]) == [1]

    def test_no_fleet_is_nothing_to_build_and_no_warning(self, tmp_path):
        out, logger = run_availability(write_week(tmp_path),
                                       [("XX00_EVcharger", "XX00", "XX00_EV", "XX00_elec")])
        assert out.main_result.empty and out.nothing_to_build
        assert not logger.warnings

    def test_a_share_above_one_is_refused(self, tmp_path):
        folder = write_week(tmp_path, weekend_connected=np.full(24, 1.2))
        out, logger = run_availability(folder, [CHARGER])
        assert out.main_result.empty
        logger.assert_logged("above one", level="error")

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        assert_processor_conforms(
            EV_fleet_availability, dimensions=["unit", "param_unit", "f", "t"],
            input_folder=str(write_week(tmp_path)), country_codes=["XX00"], start_year=2014,
            end_year=2016, df_unitdata=unitdata(CHARGER),
        )
