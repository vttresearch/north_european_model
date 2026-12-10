"""A zone's electric vehicles as a fixed share and a flexible fleet, or every car fixed.

Two processors share one week table. `EV_fleet_demand` writes what the cars need: a
fixed profile's charging from the zone's day profiles, and a fleet's driving in the
week's. `EV_fleet_availability` writes the share of a fleet's chargers that have a car
connected. What can go quietly wrong:

- a node has to be told apart by its name, or a fleet's driving is written on a zone
  that has no fleet, and a row on any other node of the grid reaches GAMS as zero
  demand without a word;
- the energy in the model has to be the demand table's, whatever unit the shapes are in;
- a day has to be the day type its date is in the zone's own calendar, holidays
  included, in the driving, in the connection and in the fixed profiles alike;
- the workbook has to be told which units got an availability series, or Backbone
  never looks at it.

The zones are FI00 and SE03, so that their holidays are real: 1 January and 6 January
are holidays in both, 6 June 2014 in Sweden alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.timeseries.model_calendar import DAY_TYPES, HOUR_COLUMNS
from src.timeseries.processors.EV_fleet_availability import EV_fleet_availability
from src.timeseries.processors.EV_fleet_demand import EV_fleet_demand
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HOURS = 8760
ZONES = ["FI00", "SE03"]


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


def profile(zone, day_type, values, *, year=None, month=None) -> dict:
    """A row of the profile file; `values` a number for a flat day or 24 numbers."""
    values = np.broadcast_to(np.asarray(values, float), (24,))
    return {"zone": zone, "year": year, "day_type": day_type, "month": month,
            **dict(zip(HOUR_COLUMNS, values))}


def same_every_day(zone, values, **where) -> list:
    """A zone's four day types, all `values`."""
    return [profile(zone, kind, values, **where) for kind in DAY_TYPES]


def evening() -> np.ndarray:
    day = np.full(24, 1.0)
    day[17:21] = 6.0
    return day


def write_profiles(folder: Path, rows: list) -> Path:
    path = folder / EV_fleet_demand.FIXED_FILE
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)
    return folder


def demands(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["country", "node", "twh/year"])


def run_demand(folder, df, *, start=2014, end=2014, countries=ZONES, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = EV_fleet_demand(
        input_folder=str(folder), country_codes=countries, start_year=start, end_year=end,
        scenario_year=2030, df_annual_demands=df, demand_grid="EV", logger=logger, **extra,
    )
    return processor.run_processor(), logger


def of_node(result: pd.DataFrame, node: str) -> np.ndarray:
    return result[result["node"] == node].sort_values("time")["value"].to_numpy()


def hour_of(day: str, hour: int = 0, start: int = 2014) -> int:
    """The position of an hour of a date in a run from 1 January of `start`."""
    return (pd.Timestamp(day) - pd.Timestamp(f"{start}-01-01")).days * 24 + hour


class TestANodeIsToldApartByItsName:
    def test_a_fleet_node_gets_the_weeks_driving_and_a_fixed_node_the_zones_profiles(self, tmp_path):
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening()))
        out, _ = run_demand(folder, demands([("FI00", "FI00_EV_fixed", 2.0),
                                             ("FI00", "FI00_EV_fleet", 1.0)]))
        fixed, fleet = -of_node(out.main_result, "FI00_EV_fixed"), -of_node(out.main_result, "FI00_EV_fleet")
        assert fixed / fixed.sum() == pytest.approx(np.tile(evening(), 365) / (365 * evening().sum()))
        # 1 January is a holiday: it drives at noon, as a weekend day. 2 January is a
        # Thursday: it drives at 08, and at no other hour.
        assert fleet[12] > 0 and fleet[7] == 0
        day = hour_of("2014-01-02")
        assert fleet[day + 7] > 0 and fleet[day:day + 24].sum() == pytest.approx(fleet[day + 7])

    def test_a_zone_with_every_car_fixed_needs_no_week_and_no_fleet(self, tmp_path):
        # The option fixed: one node a zone, so a mixed build has fleets beside it.
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening())
                                + same_every_day("SE03", evening()))
        out, logger = run_demand(folder, demands([("FI00", "FI00_EV_fixed", 3.0),
                                                  ("SE03", "SE03_EV_fixed", 1.0),
                                                  ("SE03", "SE03_EV_fleet", 2.0)]))
        assert set(out.main_result["node"]) == {"FI00_EV_fixed", "SE03_EV_fixed", "SE03_EV_fleet"}
        assert of_node(out.main_result, "FI00_EV_fixed").sum() == pytest.approx(-3.0e6)
        assert not logger.warnings

    def test_a_row_on_another_node_of_the_grid_is_named(self, tmp_path):
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening()))
        out, logger = run_demand(folder, demands([("FI00", "FI00_EV", 5.0), ("FI00", "FI00_EV_fleet", 1.0)]))
        assert set(out.main_result["node"]) == {"FI00_EV_fleet"}
        logger.assert_logged("FI00_EV", level="warn")

    def test_a_table_without_vehicles_is_nothing_to_build_and_no_warning(self, tmp_path):
        out, logger = run_demand(write_week(tmp_path), demands([("ZZ00", "ZZ00_EV_fixed", 5.0)]))
        assert out.main_result.empty and out.nothing_to_build
        logger.assert_logged("Nothing to build", level="info")
        assert not logger.warnings


class TestTheEnergyIsTheDemandTables:
    def test_each_node_sums_to_its_twh_per_year(self, tmp_path):
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening() * 123.0))
        out, _ = run_demand(folder, demands([("FI00", "FI00_EV_fixed", 2.5),
                                             ("FI00", "FI00_EV_fleet", 0.75)]))
        assert of_node(out.main_result, "FI00_EV_fixed").sum() == pytest.approx(-2.5e6)
        assert of_node(out.main_result, "FI00_EV_fleet").sum() == pytest.approx(-0.75e6)

    def test_the_mean_year_of_several_carries_the_energy(self, tmp_path):
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening()))
        out, _ = run_demand(folder, demands([("FI00", "FI00_EV_fixed", 1.0),
                                             ("FI00", "FI00_EV_fleet", 1.0)]), start=2015, end=2016)
        for node in ("FI00_EV_fixed", "FI00_EV_fleet"):
            assert of_node(out.main_result, node).sum() == pytest.approx(-2.0e6)

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening())
                                + same_every_day("SE03", evening()))
        assert_processor_conforms(
            EV_fleet_demand, dimensions=["grid", "node", "f", "t"],
            input_folder=str(folder), country_codes=ZONES, start_year=2014,
            end_year=2016, scenario_year=2030, demand_grid="EV",
            df_annual_demands=demands([("FI00", "FI00_EV_fixed", 1.0), ("FI00", "FI00_EV_fleet", 2.0),
                                       ("SE03", "SE03_EV_fixed", 3.0)]),
        )


def fixed_of(folder, *, start=2014, end=2014, zone="FI00") -> np.ndarray:
    """A zone's fixed charging in the run, scaled to the profiles' own unit on a day
    whose profile is 1."""
    out, _ = run_demand(folder, demands([(zone, f"{zone}_EV_fixed", 1.0)]), start=start, end=end)
    return -of_node(out.main_result, f"{zone}_EV_fixed")


class TestTheFixedProfiles:
    def test_each_day_is_laid_by_its_day_type(self, tmp_path):
        rows = [profile("FI00", kind, value) for kind, value in
                zip(DAY_TYPES, (1.0, 2.0, 3.0, 4.0))]
        values = fixed_of(write_profiles(tmp_path, rows))
        unit = values[hour_of("2014-01-02")]                  # a Thursday
        for day, value in (("2014-01-01", 4.0),               # New Year's Day, a Wednesday
                           ("2014-01-04", 2.0), ("2014-01-05", 3.0),
                           ("2014-04-21", 4.0),               # Easter Monday
                           ("2014-04-22", 1.0)):
            assert values[hour_of(day, 10)] == pytest.approx(value * unit), day

    def test_holidays_are_the_climate_years_own(self, tmp_path):
        rows = [profile("FI00", kind, value) for kind, value in zip(DAY_TYPES, (1.0, 1.0, 1.0, 5.0))]
        values = fixed_of(write_profiles(tmp_path, rows), start=2014, end=2015)
        unit = values[hour_of("2014-01-02")]
        # Easter Monday falls on 21 April 2014 and on 6 April 2015.
        assert values[hour_of("2015-04-06", 10)] == pytest.approx(5 * unit)
        assert values[hour_of("2015-04-21", 10)] == pytest.approx(unit)

    def test_a_leap_day_is_the_day_its_date_is(self, tmp_path):
        rows = [profile("FI00", kind, value) for kind, value in zip(DAY_TYPES, (1.0, 2.0, 3.0, 4.0))]
        values = fixed_of(write_profiles(tmp_path, rows), start=2016, end=2016)
        assert len(values) == HOURS + 24
        unit = values[hour_of("2016-01-04", start=2016)]      # a Monday
        assert values[hour_of("2016-02-29", 10, start=2016)] == pytest.approx(unit)   # a Monday

    def test_a_month_row_wins_over_the_row_without_a_month(self, tmp_path):
        rows = same_every_day("FI00", 1.0) + [profile("FI00", "weekday", 2.0, month=7)]
        values = fixed_of(write_profiles(tmp_path, rows))
        assert values[hour_of("2014-07-01", 10)] == pytest.approx(2 * values[hour_of("2014-06-30", 10)])

    def test_a_zones_rows_of_the_builds_year_win_over_those_without_a_year(self, tmp_path):
        rows = (same_every_day("FI00", evening()[::-1], year=2040)
                + same_every_day("FI00", evening(), year=2030)
                + same_every_day("FI00", 1.0)
                + same_every_day("SE03", evening()))
        folder = write_profiles(tmp_path, rows)
        for zone in ("FI00", "SE03"):
            values = fixed_of(folder, zone=zone)
            assert values[:24] / values[:24].sum() == pytest.approx(evening() / evening().sum()), zone

    def test_a_zone_without_profiles_is_named(self, tmp_path):
        folder = write_profiles(write_week(tmp_path), same_every_day("FI00", evening()))
        out, logger = run_demand(folder, demands([("FI00", "FI00_EV_fixed", 1.0),
                                                  ("SE03", "SE03_EV_fixed", 1.0)]))
        assert set(out.main_result["node"]) == {"FI00_EV_fixed"}
        logger.assert_logged("SE03_EV_fixed", level="warn")

    def test_a_zone_without_a_day_type_is_named(self, tmp_path):
        rows = [profile("FI00", kind, 1.0) for kind in DAY_TYPES if kind != "holiday"]
        out, logger = run_demand(write_profiles(tmp_path, rows), demands([("FI00", "FI00_EV_fixed", 1.0)]))
        assert out.main_result.empty
        logger.assert_logged("no holiday profile", level="warn")

    def test_a_zone_whose_country_has_no_holidays_is_said_and_built(self, tmp_path):
        rows = [profile("XX00", kind, value) for kind, value in zip(DAY_TYPES, (1.0, 2.0, 3.0, 4.0))]
        out, logger = run_demand(write_profiles(tmp_path, rows), demands([("XX00", "XX00_EV_fixed", 1.0)]),
                                 countries=["XX00"])
        values = -of_node(out.main_result, "XX00_EV_fixed")
        assert values[hour_of("2014-01-01", 10)] == pytest.approx(values[hour_of("2014-01-02", 10)])
        logger.assert_logged("No public holidays are known", level="warn")


class TestTheWeek:
    def test_a_day_is_what_its_date_is_in_the_zones_calendar(self, tmp_path):
        out, _ = run_demand(write_week(tmp_path), demands([("FI00", "FI00_EV_fleet", 1.0)]))
        values = -of_node(out.main_result, "FI00_EV_fleet")
        for day, weekend in (("2014-01-03", False), ("2014-01-04", True),   # Friday, Saturday
                             ("2014-01-06", True),                          # Epiphany, a Monday
                             ("2014-01-07", False)):
            start = hour_of(day)
            assert (values[start + 12] > 0) == weekend and (values[start + 7] > 0) != weekend, day


def unitdata(*units) -> pd.DataFrame:
    """Each unit is (name, country, node it feeds, node it draws from)."""
    return pd.DataFrame({"unit": [u[0] for u in units], "country": [u[1] for u in units],
                         "node_output1": [u[2] for u in units], "node_input1": [u[3] for u in units]})


CHARGER = ("FI00_EVfleetCharger", "FI00", "FI00_EV_fleet", "FI00_elec")


def run_availability(folder, units, *, start=2014, end=2014, countries=ZONES, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = EV_fleet_availability(
        input_folder=str(folder), country_codes=countries, start_year=start, end_year=end,
        df_unitdata=unitdata(*units), logger=logger, **extra)
    return processor.run_processor(), logger


def of_unit(result: pd.DataFrame, unit: str) -> np.ndarray:
    return result[result["unit"] == unit].sort_values("time")["value"].to_numpy()


class TestTheShareConnected:
    def test_a_fleets_charger_gets_the_weeks_connected_share(self, tmp_path):
        out, _ = run_availability(write_week(tmp_path), [CHARGER])
        values = of_unit(out.main_result, "FI00_EVfleetCharger")
        assert set(out.main_result["unit"]) == {"FI00_EVfleetCharger"}
        assert set(out.main_result["param_unit"]) == {"availability"}
        day = hour_of("2014-01-02")                            # a Thursday
        assert values[day] == pytest.approx(0.5) and values[day + 10] == pytest.approx(0.1)
        assert values[:24] == pytest.approx(0.4)               # New Year's Day
        assert values[hour_of("2014-01-04"):hour_of("2014-01-06")] == pytest.approx(0.4)

    def test_each_charger_gets_its_own_zones_holidays(self, tmp_path):
        swedish = ("SE03_EVfleetCharger", "SE03", "SE03_EV_fleet", "SE03_elec")
        out, _ = run_availability(write_week(tmp_path), [CHARGER, swedish])
        day = hour_of("2014-06-06", 10)                        # Sweden's national day, a Friday
        assert of_unit(out.main_result, "SE03_EVfleetCharger")[day] == pytest.approx(0.4)
        assert of_unit(out.main_result, "FI00_EVfleetCharger")[day] == pytest.approx(0.1)

    def test_a_unit_that_draws_from_the_fleet_gets_it_too_and_others_none(self, tmp_path):
        units = [CHARGER, ("FI00_EVfleetV2G", "FI00", "FI00_elec", "FI00_EV_fleet"),
                 ("FI00_EVcharger", "FI00", "FI00_EV_fixed", "FI00_elec"),
                 ("FI00_BatteryCharger", "FI00", "FI00_battery", "FI00_elec"),
                 ("ZZ00_EVfleetCharger", "ZZ00", "ZZ00_EV_fleet", "ZZ00_elec")]
        out, _ = run_availability(write_week(tmp_path), units)
        assert set(out.main_result["unit"]) == {"FI00_EVfleetCharger", "FI00_EVfleetV2G"}

    def test_the_workbook_is_told_which_units_read_the_series(self, tmp_path):
        out, _ = run_availability(write_week(tmp_path), [CHARGER])
        told = out.frames["unitdata"]
        assert list(told["unit"]) == ["FI00_EVfleetCharger"]
        assert list(told["usetimeseriesavailability"]) == [1]

    def test_no_fleet_is_nothing_to_build_and_no_warning(self, tmp_path):
        out, logger = run_availability(write_week(tmp_path),
                                       [("FI00_EVcharger", "FI00", "FI00_EV", "FI00_elec")])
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
            input_folder=str(write_week(tmp_path)), country_codes=["FI00"], start_year=2014,
            end_year=2016, df_unitdata=unitdata(CHARGER),
        )
