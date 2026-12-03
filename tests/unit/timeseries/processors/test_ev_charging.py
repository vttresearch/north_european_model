"""EV charging takes its yearly energy from the demand table and its hours from
TYNDP 2026's own run.

The profile file holds one block of 8760 hours per target year and weather
scenario, a column per zone, in MW of charging less what vehicles give back. The
processor does three things with it, and each has a way to go quietly wrong:

- it scales the shape to the demand table's ``twh/year``, so the energy in the
  model is the table's and not the file's;
- it counts an hour of net giving back as no charging, because the charger that
  serves the node only takes, and keeps the year's energy while doing so;
- it uses the same 8760 hours for every climate year, a leap year taking the
  last day twice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.timeseries.processors.EV_charging_TYNDP2026 import EV_charging_TYNDP2026
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HOURS = 8760


def write_profiles(folder: Path, blocks: dict) -> Path:
    """Write a profile file. `blocks` is {(target year, weather scenario): {zone: values}}."""
    frames = []
    for (year, scenario), zones in blocks.items():
        frame = pd.DataFrame(zones)
        frame.insert(0, "hour", range(1, HOURS + 1))
        frame.insert(0, "weather_scenario", scenario)
        frame.insert(0, "target_year", year)
        frames.append(frame)
    path = folder / EV_charging_TYNDP2026.PROFILE_FILE
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return folder


def daily_shape(peak_hour: int = 13) -> np.ndarray:
    """A day that repeats: charging around `peak_hour`, a little at every other hour."""
    day = np.full(24, 10.0)
    day[peak_hour - 2:peak_hour + 3] = [40.0, 80.0, 100.0, 80.0, 40.0]
    return np.tile(day, 365)


def demands(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["country", "node", "twh/year"])


def run(folder, df, *, start=2014, end=2014, scenario_year=2030, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = EV_charging_TYNDP2026(
        input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=start,
        end_year=end, scenario_year=scenario_year, df_annual_demands=df, demand_grid="EV",
        logger=logger, **extra,
    )
    return processor.run_processor().main_result, logger


class TestTheEnergyIsTheDemandTables:
    def test_a_year_sums_to_twh_per_year(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 2.5)]))
        assert result["value"].sum() == pytest.approx(-2.5e6)

    def test_the_shape_is_the_files(self, tmp_path):
        shape = daily_shape()
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": shape}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 1.0)]))
        values = -result["value"].to_numpy()
        assert values / values.sum() == pytest.approx(shape / shape.sum())

    def test_demand_is_written_negative_on_the_demand_grid(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 1.0)]))
        assert (result["value"] <= 0).all()
        assert set(result["grid"]) == {"EV"} and set(result["node"]) == {"XX00_EV"}

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape(),
                                                             "YY00": daily_shape(9)}})
        assert_processor_conforms(
            EV_charging_TYNDP2026, dimensions=["grid", "node", "f", "t"],
            input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=2014,
            end_year=2016, scenario_year=2030, demand_grid="EV",
            df_annual_demands=demands([("XX00", "XX00_EV", 1.0), ("YY00", "YY00_EV", 3.0)]),
        )


class TestGivingBackIsNoCharging:
    def test_a_negative_hour_becomes_zero_and_the_year_keeps_its_energy(self, tmp_path):
        shape = daily_shape()
        shape[::24] = -50.0  # midnight: vehicles give back more than they take
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": shape}})
        result, logger = run(folder, demands([("XX00", "XX00_EV", 4.0)]))
        values = -result["value"].to_numpy()
        assert (values[::24] == 0).all()
        assert values.sum() == pytest.approx(4.0e6)
        logger.assert_logged("count as no charging", level="info")


class TestEveryClimateYearTakesTheSameHours:
    def test_two_ordinary_years_are_the_same_year_twice(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 1.0)]), start=2014, end=2015)
        values = result["value"].to_numpy()
        assert values[:HOURS] == pytest.approx(values[HOURS:])

    def test_a_leap_year_takes_the_last_day_twice(self, tmp_path):
        shape = daily_shape()
        shape[-24:] = 7.0  # a last day unlike any other
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": shape}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 1.0)]), start=2016, end=2016)
        values = -result["value"].to_numpy()
        assert len(values) == HOURS + 24
        assert values[-24:] == pytest.approx(values[-48:-24])

    def test_the_mean_year_of_the_run_carries_twh_per_year(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 1.0)]), start=2015, end=2016)
        assert -result["value"].sum() / 2 == pytest.approx(1.0e6)


class TestWhichBlockOfTheFileIsRead:
    def test_the_scenario_year_picks_the_target_year(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape(13)},
                                           (2040, "WS077"): {"XX00": daily_shape(4)}})
        result, _ = run(folder, demands([("XX00", "XX00_EV", 1.0)]), scenario_year=2040)
        first_day = -result["value"].to_numpy()[:24]
        assert int(first_day.argmax()) == 4

    def test_a_named_weather_scenario_is_the_one_read(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape(13)},
                                           (2030, "WS029"): {"XX00": daily_shape(4)}})
        result, logger = run(folder, demands([("XX00", "XX00_EV", 1.0)]),
                             weather_scenario="WS029")
        assert int((-result["value"].to_numpy()[:24]).argmax()) == 4
        assert not logger.warnings

    def test_several_weather_scenarios_and_none_named_is_said(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape(13)},
                                           (2030, "WS029"): {"XX00": daily_shape(4)}})
        _, logger = run(folder, demands([("XX00", "XX00_EV", 1.0)]))
        logger.assert_logged("the spec names none", level="warn")

    def test_a_year_the_file_lacks_builds_nothing_and_says_how_to_get_it(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, logger = run(folder, demands([("XX00", "XX00_EV", 1.0)]), scenario_year=2040)
        assert result.empty
        logger.assert_logged("extract_ev_profiles.py --years 2040", level="warn")

    def test_a_missing_file_builds_nothing_and_names_the_script(self, tmp_path):
        result, logger = run(tmp_path, demands([("XX00", "XX00_EV", 1.0)]))
        assert result.empty
        logger.assert_logged("extract_ev_profiles.py", level="warn")


class TestWhatCannotBeBuilt:
    def test_a_zone_the_file_has_no_column_for_is_named(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, logger = run(folder, demands([("XX00", "XX00_EV", 1.0),
                                              ("YY00", "YY00_EV", 1.0)]))
        assert set(result["node"]) == {"XX00_EV"}
        logger.assert_logged("YY00_EV", level="warn")

    def test_no_demand_row_at_all_is_nothing_to_build(self, tmp_path):
        folder = write_profiles(tmp_path, {(2030, "WS003"): {"XX00": daily_shape()}})
        result, logger = run(folder, demands([("ZZ00", "ZZ00_EV", 1.0)]))
        assert result.empty
        logger.assert_logged("Nothing to build", level="warn")
