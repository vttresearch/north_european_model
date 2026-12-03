"""Electricity demand as TYNDP 2026's own run has it in one weather scenario.

The file holds one block of 8760 hours per target year and weather scenario, a
column per model zone, in MW. Unlike the other demand processors this one does
not scale: the energy written is the file's, because a weather scenario has a
yearly demand of its own and the demand table holds the mean of three. What is
pinned here:

- the hours and the energy are the file's, written negative;
- the difference to the demand table is said, not corrected;
- one weather scenario is read, by name when the file holds several;
- every climate year gets the same hours, a leap year the last day twice;
- a zone with several demand nodes shares the zone's demand by their rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.timeseries.processors.elec_demand_TYNDP2026 import elec_demand_TYNDP2026
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HOURS = 8760


def write_demand(folder: Path, blocks: dict) -> Path:
    """Write a demand file. `blocks` is {(target year, weather scenario): {zone: values}}."""
    frames = []
    for (year, scenario), zones in blocks.items():
        frame = pd.DataFrame(zones)
        frame.insert(0, "hour", range(1, HOURS + 1))
        frame.insert(0, "weather_scenario", scenario)
        frame.insert(0, "target_year", year)
        frames.append(frame)
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(folder / elec_demand_TYNDP2026.PROFILE_FILE, index=False)
    return folder


def daily(low=800.0, high=1200.0) -> np.ndarray:
    """A day that repeats, in MW, rising a little through the year."""
    day = np.concatenate([np.full(8, low), np.full(12, high), np.full(4, low)])
    return np.tile(day, 365) + np.linspace(0.0, 50.0, HOURS)


def demands(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["country", "node", "twh/year"])


def run(folder, df, *, start=2014, end=2014, scenario_year=2030, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = elec_demand_TYNDP2026(
        input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=start,
        end_year=end, scenario_year=scenario_year, df_annual_demands=df, demand_grid="elec",
        logger=logger, **extra,
    )
    return processor.run_processor().main_result, logger


class TestTheDemandIsTheFiles:
    def test_the_hours_are_written_as_they_are_and_negative(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily()}})
        result, _ = run(folder, demands([("XX00", "XX00_elec", 5.0)]), weather_scenario="WS003")
        assert -result["value"].to_numpy() == pytest.approx(daily())
        assert set(result["grid"]) == {"elec"} and set(result["node"]) == {"XX00_elec"}

    def test_the_energy_is_not_scaled_to_the_demand_table(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily()}})
        result, logger = run(folder, demands([("XX00", "XX00_elec", 5.0)]), weather_scenario="WS003")
        assert -result["value"].sum() == pytest.approx(daily().sum())
        assert -result["value"].sum() != pytest.approx(5.0e6)
        logger.assert_logged("where the demand table has 5.0 TWh", level="info")

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily(), "YY00": daily(500.0, 700.0)}})
        assert_processor_conforms(
            elec_demand_TYNDP2026, dimensions=["grid", "node", "f", "t"],
            input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=2014,
            end_year=2016, scenario_year=2030, demand_grid="elec", weather_scenario="WS003",
            df_annual_demands=demands([("XX00", "XX00_elec", 9.0), ("YY00", "YY00_elec", 5.0)]),
        )


class TestOneWeatherScenarioIsRead:
    def test_the_named_scenario_of_the_scenario_year(self, tmp_path):
        folder = write_demand(tmp_path, {
            (2030, "WS003"): {"XX00": np.full(HOURS, 100.0)},
            (2030, "WS029"): {"XX00": np.full(HOURS, 200.0)},
            (2040, "WS077"): {"XX00": np.full(HOURS, 300.0)},
        })
        result, _ = run(folder, demands([("XX00", "XX00_elec", 1.0)]), weather_scenario="WS029")
        assert -result["value"].mean() == pytest.approx(200.0)

    def test_several_scenarios_and_none_named_is_warned_about(self, tmp_path):
        folder = write_demand(tmp_path, {
            (2030, "WS003"): {"XX00": np.full(HOURS, 100.0)},
            (2030, "WS029"): {"XX00": np.full(HOURS, 200.0)},
        })
        _, logger = run(folder, demands([("XX00", "XX00_elec", 1.0)]))
        logger.assert_logged("the spec names none", level="warn")

    def test_a_scenario_the_file_lacks_builds_nothing(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily()}})
        result, logger = run(folder, demands([("XX00", "XX00_elec", 1.0)]), weather_scenario="WS099")
        logger.assert_logged("no rows for weather scenario WS099", level="warn")
        assert result.empty

    def test_a_missing_file_is_a_warning_naming_the_script(self, tmp_path):
        result, logger = run(tmp_path, demands([("XX00", "XX00_elec", 1.0)]), weather_scenario="WS003")
        logger.assert_logged("extract_demand_profiles.py", level="warn")
        assert result.empty


class TestEveryClimateYearGetsTheSameHours:
    def test_two_years_are_the_scenario_twice(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily()}})
        result, _ = run(folder, demands([("XX00", "XX00_elec", 1.0)]), start=2014, end=2015,
                        weather_scenario="WS003")
        values = result["value"].to_numpy()
        assert len(values) == 2 * HOURS
        assert values[:HOURS] == pytest.approx(values[HOURS:])

    def test_a_leap_year_takes_the_last_day_twice(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily()}})
        result, _ = run(folder, demands([("XX00", "XX00_elec", 1.0)]), start=2016, end=2016,
                        weather_scenario="WS003")
        values = result["value"].to_numpy()
        assert len(values) == HOURS + 24
        assert values[-24:] == pytest.approx(values[-48:-24])


class TestNodesComeFromTheDemandTable:
    def test_a_zone_with_two_demand_nodes_shares_by_their_rows(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": np.full(HOURS, 1000.0)}})
        result, logger = run(
            folder, demands([("XX00", "XX00_elec", 3.0), ("XX00", "XX00_elec_b", 1.0)]),
            weather_scenario="WS003",
        )
        by_node = -result.groupby("node")["value"].mean()
        assert by_node["XX00_elec"] == pytest.approx(750.0)
        assert by_node["XX00_elec_b"] == pytest.approx(250.0)
        logger.assert_logged("share the zone's demand", level="info")

    def test_a_zone_with_no_column_is_named(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily()}})
        result, logger = run(
            folder, demands([("XX00", "XX00_elec", 1.0), ("YY00", "YY00_elec", 1.0)]),
            weather_scenario="WS003",
        )
        assert set(result["node"]) == {"XX00_elec"}
        logger.assert_logged("YY00_elec: the demand file has no column for its zone", level="warn")

    def test_a_country_with_no_demand_row_is_not_built(self, tmp_path):
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": daily(), "YY00": daily()}})
        result, _ = run(folder, demands([("XX00", "XX00_elec", 1.0)]), weather_scenario="WS003")
        assert set(result["node"]) == {"XX00_elec"}

    def test_hours_of_negative_demand_are_refused_for_that_zone(self, tmp_path):
        bad = daily()
        bad[100] = -5.0
        folder = write_demand(tmp_path, {(2030, "WS003"): {"XX00": bad}})
        result, logger = run(folder, demands([("XX00", "XX00_elec", 1.0)]), weather_scenario="WS003")
        assert result.empty
        logger.assert_logged("hours of negative demand", level="warn")
