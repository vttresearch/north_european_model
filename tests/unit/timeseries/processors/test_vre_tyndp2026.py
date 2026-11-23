"""Wind and solar from TYNDP 2026's own weather scenarios.

The file holds one block of 8760 hours per target year and weather scenario, a
column per model zone, already folded from TYNDP's nodes by the extract script.
The processor's part is small, and each piece has a way to go quietly wrong:

- it writes the block of one target year and one weather scenario, and a file
  that holds several must not be read by guessing;
- it writes the same hours for every climate year, a leap year taking the last
  day twice, so that a run looks ahead into the same weather;
- it builds a series only for a node with a unit of the flow, and says so when
  such a node has no column or an empty one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.timeseries.processors.VRE_TYNDP2026 import VRE_TYNDP2026
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HOURS = 8760


def write_factors(folder: Path, blocks: dict) -> Path:
    """Write a capacity factor file. `blocks` is {(target year, weather scenario): {zone: values}}."""
    frames = []
    for (year, scenario), zones in blocks.items():
        frame = pd.DataFrame(zones)
        frame.insert(0, "hour", range(1, HOURS + 1))
        frame.insert(0, "weather_scenario", scenario)
        frame.insert(0, "target_year", year)
        frames.append(frame)
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(folder / VRE_TYNDP2026.PROFILE_FILE, index=False)
    return folder


def ramp(low=0.1, high=0.5) -> np.ndarray:
    """A year that rises from `low` to `high`, so the first and last day differ."""
    return np.linspace(low, high, HOURS)


def unitdata(*pairs) -> pd.DataFrame:
    """(flow, node) per unit, as the merged unitdata carries them."""
    return pd.DataFrame({
        "unit": [f"{node}_{flow}" for flow, node in pairs],
        "flow": [flow for flow, _ in pairs],
        "grid_output1": ["elec"] * len(pairs),
        "node_output1": [node for _, node in pairs],
    })


def run(folder, *, codes=("XX00", "YY00"), start=2014, end=2014, scenario_year=2030,
        flow="onshore", logger=None, **extra):
    logger = logger or FakeLogger()
    processor = VRE_TYNDP2026(
        input_folder=str(folder), country_codes=list(codes), start_year=start, end_year=end,
        scenario_year=scenario_year, attached_grid="elec", custom_column_value={"flow": flow},
        logger=logger, **extra,
    )
    return processor.run_processor().main_result, logger


class TestOneWeatherScenarioIsWritten:
    def test_the_values_are_the_files(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, _ = run(folder, codes=["XX00"], weather_scenario="WS003")
        assert result["value"].to_numpy() == pytest.approx(ramp())
        assert set(result["node"]) == {"XX00_elec"} and set(result["flow"]) == {"onshore"}

    def test_the_named_scenario_of_the_scenario_year_is_read(self, tmp_path):
        folder = write_factors(tmp_path, {
            (2030, "WS003"): {"XX00": np.full(HOURS, 0.2)},
            (2030, "WS029"): {"XX00": np.full(HOURS, 0.4)},
            (2040, "WS077"): {"XX00": np.full(HOURS, 0.6)},
        })
        result, logger = run(folder, codes=["XX00"], weather_scenario="WS029")
        assert result["value"].mean() == pytest.approx(0.4)
        logger.assert_logged("weather scenario WS029", level="info")

    def test_several_scenarios_and_none_named_is_warned_about(self, tmp_path):
        folder = write_factors(tmp_path, {
            (2030, "WS003"): {"XX00": np.full(HOURS, 0.2)},
            (2030, "WS029"): {"XX00": np.full(HOURS, 0.4)},
        })
        result, logger = run(folder, codes=["XX00"])
        logger.assert_logged("the spec names none", level="warn")
        assert result["value"].mean() == pytest.approx(0.2)

    def test_a_scenario_the_file_lacks_builds_nothing(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, logger = run(folder, codes=["XX00"], weather_scenario="WS099")
        logger.assert_logged("no rows for weather scenario WS099", level="warn")
        assert result.empty

    def test_a_scenario_year_the_file_lacks_builds_nothing(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, logger = run(folder, codes=["XX00"], scenario_year=2045, weather_scenario="WS003")
        logger.assert_logged("no rows for the scenario year 2045", level="warn")
        assert result.empty

    def test_a_missing_file_is_a_warning_naming_the_script(self, tmp_path):
        result, logger = run(tmp_path, codes=["XX00"], weather_scenario="WS003")
        logger.assert_logged("extract_weather.py", level="warn")
        assert result.empty

    def test_hours_that_are_not_one_to_8760_are_refused(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        path = folder / VRE_TYNDP2026.PROFILE_FILE
        frame = pd.read_csv(path).iloc[:-24]
        frame.to_csv(path, index=False)
        result, logger = run(folder, codes=["XX00"], weather_scenario="WS003")
        logger.assert_logged("does not hold the hours 1 to 8760", level="error")
        assert result.empty


class TestEveryClimateYearGetsTheSameHours:
    def test_two_years_are_the_scenario_twice(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, _ = run(folder, codes=["XX00"], start=2014, end=2015, weather_scenario="WS003")
        values = result["value"].to_numpy()
        assert len(values) == 2 * HOURS
        assert values[:HOURS] == pytest.approx(values[HOURS:])

    def test_a_leap_year_takes_the_last_day_twice(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, _ = run(folder, codes=["XX00"], start=2016, end=2016, weather_scenario="WS003")
        values = result["value"].to_numpy()
        assert len(values) == HOURS + 24
        assert values[-24:] == pytest.approx(values[-48:-24])

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp(), "YY00": ramp(0.2, 0.3)}})
        assert_processor_conforms(
            VRE_TYNDP2026, dimensions=["flow", "node", "f", "t"],
            input_folder=str(folder), country_codes=["XX00", "YY00"], start_year=2014,
            end_year=2016, scenario_year=2030, attached_grid="elec",
            custom_column_value={"flow": "onshore"}, weather_scenario="WS003",
        )


class TestUnitdataDecidesWhatIsNeeded:
    def test_a_node_with_no_unit_of_the_flow_is_not_built_or_mentioned(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, logger = run(folder, weather_scenario="WS003",
                             df_unitdata=unitdata(("onshore", "XX00_elec"), ("PV", "YY00_elec")))
        assert set(result["node"]) == {"XX00_elec"}
        logger.assert_not_logged("YY00")

    def test_a_needed_node_with_no_column_is_named(self, tmp_path):
        folder = write_factors(tmp_path, {(2030, "WS003"): {"XX00": ramp()}})
        result, logger = run(folder, weather_scenario="WS003",
                             df_unitdata=unitdata(("onshore", "XX00_elec"), ("onshore", "YY00_elec")))
        assert set(result["node"]) == {"XX00_elec"}
        logger.assert_logged("YY00: the file has no column for it", level="warn")

    def test_a_column_empty_in_this_scenario_year_counts_as_missing(self, tmp_path):
        folder = write_factors(tmp_path, {
            (2030, "WS003"): {"XX00": ramp(), "YY00": np.full(HOURS, np.nan)},
            (2050, "WS092"): {"XX00": ramp(), "YY00": ramp()},
        })
        result, logger = run(folder, weather_scenario="WS003")
        assert set(result["node"]) == {"XX00_elec"}
        logger.assert_logged("holds no values for 2030", level="warn")

    def test_a_flow_no_unit_uses_reads_nothing(self, tmp_path):
        result, logger = run(tmp_path / "absent", weather_scenario="WS003",
                             df_unitdata=unitdata(("PV", "XX00_elec")))
        assert result.empty
        logger.assert_logged("No unit uses the 'onshore' flow", level="info")
        logger.assert_not_logged("is not there")
