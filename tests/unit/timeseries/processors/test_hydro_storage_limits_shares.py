"""Seasonal storage level limits from a table of weekly shares.

The table says how full a storage may be at the beginning of each week, as a
share of its size. The processor multiplies by the size nodedata carries and
writes the result for every hour, and three things can go quietly wrong:

- the limit has to move in a straight line from one week to the next, and from
  week 52 on to week 1, or a year ends on a step the solver has to absorb;
- a node gets a series only when the model has it and nodedata gives it a size;
- the workbook has to be told which bounds came out as a series, or Backbone
  never looks at them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.timeseries.processors.hydro_storage_limits_shares import hydro_storage_limits_shares
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms


def write_table(folder: Path, nodes: dict) -> Path:
    """`nodes` is {(zone, grid): (floor per week, ceiling per week)}, each a number or 52 values."""
    rows = []
    for (zone, grid), (floor, ceiling) in nodes.items():
        for week in range(1, 53):
            rows.append({"zone": zone, "grid": grid, "week": week,
                         "floor": floor[week - 1] if isinstance(floor, list) else floor,
                         "ceiling": ceiling[week - 1] if isinstance(ceiling, list) else ceiling,
                         "source": "a test"})
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / hydro_storage_limits_shares.LIMITS_FILE, index=False)
    return folder


def nodedata(**sizes) -> pd.DataFrame:
    return pd.DataFrame({"node": list(sizes), "upwardLimit": list(sizes.values())})


def run(folder, *, codes=("XX00",), start=2014, end=2014, sizes=None, logger=None):
    logger = logger or FakeLogger()
    processor = hydro_storage_limits_shares(
        input_folder=str(folder), country_codes=list(codes), start_year=start, end_year=end,
        df_nodedata=nodedata(**(sizes if sizes is not None else {"XX00_reservoir": 1000.0})), logger=logger)
    return processor.process(), processor, logger


def of(result, boundary):
    return result[result["param_gnBoundaryTypes"] == boundary].set_index("time")["value"]


class TestTheSeries:
    def test_a_share_times_the_size(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        result, _, _ = run(tmp_path)
        assert (of(result, "downwardLimit") == 200.0).all() and (of(result, "upwardLimit") == 900.0).all()
        assert set(result["grid"]) == {"reservoir"} and set(result["node"]) == {"XX00_reservoir"}

    def test_a_week_begins_at_its_value_and_moves_straight_to_the_next(self, tmp_path):
        floor = [0.10 + 0.01 * week for week in range(52)]
        write_table(tmp_path, {("XX00", "reservoir"): (floor, 1.0)})
        series = of(run(tmp_path)[0], "downwardLimit")
        assert series[pd.Timestamp("2014-01-01 00:00")] == pytest.approx(100.0)
        assert series[pd.Timestamp("2014-01-08 00:00")] == pytest.approx(110.0)
        assert series[pd.Timestamp("2014-01-04 12:00")] == pytest.approx(105.0)

    def test_the_year_ends_where_it_begins(self, tmp_path):
        floor = [0.10 + 0.01 * week for week in range(52)]
        write_table(tmp_path, {("XX00", "reservoir"): (floor, 1.0)})
        series = of(run(tmp_path, start=2015, end=2016)[0], "downwardLimit")
        # Week 52 begins 357 days in, at 0.61; from there it moves to week 1's 0.10.
        assert series[pd.Timestamp("2015-12-24 00:00")] == pytest.approx(610.0)
        assert series[pd.Timestamp("2015-12-31 23:00")] == pytest.approx(100.0, abs=4.0)
        assert series[pd.Timestamp("2016-01-01 00:00")] == pytest.approx(100.0)
        assert series[pd.Timestamp("2016-12-31 23:00")] == pytest.approx(100.0)     # a leap year's last day
        assert series.diff().abs().max() < 4.0                                       # no step anywhere

    def test_a_floor_of_zero_all_year_is_no_series(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.0, 0.8)})
        result, processor, _ = run(tmp_path)
        assert set(result["param_gnBoundaryTypes"]) == {"upwardLimit"}
        assert processor.frames["boundarydata"]["param_gnboundarytypes"].tolist() == ["upwardLimit"]


class TestWhatIsBuilt:
    def test_the_workbook_is_told_which_bounds_are_series(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9), ("XX00", "psOpen"): (0.1, 0.8)})
        _, processor, _ = run(tmp_path, sizes={"XX00_reservoir": 1000.0, "XX00_psOpen": 50.0})
        told = processor.frames["boundarydata"]
        assert sorted(zip(told["node"], told["param_gnboundarytypes"])) == [
            ("XX00_psOpen", "downwardLimit"), ("XX00_psOpen", "upwardLimit"),
            ("XX00_reservoir", "downwardLimit"), ("XX00_reservoir", "upwardLimit")]
        assert (told["usetimeseries"] == 1).all() and set(told["grid"]) == {"reservoir", "psOpen"}

    def test_a_storage_the_model_does_not_have_is_passed_over(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9), ("XX00", "psOpen"): (0.1, 0.8),
                               ("YY00", "reservoir"): (0.2, 0.9)})
        result, _, logger = run(tmp_path)
        assert set(result["node"]) == {"XX00_reservoir"} and not logger.warnings

    def test_a_storage_without_a_size_is_named(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        result, _, logger = run(tmp_path, sizes={"XX00_reservoir": None})
        assert result.empty
        logger.assert_logged("No seasonal storage limits for 1 node(s) the table names -- XX00_reservoir",
                             level="warn")

    @pytest.mark.parametrize("floor, ceiling", [(0.6, 0.5), (0.2, 1.2), (-0.1, 0.9)])
    def test_shares_that_cannot_be_a_band_are_refused_for_the_node(self, tmp_path, floor, ceiling):
        write_table(tmp_path, {("XX00", "reservoir"): (floor, ceiling)})
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("a share outside 0 to 1 or a floor above its ceiling", level="warn")

    def test_no_table_is_said(self, tmp_path):
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("is not there. No seasonal storage limits are built", level="warn")

    def test_a_table_for_other_countries_is_nothing_to_build(self, tmp_path):
        write_table(tmp_path, {("YY00", "reservoir"): (0.2, 0.9)})
        result, processor, logger = run(tmp_path)
        assert result.empty and processor.nothing_to_build and not logger.warnings


def test_the_output_meets_the_processor_contract(tmp_path):
    write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
    assert_processor_conforms(
        hydro_storage_limits_shares, dimensions=["grid", "node", "param_gnBoundaryTypes", "f", "t"],
        input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2015,
        df_nodedata=nodedata(XX00_reservoir=1000.0), logger=FakeLogger())
