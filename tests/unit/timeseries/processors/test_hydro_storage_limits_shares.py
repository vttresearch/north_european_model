"""Seasonal storage level limits from a table of weekly shares.

The table says how full a storage may be at the beginning of each week, as a
share of its size. The processor multiplies by the size nodedata carries and
writes the result for every hour, and three things can go quietly wrong:

- the limit has to move in a straight line from one week to the next, and from
  week 52 on to week 1, or a year ends on a step the solver has to absorb;
- a node gets a series only when the model has it and nodedata gives it a size;
- the workbook has to be told which bounds came out as a series, or Backbone
  never looks at them.

And where a storage starts and ends: the typical share of the window's first day,
or the middle of the band where nothing is measured, and an end level that is the
start level on that same day's band, so the two never come from different days.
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


def write_starts(folder: Path, zones: dict) -> Path:
    """`zones` is {zone: share per week}, a number or 52 values."""
    rows = [{"zone": zone, "week": week,
             "share": shares[week - 1] if isinstance(shares, list) else shares,
             "measured": None, "source": "a test"}
            for zone, shares in zones.items() for week in range(1, 53)]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / hydro_storage_limits_shares.START_FILE, index=False)
    return folder


def nodedata(**sizes) -> pd.DataFrame:
    return pd.DataFrame({"node": list(sizes), "upwardLimit": list(sizes.values())})


def end_pin(node: str, grid: str = "reservoir", level=None, group: str | None = None) -> list:
    """A user constraint on a storage's state at one hour; `level` None leaves it to the build."""
    group = group or f"storageEnd_{node}"
    rows = [(grid, node, "v_state", 1), ("-", "-", "eq", 1), ("t008736", "-", "timestep", 1),
            ("-", "-", "penalty", 250)]
    if level is not None:
        rows.append(("-", "-", "constant", level))
    return [{"group": group, "1st dimension": first, "2nd dimension": second,
             "parameter": parameter, "value": value} for first, second, parameter, value in rows]


def run(folder, *, codes=("XX00",), start=2014, end=2014, sizes=None, logger=None,
        window_start=None, relative=None, pins=None):
    logger = logger or FakeLogger()
    nodes = nodedata(**(sizes if sizes is not None else {"XX00_reservoir": 1000.0}))
    if relative is not None:
        nodes["relative"] = nodes["node"].map(relative)
    extra = {} if window_start is None else {"window_start": window_start}
    if pins is not None:
        extra["df_userconstraintdata"] = pd.DataFrame(pins)
    processor = hydro_storage_limits_shares(
        input_folder=str(folder), country_codes=list(codes), start_year=start, end_year=end,
        df_nodedata=nodes, logger=logger, **extra)
    return processor.process(), processor, logger


def started(processor) -> dict:
    """Node -> the start share the processor gave it."""
    told = processor.frames["boundarydata"]
    told = told[told["param_gnboundarytypes"] == "relative"]
    assert (told["useconstant"] == 1).all()
    return dict(zip(told["node"], told["constant"]))


def ended(processor) -> dict:
    """Group -> the end level the processor gave it."""
    told = processor.frames.get("userconstraintdata")
    if told is None:
        return {}
    assert (told["parameter"] == "constant").all()
    assert (told[["1st dimension", "2nd dimension", "3rd dimension", "4th dimension"]] == "-").all().all()
    return dict(zip(told["group"], told["value"]))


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
        told = processor.frames["boundarydata"]
        assert told.loc[told["usetimeseries"] == 1, "param_gnboundarytypes"].tolist() == ["upwardLimit"]


class TestWhatIsBuilt:
    def test_the_workbook_is_told_which_bounds_are_series(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9), ("XX00", "psOpen"): (0.1, 0.8)})
        _, processor, _ = run(tmp_path, sizes={"XX00_reservoir": 1000.0, "XX00_psOpen": 50.0})
        told = processor.frames["boundarydata"]
        told = told[told["param_gnboundarytypes"] != "relative"]    # the start shares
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


class TestWhereAStorageStartsAndEnds:
    def test_on_1_january_week_1_of_both_tables(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": [0.4] + [0.9] * 51})
        _, processor, _ = run(tmp_path, pins=end_pin("XX00_reservoir"))
        assert started(processor) == {"XX00_reservoir": pytest.approx(0.4)}
        # 0.2 + 0.4 x (0.9 - 0.2) of 1,000 MWh
        assert ended(processor) == {"storageEnd_XX00_reservoir": 480}

    def test_a_later_day_reads_both_tables_on_that_day(self, tmp_path):
        weeks = [0.10 + 0.01 * week for week in range(52)]
        write_table(tmp_path, {("XX00", "reservoir"): (weeks, 1.0)})
        write_starts(tmp_path, {"XX00": weeks})
        # 22 January is three weeks in: week 4 begins there.
        _, processor, _ = run(tmp_path, window_start="01-22", pins=end_pin("XX00_reservoir"))
        assert started(processor) == {"XX00_reservoir": pytest.approx(0.13)}
        assert ended(processor) == {"storageEnd_XX00_reservoir": round(1000 * (0.13 + 0.13 * 0.87))}

    def test_between_two_weeks_a_straight_line(self, tmp_path):
        weeks = [0.10 + 0.07 * (week % 2) for week in range(52)]    # 0.10, 0.17, 0.10, ...
        write_table(tmp_path, {("XX00", "reservoir"): (0.0, 1.0)})
        write_starts(tmp_path, {"XX00": weeks})
        _, processor, _ = run(tmp_path, window_start="01-04")         # three days into week 1
        assert started(processor) == {"XX00_reservoir": pytest.approx(0.13)}

    def test_the_start_is_on_the_band_the_file_holds_that_day(self, tmp_path):
        # A band laid on a leap year has 1 July a day further into its weeks than a year
        # without 29 February: the start and the end are read where the file holds the day.
        weeks = [0.10 + 0.01 * week for week in range(52)]
        write_table(tmp_path, {("XX00", "reservoir"): (weeks, [0.60 + 0.005 * week for week in range(52)])})
        write_starts(tmp_path, {"XX00": weeks})
        result, processor, _ = run(tmp_path, start=1980, end=1981, window_start="07-01",
                                   pins=end_pin("XX00_reservoir"))
        day = pd.Timestamp("1980-07-01 00:00")
        floor, ceiling = of(result, "downwardLimit")[day], of(result, "upwardLimit")[day]
        share = started(processor)["XX00_reservoir"]
        assert share == pytest.approx(0.10 + 0.01 * 182 / 7, abs=0.0005)          # 1 July 1980 is day 183
        assert ended(processor) == {"storageEnd_XX00_reservoir": round(floor + share * (ceiling - floor))}

    def test_29_february_starts_as_1_march(self, tmp_path):
        weeks = [0.01 * week for week in range(52)]
        write_table(tmp_path, {("XX00", "reservoir"): (0.0, 1.0)})
        write_starts(tmp_path, {"XX00": weeks})
        leap = started(run(tmp_path, window_start="02-29")[1])
        march = started(run(tmp_path, window_start="03-01")[1])
        assert leap == march

    def test_the_workbooks_share_wins_and_sets_the_end(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": 0.8})
        _, processor, _ = run(tmp_path, relative={"XX00_reservoir": 0.5}, pins=end_pin("XX00_reservoir"))
        assert started(processor) == {}
        assert ended(processor) == {"storageEnd_XX00_reservoir": 550}

    def test_a_level_the_workbook_gives_is_left_alone(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": 0.4})
        _, processor, _ = run(tmp_path, pins=end_pin("XX00_reservoir", level=700))
        assert started(processor) == {"XX00_reservoir": pytest.approx(0.4)}
        assert ended(processor) == {}

    def test_a_storage_that_keeps_no_water_is_not_started(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": 0.4})
        _, processor, logger = run(tmp_path, sizes={"XX00_reservoir": 1000.0, "XX00_battery": 10.0},
                                   pins=end_pin("XX00_battery", grid="battery"))
        assert set(started(processor)) == {"XX00_reservoir"}
        assert ended(processor) == {} and not logger.warnings

    def test_a_kind_the_file_is_not_about_starts_at_half_its_band(self, tmp_path):
        # A closed loop and a pond in a zone the file has: the zone's share is its
        # reservoirs' filling, not theirs.
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": 0.4})
        _, processor, logger = run(tmp_path, sizes={"XX00_reservoir": 1000.0, "XX00_psClosed": 60.0,
                                                    "XX00_ror": 30.0},
                                   pins=end_pin("XX00_psClosed", grid="psClosed"))
        assert started(processor) == {"XX00_reservoir": pytest.approx(0.4), "XX00_psClosed": 0.5,
                                      "XX00_ror": 0.5}
        assert ended(processor) == {"storageEnd_XX00_psClosed": 30}
        logger.assert_logged("1 start share(s) from 'hydro_start_shares.csv', 2 at 0.5 of the band",
                             level="info")

    def test_a_storage_without_a_band_of_its_own_starts_on_its_constant_bounds(self, tmp_path):
        # psOpen has a band in another zone, so a zone's psOpen is a storage a share is for.
        write_table(tmp_path, {("YY00", "psOpen"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": 0.4})
        _, processor, _ = run(tmp_path, sizes={"XX00_psOpen": 200.0},
                              pins=end_pin("XX00_psOpen", grid="psOpen"))
        assert started(processor) == {"XX00_psOpen": pytest.approx(0.4)}
        assert ended(processor) == {"storageEnd_XX00_psOpen": 80}

    def test_a_zone_the_file_does_not_have_starts_at_half_its_band(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        _, processor, logger = run(tmp_path, pins=end_pin("XX00_reservoir"))
        assert started(processor) == {"XX00_reservoir": 0.5}
        # 0.2 + 0.5 x (0.9 - 0.2) of 1,000 MWh, on the day's band
        assert ended(processor) == {"storageEnd_XX00_reservoir": 550}
        assert not logger.warnings

    def test_an_end_with_no_size_to_take_its_level_from_is_named(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        _, processor, logger = run(tmp_path, pins=end_pin("XX00_psOpen", grid="psOpen"))
        assert ended(processor) == {}
        logger.assert_logged("without a level, and no size in nodedata to set one from: XX00_psOpen",
                             level="warn")

    def test_a_zone_without_its_52_weeks_is_named(self, tmp_path):
        write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
        write_starts(tmp_path, {"XX00": [0.4] * 51 + [1.4]})
        _, processor, logger = run(tmp_path)
        assert started(processor) == {"XX00_reservoir": 0.5}
        logger.assert_logged("do not hold 52 weeks of shares from 0 to 1: XX00", level="warn")


def test_the_output_meets_the_processor_contract(tmp_path):
    write_table(tmp_path, {("XX00", "reservoir"): (0.2, 0.9)})
    assert_processor_conforms(
        hydro_storage_limits_shares, dimensions=["grid", "node", "param_gnBoundaryTypes", "f", "t"],
        input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2015,
        df_nodedata=nodedata(XX00_reservoir=1000.0), logger=FakeLogger())
