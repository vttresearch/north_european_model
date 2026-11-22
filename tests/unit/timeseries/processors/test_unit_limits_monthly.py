"""Unit availability and minimum generation by month, from a table of shares.

The table says, per zone, unit type and month, what share of a unit's capacity is
available and what share of the available capacity must run. Four things can go
quietly wrong:

- a month's value has to hold from its first hour to its last, in every climate
  year, leap days included, or a season moves by a day;
- a row has to reach every unit of its type in its zone, whatever the unit's name;
- the workbook has to be told which units got an availability series, or Backbone
  never looks at it;
- a minimum has to be written from the availability, in MW, or it can stand above
  what the unit can make.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.timeseries.processors.unit_limits_monthly import unit_limits_monthly
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms


def write_table(folder: Path, pairs: dict, year=None) -> Path:
    """`pairs` is {(zone, unittype): (availability, must_run)}, each a number or 12 values."""
    rows = []
    for (zone, unittype), (availability, must_run) in pairs.items():
        for month in range(1, 13):
            rows.append({"year": year, "zone": zone, "unittype": unittype, "month": month,
                         "availability": availability[month - 1] if isinstance(availability, list) else availability,
                         "must_run": must_run[month - 1] if isinstance(must_run, list) else must_run,
                         "source": "a test"})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / unit_limits_monthly.LIMITS_FILE
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)
    return folder


def unitdata(*units, capacity_column="capacity") -> pd.DataFrame:
    """Each unit is (name, country, unittype, MW). The source stage names the first
    output's capacity `capacity`, as normalize_dataframe renames it."""
    return pd.DataFrame({
        "unit": [u[0] for u in units], "country": [u[1] for u in units], "unittype": [u[2] for u in units],
        "grid_output1": "elec", "node_output1": [f"{u[1]}_elec" for u in units],
        capacity_column: pd.array([u[3] for u in units], dtype="Float64"),
    })


NUCLEAR = ("XX00_nuclear", "XX00", "nuclear", 1000.0)


def run(folder, limit="availability", *, units=(NUCLEAR,), codes=("XX00",), start=2014, end=2014,
        year=2030, logger=None):
    logger = logger or FakeLogger()
    processor = unit_limits_monthly(
        input_folder=str(folder), country_codes=list(codes), start_year=start, end_year=end,
        scenario_year=year, df_unitdata=unitdata(*units), limit=limit, logger=logger)
    return processor.process(), processor, logger


def of(result, unit="XX00_nuclear"):
    return result[result["unit"] == unit].set_index("time")["value"]


MONTHLY = [0.95, 0.95, 0.95, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.95]


class TestAvailability:
    def test_a_month_holds_from_its_first_hour_to_its_last(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (MONTHLY, 0.0)})
        series = of(run(tmp_path)[0])
        assert series[pd.Timestamp("2014-03-31 23:00")] == 0.95
        assert series[pd.Timestamp("2014-04-01 00:00")] == 0.80
        assert series[pd.Timestamp("2014-11-30 23:00")] == 0.80
        assert series[pd.Timestamp("2014-12-01 00:00")] == 0.95
        assert len(series) == 8760

    def test_every_climate_year_is_the_same_leap_days_included(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (MONTHLY, 0.0)})
        series = of(run(tmp_path, start=2015, end=2016)[0])
        assert len(series) == 8760 + 8784
        assert series[pd.Timestamp("2016-02-29 12:00")] == 0.95
        assert series[pd.Timestamp("2016-04-01 00:00")] == 0.80
        assert series[pd.Timestamp("2015-07-01 00:00")] == series[pd.Timestamp("2016-07-01 00:00")]

    def test_a_row_reaches_every_unit_of_its_type_in_its_zone(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (0.9, 0.0)})
        units = (NUCLEAR, ("XX00_old_nuclear", "XX00", "nuclear", 500.0), ("XX00_gasNew", "XX00", "gasNew", 300.0))
        result, _, _ = run(tmp_path, units=units)
        assert set(result["unit"]) == {"XX00_nuclear", "XX00_old_nuclear"}
        assert set(result["param_unit"]) == {"availability"} and (result["value"] == 0.9).all()

    def test_the_workbook_is_told_which_units_have_a_series(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (0.9, 0.0)})
        _, processor, _ = run(tmp_path, units=(NUCLEAR, ("XX00_gasNew", "XX00", "gasNew", 300.0)))
        told = processor.frames["unitdata"]
        assert told["unit"].tolist() == ["XX00_nuclear"] and (told["usetimeseriesavailability"] == 1).all()

    def test_a_row_for_the_build_year_wins_over_a_row_for_every_year(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (0.7, 0.0)})
        write_table(tmp_path, {("XX00", "nuclear"): (0.9, 0.0)}, year=2030)
        write_table(tmp_path, {("XX00", "nuclear"): (0.5, 0.0)}, year=2040)
        assert (of(run(tmp_path, year=2030)[0]) == 0.9).all()
        assert (of(run(tmp_path, year=2035)[0]) == 0.7).all()


class TestMinimum:
    def test_must_run_of_the_available_capacity_in_mw(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (MONTHLY, 0.5)})
        result, processor, _ = run(tmp_path, "minGen")
        series = of(result)
        assert series[pd.Timestamp("2014-01-15 00:00")] == pytest.approx(0.5 * 0.95 * 1000.0)
        assert series[pd.Timestamp("2014-07-15 00:00")] == pytest.approx(0.5 * 0.80 * 1000.0)
        assert set(zip(result["grid"], result["node"], result["input_output"], result["param_gnu"])) == {
            ("elec", "XX00_elec", "output", "minGen")}
        assert "unitdata" not in processor.frames

    def test_a_capacity_that_keeps_its_suffix_is_read_too(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (1.0, 0.5)})
        processor = unit_limits_monthly(
            input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2014,
            scenario_year=2030, df_unitdata=unitdata(NUCLEAR, capacity_column="capacity_output1"),
            limit="minGen", logger=FakeLogger())
        assert (of(processor.process()) == 500.0).all()

    def test_a_minimum_is_rounded_down_so_the_runner_cannot_lift_it_over_its_maximum(self, tmp_path):
        # 0.7398 x 2963 MW is 2192.0274 MW; to the nearest 0.01 that is 2192.03, above it.
        write_table(tmp_path, {("XX00", "nuclear"): (0.7398, 1.0)})
        processor = unit_limits_monthly(
            input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2014,
            scenario_year=2030, df_unitdata=unitdata(("XX00_nuclear", "XX00", "nuclear", 2963.0)),
            limit="minGen", rounding_precision=2, logger=FakeLogger())
        written = of(processor.process()).round(2)    # as the runner rounds it
        assert set(written) == {2192.02}
        assert written.max() <= 0.7398 * 2963.0

    def test_a_minimum_by_month(self, tmp_path):
        must_run = [0.6] * 3 + [0.0] * 8 + [0.6]
        write_table(tmp_path, {("XX00", "nuclear"): (1.0, must_run)})
        series = of(run(tmp_path, "minGen")[0])
        assert series[pd.Timestamp("2014-02-01 00:00")] == pytest.approx(600.0)
        assert series[pd.Timestamp("2014-08-01 00:00")] == 0.0

    def test_no_must_run_is_no_series_and_nothing_said(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (0.9, 0.0)})
        result, processor, logger = run(tmp_path, "minGen")
        assert result.empty and processor.nothing_to_build and not logger.warnings

    def test_a_unit_without_a_capacity_is_named(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (0.9, 0.5)})
        result, _, logger = run(tmp_path, "minGen", units=(("XX00_nuclear", "XX00", "nuclear", None),))
        assert result.empty
        logger.assert_logged("XX00_nuclear: no capacity, grid or node", level="warn")


class TestWhatIsSaid:
    def test_months_missing_are_named(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): ([0.9] * 11 + [None], 0.0)})
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("XX00 nuclear: the table does not hold its availability for all 12 months",
                             level="warn")

    @pytest.mark.parametrize("availability, must_run, limit, words", [
        (1.2, 0.0, "availability", "an availability outside 0 to 1"),
        (0.9, 1.5, "minGen", "a must-run missing in a month or outside 0 to 1"),
    ])
    def test_shares_outside_zero_to_one_are_refused(self, tmp_path, availability, must_run, limit, words):
        write_table(tmp_path, {("XX00", "nuclear"): (availability, must_run)})
        result, _, logger = run(tmp_path, limit)
        assert result.empty
        logger.assert_logged(words, level="warn")

    def test_a_unit_type_the_zone_does_not_have_is_passed_over(self, tmp_path):
        write_table(tmp_path, {("XX00", "nuclear"): (0.9, 0.0), ("XX00", "coalOld"): (0.8, 0.0),
                               ("YY00", "nuclear"): (0.9, 0.0)})
        result, _, logger = run(tmp_path)
        assert set(result["unit"]) == {"XX00_nuclear"} and not logger.warnings

    def test_a_table_for_other_countries_is_nothing_to_build(self, tmp_path):
        write_table(tmp_path, {("YY00", "nuclear"): (0.9, 0.0)})
        result, processor, logger = run(tmp_path)
        assert result.empty and processor.nothing_to_build and not logger.warnings

    def test_no_table_is_said(self, tmp_path):
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("is not there. No availability series are built", level="warn")

    def test_an_unknown_limit_stops_the_processor(self, tmp_path):
        with pytest.raises(ValueError, match="limit must be one of"):
            run(tmp_path, "maximum")


@pytest.mark.parametrize("limit, dimensions", [
    ("availability", ["unit", "param_unit", "f", "t"]),
    ("minGen", ["grid", "node", "unit", "input_output", "param_gnu", "f", "t"]),
])
def test_the_output_meets_the_processor_contract(tmp_path, limit, dimensions):
    write_table(tmp_path, {("XX00", "nuclear"): (MONTHLY, 0.5)})
    assert_processor_conforms(
        unit_limits_monthly, dimensions=dimensions,
        input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2015,
        scenario_year=2030, df_unitdata=unitdata(NUCLEAR), limit=limit, logger=FakeLogger())
