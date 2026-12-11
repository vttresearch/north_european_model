"""Unit availability and minimum generation by month, from two tables of shares.

The defaults say, per unit type, what share of a unit's capacity is available in each
month; the exceptions say what a zone's own is, in a year or in every year, and what
share of the available capacity must run. What can go quietly wrong:

- a month's value has to hold from its first hour to its last, in every climate
  year, leap days included, or a season moves by a day;
- a unit has to read the most particular row there is: its zone's of the build's year,
  its zone's of every year (year 1, as in the source workbooks), its type's, and a unit
  type on biofuel its class's;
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

MONTHS = [f"m{month:02d}" for month in range(1, 13)]


def twelve(values) -> list:
    return list(values) if isinstance(values, list) else [values] * 12


def append(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)


def write_defaults(folder: Path, rows: dict) -> Path:
    """`rows` is {(unittype, limit): a number or 12 values}."""
    append(folder / unit_limits_monthly.DEFAULTS_FILE,
           [{"unittype": t, "limit": limit, **dict(zip(MONTHS, twelve(v))), "source": "a test"}
            for (t, limit), v in rows.items()])
    return folder


def write_exceptions(folder: Path, rows: dict, year=1) -> Path:
    """`rows` is {(zone, unittype, limit): a number or 12 values}; `year` 1 is every year."""
    append(folder / unit_limits_monthly.EXCEPTIONS_FILE,
           [{"zone": z, "unittype": t, "year": year, "limit": limit, **dict(zip(MONTHS, twelve(v))),
             "source": "a test"} for (z, t, limit), v in rows.items()])
    return folder


def write_both(folder: Path, defaults: dict = None, exceptions: dict = None, year=1) -> Path:
    """Both files, either of them header-only when it has no rows."""
    write_defaults(folder, defaults or {})
    write_exceptions(folder, exceptions or {}, year=year)
    for name, header in ((unit_limits_monthly.DEFAULTS_FILE, ["unittype", "limit", *MONTHS]),
                         (unit_limits_monthly.EXCEPTIONS_FILE, ["zone", "unittype", "year", "limit", *MONTHS])):
        path = folder / name
        if path.read_text().strip() == "":
            pd.DataFrame(columns=header).to_csv(path, index=False)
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
        year=2030, logger=None, **extra):
    logger = logger or FakeLogger()
    processor = unit_limits_monthly(
        input_folder=str(folder), country_codes=list(codes), start_year=start, end_year=end,
        scenario_year=year, df_unitdata=unitdata(*units), limit=limit, logger=logger, **extra)
    return processor.process(), processor, logger


def of(result, unit="XX00_nuclear"):
    return result[result["unit"] == unit].set_index("time")["value"]


MONTHLY = [0.95, 0.95, 0.95, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.95]


class TestAvailability:
    def test_a_month_holds_from_its_first_hour_to_its_last(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): MONTHLY})
        series = of(run(tmp_path)[0])
        assert series[pd.Timestamp("2014-03-31 23:00")] == 0.95
        assert series[pd.Timestamp("2014-04-01 00:00")] == 0.80
        assert series[pd.Timestamp("2014-11-30 23:00")] == 0.80
        assert series[pd.Timestamp("2014-12-01 00:00")] == 0.95
        assert len(series) == 8760

    def test_every_climate_year_is_the_same_leap_days_included(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): MONTHLY})
        series = of(run(tmp_path, start=2015, end=2016)[0])
        assert len(series) == 8760 + 8784
        assert series[pd.Timestamp("2016-02-29 12:00")] == 0.95
        assert series[pd.Timestamp("2016-04-01 00:00")] == 0.80
        assert series[pd.Timestamp("2015-07-01 00:00")] == series[pd.Timestamp("2016-07-01 00:00")]

    def test_a_default_reaches_every_unit_of_its_type_in_every_zone(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9})
        units = (NUCLEAR, ("XX00_old_nuclear", "XX00", "nuclear", 500.0), ("YY00_nuclear", "YY00", "Nuclear", 800.0),
                 ("XX00_gasNew", "XX00", "gasNew", 300.0))
        result, _, _ = run(tmp_path, units=units, codes=("XX00", "YY00"))
        assert set(result["unit"]) == {"XX00_nuclear", "XX00_old_nuclear", "YY00_nuclear"}
        assert set(result["param_unit"]) == {"availability"} and (result["value"] == 0.9).all()

    def test_the_workbook_is_told_which_units_have_a_series(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9})
        _, processor, _ = run(tmp_path, units=(NUCLEAR, ("XX00_gasNew", "XX00", "gasNew", 300.0)))
        told = processor.frames["unitdata"]
        assert told["unit"].tolist() == ["XX00_nuclear"] and (told["usetimeseriesavailability"] == 1).all()

    def test_the_most_particular_row_wins(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.6},
                   {("XX00", "nuclear", "availability"): 0.7})
        write_exceptions(tmp_path, {("XX00", "nuclear", "availability"): 0.9}, year=2030)
        write_exceptions(tmp_path, {("XX00", "nuclear", "availability"): 0.5}, year=2040)
        units = (NUCLEAR, ("YY00_nuclear", "YY00", "nuclear", 800.0))
        assert (of(run(tmp_path, units=units, codes=("XX00", "YY00"), year=2030)[0]) == 0.9).all()
        assert (of(run(tmp_path, units=units, codes=("XX00", "YY00"), year=2035)[0]) == 0.7).all()
        assert (of(run(tmp_path, units=units, codes=("XX00", "YY00"), year=2035)[0], "YY00_nuclear") == 0.6).all()

    @pytest.mark.parametrize("year", [None, 2])
    def test_a_row_of_no_year_is_named_and_not_read(self, tmp_path, year):
        write_both(tmp_path, {("nuclear", "availability"): 0.6},
                   {("XX00", "nuclear", "availability"): 0.7}, year=year)
        result, _, logger = run(tmp_path)
        assert (of(result) == 0.6).all()
        logger.assert_logged("neither a scenario year nor 1, for every year, and are not read: "
                             "xx00 nuclear", level="error")

    def test_a_type_with_a_suffix_reads_its_class_unless_it_is_named(self, tmp_path):
        write_both(tmp_path, {("coalOld1", "availability"): 0.8, ("coalOld1Cofire", "availability"): 0.7})
        units = (("XX00_coalOld1Bio", "XX00", "coalOld1Bio", 100.0),
                 ("XX00_coalOld1Cofire", "XX00", "coalOld1Cofire", 100.0))
        result, _, _ = run(tmp_path, units=units, type_suffixes=["Bio", "Cofire"])
        assert (of(result, "XX00_coalOld1Bio") == 0.8).all()
        assert (of(result, "XX00_coalOld1Cofire") == 0.7).all()
        result, _, _ = run(tmp_path, units=units)
        assert set(result["unit"]) == {"XX00_coalOld1Cofire"}


class TestMinimum:
    def test_must_run_of_the_available_capacity_in_mw(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): MONTHLY}, {("XX00", "nuclear", "must_run"): 0.5})
        result, processor, _ = run(tmp_path, "minGen")
        series = of(result)
        assert series[pd.Timestamp("2014-01-15 00:00")] == pytest.approx(0.5 * 0.95 * 1000.0)
        assert series[pd.Timestamp("2014-07-15 00:00")] == pytest.approx(0.5 * 0.80 * 1000.0)
        assert set(zip(result["grid"], result["node"], result["input_output"], result["param_gnu"])) == {
            ("elec", "XX00_elec", "output", "minGen")}
        assert "unitdata" not in processor.frames

    def test_a_zones_availability_and_its_must_run_come_from_their_own_rows(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9},
                   {("XX00", "nuclear", "availability"): 0.8, ("XX00", "nuclear", "must_run"): 0.5})
        assert of(run(tmp_path, "minGen")[0]).to_numpy() == pytest.approx(400.0)

    def test_a_capacity_that_keeps_its_suffix_is_read_too(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 1.0}, {("XX00", "nuclear", "must_run"): 0.5})
        processor = unit_limits_monthly(
            input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2014,
            scenario_year=2030, df_unitdata=unitdata(NUCLEAR, capacity_column="capacity_output1"),
            limit="minGen", logger=FakeLogger())
        assert (of(processor.process()) == 500.0).all()

    def test_a_minimum_is_rounded_down_so_the_runner_cannot_lift_it_over_its_maximum(self, tmp_path):
        # 0.7398 x 2963 MW is 2192.0274 MW; to the nearest 0.01 that is 2192.03, above it.
        write_both(tmp_path, {("nuclear", "availability"): 0.7398}, {("XX00", "nuclear", "must_run"): 1.0})
        processor = unit_limits_monthly(
            input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2014,
            scenario_year=2030, df_unitdata=unitdata(("XX00_nuclear", "XX00", "nuclear", 2963.0)),
            limit="minGen", rounding_precision=2, logger=FakeLogger())
        written = of(processor.process()).round(2)    # as the runner rounds it
        assert set(written) == {2192.02}
        assert written.max() <= 0.7398 * 2963.0

    def test_a_minimum_by_month(self, tmp_path):
        must_run = [0.6] * 3 + [0.0] * 8 + [0.6]
        write_both(tmp_path, {("nuclear", "availability"): 1.0}, {("XX00", "nuclear", "must_run"): must_run})
        series = of(run(tmp_path, "minGen")[0])
        assert series[pd.Timestamp("2014-02-01 00:00")] == pytest.approx(600.0)
        assert series[pd.Timestamp("2014-08-01 00:00")] == 0.0

    def test_no_must_run_is_no_series_and_nothing_said(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9})
        result, processor, logger = run(tmp_path, "minGen")
        assert result.empty and processor.nothing_to_build and not logger.warnings

    def test_a_unit_without_a_capacity_is_named(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9}, {("XX00", "nuclear", "must_run"): 0.5})
        result, _, logger = run(tmp_path, "minGen", units=(("XX00_nuclear", "XX00", "nuclear", None),))
        assert result.empty
        logger.assert_logged("XX00_nuclear: no capacity, grid or node", level="warn")

    def test_a_must_run_without_an_availability_is_named(self, tmp_path):
        write_both(tmp_path, {}, {("XX00", "nuclear", "must_run"): 0.5})
        result, _, logger = run(tmp_path, "minGen")
        assert result.empty
        logger.assert_logged("XX00 nuclear: a must-run but no availability", level="warn")


class TestWhatIsSaid:
    def test_a_month_missing_is_named(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): [0.9] * 11 + [None]})
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("XX00 nuclear: an availability missing in a month or outside 0 to 1", level="warn")

    @pytest.mark.parametrize("availability, must_run, limit, words", [
        (1.2, 0.0, "availability", "an availability missing in a month or outside 0 to 1"),
        (0.9, 1.5, "minGen", "a must-run missing in a month or outside 0 to 1"),
    ])
    def test_shares_outside_zero_to_one_are_refused(self, tmp_path, availability, must_run, limit, words):
        write_both(tmp_path, {("nuclear", "availability"): availability},
                   {("XX00", "nuclear", "must_run"): must_run})
        result, _, logger = run(tmp_path, limit)
        assert result.empty
        logger.assert_logged(words, level="warn")

    def test_a_row_held_twice_is_named(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9},
                   {("XX00", "nuclear", "availability"): 0.8})
        write_exceptions(tmp_path, {("XX00", "nuclear", "availability"): 0.7})
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("the tables hold its availability twice", level="warn")

    def test_rows_for_types_and_zones_the_run_does_not_have_are_passed_over(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9, ("coalOld", "availability"): 0.8},
                   {("YY00", "nuclear", "must_run"): 0.5})
        result, _, logger = run(tmp_path)
        assert set(result["unit"]) == {"XX00_nuclear"} and not logger.warnings

    def test_tables_without_a_unit_of_the_run_are_nothing_to_build(self, tmp_path):
        write_both(tmp_path, {("coalOld", "availability"): 0.9})
        result, processor, logger = run(tmp_path)
        assert result.empty and processor.nothing_to_build and not logger.warnings

    def test_either_table_alone_is_enough_and_nothing_is_said(self, tmp_path):
        write_defaults(tmp_path, {("nuclear", "availability"): 0.9})
        result, _, logger = run(tmp_path)
        assert (of(result) == 0.9).all() and not logger.warnings
        (tmp_path / unit_limits_monthly.DEFAULTS_FILE).unlink()
        write_exceptions(tmp_path, {("XX00", "nuclear", "availability"): 0.8})
        result, _, logger = run(tmp_path)
        assert (of(result) == 0.8).all() and not logger.warnings

    def test_no_table_is_said(self, tmp_path):
        result, _, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("Neither unit limit table", level="warn")

    def test_a_row_with_another_limit_is_named_and_not_read(self, tmp_path):
        write_both(tmp_path, {("nuclear", "availability"): 0.9, ("nuclear", "mustrun"): 0.5})
        result, _, logger = run(tmp_path, "minGen")
        assert result.empty
        logger.assert_logged("are not read -- mustrun", level="warn")

    def test_an_unknown_limit_stops_the_processor(self, tmp_path):
        with pytest.raises(ValueError, match="limit must be one of"):
            run(tmp_path, "maximum")


@pytest.mark.parametrize("limit, dimensions", [
    ("availability", ["unit", "param_unit", "f", "t"]),
    ("minGen", ["grid", "node", "unit", "input_output", "param_gnu", "f", "t"]),
])
def test_the_output_meets_the_processor_contract(tmp_path, limit, dimensions):
    write_both(tmp_path, {("nuclear", "availability"): MONTHLY}, {("XX00", "nuclear", "must_run"): 0.5})
    assert_processor_conforms(
        unit_limits_monthly, dimensions=dimensions,
        input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014, end_year=2015,
        scenario_year=2030, df_unitdata=unitdata(NUCLEAR), limit=limit, logger=FakeLogger())
