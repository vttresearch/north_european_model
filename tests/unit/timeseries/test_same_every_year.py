"""A series that is the same every climate year is written once.

A processor that declares ``same_every_year`` is a plan, not weather. The runner
hands it the years of one window, writes its series to one GDX file without a
year in its name, and ``import_timeseries.inc`` names that file for every climate
year. No forecast branches are built from it.

docs/timeseries.html, section "Climate years and the window".
"""

import pytest

from src.GDX_exchange import read_gdx_parameter
from src.timeseries.timeseries_helpers import (
    climate_years_with_a_window,
    plan_window_years,
)
from tests._common.processor_contract import run_fake_processor


class TestTheClimateYearsWithAWindow:
    def test_a_window_of_a_year_fits_every_year(self):
        assert climate_years_with_a_window(
            2014, 2015, bb_ts_start="01-01", bb_ts_length=365) == [2014, 2015]

    def test_a_window_that_runs_past_the_data_drops_its_year(self):
        assert climate_years_with_a_window(
            2014, 2015, bb_ts_start="07-01", bb_ts_length=365) == [2014]
        assert climate_years_with_a_window(
            2014, 2015, bb_ts_start="01-01", bb_ts_length=730) == [2014]


class TestTheWindowAPlanIsWrittenOn:
    """The first window without a 29 February, so the one calendar is the common one."""

    def test_a_leap_first_year_is_passed_over(self):
        assert plan_window_years(
            [1980, 1981, 1982], bb_ts_start="01-01", bb_ts_length=365) == (1981, 1981)

    def test_a_window_is_judged_by_its_own_days_not_its_year(self):
        # Two days of January hold no 29 February, leap year or not.
        assert plan_window_years(
            [2016, 2017], bb_ts_start="01-01", bb_ts_length=2) == (2016, 2016)

    def test_a_window_over_the_year_change_names_both_years(self):
        # From July 2015 it reaches 29 February 2016; from July 2016 it does not.
        assert plan_window_years(
            [2015, 2016], bb_ts_start="07-01", bb_ts_length=365) == (2016, 2017)

    def test_where_every_window_holds_one_it_is_the_first(self):
        assert plan_window_years(
            [2016], bb_ts_start="01-01", bb_ts_length=365) == (2016, 2016)


#: A series over exactly the years the processor was handed, its value the hour of day.
BODY = (
    '_t = pd.date_range(f"{self.kwargs[\'start_year\']}-01-01", '
    'f"{self.kwargs[\'end_year\']}-12-31 23:00", freq="h")'
)
MAIN_RESULT = (
    'pd.DataFrame({"grid": "elec", "node": "FI00_elec", "time": _t, "value": 1.0 + _t.hour})'
)


def _run(tmp_path, *, same_every_year=True, **config_overrides):
    return run_fake_processor(
        tmp_path, MAIN_RESULT,
        body=BODY,
        class_body="same_every_year = True" if same_every_year else "",
        spec_overrides={"gdx_name_suffix": "plan"},
        config_overrides=config_overrides,
    )


def _handed(run) -> tuple:
    scalars = run.cache_manager.processor_input_records["FakeProcessor"]["scalars"]
    return scalars["start_year"], scalars["end_year"]


@pytest.mark.gams
class TestThroughTheRunner:
    def test_one_file_without_a_year_and_no_forecast_file(self, tmp_path):
        """The shared config has two climate years and three forecast branches."""
        run = _run(tmp_path)

        run.logger.assert_clean()
        assert [f.name for f in run.gdx_files] == ["ts_test_plan.gdx"]

    def test_the_file_holds_one_window_on_the_realized_branch(self, tmp_path):
        run = _run(tmp_path)

        records = read_gdx_parameter(str(run.gdx_files[0]), "ts_test")
        records = records.astype({"f": str, "t": str})
        assert set(records["f"]) == {"f00"}
        assert sorted(records["t"]) == [f"t{step:06d}" for step in range(1, 49)]

    def test_every_climate_year_is_pointed_at_the_one_file(self, tmp_path):
        run = _run(tmp_path)

        include = (run.output_folder / "import_timeseries.inc").read_text()
        assert "'%input_dir%/timeseries/ts_test_plan.gdx'" in include
        assert "%climateYear%" not in include

    def test_the_processor_is_handed_one_window_s_years(self, tmp_path):
        assert _handed(_run(tmp_path)) == (2014, 2014)

    def test_a_leap_first_year_is_not_the_calendar(self, tmp_path):
        run = _run(tmp_path, start_year=2016, end_year=2018, bb_timeseries_length=365)

        assert _handed(run) == (2017, 2017)
        run.logger.assert_logged("on the calendar of 2017")

    def test_without_the_declaration_every_year_has_its_file(self, tmp_path):
        run = _run(tmp_path, same_every_year=False)

        assert _handed(run) == (2014, 2015)
        assert [f.name for f in run.gdx_files] == [
            "ts_test_plan_2014.gdx", "ts_test_plan_2015.gdx", "ts_test_plan_forecasts.gdx",
        ]
