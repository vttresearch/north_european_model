"""Hydro inflow from PECD 4.2, as Copernicus serves it.

One file is one series and one year: a week's energy per zone, a row a week from
the Monday on or before 1 January. The processor's part is to lay those weeks on
the model's hours without changing them, and each piece has a way to go quietly
wrong:

- an hour takes a 168th of the week it lies in, and the year's last days, which
  belong to the next file's first week, must not come out empty;
- run-of-river and pondage are one grid here, and a folded zone is the sum of its
  source zones;
- a weather scenario is one projected year of one climate model, read by a table,
  and written under every climate year of the config;
- a projection's folder is read on the calendar as history is, and a folder of
  two climate sources is refused;
- only the nodes the model has are built, and nothing is repaired: a zero week
  is the source's own value;
- a zone's factor, where the spec gives one, is the only change to a value: it
  multiplies every series of the zone as the files name it, before folding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.infrastructure.config_reader import _validate_spec_zone_factors
from src.timeseries.processors.base_processor import SourceDataError
from src.timeseries.processors.hydro_inflow_PECD42 import hydro_inflow_PECD42
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HEADER = "# General\n## Title\n### Hydropower Inflow\n## Unit\n### {unit}\n## URL\n### https://example.org\n#\n"


def monday_of(year: int) -> pd.Timestamp:
    """The Monday on or before the year's 1 January: where its file begins."""
    first = pd.Timestamp(f"{year}-01-01")
    return first - pd.Timedelta(first.dayofweek, unit="D")


def weeks_of(year: int) -> pd.DatetimeIndex:
    """The Mondays a year's file has a row for: up to the last one before the next file's first."""
    return pd.date_range(monday_of(year), monday_of(year + 1) - pd.Timedelta(7, unit="D"), freq="7D")


def write_year(folder: Path, year: int, series: str, zones: dict, *, model: str | None = None,
               unit: str = "MWh") -> Path:
    """Write one Copernicus file: `zones` is {zone: value per week, a number or a list}."""
    weeks = weeks_of(year)
    start, end = weeks[0], weeks[-1]
    frame = pd.DataFrame({"Date": weeks.strftime("%Y-%m-%d")})
    for zone, values in zones.items():
        frame[zone] = values
    stream = f"P_CMI6_CMCC_{model}" if model else "H_ERA5_ECMW_T639"
    scenario = "SP245" if model else "NA---"
    name = (f"{stream}_{series}_0000m_Pecd_SZON_S{start:%Y%m%d}0000_E{end:%Y%m%d}0000_NRG_TIM_07d_NA-_noc_org_"
            f"NA_{scenario}_NA---_StRnF_PECD4.2_fv1.csv")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(HEADER.format(unit=unit) + frame.to_csv(index=False, lineterminator="\n"))
    return folder / name


def nodedata(*nodes) -> pd.DataFrame:
    return pd.DataFrame({"node": list(nodes)})


def run(folder, *, codes=("XX00",), start=2014, end=2014, nodes=("XX00_reservoir",), logger=None, **extra):
    logger = logger or FakeLogger()
    processor = hydro_inflow_PECD42(input_folder=str(folder), country_codes=list(codes), start_year=start,
                                    end_year=end, df_nodedata=nodedata(*nodes), logger=logger, **extra)
    return processor.process(), logger


class TestHistory:
    def test_an_hour_takes_a_168th_of_its_week(self, tmp_path):
        weeks = len(weeks_of(2014))
        write_year(tmp_path, 2014, "HRI", {"XX00": [168.0 * (w + 1) for w in range(weeks)]})
        result, _ = run(tmp_path)
        series = result.set_index("time")["value"]
        # 1 January 2014 is a Wednesday, in the week that began on 30 December 2013.
        assert series[pd.Timestamp("2014-01-01 00:00")] == 1.0
        assert series[pd.Timestamp("2014-01-05 23:00")] == 1.0
        assert series[pd.Timestamp("2014-01-06 00:00")] == 2.0
        assert len(series) == 8760 and not series.isna().any()

    def test_the_years_last_days_take_the_next_files_first_week(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        write_year(tmp_path, 2015, "HRI", {"XX00": 336.0})
        result, _ = run(tmp_path)
        series = result.set_index("time")["value"]
        # The 2015 file begins on Monday 29 December 2014.
        assert series[pd.Timestamp("2014-12-28 23:00")] == 1.0
        assert series[pd.Timestamp("2014-12-29 00:00")] == 2.0

    def test_without_the_next_file_they_take_the_last_week(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        result, _ = run(tmp_path)
        assert result.set_index("time")["value"][pd.Timestamp("2014-12-31 23:00")] == 1.0

    def test_a_climate_year_without_a_file_is_said(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        result, logger = run(tmp_path, start=2014, end=2016)
        assert result[result["time"].dt.year == 2016]["value"].isna().all()
        logger.assert_logged("no inflow file for 1 climate year(s) -- 2016", level="warn")

    def test_river_and_pondage_are_one_grid(self, tmp_path):
        write_year(tmp_path, 2014, "HRR", {"XX00": 168.0})
        write_year(tmp_path, 2014, "HPI", {"XX00": 84.0})
        result, _ = run(tmp_path, nodes=("XX00_ror",))
        assert set(result["grid"]) == {"ror"} and (result["value"] == 1.5).all()

    def test_open_loop_water_goes_to_the_open_loop_node(self, tmp_path):
        write_year(tmp_path, 2014, "HOL", {"XX00": 168.0})
        result, _ = run(tmp_path, nodes=("XX00_psOpen", "XX00_psClosed"))
        assert set(result["node"]) == {"XX00_psOpen"}

    def test_a_folded_zone_is_the_sum_of_its_sources(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"AA01": 168.0, "AA02": 336.0, "XX00": 504.0})
        result, _ = run(tmp_path, codes=("AA00",), nodes=("AA00_reservoir",),
                        zone_folding={"AA00": ["AA01", "AA02"]})
        assert (result["value"] == 3.0).all()

    def test_a_zero_week_is_the_sources_value(self, tmp_path):
        weeks = len(weeks_of(2014))
        write_year(tmp_path, 2014, "HRI", {"XX00": [0.0] * 5 + [168.0] * (weeks - 5)})
        result, logger = run(tmp_path)
        assert (result.set_index("time")["value"][:pd.Timestamp("2014-01-31")] == 0.0).any()
        assert not logger.warnings


class TestProjectionOnTheCalendar:
    def test_a_projection_s_years_are_the_climate_years(self, tmp_path):
        write_year(tmp_path, 2030, "HRI", {"XX00": 168.0}, model="CMR5")
        write_year(tmp_path, 2031, "HRI", {"XX00": 336.0}, model="CMR5")
        result, logger = run(tmp_path, start=2030, end=2031)
        series = result.set_index("time")["value"]
        assert series[pd.Timestamp("2030-06-01")] == 1.0 and series[pd.Timestamp("2031-06-01")] == 2.0
        assert len(series) == 2 * 8760 and not series.isna().any()
        logger.assert_logged("climate model CMR5 under SSP245, 2030 to 2031", level="info")

    def test_a_folder_of_two_climate_sources_is_refused(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        write_year(tmp_path, 2015, "HRI", {"XX00": 168.0}, model="CMR5")
        with pytest.raises(SourceDataError):
            run(tmp_path, start=2014, end=2015)


class TestWhatIsBuilt:
    def test_only_the_nodes_the_model_has(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0, "YY00": 168.0})
        write_year(tmp_path, 2014, "HRR", {"XX00": 168.0})
        result, logger = run(tmp_path, codes=("XX00", "YY00"), nodes=("XX00_reservoir",))
        # Run-of-river water of a zone without a river plant is not an absence to report.
        assert set(result["node"]) == {"XX00_reservoir"} and not logger.warnings

    def test_a_plant_without_water_is_named(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        _, logger = run(tmp_path, nodes=("XX00_reservoir", "XX00_ror"))
        logger.assert_logged("No inflow for 1 hydro node(s) the model has -- XX00_ror", level="warn")

    def test_no_hydro_node_is_nothing_to_build(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        logger = FakeLogger()
        processor = hydro_inflow_PECD42(input_folder=str(tmp_path), country_codes=["XX00"], start_year=2014,
                                        end_year=2014, df_nodedata=nodedata("XX00_elec"), logger=logger)
        assert processor.process().empty and processor.nothing_to_build and not logger.warnings

    def test_a_folder_without_files_is_said(self, tmp_path):
        result, logger = run(tmp_path)
        assert result.empty
        logger.assert_logged("holds no PECD 4.2 hydro inflow file", level="warn")

    def test_a_file_that_states_another_unit_is_refused(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0}, unit="GWh")
        with pytest.raises(SourceDataError):
            run(tmp_path)


class TestWeatherScenario:
    @pytest.fixture
    def folder(self, tmp_path):
        weeks = len(weeks_of(2027))
        write_year(tmp_path, 2027, "HRI", {"XX00": [168.0 * (w + 1) for w in range(weeks)]}, model="CMR5")
        write_year(tmp_path, 2027, "HRI", {"XX00": 1680.0}, model="ECE3")
        write_year(tmp_path, 2027, "HRI", {"XX00": 16800.0})               # history: never read here
        pd.DataFrame([{"target_year": 2030, "weather_scenario": "WS003", "climate_model": "CMR5", "year": 2027},
                      {"target_year": 2030, "weather_scenario": "WS011", "climate_model": "ECE3", "year": 2027},
                      {"target_year": 2030, "weather_scenario": "WS029", "climate_model": "MEHR", "year": 2033}]
                     ).to_csv(tmp_path / hydro_inflow_PECD42.SCENARIO_FILE, index=False)
        return tmp_path

    def test_the_scenarios_model_and_year_are_read(self, folder):
        result, logger = run(folder, weather_scenario="WS003", scenario_year=2030)
        series = result.set_index("time")["value"]
        # 1 January 2027 is a Friday, in the week that began on 28 December 2026.
        assert series[pd.Timestamp("2014-01-01 00:00")] == 1.0
        assert series[pd.Timestamp("2014-01-04 00:00")] == 2.0
        logger.assert_logged("weather scenario WS003, climate model CMR5, 2027: 1 node(s)", level="info")
        other, _ = run(folder, weather_scenario="WS011", scenario_year=2030)
        assert (other["value"] == 10.0).all()

    def test_every_climate_year_holds_the_same_hours(self, folder):
        result, _ = run(folder, start=2015, end=2016, weather_scenario="WS003", scenario_year=2030)
        series = result.set_index("time")["value"]
        first, second = series[series.index.year == 2015], series[series.index.year == 2016]
        assert len(first) == 8760 and len(second) == 8784
        assert np.array_equal(first.to_numpy(), second.to_numpy()[:8760])
        # A leap year takes the last day twice.
        assert np.array_equal(second.to_numpy()[-24:], second.to_numpy()[-48:-24])

    def test_a_scenario_without_its_files_is_said(self, folder):
        result, logger = run(folder, weather_scenario="WS029", scenario_year=2030)
        assert result.empty
        logger.assert_logged("no PECD 4.2 hydro inflow file of climate model MEHR for 2033", level="warn")

    def test_a_scenario_the_table_lacks_is_said(self, folder):
        result, logger = run(folder, weather_scenario="WS099", scenario_year=2030)
        assert result.empty
        logger.assert_logged("has 0 row(s) for weather scenario WS099 of 2030", level="warn")


class TestZoneFactors:
    def test_a_factor_scales_every_series_of_its_zone_and_no_other(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0, "YY00": 168.0})
        write_year(tmp_path, 2014, "HRR", {"XX00": 336.0})
        result, _ = run(tmp_path, codes=("XX00", "YY00"),
                        nodes=("XX00_reservoir", "XX00_ror", "YY00_reservoir"),
                        zone_factors={"xx00": 0.5})
        value = result.groupby("node")["value"].unique()
        assert list(value["XX00_reservoir"]) == [0.5] and list(value["XX00_ror"]) == [1.0]
        assert list(value["YY00_reservoir"]) == [1.0]

    def test_a_factor_applies_to_a_source_zone_before_it_is_folded(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"AA01": 168.0, "AA02": 336.0})
        result, _ = run(tmp_path, codes=("AA00",), nodes=("AA00_reservoir",),
                        zone_folding={"AA00": ["AA01", "AA02"]}, zone_factors={"AA01": 3.0})
        assert (result["value"] == 5.0).all()

    def test_a_weather_scenario_is_scaled_too(self, tmp_path):
        write_year(tmp_path, 2027, "HRI", {"XX00": 168.0}, model="CMR5")
        pd.DataFrame([{"target_year": 2030, "weather_scenario": "WS003", "climate_model": "CMR5",
                       "year": 2027}]).to_csv(tmp_path / hydro_inflow_PECD42.SCENARIO_FILE, index=False)
        result, logger = run(tmp_path, weather_scenario="WS003", scenario_year=2030,
                             zone_factors={"XX00": 1.25})
        assert (result["value"] == 1.25).all()
        logger.assert_logged("1 node(s), zones scaled: XX00 x1.25", level="info")

    def test_a_factor_for_a_zone_the_files_lack_is_said(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        result, logger = run(tmp_path, zone_factors={"XX00": 2.0, "ZZ00": 0.5})
        assert (result["value"] == 2.0).all()
        logger.assert_logged("zone_factors names 1 zone(s) the inflow files have no column for -- ZZ00",
                             level="warn")

    def test_without_factors_the_files_are_as_served(self, tmp_path):
        write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
        result, logger = run(tmp_path, zone_factors={})
        assert (result["value"] == 1.0).all() and "scaled" not in " ".join(logger.messages)


class TestZoneFactorsInTheConfig:
    @staticmethod
    def check(factors, processor="hydro_inflow_PECD42"):
        _validate_spec_zone_factors({"hydro inflow": {"processor_name": processor, "zone_factors": factors}})

    def test_well_formed_factors_pass(self):
        self.check({"NOS1": 0.746, "NOS3": 1.38, "NOM1": 2})
        self.check(None)

    @pytest.mark.parametrize("factors, said", [
        (["NOS1", 0.7], "must be a dict"),
        ({"NOS1": 0}, "above zero"),
        ({"NOS1": -0.5}, "above zero"),
        ({"NOS1": True}, "above zero"),
        ({"NOS1": "0.7"}, "above zero"),
        ({"NOS1": float("nan")}, "above zero"),
        ({"": 0.7}, "not a zone name"),
    ])
    def test_malformed_factors_stop_the_run_and_say_why(self, factors, said):
        with pytest.raises(ValueError, match=said):
            self.check(factors)

    def test_a_processor_that_does_not_read_them_is_refused(self):
        with pytest.raises(ValueError, match="read only by hydro_inflow_PECD42"):
            self.check({"NOS1": 0.7}, processor="VRE_PECD")


def test_the_output_meets_the_processor_contract(tmp_path):
    write_year(tmp_path, 2014, "HRI", {"XX00": 168.0})
    write_year(tmp_path, 2015, "HRI", {"XX00": 336.0})
    write_year(tmp_path, 2014, "HRR", {"XX00": 84.0})
    write_year(tmp_path, 2015, "HRR", {"XX00": 84.0})
    assert_processor_conforms(
        hydro_inflow_PECD42, dimensions=["grid", "node", "f", "t"], input_folder=str(tmp_path),
        country_codes=["XX00"], start_year=2014, end_year=2015,
        df_nodedata=nodedata("XX00_reservoir", "XX00_ror"), logger=FakeLogger())
