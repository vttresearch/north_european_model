"""Electricity demand of every climate year, from that year's temperature.

A target year's base hours move by a zone's response to the 24-hour mean temperature:
degrees under its heating threshold, or over its cooling one, against the base's own. What is
pinned here:

- a climate year as warm as the base, hour by hour, is the base;
- a colder hour adds the hour of day's coefficient for every degree under the threshold;
- day d takes the base's day d, and a leap year's 29 February the base's 28th;
- no hour falls below the zone's floor;
- the mean climate year carries the demand table's energy, as for elec_demand_TYNDP2026;
- a climate year without temperature builds nothing, and says which.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.timeseries.processors.elec_demand_fromTemperature import elec_demand_fromTemperature
from tests._common.fixtures import FakeLogger
from tests._common.processor_contract import assert_processor_conforms

HOURS = 8760
BASE_MW = 1000.0
BASE_T = 5.0


def write_response(folder: Path, *, t_heat=15.0, b_heat=10.0, floor=50.0, base=None, t_base=BASE_T):
    """The four files of one zone, XX00, whose temperature is PECD zone XX01's."""
    folder.mkdir(parents=True, exist_ok=True)
    hours = {"target_year": 2030, "hour": np.arange(1, HOURS + 1)}
    pd.DataFrame({**hours, "XX00": BASE_MW if base is None else base}).to_csv(folder / "demand_base.csv", index=False)
    pd.DataFrame({**hours, "XX00": t_base}).to_csv(folder / "temperature_base.csv", index=False)
    row = {"target_year": 2030, "zone": "XX00", "base": "WS003", "t_heat": t_heat, "t_cool": 20.0,
           "floor_mw": floor, **{f"heat_h{h:02d}": b_heat for h in range(24)},
           **{f"cool_h{h:02d}": 0.0 for h in range(24)}}
    pd.DataFrame([row]).to_csv(folder / "demand_response.csv", index=False)
    pd.DataFrame([{"target_year": 2030, "zone": "XX00", "pecd_zone": "XX01", "weight": 1.0}]).to_csv(
        folder / "temperature_zones.csv", index=False)
    return folder


def write_temperature(folder: Path, year: int, values) -> None:
    """One PECD temperature file: a comment block, then Date and a zone column. Short field values keep
    the path under Windows' 260 characters."""
    folder.mkdir(parents=True, exist_ok=True)
    stamps = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    frame = pd.DataFrame({"Date": stamps.strftime("%Y-%m-%d %H:%M:%S"), "XX01": values})
    name = f"H_E_E_T_TAW_0_P_S_S{year}01010000_E{year}12312300_I_T_01h_C_n_o_NA_NA---_N_N_P_f.csv"
    (folder / name).write_text("## Unit\n### C\n" + frame.to_csv(index=False, lineterminator="\n"))


def run(tmp_path, *, start=2014, end=2014, twh=None, logger=None):
    logger = logger or FakeLogger()
    processor = elec_demand_fromTemperature(
        input_folder=str(tmp_path / "response"), temperature_folder=str(tmp_path / "temperature"),
        country_codes=["XX00"], start_year=start, end_year=end, scenario_year=2030,
        df_annual_demands=pd.DataFrame({"country": ["XX00"], "node": ["XX00_elec"],
                                        "twh/year": [twh if twh is not None else BASE_MW * HOURS / 1e6]}),
        demand_grid="elec", logger=logger)
    return processor, logger


class TestTheResponse:
    def test_a_year_as_warm_as_the_base_is_the_base(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2014, BASE_T)
        processor, _ = run(tmp_path)
        blocks = processor.read_profiles("nothing")
        assert np.allclose(blocks["XX00"], BASE_MW)

    def test_a_colder_hour_adds_the_coefficient_for_every_degree(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2014, BASE_T - 3.0)
        processor, _ = run(tmp_path)
        blocks = processor.read_profiles("nothing")
        assert np.allclose(blocks["XX00"], BASE_MW + 10.0 * 3.0)

    def test_no_hour_falls_below_the_floor(self, tmp_path):
        write_response(tmp_path / "response", b_heat=-500.0)
        write_temperature(tmp_path / "temperature", 2014, BASE_T - 3.0)
        processor, _ = run(tmp_path)
        assert (processor.read_profiles("nothing")["XX00"] == 50.0).all()

    def test_a_leap_year_s_29_february_takes_the_base_s_28th(self, tmp_path):
        base = np.repeat(np.arange(365, dtype=float), 24)
        write_response(tmp_path / "response", base=base)
        write_temperature(tmp_path / "temperature", 2016, BASE_T)
        processor, _ = run(tmp_path, start=2016, end=2016)
        values = processor.read_profiles("nothing")["XX00"].to_numpy()
        assert len(values) == 8784
        assert values[58 * 24] == 58 and values[59 * 24] == 58 and values[60 * 24] == 59
        assert values[-1] == 364

    def test_the_year_before_starts_the_24_hour_mean(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2013, BASE_T - 24.0)
        write_temperature(tmp_path / "temperature", 2014, BASE_T)
        processor, _ = run(tmp_path)
        first = processor.read_profiles("nothing")["XX00"].to_numpy()
        # The first hour's mean holds 23 hours of the colder year before.
        assert first[0] == pytest.approx(BASE_MW + 10.0 * 23.0) and first[23] == pytest.approx(BASE_MW)


class TestTheBuild:
    def test_the_mean_year_carries_the_table_s_energy(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2014, BASE_T - 3.0)
        write_temperature(tmp_path / "temperature", 2015, BASE_T)
        processor, logger = run(tmp_path, start=2014, end=2015, twh=20.0)
        result = processor.process()
        years = result.groupby(result["time"].dt.year)["value"].sum() / -1e6
        assert years.mean() == pytest.approx(20.0) and years[2014] > years[2015]
        logger.assert_logged("moved by the temperature of 2014-2015", level="info")

    def test_it_conforms_to_the_processor_contract(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2014, BASE_T)
        assert_processor_conforms(
            elec_demand_fromTemperature, dimensions=["grid", "node", "f", "t"],
            input_folder=str(tmp_path / "response"), temperature_folder=str(tmp_path / "temperature"),
            country_codes=["XX00"], start_year=2014, end_year=2014, scenario_year=2030,
            df_annual_demands=pd.DataFrame({"country": ["XX00"], "node": ["XX00_elec"], "twh/year": [8.76]}),
            demand_grid="elec", logger=FakeLogger())

    def test_a_climate_year_without_temperature_builds_nothing_and_says_which(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2014, BASE_T)
        processor, logger = run(tmp_path, start=2014, end=2015)
        assert processor.process().empty
        logger.assert_logged("no temperature file for 1 climate year(s) -- 2015", level="warn")

    def test_a_target_year_the_folder_lacks_is_said(self, tmp_path):
        write_response(tmp_path / "response")
        write_temperature(tmp_path / "temperature", 2014, BASE_T)
        logger = FakeLogger()
        processor = elec_demand_fromTemperature(
            input_folder=str(tmp_path / "response"), temperature_folder=str(tmp_path / "temperature"),
            country_codes=["XX00"], start_year=2014, end_year=2014, scenario_year=2040,
            df_annual_demands=pd.DataFrame({"country": ["XX00"], "node": ["XX00_elec"], "twh/year": [1.0]}),
            demand_grid="elec", logger=logger)
        assert processor.process().empty
        logger.assert_logged("holds no rows for the scenario year 2040", level="warn")
