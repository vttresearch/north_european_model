"""Which climate source a build stands on, and the folders that hold it.

A folder's name ends in its climate source, ERA5 or <model>-<SSP>, and a spec writes
{climate_source} there so that one line of the config moves every folder. The registry says
what a folder stem is as a Copernicus request. What can go quietly wrong:

- a misspelt source or placeholder that the build reads as a folder of that name, and so
  finds empty;
- a folder name matched to the wrong stem, when one stem starts another;
- a year counted as present from a file of another source, or a weekly file counted
  under the year before (its first week starts in December);
- a weather scenario per scenario year that misses a year.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.infrastructure import config_reader
from src.timeseries import climate_sources as cs

REGISTRY = """# a comment line
folder,variables,technology,spatial,years_before,holds
PECD42-onshore-SP277HH100,wind_power_onshore_capacity_factor,34,peon,0,onshore wind turbine
PECD42-onshore-SP277HH100-P2ON,wind_power_onshore_capacity_factor,34,p2on,0,the same in ERAA 2026's zones
PECD42-hydro-inflow,hydropower_reservoir_inflow;hydropower_run_of_river_inflow,-,szon,0,hydro inflow
PECD42-temperature-populationWeighted,population_weighted_temperature,-,szon,1,temperature
"""

#: A PECD file name, its 22 fields kept short: Windows stops a path at 260 characters.
HOURLY = "{stream}_W_N_P_P_S{year}01010000_E{year}12312300_C_T_01h_C_n_o_34_{ssp}_R_P_P_f.csv"


def registry(tmp_path) -> dict:
    (tmp_path / cs.REGISTRY_FILE).write_text(REGISTRY, encoding="utf-8")
    return cs.read_registry(tmp_path / cs.REGISTRY_FILE)


def hourly_file(folder: Path, year: int, model: str | None = None) -> Path:
    stream = f"P_C_C_{model}" if model else "H_E_E_T"
    name = HOURLY.format(stream=stream, year=year, ssp="SP245" if model else "NA---")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("Date,XX00\n", encoding="utf-8")
    return folder / name


class TestClimateSource:
    @pytest.mark.parametrize("text, name, model", [
        ("ERA5", "ERA5", None), ("era5", "ERA5", None),
        ("CMR5-SSP245", "CMR5-SSP245", "CMR5"), ("mehr-ssp585", "MEHR-SSP585", "MEHR"),
        # Written as a Python string, as the config's other values are.
        ("'CMR5-SSP245'", "CMR5-SSP245", "CMR5"),
    ])
    def test_reads_history_and_a_model_under_an_ssp(self, text, name, model):
        source = cs.parse_climate_source(text)
        assert (source.name, source.model) == (name, model)

    @pytest.mark.parametrize("text", ["CMR5", "CMR5-SSP999", "GFDL-SSP245", "ERA6", ""])
    def test_refuses_what_it_does_not_know_and_says_what_it_takes(self, text):
        with pytest.raises(ValueError, match="CMR5-SSP245"):
            cs.parse_climate_source(text)

    def test_the_years_are_the_source_s_own(self):
        assert cs.parse_climate_source("ERA5").years == cs.HISTORY_YEARS
        assert cs.parse_climate_source("ECE3-SSP126").years == cs.PROJECTION_YEARS

    def test_a_projection_s_request_names_its_model_and_scenario(self):
        fields = cs.parse_climate_source("ECE3-SSP126").request_fields()
        assert fields == {"temporal_period": ["future_projections"], "origin": ["ec_earth3"],
                          "emission_scenario": ["ssp1_2_6"]}


class TestPlaceholder:
    def test_fills_the_climate_source(self):
        source = cs.parse_climate_source("CMR5-SSP245")
        assert cs.fill_placeholder("PECD42-PV-utilityFixed-{climate_source}/", source, "x") == \
            "PECD42-PV-utilityFixed-CMR5-SSP245/"

    def test_any_other_placeholder_stops_the_build(self):
        with pytest.raises(ValueError, match="{climate_model}"):
            cs.fill_placeholder("PECD42-PV-{climate_model}/", cs.parse_climate_source("ERA5"), "x")


class TestRegistry:
    def test_a_folder_is_a_stem_and_a_source(self, tmp_path):
        entry, source = cs.match_folder("PECD42-onshore-SP277HH100-CMR5-SSP245/", registry(tmp_path))
        assert entry.technology == "34" and source.name == "CMR5-SSP245"

    def test_a_longer_stem_is_not_taken_for_a_source(self, tmp_path):
        entry, source = cs.match_folder("PECD42-onshore-SP277HH100-P2ON-ERA5", registry(tmp_path))
        assert entry.spatial == "p2on" and source.name == "ERA5"

    @pytest.mark.parametrize("name", ["PECD42-onshore-SP277HH100", "TYNDP2026-PV-fleet/",
                                      "PECD42-onshore-SP277HH100-CMR5", "PECD42-hydro-inflow-ERA5-old"])
    def test_a_folder_the_registry_does_not_know_is_none(self, tmp_path, name):
        assert cs.match_folder(name, registry(tmp_path)) is None

    def test_hydro_has_no_technology_and_several_variables(self, tmp_path):
        entry = registry(tmp_path)["PECD42-hydro-inflow"]
        assert entry.technology is None and len(entry.variables) == 2


class TestYearsPresent:
    def test_a_weekly_file_counts_for_the_year_its_weeks_are_of(self):
        name = ("H_ERA5_ECMW_T639_HRI_0000m_Pecd_SZON_S202412300000_E202512220000_NRG_TIM_07d_COM_noc_org_"
                "NA_NA---_NA---_StRnF_PECD4.2_fv1.csv")
        assert cs.file_year(cs.file_fields(name)) == 2025

    def test_only_files_of_the_source_count(self, tmp_path):
        entry = registry(tmp_path)["PECD42-onshore-SP277HH100"]
        folder = tmp_path / "f"
        hourly_file(folder, 2030)
        hourly_file(folder, 2031, model="CMR5")
        history, cmr5 = cs.parse_climate_source("ERA5"), cs.parse_climate_source("CMR5-SSP245")
        assert cs.missing_years(folder, entry, history, [2030, 2031]) == [2031]
        assert cs.missing_years(folder, entry, cmr5, [2030, 2031]) == [2030]

    def test_another_model_s_file_does_not_count(self, tmp_path):
        entry = registry(tmp_path)["PECD42-onshore-SP277HH100"]
        hourly_file(tmp_path / "f", 2030, model="MEHR")
        assert cs.missing_years(tmp_path / "f", entry, cs.parse_climate_source("CMR5-SSP245"), [2030]) == [2030]

    def test_a_year_needs_a_file_per_variable(self, tmp_path):
        entry = registry(tmp_path)["PECD42-hydro-inflow"]
        folder = tmp_path / "f"
        folder.mkdir()
        (folder / "H_E_E_T_HRI_0_P_S_S201312300000_E201412220000_N_T_07d_C_n_o_NA_NA---_N_S_P_f.csv").write_text("Date")
        assert cs.missing_years(folder, entry, cs.parse_climate_source("ERA5"), [2014]) == [2014]

    def test_temperature_needs_the_year_before_but_not_before_the_source(self, tmp_path):
        entry = registry(tmp_path)["PECD42-temperature-populationWeighted"]
        assert cs.years_needed(entry, cs.parse_climate_source("ERA5"), 1990, 1991) == [1989, 1990, 1991]
        assert cs.years_needed(entry, cs.parse_climate_source("CMR5-SSP245"), 2015, 2016) == [2015, 2016]


class TestConfig:
    INI = """[inputdata]
scenarios = ['S']
scenario_years = [2030, 2040]
country_codes = ['FI00']
output_folder_prefix = input-{{climate_source}}
{source_line}
climate_data = {years}
timeseries_specs = {{
    'wind': {{
        'processor_name': 'VRE_PECD', 'bb_parameter': 'ts_cf',
        'bb_parameter_dimensions': ['flow', 'node', 'f', 't'],
        'input_sub_folder': 'PECD42-onshore-SP277HH100-{{climate_source}}/',
        'weather_scenario': {weather},
        }},
    }}
"""

    def load(self, tmp_path, source_line="", years="2014", weather="'WS003'"):
        path = tmp_path / "c.ini"
        path.write_text(self.INI.format(source_line=source_line, years=years, weather=weather),
                        encoding="utf-8")
        return config_reader.load_config(path)

    def test_history_is_the_default(self, tmp_path):
        config = self.load(tmp_path)
        assert config["climate_source"] == "ERA5"
        assert config["timeseries_specs"]["wind"]["input_sub_folder"] == "PECD42-onshore-SP277HH100-ERA5/"
        assert config["output_folder_prefix"] == "input-ERA5"

    def test_a_projection_moves_every_folder_and_its_years(self, tmp_path):
        config = self.load(tmp_path, "climate_source = CMR5-SSP245", "2040-2041")
        assert config["timeseries_specs"]["wind"]["input_sub_folder"] == \
            "PECD42-onshore-SP277HH100-CMR5-SSP245/"
        assert (config["start_year"], config["end_year"]) == (2040, 2041)

    def test_a_year_outside_the_source_stops_the_build(self, tmp_path):
        with pytest.raises(ValueError, match="between 2015 and 2100"):
            self.load(tmp_path, "climate_source = CMR5-SSP245", "2010")
        with pytest.raises(ValueError, match="between 1980 and 2025"):
            self.load(tmp_path, "", "2030")

    def test_a_weather_scenario_a_scenario_year(self, tmp_path):
        config = self.load(tmp_path, weather="{2030: 'WS003', 2040: 'WS077'}")
        spec = config["timeseries_specs"]["wind"]
        assert config_reader.weather_scenario_of(spec, 2040) == "WS077"
        assert config_reader.weather_scenario_of({"weather_scenario": "WS003"}, 2040) == "WS003"

    def test_a_scenario_year_without_its_weather_scenario_stops_the_build(self, tmp_path):
        with pytest.raises(ValueError, match="scenario year\\(s\\) 2040"):
            self.load(tmp_path, weather="{2030: 'WS003'}")

    def test_the_folders_a_config_reads_and_lacks(self, tmp_path):
        registry(tmp_path)
        (tmp_path / "timeseries").mkdir()
        hourly_file(tmp_path / "timeseries" / "PECD42-onshore-SP277HH100-ERA5", 2014)
        config = self.load(tmp_path, years="2014-2015")
        (need,) = cs.folder_needs(tmp_path, config)
        assert need.folder.name == "PECD42-onshore-SP277HH100-ERA5"
        assert need.years == (2014, 2015) and need.missing == (2015,) and need.specs == ("wind",)


class TestAMixOfFolders:
    """`input_sub_folder` as {folder: share}: each folder filled, checked and fetched like
    one folder alone. See "A mix of turbines" in docs/vre-timeseries.html."""

    INI = """[inputdata]
scenarios = ['S']
scenario_years = [2030]
country_codes = ['FI00']
climate_data = 2014-2015
timeseries_specs = {{
    'wind': {{
        'processor_name': '{processor}', 'bb_parameter': 'ts_cf',
        'bb_parameter_dimensions': ['flow', 'node', 'f', 't'],
        'input_sub_folder': {mix},
        }},
    }}
"""
    MIX = ("{'PECD42-onshore-current-{climate_source}/': 0.5, "
           "'PECD42-onshore-SP277HH100-{climate_source}/': 0.5}")

    def load(self, tmp_path, mix=MIX, processor="VRE_PECD"):
        path = tmp_path / "c.ini"
        path.write_text(self.INI.format(mix=mix, processor=processor), encoding="utf-8")
        return config_reader.load_config(path)

    def test_each_folder_is_filled_in(self, tmp_path):
        mix = self.load(tmp_path)["timeseries_specs"]["wind"]["input_sub_folder"]
        assert mix == {"PECD42-onshore-current-ERA5/": 0.5, "PECD42-onshore-SP277HH100-ERA5/": 0.5}

    @pytest.mark.parametrize("mix, match", [
        ("{'a/': 0.5, 'b/': 0.4}", "sum to 0.9"),
        ("{'a/': 1.2, 'b/': -0.2}", "above zero"),
        ("{'a/': '0.5', 'b/': 0.5}", "above zero"),
        ("{}", "empty mix"),
        ("{'a-{climate_source}/': 0.5, 'a-ERA5/': 0.5}", "names one folder twice"),
    ])
    def test_shares_that_are_not_a_fleet_s_stop_the_build(self, tmp_path, mix, match):
        with pytest.raises(ValueError, match=match):
            self.load(tmp_path, mix=mix)

    def test_a_processor_that_reads_one_folder_stops_the_build(self, tmp_path):
        with pytest.raises(ValueError, match="only VRE_PECD reads"):
            self.load(tmp_path, processor="hydro_inflow_PECD42")

    def test_each_folder_is_one_the_config_reads_and_may_lack(self, tmp_path):
        registry(tmp_path)
        (tmp_path / "timeseries").mkdir()
        hourly_file(tmp_path / "timeseries" / "PECD42-onshore-SP277HH100-ERA5", 2014)
        config = self.load(tmp_path)
        assert set(cs.config_folders(config)) == {"PECD42-onshore-current-ERA5/", "PECD42-onshore-SP277HH100-ERA5/"}
        (need,) = cs.folder_needs(tmp_path, config)   # the registry above knows SP277HH100 only
        assert need.folder.name == "PECD42-onshore-SP277HH100-ERA5" and need.missing == (2015,)
