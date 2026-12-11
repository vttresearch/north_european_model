"""A built folder's record, build_info.json: what a script reading the folder finds there."""
from pathlib import Path

from src import build_info


def config(**overrides):
    base = {
        "climate_source": "ERA5", "climate_data": "1982-1983", "start_year": 1982,
        "end_year": 1983, "bb_timeseries_start": "06-01", "bb_timeseries_length": 364,
        "bb_horizon_weeks": 52, "bb_t_jump": 168, "bb_penalty": None,
        "country_codes": ["FI00"], "exclude_grids": [], "exclude_nodes": [],
        "energy_quantiles": {}, "forecast_weights": {}, "forecast_branches": {},
        "timeseries_specs": {"hydro": {"processor_name": "hydro_inflow_PECD42"}},
        "variants": {"ev-fixed": {"ev": {"all": "fixed"}}},
        "scenarios": ["NationalTrends2026"], "unitdata_files": ["a.xlsx"],
    }
    return {**base, **overrides}


def write(folder: Path, build: str = "", **overrides) -> dict:
    build_info.write(folder, config(**overrides), Path("src_files/config_x.ini"),
                     "NationalTrends2026", 2030, build, "2026-12-10 15:00:00", True, [])
    return build_info.read(folder)


class TestTheRecord:
    def test_it_names_the_first_day_and_the_window_under_their_config_names(self, tmp_path):
        info = write(tmp_path)
        assert (info["bb_timeseries_start"], info["bb_timeseries_length"]) == ("06-01", 364)
        assert (info["start_year"], info["end_year"]) == (1982, 1983)

    def test_it_says_what_built_the_folder(self, tmp_path):
        info = write(tmp_path)
        assert info["format"] == build_info.FORMAT
        assert (info["scenario"], info["year"], info["build"]) == ("NationalTrends2026", 2030, "")
        assert info["config_file"] == "config_x.ini"
        assert info["built_at"] == "2026-12-10 15:00:00"
        assert info["workflow_run_successfully"] is True and info["partial_causes"] == []

    def test_a_build_carries_its_own_variant_choice(self, tmp_path):
        assert write(tmp_path, build="ev-fixed")["variant_choice"] == {"ev": {"all": "fixed"}}
        assert write(tmp_path)["variant_choice"] == {}

    def test_settings_the_data_does_not_follow_are_left_out(self, tmp_path):
        info = write(tmp_path)
        assert "unitdata_files" not in info and "variants" not in info

    def test_a_folder_without_one_reads_as_empty(self, tmp_path):
        assert build_info.read(tmp_path) == {}
