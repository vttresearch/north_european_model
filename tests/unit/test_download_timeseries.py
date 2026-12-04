"""Downloading the Copernicus folders a build reads, and the build's question before it does.

A download is long, so nothing is fetched without a yes, and an automated run must never stop
at a question forever. What can go wrong without a sound:

- a build that downloads unasked, or waits at a prompt with no one to answer;
- a request for a year under a file version the store no longer serves, which it refuses;
- a request that costs more than the store allows;
- a downloaded file laid over the one a folder already has.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

import build_input_data
import download_timeseries as dt
from src.timeseries import climate_sources as cs
from src.utils import ask_yes_no


class FakeClient:
    """The store's form: which years each file version offers."""

    def __init__(self, offered: dict):
        self.offered = offered
        self.calls = []

    def apply_constraints(self, dataset, request):
        self.calls.append(request)
        if "file_version" in request:
            return {"year": [str(y) for y in self.offered.get(request["file_version"][0], [])]}
        years = {int(y) for y in request.get("year", [])}
        return {"file_version": [v for v, ys in self.offered.items() if years & set(ys)]}


def need(variables=("population_weighted_temperature",), missing=(2020, 2021, 2022), technology=None):
    entry = cs.RegistryEntry("PECD42-temperature-populationWeighted", tuple(variables), technology, "szon", 0, "t")
    return cs.FolderNeed(Path("x"), entry, cs.parse_climate_source("ERA5"), tuple(missing), tuple(missing), ())


class TestRequests:
    def test_a_year_goes_under_the_version_that_offers_it(self):
        client = FakeClient({"fv1": range(2022, 2027), "fv2": range(1950, 2022)})
        requests, left = dt.requests_of(need(), client, "pecd")
        assert left == []
        assert [(r["file_version"], r["year"]) for r in requests] == [
            (["fv2"], ["2020", "2021"]), (["fv1"], ["2022"])]

    def test_a_year_no_version_offers_is_left(self):
        requests, left = dt.requests_of(need(missing=(2030,)), FakeClient({"fv1": [2020]}), "pecd")
        assert requests == [] and left == [2030]

    def test_a_request_costs_at_most_what_the_store_allows(self):
        years = tuple(range(2015, 2101))
        hydro = need(variables=("a", "b", "c", "d"), missing=years)
        requests, _ = dt.requests_of(hydro, FakeClient({"fv1": years}), "pecd")
        assert all(len(r["year"]) * 4 <= dt.MAX_COST for r in requests)
        assert sum(len(r["year"]) for r in requests) == len(years)

    def test_wind_takes_resource_grade_b_and_its_technology(self):
        wind = need(variables=("wind_power_onshore_capacity_factor",), technology="34")
        request = dt.base_request(wind)
        assert request["technology"] == ["34"] and request["energy_scenario"] == ["resource_grade_b"]
        assert "energy_scenario" not in dt.base_request(need())


class TestSettle:
    NAME = "H_E_E_T_HRI_0_P_S_S201312300000_E201412220000_N_T_07d_C_n_o_NA_NA---_N_S_P_f.csv"

    def test_a_file_the_folder_has_is_kept(self, tmp_path):
        staging, folder = tmp_path / "s", tmp_path / "f"
        staging.mkdir()
        folder.mkdir()
        (folder / self.NAME).write_text("old")
        (staging / self.NAME).write_text("new")
        moved, faults = dt.settle(staging, folder)
        assert moved == [] and (folder / self.NAME).read_text() == "old"

    def test_a_new_file_is_moved_in(self, tmp_path):
        staging, folder = tmp_path / "s", tmp_path / "f"
        staging.mkdir()
        (staging / self.NAME).write_text("new")
        moved, faults = dt.settle(staging, folder)
        assert moved == [self.NAME] and faults == [] and (folder / self.NAME).read_text() == "new"

    def test_an_hourly_file_short_of_its_year_is_dropped(self, tmp_path):
        staging, folder = tmp_path / "s", tmp_path / "f"
        staging.mkdir()
        name = "H_E_E_T_W_N_P_P_S201401010000_E201412312300_C_T_01h_C_n_o_34_NA---_R_P_P_f.csv"
        (staging / name).write_text("Date,XX00\n2014-01-01 00:00:00,0.1\n")
        moved, faults = dt.settle(staging, folder)
        assert moved == [] and "1 rows, not the 8760 hours of 2014" in faults[0]


class TestAsk:
    def test_without_a_terminal_nobody_is_asked(self):
        out = io.StringIO()
        assert ask_yes_no("Download?", timeout=1, stdin=io.StringIO("y\n"), out=out) is None
        assert out.getvalue() == ""


class TestTheBuildAsksFirst:
    @pytest.fixture
    def missing(self, monkeypatch):
        lacking = need()
        monkeypatch.setattr(cs, "folder_needs", lambda input_folder, config: [lacking])
        fetched = []
        monkeypatch.setattr(dt, "download", lambda needs, input_folder: fetched.append(needs) or 0)
        return fetched

    def test_without_a_terminal_nothing_is_fetched_and_the_build_stops(self, missing, monkeypatch, capsys):
        monkeypatch.setattr(build_input_data, "ask_yes_no", lambda *a, **k: None)
        assert not build_input_data._copernicus_folders_ready(Path("src_files"), Path("c.ini"), {}, False)
        assert missing == [] and "--download" in capsys.readouterr().out

    def test_a_no_stops_the_build(self, missing, monkeypatch):
        monkeypatch.setattr(build_input_data, "ask_yes_no", lambda *a, **k: False)
        assert not build_input_data._copernicus_folders_ready(Path("src_files"), Path("c.ini"), {}, False)
        assert missing == []

    def test_a_yes_fetches(self, missing, monkeypatch):
        monkeypatch.setattr(build_input_data, "ask_yes_no", lambda *a, **k: True)
        assert build_input_data._copernicus_folders_ready(Path("src_files"), Path("c.ini"), {}, False)
        assert len(missing) == 1

    def test_download_fetches_without_asking(self, missing, monkeypatch):
        def never(*a, **k):
            raise AssertionError("asked")
        monkeypatch.setattr(build_input_data, "ask_yes_no", never)
        assert build_input_data._copernicus_folders_ready(Path("src_files"), Path("c.ini"), {}, True)
        assert len(missing) == 1

    def test_nothing_missing_asks_nothing(self, monkeypatch):
        monkeypatch.setattr(cs, "folder_needs", lambda input_folder, config: [])
        assert build_input_data._copernicus_folders_ready(Path("src_files"), Path("c.ini"), {}, False)
