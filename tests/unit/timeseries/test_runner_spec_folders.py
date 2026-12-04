"""What the runner hands a processor from its spec: its own year's weather scenario, and every folder.

A spec may name a weather scenario for each scenario year, so that one config builds all of them;
the processor must see the one of the year it builds, never the dict. And a spec may name folders
beside its own, `fill_sub_folder` or `temperature_sub_folder`: each reaches the processor joined
onto the timeseries folder as `fill_folder`, `temperature_folder`. Got wrong, a build reads the
wrong year's weather or no temperature at all, and nothing in its log says so.
"""

from __future__ import annotations

import json

from tests._common.processor_contract import hourly_frame, run_fake_processor

KEYS = ("weather_scenario", "temperature_folder", "fill_folder", "temperature_sub_folder")


def seen(tmp_path, *, spec, scenario_year=None) -> dict:
    """The kwargs of KEYS the fake processor was given."""
    out = tmp_path / "kwargs.json"
    body = (f"import json\n"
            f"open(r'{out}', 'w').write(json.dumps({{k: self.kwargs.get(k) for k in {KEYS!r}}}))")
    run_fake_processor(tmp_path, hourly_frame(), body=body, spec_overrides=spec, scenario_year=scenario_year)
    return json.loads(out.read_text())


class TestWhatTheProcessorIsGiven:
    def test_a_weather_scenario_a_year_reaches_it_as_its_year_s(self, tmp_path):
        kwargs = seen(tmp_path, spec={"weather_scenario": {2030: "WS003", 2040: "WS077"}}, scenario_year=2040)
        assert kwargs["weather_scenario"] == "WS077"

    def test_one_weather_scenario_reaches_it_as_it_is(self, tmp_path):
        assert seen(tmp_path, spec={"weather_scenario": "WS003"}, scenario_year=2040)["weather_scenario"] == "WS003"

    def test_a_folder_beside_its_own_reaches_it_joined(self, tmp_path):
        kwargs = seen(tmp_path, spec={"temperature_sub_folder": "PECD42-temperature-x-ERA5/"})
        assert kwargs["temperature_folder"].replace("\\", "/").endswith("input/timeseries/PECD42-temperature-x-ERA5/")
        assert kwargs["temperature_sub_folder"] is None and kwargs["fill_folder"] is None


class TestAMixOfFolders:
    """`input_sub_folder` as {folder: share} reaches the processor as `folder_mix`, every
    folder joined like its own, and the cache watches every folder's files."""

    def test_each_folder_reaches_it_joined_with_its_share(self, tmp_path):
        out = tmp_path / "kwargs.json"
        body = (f"import json\n"
                f"open(r'{out}', 'w').write(json.dumps({{k: self.kwargs.get(k) "
                f"for k in ('folder_mix', 'input_folder')}}))")
        run_fake_processor(tmp_path, hourly_frame(), body=body,
                           spec_overrides={"input_sub_folder": {"old/": 0.25, "new/": 0.75}})
        kwargs = json.loads(out.read_text())
        mix = {path.replace("\\", "/"): share for path, share in kwargs["folder_mix"].items()}
        assert [p.rsplit("input/timeseries/", 1)[1] for p in mix] == ["old/", "new/"]
        assert list(mix.values()) == [0.25, 0.75]
        assert kwargs["input_folder"].replace("\\", "/").endswith("input/timeseries/old/")

    def test_a_spec_of_one_folder_is_given_no_mix(self, tmp_path):
        out = tmp_path / "kwargs.json"
        body = f"import json\nopen(r'{out}', 'w').write(json.dumps(self.kwargs.get('folder_mix')))"
        run_fake_processor(tmp_path, hourly_frame(), body=body,
                           spec_overrides={"input_sub_folder": "old/"})
        assert json.loads(out.read_text()) is None
