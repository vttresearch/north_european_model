"""
A built input folder's own record, ``build_info.json``: what built it, and the settings
its data follows, such as the day its first hour is.

The build writes it at the end of every build, beside ``inputData.xlsx``; scripts that
read a folder read it here. A key that comes from the config keeps its name there.
docs/index.html, "Good to know", is the documentation.
"""
import json
from pathlib import Path

FILE_NAME = "build_info.json"

#: The record's layout. Raise it when a key changes meaning; adding a key does not.
FORMAT = 1

#: The config's settings a folder's data follows, under their config names.
CONFIG_KEYS = (
    "climate_source", "climate_data", "start_year", "end_year",
    "bb_timeseries_start", "bb_timeseries_length",
    "bb_horizon_weeks", "bb_t_jump", "bb_penalty",
    "country_codes", "exclude_grids", "exclude_nodes",
    "energy_quantiles", "forecast_weights", "forecast_branches",
    "timeseries_specs",
)


def write(folder: Path, config: dict, config_file: Path, scenario: str, year: int,
          build: str, built_at: str, run_successfully: bool, partial_causes: list) -> None:
    """Write the folder's record. ``build`` is '' for the build without a suffix."""
    record = {
        "format": FORMAT,
        "scenario": scenario,
        "year": year,
        "build": build,
        "config_file": Path(config_file).name,
        "built_at": built_at,
        "workflow_run_successfully": run_successfully,
        "partial_causes": list(partial_causes),
        **{key: config[key] for key in CONFIG_KEYS if key in config},
        "variant_choice": (config.get("variants") or {}).get(build, {}),
    }
    (Path(folder) / FILE_NAME).write_text(json.dumps(record, indent=4), encoding="utf-8")


def read(folder: Path) -> dict:
    """The folder's record, or {} where it has none."""
    path = Path(folder) / FILE_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
