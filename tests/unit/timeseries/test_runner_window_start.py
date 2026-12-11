"""The window's first day reaches a processor that asks for it, and no other.

A processor returns every hour of the climate years and never sees the window, so
`bb_timeseries_start` is handed over only on request (`reads_window_start`): a new
kwarg would change the cache record of every processor and rerun them all.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.timeseries.timeseries_processor import ProcessorRunner
from tests._common.fixtures import FakeLogger

PROCESSORS = Path("src/timeseries/processors")


def prepared(name: str, tmp_path: Path) -> dict:
    pipeline = SimpleNamespace(
        df_nodedata=pd.DataFrame({"node": ["XX00_reservoir"], "upwardLimit": [1000.0]}),
        df_userconstraintdata=pd.DataFrame({"group": ["g"], "1st dimension": ["-"],
                                            "2nd dimension": ["-"], "parameter": ["eq"],
                                            "value": [1]}),
    )
    runner = ProcessorRunner(
        processor_spec={"name": name, "human_name": name, "file": str(PROCESSORS / f"{name}.py"),
                        "spec": {"input_sub_folder": "nowhere/"}},
        config={"country_codes": ["XX00"], "start_year": 2014, "end_year": 2014,
                "exclude_nodes": [], "bb_timeseries_start": "06-01",
                "bb_timeseries_length": 30},
        input_folder=tmp_path, output_folder=tmp_path, cache_manager=None,
        source_data_pipeline=pipeline, logger=FakeLogger(), scenario_year=2030)
    ready, failure = runner._prepare()
    assert failure is None, failure
    return ready.kwargs


def test_a_processor_that_asks_gets_the_first_day(tmp_path):
    assert prepared("hydro_storage_limits_shares", tmp_path)["window_start"] == "06-01"


def test_a_processor_that_does_not_ask_gets_nothing_new(tmp_path):
    assert "window_start" not in prepared("hydro_inflow_PECD42", tmp_path)
