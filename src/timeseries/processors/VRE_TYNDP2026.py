import numpy as np
import pandas as pd

from src.timeseries.processors.base_TYNDP2026 import WeatherScenarioProcessor
from src.timeseries.timeseries_helpers import nodes_needing_flow


class VRE_TYNDP2026(WeatherScenarioProcessor):
    """
    Capacity factors for wind and solar from TYNDP 2026's own weather scenarios.

    TYNDP 2026 runs on projected weather: 30 weather scenarios per target year,
    of which three are run and weighted. `TYNDP2026-scenario/extract_weather.py`
    pulls those three out of the package once, already folded into the model's
    zones, into one file per technology: an hourly capacity factor per zone, for
    a target year and weather scenario. This processor writes one of those
    scenarios as `ts_cf`.

    The same hours are written for every climate year of the config. A run of one
    climate year then looks ahead into the same weather again, which is how
    TYNDP's own run sees a year: its storages end where they started.

    Reading the file, the weather scenario and the climate years are the
    family's, `base_TYNDP2026.WeatherScenarioProcessor`.
    docs/tyndp2026-weather-timeseries.html is the documentation and carries the
    reasoning: what a zone's series is made of, what a weather scenario is, and
    what a leap year gets.

    Parameters, beside the family's
    ----------
    attached_grid : str
        Suffix appended to each country code to form the node, e.g. `elec`.
    custom_column_value : dict, optional
        Written into the output columns it names; `flow` is the one used here.
    """

    #: A capacity factor is a fraction of installed capacity.
    value_range = (0.0, 1.0)
    value_sign = "non_negative"

    #: unitdata answers which nodes have a unit of this flow; see VRE_PECD.
    requires_source_data = {'unitdata': ('flow', 'node', 'node_output*')}

    PROFILE_FILE = 'capacity_factors.csv'
    reads_input_files = (PROFILE_FILE,)
    FILE_LABEL = 'capacity factor file'
    WRITTEN_BY = 'TYNDP2026-scenario/extract_weather.py'
    READ_NOTE = 'Capacity factors'

    REQUIRED = ('attached_grid',)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.custom_column_value = kwargs.get('custom_column_value') or {}
        self.df_unitdata = kwargs.get('df_unitdata')

    @property
    def flow(self) -> str:
        """The `flow` this spec writes, e.g. 'onshore'."""
        return self.custom_column_value.get('flow', '')

    def _needed_codes(self):
        """The configured country codes that have a unit of this flow, as VRE_PECD
        works them out: a series for a node with no such unit is inert."""
        needed = nodes_needing_flow(self.df_unitdata, self.flow)
        if needed is None or not self.attached_grid:
            return list(self.country_codes)
        return [code for code in self.country_codes if f"{code}_{self.attached_grid}" in needed]

    def process(self) -> pd.DataFrame:
        """
        Write one weather scenario's capacity factors for every node that has a
        unit of this flow.

        Returns
        -------
        pd.DataFrame
            Long format ['flow', 'node', 'time', 'value'], hourly.
        """
        empty = pd.DataFrame(columns=['flow', 'node', 'time', 'value'])
        what = self.flow or self.attached_grid

        needed_codes = self._needed_codes()
        if not needed_codes:
            self.logger.log_status(
                f"No unit uses the '{what}' flow, so nothing is built.",
                level="info",
            )
            self.nothing_to_build = True
            return empty

        profiles = self.read_profiles(
            f"No '{what}' capacity factors will be built, so units on those nodes "
            f"cannot generate."
        )
        if profiles is None:
            return empty
        zone_columns = self.zone_columns(profiles)

        columns, unbuilt = {}, []
        for code in needed_codes:
            column = zone_columns.get(str(code).strip().upper())
            if column is None:
                unbuilt.append((code, "the file has no column for it"))
                continue
            standard_year = pd.to_numeric(profiles[column], errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(standard_year).any() or not (standard_year > 0).any():
                unbuilt.append((code, f"its column holds no values for {self.scenario_year}"))
                continue
            columns[f"{code}_{self.attached_grid}"] = self.over_climate_years(standard_year)

        self.logger.log_status(
            f"Capacity factors built for {len(columns)} of {len(needed_codes)} country code(s).",
            level="info",
        )
        if unbuilt:
            self.logger.log_status(
                f"No '{what}' capacity factors for {len(unbuilt)} code(s) -- "
                f"{self.unbuilt_detail(unbuilt)}. Units on those nodes cannot generate.",
                level="warn",
            )
        if not columns:
            return empty
        return self.long_frame(columns, 'flow', self.flow)
