import numpy as np
import pandas as pd

from src.timeseries.processors.base_TYNDP2026 import WeatherScenarioDemand


class elec_demand_TYNDP2026(WeatherScenarioDemand):
    """
    Hourly electricity demand as TYNDP 2026's own run has it in one weather scenario.

    TYNDP 2026's demand follows its weather: each weather scenario it runs has an
    hourly demand of its own, cold spells and all, and a yearly total of its own.
    `TYNDP2026-scenario/extract_demand_profiles.py` pulls that out of the hourly
    results once, into one file: demand in MW per model zone and hour, for a
    target year and weather scenario. This processor writes one of those
    scenarios as demand, as it is.

    The energy is the file's, not the demand table's. The table's `twh/year` is
    the weighted mean of a year's three weather scenarios, so a single scenario
    is above or below it by what its weather does. The processor says by how
    much. The demand table still decides which nodes there are.

    Reading the file, the weather scenario, the climate years and the walk over
    the demand table are the family's, `base_TYNDP2026.WeatherScenarioDemand`.
    docs/tyndp2026-weather-timeseries.html is the documentation and carries the
    reasoning: what the demand is made of, why it is not scaled, and what a leap
    year gets.
    """

    PROFILE_FILE = 'elec_demand_TYNDP2026.csv'
    reads_input_files = (PROFILE_FILE,)
    FILE_LABEL = 'demand file'
    FILE_WORD = 'demand file'
    WRITTEN_BY = 'TYNDP2026-scenario/extract_demand_profiles.py'

    MWH_TO_TWH = 1e-6

    def __init__(self, **kwargs_processor):
        super().__init__(**kwargs_processor)
        #: What `build_zone` has built so far, for the one line `report_built` writes.
        self._file_twh = 0.0
        self._table_twh = 0.0
        self._split = []

    def build_zone(self, country, nodes, values, unbuilt) -> dict:
        """The zone's hours as they are, shared among its demand nodes.

        The file holds a zone's demand once. A zone with several demand nodes
        shares it in proportion to their rows of the demand table.
        """
        standard_year = pd.to_numeric(values, errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(standard_year).all() or standard_year.sum() <= 0:
            unbuilt.extend((row['node'], "its zone's column holds no demand") for row in nodes)
            return {}
        if (standard_year < 0).any():
            unbuilt.extend((row['node'], "its zone's column has hours of negative demand")
                           for row in nodes)
            return {}

        table = pd.to_numeric(pd.Series([row['twh'] for row in nodes]), errors='coerce')
        if table.isna().any() or (table < 0).any() or table.sum() <= 0:
            unbuilt.extend((row['node'], f"its twh/year is {row['twh']!r}") for row in nodes)
            return {}
        if len(nodes) > 1:
            self._split.append(country)

        hourly = self.over_climate_years(standard_year)
        self._file_twh += standard_year.sum() * self.MWH_TO_TWH
        self._table_twh += float(table.sum())
        return {row['node']: hourly * (float(annual) / float(table.sum()))
                for row, annual in zip(nodes, table)}

    def report_built(self, columns: dict) -> None:
        self.logger.log_status(
            f"{self.demand_grid} demand built for {len(columns)} node(s): "
            f"{self._file_twh:.1f} TWh in weather scenario {self.used_scenario} of "
            f"{self.scenario_year}, where the demand table has {self._table_twh:.1f} TWh "
            f"for a normal year.",
            level="info",
        )
        if self._split:
            self.logger.log_status(
                f"{len(self._split)} zone(s) have several {self.demand_grid} demand nodes and "
                f"share the zone's demand by their twh/year.",
                level="info",
            )
