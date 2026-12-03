import numpy as np
import pandas as pd

from src.timeseries.processors.base_TYNDP2026 import WeatherScenarioDemand


class elec_demand_TYNDP2026(WeatherScenarioDemand):
    """
    Hourly electricity demand in the shape TYNDP 2026's own run gives it, in one
    weather scenario or a block a climate year.

    TYNDP 2026's demand follows its weather: each weather scenario it runs has an
    hourly demand of its own, cold spells and all. `TYNDP2026-scenario/extract_demand_profiles.py`
    pulls that out of the hourly results once, into one file: demand in MW per
    model zone and hour, for a target year and weather scenario. With
    `weather_scenario: 'history'` the file holds instead a block a climate year,
    `CY<year>`, which `TYNDP2026-scenario/extract_demand_history.py` writes.

    The hours give the shape and the demand table the energy: the mean calendar
    year of the config's climate years carries each node's `twh/year`, as for EV
    charging, and a cold year more than a mild one. The demand table decides which
    nodes there are.

    Reading the file, the weather scenario, the climate years and the walk over
    the demand table are the family's, `base_TYNDP2026.WeatherScenarioDemand`.
    docs/tyndp2026-weather-timeseries.html is the documentation.
    """

    PROFILE_FILE = 'elec_demand_TYNDP2026.csv'
    reads_input_files = (PROFILE_FILE,)
    FILE_LABEL = 'demand file'
    FILE_WORD = 'demand file'
    WRITTEN_BY = 'TYNDP2026-scenario/extract_demand_profiles.py'

    MWH_TO_TWH = 1e-6
    TWH_TO_MWH = 1e6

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

        # The mean calendar year of the run carries each node's twh/year, as for EV
        # charging: the file gives the hours their shape, the table the energy.
        hourly = self.over_climate_years(standard_year)
        years = len(self.climate_years)
        self._file_twh += hourly.sum() / years * self.MWH_TO_TWH
        self._table_twh += float(table.sum())
        shape = hourly * (years / hourly.sum())
        return {row['node']: float(annual) * self.TWH_TO_MWH * shape
                for row, annual in zip(nodes, table)}

    def report_built(self, columns: dict) -> None:
        source = ("a block a climate year" if self.history
                  else f"weather scenario {self.used_scenario}")
        self.logger.log_status(
            f"{self.demand_grid} demand built for {len(columns)} node(s) of {self.scenario_year}: "
            f"the hours of {source}, scaled from {self._file_twh:.1f} TWh in their mean year "
            f"to the demand table's {self._table_twh:.1f} TWh.",
            level="info",
        )
        if self._split:
            self.logger.log_status(
                f"{len(self._split)} zone(s) have several {self.demand_grid} demand nodes and "
                f"share the zone's demand by their twh/year.",
                level="info",
            )
