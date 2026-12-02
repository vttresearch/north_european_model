import numpy as np
import pandas as pd

from src.timeseries.processors.base_TYNDP2026 import WeatherScenarioDemand


class EV_charging_TYNDP2026(WeatherScenarioDemand):
    """
    Electric vehicle charging demand, in the shape TYNDP 2026's own run gave it.

    TYNDP 2026 decides when vehicles charge, and its hourly results hold what it
    decided. `TYNDP2026-scenario/extract_ev_profiles.py` pulls that out once, into
    one small file: net charging in MW per model zone and hour, for a target year
    and weather scenario. This processor gives each zone's yearly charging energy,
    from the demand table, that hourly shape.

    The same 8760 hours are used for every climate year. The profile belongs to
    one of TYNDP's projected weather years, so it carries that year's wind and
    sun, not the climate year's own.

    It serves a zone's plain EV node, `<zone>_EV`. A node of the grid with a suffix,
    `<zone>_EV_fixed` or `<zone>_EV_fleet`, belongs to a zone built as a fleet, which
    `EV_fleet_demand` serves: it is left alone here, and a build with nothing but
    fleets has nothing for this processor to do.

    Reading the file, the weather scenario, the climate years and the walk over
    the demand table are the family's, `base_TYNDP2026.WeatherScenarioDemand`.
    docs/ev-charging-timeseries.html is the documentation and carries the reasoning:
    what `twh/year` means here, why an hour of giving back counts as no charging,
    and what a leap year gets, a day's charging more.
    """

    PROFILE_FILE = 'EV_charging_TYNDP2026.csv'
    reads_input_files = (PROFILE_FILE,)
    FILE_LABEL = 'charging profile file'
    FILE_WORD = 'profile file'
    WRITTEN_BY = 'TYNDP2026-scenario/extract_ev_profiles.py'
    EMPTY_YEAR_HINT = ' Run TYNDP2026-scenario/extract_ev_profiles.py --years {year}.'
    READ_NOTE = 'Charging profile'

    TWH_TO_MWH = 1e6

    def __init__(self, **kwargs_processor):
        super().__init__(**kwargs_processor)
        #: Zones where `build_zone` met hours of vehicles giving back, for `report_built`.
        self._giving_back = []

    def demand_rows_by_country(self):
        """The family's rows, less the nodes with a suffix: those are a fleet's."""
        grouped = super().demand_rows_by_country()
        if grouped is None:
            return None
        plain = {}
        for country, rows in grouped.items():
            own = [row for row in rows
                   if row['node'].strip().lower() == f"{country}_{self.demand_grid}".lower()]
            if own:
                plain[country] = own
        if grouped and not plain:
            self._only_fleets = True
        return plain

    def process(self) -> pd.DataFrame:
        self._only_fleets = False
        rows = self.demand_rows_by_country()
        if rows is None:    # said why already
            return pd.DataFrame(columns=['grid', 'node', 'time', 'value'])
        if self._only_fleets:
            self.logger.log_status(
                f"Every {self.demand_grid} node of the configured countries is a fleet's. "
                f"Nothing to build.",
                level="info",
            )
            self.nothing_to_build = True
            return pd.DataFrame(columns=['grid', 'node', 'time', 'value'])
        return super().process()

    def build_zone(self, country, nodes, values, unbuilt) -> dict:
        """Each node's yearly charging energy in the zone's hourly shape.

        An hour where vehicles give back more than they take cannot be served by
        a charger, which only takes. It counts as no charging, and the scaling
        keeps the year's energy.
        """
        net = values.to_numpy(dtype=float)
        if (net < 0).any():
            self._giving_back.append(country)
        standard_year = np.clip(net, 0.0, None)
        if not np.isfinite(standard_year).all() or standard_year.sum() <= 0:
            unbuilt.extend((row['node'], "its zone's profile holds no charging") for row in nodes)
            return {}

        # The mean calendar year of the run sums to one, as for electricity
        # demand: twh/year is a normal year.
        shape = self.over_climate_years(standard_year)
        shape = shape * (len(self.climate_years) / shape.sum())

        built = {}
        for row in nodes:
            annual = pd.to_numeric(row['twh'], errors='coerce')
            if pd.isna(annual) or annual < 0:
                unbuilt.append((row['node'], f"its twh/year is {row['twh']!r}"))
                continue
            built[row['node']] = float(annual) * self.TWH_TO_MWH * shape
        return built

    def report_built(self, columns: dict) -> None:
        self.logger.log_status(
            f"{self.demand_grid} demand built for {len(columns)} node(s).", level="info"
        )
        if self._giving_back:
            self.logger.log_status(
                f"Hours of vehicles giving back more than they take count as no charging "
                f"in {len(self._giving_back)} zone(s).",
                level="info",
            )
