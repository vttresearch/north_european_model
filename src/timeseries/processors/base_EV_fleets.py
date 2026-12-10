"""
What the two processors of an electric vehicle fleet share: the fleet's week.

A module named ``base_*.py`` in this folder holds a base class for a family of
processors, not a processor; see ``base_TYNDP2026.py`` for what follows from the name.

A fleet's week is one small table, ``week_profiles.csv``, 24 rows:

    hour, driving_weekday, driving_weekend, connected_weekday, connected_weekend

``hour`` 1 is 00:00 to 01:00. ``driving_*`` is the share of a week's driving in that
hour of a weekday and of a weekend day; ``connected_*`` the share of the fleet's
charger capacity that has a car connected. The same week is written for every week of
every climate year: a fleet's habits are a plan, not weather. A Saturday, a Sunday and
a holiday of the zone's country are a weekend day, by the calendar of the climate year
(``src/timeseries/model_calendar.py``).

`FleetWeekProcessor` reads the table, decides which hours of a zone are a weekend's,
and names the nodes that are a fleet's.

    FleetWeekProcessor      EV_fleet_demand, EV_fleet_availability

docs/ev-fleets.html is the documentation of both.
"""
import os

import numpy as np
import pandas as pd

from src.timeseries import model_calendar
from src.timeseries.processors.base_processor import BaseProcessor
from src.utils import summarise


class FleetWeekProcessor(BaseProcessor):
    """
    Reads a fleet's week and lays it over the climate years.

    Parameters
    ----------
    input_folder : str
        Folder holding ``week_profiles.csv``, pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries (zones) the run includes.
    start_year, end_year : int
        First and last climate year.
    fleet_grid : str, optional
        The grid of the fleets' nodes. Default 'EV', or the spec's ``demand_grid``.
    fleet_suffix : str, optional
        The node suffix that marks a flexible fleet's node. Default 'fleet':
        ``FI00_EV_fleet``.
    """

    WEEK_FILE = 'week_profiles.csv'
    WEEK_COLUMNS = ('hour', 'driving_weekday', 'driving_weekend',
                    'connected_weekday', 'connected_weekend')

    #: The kwargs both processors refuse to start without, and what a subclass adds.
    SHARED_REQUIRED = ('input_folder', 'country_codes', 'start_year', 'end_year')
    REQUIRED = ()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        required_params = [*self.SHARED_REQUIRED, *self.REQUIRED]
        missing_params = [param for param in required_params if param not in kwargs]
        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")
        for param in required_params:
            setattr(self, param, kwargs[param])

        self.fleet_grid = str(kwargs.get('fleet_grid') or kwargs.get('demand_grid') or 'EV')
        self.fleet_suffix = str(kwargs.get('fleet_suffix') or 'fleet')

        self.week_file = os.path.join(self.input_folder, self.WEEK_FILE)
        self._day_types = {}

    # ------------------------------------------------------------------
    # The hours
    # ------------------------------------------------------------------

    @property
    def climate_years(self) -> range:
        return range(int(self.start_year), int(self.end_year) + 1)

    @property
    def output_index(self) -> pd.DatetimeIndex:
        return model_calendar.run_hours(self.start_year, self.end_year)

    def day_types(self, zone) -> np.ndarray:
        """Each hour's day type in the zone, over the output index, as its place in
        ``model_calendar.DAY_TYPES``."""
        key = str(zone).strip().upper()
        if key not in self._day_types:
            self._day_types[key] = model_calendar.day_type_codes(self.output_index, key)
        return self._day_types[key]

    def weekend_hours(self, zone) -> np.ndarray:
        """True for the hours of a Saturday, a Sunday or a holiday in the zone."""
        return self.day_types(zone) != model_calendar.WEEKDAY

    def week_series(self, week: pd.DataFrame, name: str, zone) -> np.ndarray:
        """A column pair of the week, ``<name>_weekday`` and ``<name>_weekend``, hour by
        hour over the output index, on the zone's weekends."""
        hour = self.output_index.hour.to_numpy()
        weekday = week[f"{name}_weekday"].to_numpy(float)
        weekend = week[f"{name}_weekend"].to_numpy(float)
        return np.where(self.weekend_hours(zone), weekend[hour], weekday[hour])

    def tell_unknown_countries(self, zones) -> None:
        """Say which zones have no holidays here, so that a holiday there is the
        weekday it falls on."""
        unknown = sorted({str(z).strip().upper() for z in zones if not model_calendar.knows_country(z)})
        if unknown:
            self.logger.log_status(
                f"No public holidays are known for the country of {len(unknown)} zone(s), "
                f"{summarise(unknown)}: a holiday there is the weekday it falls on.",
                level="warn",
            )

    # ------------------------------------------------------------------
    # The week's table
    # ------------------------------------------------------------------

    def read_week(self, nothing: str):
        """The week's table ordered by hour, or None having said why. `nothing` is the
        sentence that says what cannot be built as a result."""
        if not os.path.isfile(self.week_file):
            self.logger.log_status(
                f"The fleet week table '{self.week_file}' is not there. {nothing}",
                level="warn",
            )
            return None
        week = self.read_input_csv(self.week_file)
        absent = [column for column in self.WEEK_COLUMNS if column not in week.columns]
        if absent:
            self.logger.log_status(
                f"'{self.week_file}' has no {', '.join(absent)} column. {nothing}",
                level="error",
            )
            return None
        week = week.sort_values('hour').reset_index(drop=True)
        hours = pd.to_numeric(week['hour'], errors='coerce').to_numpy()
        values = week[list(self.WEEK_COLUMNS[1:])].apply(pd.to_numeric, errors='coerce')
        if len(hours) != 24 or not (hours == np.arange(1, 25)).all():
            self.logger.log_status(
                f"'{self.week_file}' does not hold the hours 1 to 24 once each "
                f"({len(hours)} row(s)). {nothing}",
                level="error",
            )
            return None
        if values.isna().any().any() or (values < 0).any().any():
            self.logger.log_status(
                f"'{self.week_file}' holds an empty or negative share. {nothing}",
                level="error",
            )
            return None
        week[list(self.WEEK_COLUMNS[1:])] = values
        return week

    # ------------------------------------------------------------------
    # Whose node it is
    # ------------------------------------------------------------------

    def node_kind(self, node) -> str | None:
        """The suffix of a node of the fleets' grid, lower-cased: 'fleet' for
        ``FI00_EV_fleet``. None for the zone's plain node, ``FI00_EV``, and for a node
        of another grid."""
        if node is None or pd.isna(node):
            return None
        parts = str(node).strip().split('_')
        if len(parts) < 3 or parts[1].lower() != self.fleet_grid.lower():
            return None
        return '_'.join(parts[2:]).lower()

    def is_fleet_node(self, node) -> bool:
        return self.node_kind(node) == self.fleet_suffix.lower()
