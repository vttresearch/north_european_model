import calendar
import os

import numpy as np
import pandas as pd

from src.timeseries.processors.base_EV_fleets import FleetWeekProcessor
from src.utils import summarise


class EV_fleet_demand(FleetWeekProcessor):
    """
    What a zone's electric vehicles need, hour by hour, as negative ``ts_influx``.

    A zone's vehicles are one or two nodes of the grid EV, each a row of the demand
    table:

    - ``<zone>_EV_fixed``: the cars that charge on a fixed profile. The row's
      ``twh/year`` is spread over the year in the zone's own shape, from
      ``fixed_charging.csv``. The node holds nothing, so this is what its charger
      takes from the grid in the same hour.
    - ``<zone>_EV_fleet``, when the zone has one: a flexible fleet. The row's
      ``twh/year`` is spread over the week the cars drive in, from
      ``week_profiles.csv``, the same week all year. The node is a battery: the energy
      leaves it as the cars drive, and the fleet's charger fills it when the run
      chooses.

    A row of the grid on another node gets no series, and the build is told.

    Each node's yearly energy is its ``twh/year`` in the mean calendar year of the
    run, as for electricity demand. A fleet's energy is stated as bought from the
    grid, so the charging loss is in it and the fleet's charger loses nothing.

    ``fixed_charging.csv`` has a row per hour, 1 to 8760, and a column per zone, in any
    unit: only the shape is read. With a ``year`` column it holds a block of hours per
    scenario year, and the build's year is read. It has no leap day: a leap year takes
    the last day twice. docs/ev-fleets.html is the documentation.

    Parameters, beside the family's
    ----------
    df_annual_demands : pd.DataFrame
        Demand rows already filtered to ``demand_grid`` by ProcessorRunner.
    demand_grid : str
        The grid of the vehicles' nodes, written into the output.
    scenario_year : int, optional
        The block of ``fixed_charging.csv`` to read, when the file has a ``year`` column.
    fixed_suffix : str, optional
        The node suffix of the cars on a fixed profile. Default 'fixed'.

    Returns
    -------
    main_result : pd.DataFrame
        Long format ['grid', 'node', 'time', 'value'], hourly, value negative, MWh/h.
    """

    #: Demand is written as negative `ts_influx`.
    value_sign = "non_positive"

    #: The demand table column read by name; see source_workbook_shape.DERIVATION_INPUTS.
    reads_source_columns = ("twh/year",)

    #: demanddata reaches the processor as df_annual_demands, already filtered to its
    #: demand_grid by ProcessorRunner. These are the columns read from it.
    requires_source_data = {'demanddata': ('country', 'node', 'twh/year')}

    FIXED_FILE = 'fixed_charging.csv'
    reads_input_files = (FleetWeekProcessor.WEEK_FILE, FIXED_FILE)

    REQUIRED = ('df_annual_demands', 'demand_grid')

    STANDARD_YEAR_HOURS = 8760
    TWH_TO_MWH = 1e6

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scenario_year = kwargs.get('scenario_year')
        self.fixed_suffix = str(kwargs.get('fixed_suffix') or 'fixed')
        self.fixed_file = os.path.join(self.input_folder, self.FIXED_FILE)

    # ------------------------------------------------------------------
    # The demand rows
    # ------------------------------------------------------------------

    def _column(self, df, name):
        """A column by case-folded name, or None."""
        for col in df.columns:
            if str(col).strip().lower() == name:
                return col
        return None

    def _rows(self):
        """(fixed rows, fleet rows, other rows), each a list of {'country', 'node', 'twh'}
        of the configured countries, or None when the table lacks a column this needs."""
        df = self.df_annual_demands
        columns = {name: self._column(df, name) for name in ('country', 'node', 'twh/year')}
        missing = [name for name, column in columns.items() if column is None]
        if missing:
            self.logger.log_status(
                f"The {self.demand_grid} demand table has no {' or '.join(missing)} column, "
                f"so its rows cannot be turned into nodes. Columns received: "
                f"{', '.join(str(c) for c in df.columns)}. No vehicle demand can be built.",
                level="error",
            )
            return None
        codes = {str(code).strip().upper() for code in self.country_codes}
        fixed, fleet, other = [], [], []
        for _, row in df.iterrows():
            country = row[columns['country']]
            if pd.isna(country) or str(country).strip().upper() not in codes:
                continue
            kind = self.node_kind(row[columns['node']])
            entry = {'country': str(country).strip(), 'node': str(row[columns['node']]),
                     'twh': row[columns['twh/year']]}
            if kind == self.fixed_suffix.lower():
                fixed.append(entry)
            elif kind == self.fleet_suffix.lower():
                fleet.append(entry)
            else:
                other.append(entry)
        return fixed, fleet, other

    # ------------------------------------------------------------------
    # The two shapes
    # ------------------------------------------------------------------

    def _over_climate_years(self, standard_year: np.ndarray) -> np.ndarray:
        """A year of 8760 hours once for every climate year; a leap year takes the last
        day a second time, the convention the demand profiles follow."""
        return np.concatenate([
            np.concatenate([standard_year, standard_year[-24:]]) if calendar.isleap(year)
            else standard_year for year in self.climate_years])

    def _mean_year(self, shape: np.ndarray) -> np.ndarray:
        """A shape scaled so that the mean calendar year of the run sums to one."""
        return shape * (len(self.climate_years) / shape.sum())

    def _read_fixed(self):
        """The fixed charging file's hours of this build, ordered, or None having said why."""
        nothing = "No charging on a fixed profile can be built."
        if not os.path.isfile(self.fixed_file):
            self.logger.log_status(
                f"The fixed charging file '{self.fixed_file}' is not there. {nothing}",
                level="warn",
            )
            return None
        table = self.read_input_csv(self.fixed_file)
        if 'hour' not in table.columns:
            self.logger.log_status(f"'{self.fixed_file}' has no hour column. {nothing}", level="error")
            return None
        if 'year' in table.columns:
            years = pd.to_numeric(table['year'], errors='coerce')
            wanted = pd.to_numeric(self.scenario_year, errors='coerce')
            own = table[years == wanted]
            table = own if not own.empty else table[years.isna()]
            if table.empty:
                self.logger.log_status(
                    f"'{self.fixed_file}' holds no rows for the scenario year "
                    f"{self.scenario_year}, and none without a year. {nothing}",
                    level="warn",
                )
                return None
            table = table.drop(columns='year')
        table = table.sort_values('hour').reset_index(drop=True)
        hours = pd.to_numeric(table['hour'], errors='coerce').to_numpy()
        expected = np.arange(1, self.STANDARD_YEAR_HOURS + 1)
        if len(hours) != len(expected) or not (hours == expected).all():
            self.logger.log_status(
                f"'{self.fixed_file}' does not hold the hours 1 to {self.STANDARD_YEAR_HOURS} "
                f"once each ({len(hours)} row(s)). {nothing}",
                level="error",
            )
            return None
        return table

    def _build(self, rows, shape_of, columns: dict, unbuilt: list) -> int:
        """Write each row's yearly energy in its shape into `columns`; the number built."""
        built = 0
        for row in rows:
            shape = shape_of(row)
            if shape is None:
                continue
            annual = pd.to_numeric(row['twh'], errors='coerce')
            if pd.isna(annual) or annual < 0:
                unbuilt.append((row['node'], f"its twh/year is {row['twh']!r}"))
                continue
            columns[row['node']] = float(annual) * self.TWH_TO_MWH * shape
            built += 1
        return built

    def process(self) -> pd.DataFrame:
        empty = pd.DataFrame(columns=['grid', 'node', 'time', 'value'])
        found = self._rows()
        if found is None:
            return empty
        fixed_rows, fleet_rows, other_rows = found
        if not fixed_rows and not fleet_rows and not other_rows:
            self.logger.log_status(
                f"No configured country has a demand row on the grid {self.demand_grid}. "
                f"Nothing to build.",
                level="info",
            )
            self.nothing_to_build = True
            return empty

        columns = {}
        n_fixed = n_fleet = 0
        unbuilt = [(row['node'], f"its node is neither <zone>_{self.demand_grid}_"
                                 f"{self.fixed_suffix} nor _{self.fleet_suffix}")
                   for row in other_rows]

        if fleet_rows:
            week = self.read_week("No fleet's driving can be built.")
            if week is not None:
                pattern = self.week_series(week, 'driving')
                if pattern.sum() > 0:
                    driving = self._mean_year(pattern)
                    n_fleet = self._build(fleet_rows, lambda row: driving, columns, unbuilt)
                else:
                    unbuilt.extend((row['node'], "the week table holds no driving") for row in fleet_rows)

        if fixed_rows:
            table = self._read_fixed()
            if table is not None:
                zone_column = {str(c).strip().upper(): c for c in table.columns if c != 'hour'}

                def fixed_shape(row):
                    column = zone_column.get(row['country'].upper())
                    if column is None:
                        unbuilt.append((row['node'], "the fixed charging file has no column for its zone"))
                        return None
                    year = pd.to_numeric(table[column], errors='coerce').to_numpy(float)
                    if not np.isfinite(year).all() or (year < 0).any() or year.sum() <= 0:
                        unbuilt.append((row['node'], "its zone's column is empty, negative or holds no charging"))
                        return None
                    return self._mean_year(self._over_climate_years(year))

                n_fixed = self._build(fixed_rows, fixed_shape, columns, unbuilt)

        if columns:
            self.logger.log_status(
                f"Vehicle demand built: {n_fixed} node(s) on a fixed profile, {n_fleet} "
                f"fleet(s) on the week's driving.",
                level="info",
            )
        if unbuilt:
            by_reason = {}
            for name, reason in sorted(unbuilt):
                by_reason.setdefault(reason, []).append(name)
            detail = '; '.join(f"{summarise(names)}: {reason}" for reason, names in sorted(by_reason.items()))
            self.logger.log_status(
                f"No vehicle demand for {len(unbuilt)} node(s) -- {detail}. These reach GAMS "
                f"as zero demand.",
                level="warn",
            )
        if not columns:
            return empty

        result = pd.DataFrame(columns, index=self.output_index).reset_index(names='time')
        result = result.melt(id_vars=['time'], var_name='node', value_name='value')
        result['value'] = -result['value']
        result['grid'] = self.demand_grid
        return result[['grid', 'node', 'time', 'value']]
