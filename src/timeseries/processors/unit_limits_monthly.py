import os

import numpy as np
import pandas as pd

from src.timeseries.processors.base_processor import BaseProcessor
from src.utils import summarise


class unit_limits_monthly(BaseProcessor):
    """
    Unit availability, or a unit's minimum generation, by month from a table of shares.

    The table states, per zone, unit type and month, the share of a unit's capacity
    that is available, and the share of the *available* capacity that must run. One
    spec turns it into a ``ts_unit`` availability, another into a ``ts_gnu_io``
    minimum generation; which one is the spec's ``limit``:

    - ``availability``: the share as it is, for every unit of that type in that
      zone. Each unit written is contributed to unitdata with
      ``useTimeseriesAvailability = 1``, since Backbone ignores an availability
      series without it. A value written in a workbook wins over the contribution.
    - ``minGen``: must-run x availability x the first output's capacity, in MW, on the
      unit's first output. Backbone does not scale a minimum by availability, so
      the minimum is written from it: it never exceeds what the unit can make, and
      a unit in maintenance loses its must-run with it. It is rounded down to the
      spec's ``rounding_precision``: rounded to nearest, a must-run of 1 can stand a
      hair above the maximum, and Backbone pays a dummy for that in every hour. A
      zone and type whose must-run is zero in every month gets no series.

    A month's value holds from its first hour to its last: a change of season is a
    step, as maintenance and a monthly must-run are. The same twelve months are
    written for every climate year, since the limits are a plan, not weather.

    A unit the table has no row for keeps its constant availability and no minimum,
    and is not reported: which units have a profile is a property of the table, the
    same every run. docs/unit-limits-timeseries.html is the documentation.

    Parameters
    ----------
    input_folder : str
        Folder holding ``unit_limits.csv``, pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries (zones) the run includes.
    start_year, end_year : int
        First and last climate year.
    scenario_year : int
        The build's year: a table row with a ``year`` holds for that year only, a row
        without one for every year.
    df_unitdata : pd.DataFrame
        Merged unitdata: the units, their types and countries, their first output's
        grid and node and its capacity. The source stage names that capacity
        ``capacity``; ``capacity_output1`` is read where a frame keeps the suffix.
    limit : {'availability', 'minGen'}
        Which series to write.
    rounding_precision : int, optional
        The spec's decimals, which the runner rounds the output to. A minimum is
        rounded down to them first. Without it, a minimum is not rounded here.

    Returns
    -------
    main_result : pd.DataFrame
        ``limit = 'availability'``: long format ['unit', 'param_unit', 'time', 'value'],
        a share of capacity. ``limit = 'minGen'``: ['grid', 'node', 'unit',
        'input_output', 'param_gnu', 'time', 'value'], MW.
    frames['unitdata'] : pd.DataFrame
        With ``limit = 'availability'`` only: one row per unit written, stating
        ``usetimeseriesavailability``.
    """

    #: Availability is a share and a minimum is MW; neither is below zero.
    value_sign = "non_negative"

    #: The units are read from unitdata, never kept as a copy in the table.
    requires_source_data = {'unitdata': ('unit', 'country', 'unittype', 'grid_output1',
                                         'node_output1', 'capacity', 'capacity_output1')}

    LIMITS_FILE = 'unit_limits.csv'
    reads_input_files = (LIMITS_FILE,)

    #: The table's columns. `year` is optional; `source` is free text, for the reader.
    COLUMNS = ('zone', 'unittype', 'month', 'availability', 'must_run')
    MONTHS = 12
    LIMITS = ('availability', 'minGen')

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        required_params = ['input_folder', 'country_codes', 'start_year', 'end_year',
                           'scenario_year', 'df_unitdata', 'limit']
        missing_params = [param for param in required_params if param not in kwargs]
        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")
        for param in required_params:
            setattr(self, param, kwargs[param])
        if self.limit not in self.LIMITS:
            raise ValueError(f"limit must be one of {', '.join(self.LIMITS)}, not '{self.limit}'")
        self.rounding_precision = kwargs.get('rounding_precision')

        self.limits_file = os.path.join(self.input_folder, self.LIMITS_FILE)
        self.start_date = pd.Timestamp(f"{self.start_year}-01-01")
        self.end_date = pd.Timestamp(f"{self.end_year}-12-31 23:00")

    def _units(self) -> pd.DataFrame:
        """The units of the configured countries: unit, zone, unittype, grid, node, MW.

        Each capacity cell is converted on its own: unitdata arrives under the
        source-data conventions, where an all-NA column is ``object``.
        """
        frame = self.df_unitdata
        names = ['unit', 'zone', 'unittype', 'grid', 'node', 'capacity']
        if frame is None or getattr(frame, 'empty', True):
            return pd.DataFrame(columns=names)
        columns = {str(c).lower(): c for c in frame.columns}
        # The source stage renames a numeric capacity_output1 to capacity
        # (normalize_dataframe); a frame made elsewhere may keep the suffix.
        capacity = 'capacity_output1' if 'capacity_output1' in columns else 'capacity'
        wanted = {'unit': 'unit', 'country': 'zone', 'unittype': 'unittype', 'grid_output1': 'grid',
                  'node_output1': 'node', capacity: 'capacity'}
        out = pd.DataFrame({new: (frame[columns[old]].to_numpy() if old in columns else pd.NA)
                            for old, new in wanted.items()})
        out = out[out['unit'].notna() & out['zone'].notna() & out['unittype'].notna()].copy()
        out['zone'] = out['zone'].astype(str).str.strip()
        out['unittype'] = out['unittype'].astype(str).str.strip()
        out['capacity'] = [pd.to_numeric(value, errors='coerce') for value in out['capacity']]
        countries = {str(code).strip().upper() for code in self.country_codes}
        return out[out['zone'].str.upper().isin(countries)].reset_index(drop=True)

    def _table(self) -> pd.DataFrame | None:
        """The table's rows for this build's year and countries, or None when it cannot be read."""
        if not os.path.isfile(self.limits_file):
            self.logger.log_status(
                f"The unit limit table '{self.limits_file}' is not there. No {self.limit} series "
                f"are built, so every unit keeps its constant availability and no minimum.",
                level="warn",
            )
            return None
        table = self.read_input_csv(self.limits_file)
        absent = [column for column in self.COLUMNS if column not in table.columns]
        if absent:
            self.logger.log_status(
                f"'{self.limits_file}' has no {', '.join(absent)} column. No {self.limit} series "
                f"can be built.",
                level="error",
            )
            return None
        table = table.copy()
        table['zone'] = table['zone'].astype(str).str.strip()
        table['unittype'] = table['unittype'].astype(str).str.strip()
        table['month'] = pd.to_numeric(table['month'], errors='coerce')
        for column in ('availability', 'must_run'):
            table[column] = pd.to_numeric(table[column], errors='coerce')
        # A row for this year is preferred to a row for every year.
        if 'year' in table.columns:
            year = pd.to_numeric(table['year'], errors='coerce')
            table = table[year.isna() | (year == int(self.scenario_year))].copy()
            table['_own_year'] = year.loc[table.index].notna()
            table = table.sort_values('_own_year', ascending=False)
            table = table.drop_duplicates(['zone', 'unittype', 'month']).drop(columns='_own_year')
        countries = {str(code).strip().upper() for code in self.country_codes}
        return table[table['zone'].str.upper().isin(countries)
                     & table['month'].between(1, self.MONTHS)]

    def process(self) -> pd.DataFrame:
        if self.limit == 'availability':
            columns = ['unit', 'param_unit', 'time', 'value']
        else:
            columns = ['grid', 'node', 'unit', 'input_output', 'param_gnu', 'time', 'value']
        empty = pd.DataFrame(columns=columns)

        table = self._table()
        if table is None:
            return empty
        units = self._units()
        index = pd.date_range(self.start_date, self.end_date, freq='60min')
        month_of_hour = index.month.to_numpy() - 1

        series, unbuilt = {}, []
        for (zone, unittype), rows in table.groupby(['zone', 'unittype'], sort=True):
            mine = units[(units['zone'].str.upper() == zone.upper())
                         & (units['unittype'].str.lower() == unittype.lower())]
            if mine.empty:
                continue    # a unit type the zone does not have: nothing to say
            rows = rows.drop_duplicates('month').set_index('month').reindex(range(1, self.MONTHS + 1))
            availability = rows['availability'].to_numpy(float)
            must_run = rows['must_run'].to_numpy(float)
            if np.isnan(availability).any():
                unbuilt.append((f"{zone} {unittype}", f"the table does not hold its availability "
                                                      f"for all {self.MONTHS} months"))
                continue
            if ((availability < 0) | (availability > 1)).any():
                unbuilt.append((f"{zone} {unittype}", "an availability outside 0 to 1"))
                continue
            if self.limit == 'availability':
                for unit in mine['unit']:
                    series[str(unit)] = availability[month_of_hour]
                continue
            if np.isnan(must_run).all() or not np.nansum(must_run) > 0:
                continue    # no must-run: no minimum, and nothing to say
            if np.isnan(must_run).any() or ((must_run < 0) | (must_run > 1)).any():
                unbuilt.append((f"{zone} {unittype}", "a must-run missing in a month or outside 0 to 1"))
                continue
            for rec in mine.itertuples(index=False):
                if not (pd.notna(rec.capacity) and float(rec.capacity) > 0) or pd.isna(rec.node) or pd.isna(rec.grid):
                    unbuilt.append((str(rec.unit), "no capacity, grid or node in unitdata to scale "
                                                   "the must-run"))
                    continue
                monthly = must_run * availability * float(rec.capacity)
                if self.rounding_precision is not None:
                    # Down, so the runner's rounding to nearest has nothing left to lift.
                    step = 10.0 ** int(self.rounding_precision)
                    monthly = np.floor(monthly * step) / step
                series[(str(rec.grid), str(rec.node), str(rec.unit))] = monthly[month_of_hour]

        if self.limit == 'availability':
            self.frames['unitdata'] = pd.DataFrame(
                {'unit': sorted(series), 'usetimeseriesavailability': 1},
                columns=['unit', 'usetimeseriesavailability'])

        what = "availability" if self.limit == 'availability' else "minimum generation"
        if series:
            self.logger.log_status(f"Unit {what} by month: {len(series)} unit(s).", level="info")
        if unbuilt:
            by_reason = {}
            for name, reason in unbuilt:
                by_reason.setdefault(reason, []).append(name)
            detail = '; '.join(f"{summarise(names)}: {reason}" for reason, names in sorted(by_reason.items()))
            self.logger.log_status(
                f"No {what} series for {len(unbuilt)} zone and unit type pair(s) or unit(s) the "
                f"table names -- {detail}. These keep their constant availability and no minimum.",
                level="warn",
            )
        if not series:
            if not unbuilt:
                self.logger.log_status(
                    f"The unit limit table gives no {what} for a unit of the configured countries. "
                    f"Nothing to build.", level="info")
                self.nothing_to_build = True
            return empty

        if self.limit == 'availability':
            parts = [pd.DataFrame({'unit': unit, 'param_unit': 'availability', 'time': index, 'value': values})
                     for unit, values in series.items()]
        else:
            parts = [pd.DataFrame({'grid': grid, 'node': node, 'unit': unit, 'input_output': 'output',
                                   'param_gnu': 'minGen', 'time': index, 'value': values})
                     for (grid, node, unit), values in series.items()]
        return pd.concat(parts, ignore_index=True)[columns]
