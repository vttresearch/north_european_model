import os

import numpy as np
import pandas as pd

from src.timeseries import model_calendar
from src.timeseries.processors.base_processor import BaseProcessor
from src.utils import summarise


class unit_limits_monthly(BaseProcessor):
    """
    Unit availability, or a unit's minimum generation, by month from two tables of shares.

    A row states, for a unit type and a limit, twelve monthly shares, ``m01`` to ``m12``:

    - ``availability``: the share of a unit's capacity that is available;
    - ``must_run``: the share of the *available* capacity that must run.

    ``unit_limits_defaults.csv`` holds a unit type's limits in every zone:
    ``unittype, limit, m01..m12``. ``unit_limits_exceptions.csv`` holds a zone's own:
    ``zone, unittype, year, limit, m01..m12``, where ``year`` is a scenario year, or 1
    for every scenario year, as in the source workbooks. Both can carry a free-text
    ``source``, and either may be absent. For a unit, a limit is read from the first
    that has it: its zone's exception of the build's year, its zone's exception of
    year 1, its type's default.

    A unit type ending in one of the spec's ``type_suffixes`` and named in neither file
    reads the limits of the type without the ending: with ``['Bio']``, ``coalOld1Bio``
    reads ``coalOld1``'s.

    One spec turns the limits into a ``ts_unit`` availability, another into a
    ``ts_gnu_io`` minimum generation; which one is the spec's ``limit``:

    - ``availability``: the share as it is. Each unit written is contributed to
      unitdata with ``useTimeseriesAvailability = 1``, since Backbone ignores an
      availability series without it. A value written in a workbook wins over the
      contribution.
    - ``minGen``: must-run x availability x the first output's capacity, in MW, on the
      unit's first output. Backbone does not scale a minimum by availability, so
      the minimum is written from it: it never exceeds what the unit can make, and
      a unit in maintenance loses its must-run with it. It is rounded down to the
      spec's ``rounding_precision``: rounded to nearest, a must-run of 1 can stand a
      hair above the maximum, and Backbone pays a dummy for that in every hour. A
      unit whose must-run is zero in every month gets no series.

    A month's value holds from its first hour to its last: a change of season is a
    step, as maintenance and a monthly must-run are. The limits are a plan, not
    weather, so the twelve months are written once, on the calendar of one window,
    and a run of any climate year reads them (``same_every_year``).

    A unit neither file has a limit for keeps its constant availability and no minimum,
    and is not reported: which units have a profile is a property of the tables, the
    same every run. docs/unit-limits-timeseries.html is the documentation.

    Parameters
    ----------
    input_folder : str
        Folder holding the two files, pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries (zones) the run includes.
    start_year, end_year : int
        The years of the one window the series is written on.
    scenario_year : int
        The build's year, for the exceptions of one year.
    df_unitdata : pd.DataFrame
        Merged unitdata: the units, their types and countries, their first output's
        grid and node and its capacity. The source stage names that capacity
        ``capacity``; ``capacity_output1`` is read where a frame keeps the suffix.
    limit : {'availability', 'minGen'}
        Which series to write.
    type_suffixes : list of str, optional
        Unit type endings that read the limits of the type without them.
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

    #: A plan, not weather: one file, read by every climate year.
    same_every_year = True

    #: The units are read from unitdata, never kept as a copy in the tables.
    requires_source_data = {'unitdata': ('unit', 'country', 'unittype', 'grid_output1',
                                         'node_output1', 'capacity', 'capacity_output1')}

    DEFAULTS_FILE = 'unit_limits_defaults.csv'
    EXCEPTIONS_FILE = 'unit_limits_exceptions.csv'
    reads_input_files = (DEFAULTS_FILE, EXCEPTIONS_FILE)

    MONTH_COLUMNS = tuple(f"m{month:02d}" for month in range(1, 13))
    #: The columns each file needs. ``source`` is optional.
    KEYS = {DEFAULTS_FILE: ('unittype', 'limit'), EXCEPTIONS_FILE: ('zone', 'unittype', 'limit')}
    #: The exceptions' year that holds in every scenario year, as in the source workbooks.
    EVERY_YEAR = 1
    #: The limits a row can state, and the series a spec can write.
    ROW_LIMITS = ('availability', 'must_run')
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
        suffixes = kwargs.get('type_suffixes') or []
        if isinstance(suffixes, str):
            suffixes = [suffixes]
        self.type_suffixes = [str(s).strip().lower() for s in suffixes if str(s).strip()]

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

    # ------------------------------------------------------------------
    # The two tables
    # ------------------------------------------------------------------

    def _read(self, name: str) -> pd.DataFrame | None:
        """A file's rows with its keys tidied, or None: absent, or unreadable having said why.
        Either file may be absent; `read_limits` says so when both are."""
        path = os.path.join(self.input_folder, name)
        if not os.path.isfile(path):
            return None
        table = self.read_input_csv(path)
        needed = (*self.KEYS[name], *(('year',) if name == self.EXCEPTIONS_FILE else ()),
                  *self.MONTH_COLUMNS)
        absent = [column for column in needed if column not in table.columns]
        if absent:
            self.logger.log_status(
                f"'{path}' has no {', '.join(absent[:3])} column. The {self.limit} series are "
                f"built without it.",
                level="error",
            )
            return None
        table = table.copy()
        for column in self.KEYS[name]:
            table[column] = table[column].astype('string').str.strip().str.lower()
        if name == self.EXCEPTIONS_FILE:
            table['year'] = pd.to_numeric(table['year'], errors='coerce')
            wrong = ~(table['year'].eq(self.EVERY_YEAR) | table['year'].between(1900, 2200)).fillna(False)
            if wrong.any():
                self.logger.log_status(
                    f"{int(wrong.sum())} row(s) of '{path}' have a year that is neither a scenario "
                    f"year nor {self.EVERY_YEAR}, for every year, and are not read: "
                    f"{summarise([f'{z} {t}' for z, t in table.loc[wrong, ['zone', 'unittype']].itertuples(index=False)])}.",
                    level="error",
                )
                table = table[~wrong]
        return table

    def read_limits(self) -> tuple[dict, set] | None:
        """(limits, named types), for `limits_of`. Limits: key -> twelve values, the key
        (unittype, limit) for a default and (zone, unittype, limit, own_year) for an
        exception, own_year False for year 1; a key held twice maps to None. None when
        neither file can be read."""
        limits, named, any_file, unknown = {}, set(), False, set()
        countries = {str(code).strip().lower() for code in self.country_codes}
        for name in (self.DEFAULTS_FILE, self.EXCEPTIONS_FILE):
            table = self._read(name)
            if table is None:
                any_file = any_file or os.path.isfile(os.path.join(self.input_folder, name))
                continue
            any_file = True
            named |= set(table['unittype'].dropna())
            unknown |= set(table.loc[~table['limit'].isin(self.ROW_LIMITS), 'limit'].fillna('(empty)'))
            if name == self.EXCEPTIONS_FILE:
                table = table[table['zone'].isin(countries)
                              & table['year'].isin([self.EVERY_YEAR, int(self.scenario_year)])]
            values = table[list(self.MONTH_COLUMNS)].apply(pd.to_numeric, errors='coerce').to_numpy(float)
            for row, months in zip(table.to_dict('records'), values):
                if row['limit'] not in self.ROW_LIMITS:
                    continue
                if name == self.DEFAULTS_FILE:
                    key = (row['unittype'], row['limit'])
                else:
                    key = (row['zone'], row['unittype'], row['limit'], row['year'] != self.EVERY_YEAR)
                limits[key] = None if key in limits else months
        if not any_file:
            self.logger.log_status(
                f"Neither unit limit table, {self.DEFAULTS_FILE} or {self.EXCEPTIONS_FILE}, is in "
                f"'{self.input_folder}'. The {self.limit} series are not built.",
                level="warn",
            )
            return None
        if unknown:
            self.logger.log_status(
                f"Rows of the unit limit tables with a limit other than "
                f"{' or '.join(self.ROW_LIMITS)} are not read -- {summarise(sorted(unknown))}.",
                level="warn",
            )
        return limits, named

    def limits_of(self, limits: dict, named: set, zone, unittype, limit: str):
        """A unit's twelve values of a limit, 'availability' or 'must_run', from
        `read_limits`: (values, None), (None, None) when nothing holds one, or
        (None, reason)."""
        zone, unittype = str(zone).strip().lower(), self._type_read(str(unittype).strip().lower(), named)
        for key in ((zone, unittype, limit, True), (zone, unittype, limit, False), (unittype, limit)):
            if key in limits:
                if limits[key] is None:
                    return None, f"the tables hold its {limit} twice"
                return limits[key], None
        return None, None

    def _type_read(self, unittype: str, named: set) -> str:
        """The unit type whose limits a unit reads."""
        if unittype in named:
            return unittype
        for suffix in self.type_suffixes:
            if unittype.endswith(suffix) and len(unittype) > len(suffix):
                return unittype[:-len(suffix)]
        return unittype

    # ------------------------------------------------------------------

    def process(self) -> pd.DataFrame:
        if self.limit == 'availability':
            columns = ['unit', 'param_unit', 'time', 'value']
        else:
            columns = ['grid', 'node', 'unit', 'input_output', 'param_gnu', 'time', 'value']
        empty = pd.DataFrame(columns=columns)

        found = self.read_limits()
        if found is None:
            return empty
        limits, named = found
        units = self._units()
        index = model_calendar.run_hours(self.start_year, self.end_year)
        month_of_hour = index.month.to_numpy() - 1

        series, unbuilt = {}, {}
        for rec in units.itertuples(index=False):
            pair = f"{rec.zone} {rec.unittype}"
            availability, why = self.limits_of(limits, named, rec.zone, rec.unittype, 'availability')
            if why:
                unbuilt.setdefault(why, set()).add(pair)
                continue
            if availability is not None and (np.isnan(availability).any()
                                             or ((availability < 0) | (availability > 1)).any()):
                unbuilt.setdefault("an availability missing in a month or outside 0 to 1", set()).add(pair)
                continue
            if self.limit == 'availability':
                if availability is not None:
                    series[str(rec.unit)] = availability[month_of_hour]
                continue
            must_run, why = self.limits_of(limits, named, rec.zone, rec.unittype, 'must_run')
            if why:
                unbuilt.setdefault(why, set()).add(pair)
                continue
            if must_run is None or not np.nansum(must_run) > 0:
                continue    # no must-run: no minimum, and nothing to say
            if np.isnan(must_run).any() or ((must_run < 0) | (must_run > 1)).any():
                unbuilt.setdefault("a must-run missing in a month or outside 0 to 1", set()).add(pair)
                continue
            if availability is None:
                unbuilt.setdefault("a must-run but no availability", set()).add(pair)
                continue
            if not (pd.notna(rec.capacity) and float(rec.capacity) > 0) or pd.isna(rec.node) or pd.isna(rec.grid):
                unbuilt.setdefault("no capacity, grid or node in unitdata to scale the must-run",
                                   set()).add(str(rec.unit))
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
            count = sum(len(names) for names in unbuilt.values())
            detail = '; '.join(f"{summarise(sorted(names))}: {reason}"
                               for reason, names in sorted(unbuilt.items()))
            self.logger.log_status(
                f"No {what} series for {count} zone and unit type pair(s) or unit(s) -- "
                f"{detail}. These keep their constant availability and no minimum.",
                level="warn",
            )
        if not series:
            if not unbuilt:
                self.logger.log_status(
                    f"The unit limit tables give no {what} for a unit of the configured countries. "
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
