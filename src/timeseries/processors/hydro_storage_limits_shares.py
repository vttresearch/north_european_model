import os

import numpy as np
import pandas as pd

from src.timeseries.processors.base_processor import BaseProcessor
from src.utils import summarise


class hydro_storage_limits_shares(BaseProcessor):
    """
    Seasonal storage level limits from a table of weekly shares, as ts_node
    upwardLimit and downwardLimit.

    The table states, per zone, grid and week, the lowest and the highest level a
    storage may hold as a share of its size, at the beginning of the week. The
    size is the node's ``upwardLimit`` in nodedata, in MWh, so a share times it is
    stored energy. The limits are a pattern, not weather, so the 52 weeks are
    written once, and a run of any climate year reads them (``same_every_year``).

    Between two weeks the limit moves in a straight line, and from week 52 it
    moves on to week 1, so a year ends where the next begins.

    A node the table has no rows for keeps the constant bounds nodedata gives it,
    and is not reported: which storages have a seasonal band is a property of the
    table, the same every run.

    Where a storage starts, and ends
    --------------------------------
    The run's first day is the window's, ``bb_timeseries_start``. Every hydro
    storage, a node of one of ``STORAGE_GRIDS`` with a size in nodedata, starts at
    a share of its band on that day: the workbook's ``relative`` where it gives
    one; else, for a kind the limit table has (its grid), its zone's typical share
    of that day from ``hydro_start_shares.csv``; else ``DEFAULT_START_SHARE``. Its
    start level in MWh is that share of the band on the same day, the seasonal one
    or nodedata's constants. A user constraint on the storage's state that gives no
    level, ``constant``, is held at that start level: the storage ends where it
    starts, whatever the day. The day is placed on the weeks as the band's own
    first year places it, so the start is the band's at the file's first hour.
    docs/hydro-pecd42.html is the documentation.

    Parameters
    ----------
    input_folder : str
        Folder holding ``hydro_level_limits.csv`` and ``hydro_start_shares.csv``,
        pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries the run includes.
    start_year, end_year : int
        The years of the one window the series is written on.
    df_nodedata : pd.DataFrame
        Merged nodedata, for the storage sizes and the workbook's start shares.
    window_start : str, optional
        The window's first day, 'MM-DD'. Default '01-01'.
    df_userconstraintdata : pd.DataFrame, optional
        Merged user constraints, for the end levels left to the build.

    Returns
    -------
    main_result : pd.DataFrame
        Long format ['grid', 'node', 'param_gnBoundaryTypes', 'time', 'value'], MWh.
    frames['boundarydata'] : pd.DataFrame
        One row per (grid, node, boundary type) that got a series, stating
        usetimeseries. Without it the workbook would write the node's nodedata
        constant and Backbone would never look at the series. And a ``relative``
        row, the start share, for each storage the build starts.
    frames['userconstraintdata'] : pd.DataFrame
        The ``constant`` of each user constraint whose level is the start's.
    """

    #: Bounds are stored energy.
    value_sign = "non_negative"

    MAXVARIABLE = 'upwardLimit'
    MINVARIABLE = 'downwardLimit'
    START_SHARE = 'relative'

    #: The storage size is read from nodedata, never kept as a copy here, and so
    #: are the workbook's own start shares and the user constraints on a state.
    requires_source_data = {
        'nodedata': ('node', MAXVARIABLE, MINVARIABLE, START_SHARE),
        'userconstraintdata': ('group', '1st dimension', '2nd dimension', 'parameter', 'value'),
    }
    reads_window_start = True
    #: A pattern, not weather: one file, read by every climate year.
    same_every_year = True

    #: The hydro storages a start is chosen for, by grid, besides the limit table's own.
    STORAGE_GRIDS = ('reservoir', 'psOpen', 'psClosed', 'ror')
    #: The start share of a storage the start-share table has none for: the middle of its band.
    DEFAULT_START_SHARE = 0.5

    LIMITS_FILE = 'hydro_level_limits.csv'
    START_FILE = 'hydro_start_shares.csv'
    reads_input_files = (LIMITS_FILE, START_FILE)

    #: The tables' columns. `source` is free text, for the reader of the file.
    COLUMNS = ('zone', 'grid', 'week', 'floor', 'ceiling')
    START_COLUMNS = ('zone', 'week', 'share')
    WEEKS = 52

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        required_params = ['input_folder', 'country_codes', 'start_year', 'end_year', 'df_nodedata']
        missing_params = [param for param in required_params if param not in kwargs]
        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")
        for param in required_params:
            setattr(self, param, kwargs[param])
        self.window_start = str(kwargs.get('window_start') or '01-01')
        self.df_userconstraintdata = kwargs.get('df_userconstraintdata')

        self.limits_file = os.path.join(self.input_folder, self.LIMITS_FILE)
        self.start_file = os.path.join(self.input_folder, self.START_FILE)
        self.start_date = pd.Timestamp(f"{self.start_year}-01-01")
        self.end_date = pd.Timestamp(f"{self.end_year}-12-31 23:00")

    def _node_values(self, column: str) -> dict:
        """Node -> a nodedata column's number, where the cell holds one.

        Each cell is converted on its own: nodedata arrives under the source-data
        conventions, where an all-NA column is ``object`` and 0 is not NA.
        """
        frame = self.df_nodedata
        if frame is None or getattr(frame, 'empty', True):
            return {}
        columns = {str(c).lower(): c for c in frame.columns}
        node_col, value_col = columns.get('node'), columns.get(column.lower())
        if node_col is None or value_col is None:
            return {}
        values = {}
        for node, cell in zip(frame[node_col], frame[value_col]):
            value = pd.to_numeric(cell, errors='coerce')
            if not pd.isna(node) and pd.notna(value):
                values[str(node)] = float(value)
        return values

    def _node_sizes(self) -> dict:
        """Node -> storage size in MWh from nodedata ``upwardLimit``, where it is a number above zero."""
        return {node: size for node, size in self._node_values(self.MAXVARIABLE).items() if size > 0}

    def _nodes_in_model(self) -> set:
        frame = self.df_nodedata
        if frame is None or getattr(frame, 'empty', True):
            return set()
        columns = {str(c).lower(): c for c in frame.columns}
        if 'node' not in columns:
            return set()
        return {str(node) for node in frame[columns['node']] if not pd.isna(node)}

    def _on_the_weeks(self, weekly: np.ndarray, position):
        """52 weekly values, each at its week's beginning, read at a position in weeks
        from 1 January: in a straight line between two beginnings, and after week
        52's on to week 1's, reached 364 days in and held for the day or two left."""
        points = np.append(weekly, weekly[0])
        return np.interp(np.minimum(position, float(self.WEEKS)), np.arange(self.WEEKS + 1), points)

    def _over_the_years(self, weekly: np.ndarray) -> np.ndarray:
        """52 weekly values as hourly values over the years asked for; week k begins
        7 * (k - 1) days into each year."""
        blocks = []
        for year in range(int(self.start_year), int(self.end_year) + 1):
            hours = len(pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq='60min'))
            blocks.append(self._on_the_weeks(weekly, np.arange(hours) / (24.0 * 7.0)))
        return np.concatenate(blocks)

    def _first_day(self) -> float:
        """The window's first day as a position in weeks from 1 January of the first
        year written, as _over_the_years places it: in a leap year a day further on
        from 1 March. 29 February of a year without one is placed on 1 March."""
        month, day = (int(part) for part in self.window_start.split('-'))
        year = int(self.start_year)
        if (month, day) == (2, 29) and not pd.Timestamp(year, 1, 1).is_leap_year:
            month, day = 3, 1
        return (pd.Timestamp(year, month, day) - pd.Timestamp(year, 1, 1)).days / 7.0

    def _start_shares(self) -> dict:
        """Zone -> its 52 weekly start shares, from the start-share table, or {} having said why."""
        if not os.path.isfile(self.start_file):
            return {}
        table = self.read_input_csv(self.start_file)
        absent = [column for column in self.START_COLUMNS if column not in table.columns]
        if absent:
            self.logger.log_status(
                f"'{self.start_file}' has no {', '.join(absent)} column. No storage gets its "
                f"start share from it.", level="error")
            return {}
        countries = {str(code).strip().upper() for code in self.country_codes}
        table = table[table['zone'].astype(str).str.strip().str.upper().isin(countries)]
        shares, refused = {}, []
        for zone, group in table.groupby(table['zone'].astype(str).str.strip()):
            weekly = pd.to_numeric(group.drop_duplicates('week').set_index('week')['share'],
                                   errors='coerce').reindex(range(1, self.WEEKS + 1))
            if weekly.isna().any() or not weekly.between(0, 1).all():
                refused.append(zone)
                continue
            shares[zone] = weekly.to_numpy(float)
        if refused:
            self.logger.log_status(
                f"{len(refused)} zone(s) of '{self.start_file}' do not hold {self.WEEKS} weeks of "
                f"shares from 0 to 1: {summarise(refused)}. Their storages start as the workbook "
                f"says, or at {self.DEFAULT_START_SHARE:g} of their band.", level="warn")
        return shares

    def _open_end_levels(self) -> dict:
        """Node -> the user constraint groups on its state that give no level.

        A group counts when one of its ``v_state`` rows names the node and it has no
        ``constant`` with a value.
        """
        frame = self.df_userconstraintdata
        if frame is None or getattr(frame, 'empty', True):
            return {}
        columns = {str(c).lower(): c for c in frame.columns}
        needed = ('group', '1st dimension', '2nd dimension', 'parameter')
        if any(name not in columns for name in needed):
            return {}
        group, node, parameter = (frame[columns[name]].astype(str).str.strip()
                                  for name in ('group', '2nd dimension', 'parameter'))
        value = (pd.to_numeric(frame[columns['value']], errors='coerce')
                 if 'value' in columns else pd.Series(np.nan, index=frame.index))
        levelled = set(group[(parameter == 'constant') & value.notna()])
        open_levels = {}
        for name, on in zip(group[parameter == 'v_state'], node[parameter == 'v_state']):
            if name not in levelled:
                open_levels.setdefault(on, []).append(name)
        return {on: sorted(set(names)) for on, names in open_levels.items()}

    def _starts(self, grids: set, bands: dict, sizes: dict) -> tuple[list, list]:
        """(boundarydata rows, userconstraintdata rows): each hydro storage's start
        share, where the build chooses it, and the level of each user constraint on
        its state that gives none."""
        start_shares = self._start_shares()
        given = self._node_values(self.START_SHARE)
        floors = self._node_values(self.MINVARIABLE)
        open_levels = self._open_end_levels()
        position = self._first_day()
        kinds = set(self.STORAGE_GRIDS) | grids

        shares, levels, started, from_file = [], [], set(), 0
        for node, size in sorted(sizes.items()):
            zone, _, grid = node.partition('_')
            if grid not in kinds:
                continue
            if node in given:
                share = given[node]
            else:
                if grid in grids and zone in start_shares:
                    share = round(float(self._on_the_weeks(start_shares[zone], position)), 3)
                    from_file += 1
                else:
                    share = self.DEFAULT_START_SHARE
                shares.append({'grid': grid, 'node': node, 'param_gnboundarytypes': self.START_SHARE,
                               'useconstant': 1, 'constant': share})
            started.add(node)
            if node in bands:
                floor, ceiling = (float(self._on_the_weeks(weekly, position)) * size
                                  for weekly in bands[node])
            else:
                floor, ceiling = floors.get(node, 0.0), size
            level = round(floor + share * (ceiling - floor))
            for group in open_levels.get(node, []):
                levels.append({'group': group, '1st dimension': '-', '2nd dimension': '-',
                               '3rd dimension': '-', '4th dimension': '-',
                               'parameter': 'constant', 'value': level})

        if shares or levels:
            self.logger.log_status(
                f"Storage starts on {self.window_start}: {from_file} start share(s) from "
                f"'{self.START_FILE}', {len(shares) - from_file} at {self.DEFAULT_START_SHARE:g} "
                f"of the band, {len(levels)} end level(s) at the start level.", level="info")
        unsized = sorted(node for node in open_levels
                         if node not in started and node.partition('_')[2] in kinds)
        if unsized:
            self.logger.log_status(
                f"{len(unsized)} storage(s) have a user constraint on their state without a "
                f"level, and no size in nodedata to set one from: {summarise(unsized)}. Backbone "
                f"reads the missing level as 0. Give the node an '{self.MAXVARIABLE}', or the "
                f"constraint a 'constant'.", level="warn")
        return shares, levels

    def process(self) -> pd.DataFrame:
        """
        Returns
        -------
        pd.DataFrame
            Long format ['grid', 'node', 'param_gnBoundaryTypes', 'time', 'value'].
        """
        columns = ['grid', 'node', 'param_gnBoundaryTypes', 'time', 'value']
        empty = pd.DataFrame(columns=columns)
        if not os.path.isfile(self.limits_file):
            self.logger.log_status(
                f"The level limit table '{self.limits_file}' is not there. No seasonal storage "
                f"limits are built, so every hydro storage keeps the constant bounds from nodedata.",
                level="warn",
            )
            return empty
        table = self.read_input_csv(self.limits_file)
        absent = [column for column in self.COLUMNS if column not in table.columns]
        if absent:
            self.logger.log_status(
                f"'{self.limits_file}' has no {', '.join(absent)} column. No seasonal storage "
                f"limits can be built.",
                level="error",
            )
            return empty

        # The kinds of storage the table has a band for: the ones its start shares are for.
        grids = set(table['grid'].astype(str).str.strip())
        countries = {str(code).strip().upper() for code in self.country_codes}
        table = table[table['zone'].astype(str).str.strip().str.upper().isin(countries)
                      & table['week'].between(1, self.WEEKS)].copy()
        table['node'] = table['zone'].astype(str).str.strip() + '_' + table['grid'].astype(str).str.strip()
        model_nodes, sizes = self._nodes_in_model(), self._node_sizes()

        index = pd.date_range(self.start_date, self.end_date, freq='60min')
        series, rows, unbuilt, bands = {}, [], [], {}
        for node, group in table.groupby('node', sort=True):
            if model_nodes and node not in model_nodes:
                continue    # a storage the model does not have: nothing to say
            if node not in sizes:
                unbuilt.append((node, f"no usable '{self.MAXVARIABLE}' in nodedata to scale the shares"))
                continue
            group = group.drop_duplicates('week').set_index('week').reindex(range(1, self.WEEKS + 1))
            shares = group[['floor', 'ceiling']].apply(pd.to_numeric, errors='coerce')
            if shares['ceiling'].isna().any() or shares['floor'].isna().any():
                unbuilt.append((node, f"the table does not hold its {self.WEEKS} weeks"))
                continue
            wrong = int(((shares < 0) | (shares > 1)).any(axis=1).sum()
                        + (shares['floor'] > shares['ceiling']).sum())
            if wrong:
                unbuilt.append((node, f"{wrong} week(s) with a share outside 0 to 1 or a floor above its ceiling"))
                continue
            bands[node] = (shares['floor'].to_numpy(float), shares['ceiling'].to_numpy(float))
            for boundary, column in ((self.MINVARIABLE, 'floor'), (self.MAXVARIABLE, 'ceiling')):
                values = self._over_the_years(shares[column].to_numpy(float)) * sizes[node]
                if not values.sum() > 0:
                    continue    # a floor of zero all year is no floor: the constant says the same
                series[(node, boundary)] = values
                rows.append({'grid': node.split('_')[1], 'node': node,
                             'param_gnboundarytypes': boundary, 'usetimeseries': 1})

        starts, levels = self._starts(grids, bands, sizes)
        self.frames['boundarydata'] = pd.DataFrame(
            rows + starts, columns=['grid', 'node', 'param_gnboundarytypes', 'usetimeseries',
                                    'useconstant', 'constant'])
        if levels:
            self.frames['userconstraintdata'] = pd.DataFrame(levels)

        nodes = sorted({node for node, _ in series})
        if nodes:
            self.logger.log_status(
                f"Seasonal storage limits from weekly shares: {len(nodes)} node(s).", level="info")
        if unbuilt:
            by_reason = {}
            for node, reason in unbuilt:
                by_reason.setdefault(reason, []).append(node)
            detail = '; '.join(f"{summarise(names)}: {reason}" for reason, names in sorted(by_reason.items()))
            self.logger.log_status(
                f"No seasonal storage limits for {len(unbuilt)} node(s) the table names -- {detail}. "
                f"These keep whatever constant bounds nodedata gives them.",
                level="warn",
            )
        if not series:
            if not unbuilt:
                self.logger.log_status(
                    "The level limit table names no storage of the configured countries. "
                    "Nothing to build.", level="info")
                self.nothing_to_build = True
            return empty

        parts = [pd.DataFrame({'grid': node.split('_')[1], 'node': node, 'param_gnBoundaryTypes': boundary,
                               'time': index, 'value': values})
                 for (node, boundary), values in series.items()]
        return pd.concat(parts, ignore_index=True)[columns]
