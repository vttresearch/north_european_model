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
    stored energy. The same 52 weeks are written for every climate year: the
    limits are a pattern, not weather.

    Between two weeks the limit moves in a straight line, and from week 52 it
    moves on to week 1, so a year ends where the next begins.

    A node the table has no rows for keeps the constant bounds nodedata gives it,
    and is not reported: which storages have a seasonal band is a property of the
    table, the same every run. docs/hydro-pecd42.html is the documentation and
    carries the reasoning: where the shares of a scenario come from and why the
    weeks are joined by straight lines.

    Parameters
    ----------
    input_folder : str
        Folder holding ``hydro_level_limits.csv``, pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries the run includes.
    start_year, end_year : int
        First and last climate year.
    df_nodedata : pd.DataFrame
        Merged nodedata, for the storage sizes.

    Returns
    -------
    main_result : pd.DataFrame
        Long format ['grid', 'node', 'param_gnBoundaryTypes', 'time', 'value'], MWh.
    frames['boundarydata'] : pd.DataFrame
        One row per (grid, node, boundary type) that got a series, stating
        usetimeseries. Without it the workbook would write the node's nodedata
        constant and Backbone would never look at the series.
    """

    #: Bounds are stored energy.
    value_sign = "non_negative"

    MAXVARIABLE = 'upwardLimit'
    MINVARIABLE = 'downwardLimit'

    #: The storage size is read from nodedata, never kept as a copy here.
    requires_source_data = {'nodedata': ('node', MAXVARIABLE)}

    LIMITS_FILE = 'hydro_level_limits.csv'
    reads_input_files = (LIMITS_FILE,)

    #: The table's columns. `source` is free text, for the reader of the file.
    COLUMNS = ('zone', 'grid', 'week', 'floor', 'ceiling')
    WEEKS = 52

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        required_params = ['input_folder', 'country_codes', 'start_year', 'end_year', 'df_nodedata']
        missing_params = [param for param in required_params if param not in kwargs]
        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")
        for param in required_params:
            setattr(self, param, kwargs[param])

        self.limits_file = os.path.join(self.input_folder, self.LIMITS_FILE)
        self.start_date = pd.Timestamp(f"{self.start_year}-01-01")
        self.end_date = pd.Timestamp(f"{self.end_year}-12-31 23:00")

    def _node_sizes(self) -> dict:
        """Node -> storage size in MWh from nodedata ``upwardLimit``, where it is a number above zero.

        Each cell is converted on its own: nodedata arrives under the source-data
        conventions, where an all-NA column is ``object``.
        """
        frame = self.df_nodedata
        if frame is None or getattr(frame, 'empty', True):
            return {}
        columns = {str(c).lower(): c for c in frame.columns}
        node_col, size_col = columns.get('node'), columns.get(self.MAXVARIABLE.lower())
        if node_col is None or size_col is None:
            return {}
        sizes = {}
        for node, size in zip(frame[node_col], frame[size_col]):
            value = pd.to_numeric(size, errors='coerce')
            if not pd.isna(node) and pd.notna(value) and float(value) > 0:
                sizes[str(node)] = float(value)
        return sizes

    def _nodes_in_model(self) -> set:
        frame = self.df_nodedata
        if frame is None or getattr(frame, 'empty', True):
            return set()
        columns = {str(c).lower(): c for c in frame.columns}
        if 'node' not in columns:
            return set()
        return {str(node) for node in frame[columns['node']] if not pd.isna(node)}

    def _over_the_years(self, weekly: np.ndarray) -> np.ndarray:
        """52 weekly values, each the level at its week's beginning, as hourly values over the climate years.

        Week k begins 7 * (k - 1) days into the year. Between two beginnings the
        value moves in a straight line; after week 52's it moves to week 1's,
        reached 364 days in and held for the day or two that are left.
        """
        points = np.append(weekly, weekly[0])
        blocks = []
        for year in range(int(self.start_year), int(self.end_year) + 1):
            hours = len(pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq='60min'))
            position = np.minimum(np.arange(hours) / (24.0 * 7.0), float(self.WEEKS))
            blocks.append(np.interp(position, np.arange(self.WEEKS + 1), points))
        return np.concatenate(blocks)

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

        countries = {str(code).strip().upper() for code in self.country_codes}
        table = table[table['zone'].astype(str).str.strip().str.upper().isin(countries)
                      & table['week'].between(1, self.WEEKS)].copy()
        table['node'] = table['zone'].astype(str).str.strip() + '_' + table['grid'].astype(str).str.strip()
        model_nodes, sizes = self._nodes_in_model(), self._node_sizes()

        index = pd.date_range(self.start_date, self.end_date, freq='60min')
        series, rows, unbuilt = {}, [], []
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
            for boundary, column in ((self.MINVARIABLE, 'floor'), (self.MAXVARIABLE, 'ceiling')):
                values = self._over_the_years(shares[column].to_numpy(float)) * sizes[node]
                if not values.sum() > 0:
                    continue    # a floor of zero all year is no floor: the constant says the same
                series[(node, boundary)] = values
                rows.append({'grid': node.split('_')[1], 'node': node,
                             'param_gnboundarytypes': boundary, 'usetimeseries': 1})

        self.frames['boundarydata'] = pd.DataFrame(
            rows, columns=['grid', 'node', 'param_gnboundarytypes', 'usetimeseries'])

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
