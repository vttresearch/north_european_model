import calendar
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.timeseries.processors.base_processor import BaseProcessor
from src.timeseries.timeseries_helpers import (
    fold_zone_rows,
    nodes_present_in_nodedata,
    read_zone_factors,
    read_zone_folding,
)
from src.utils import summarise


class hydro_inflow_PECD42(BaseProcessor):
    """
    Hydro inflow from PECD 4.2, as the Copernicus Climate Data Store serves it.

    Copernicus has four inflow series per zone, each a week's energy in MWh:
    reservoir (``HRI``), run-of-river (``HRR``), run-of-river with pondage
    (``HPI``) and open-loop pumped storage (``HOL``). One file is one series and
    one year. This processor reads the files as they come, with no repair, and
    writes them as ``ts_influx`` in MWh per hour: an hour gets a 168th of its
    week. The only change to a value is a zone's factor, where the spec gives one.

    Two ways of reading, and the spec says which:

    - **On the calendar** (no ``weather_scenario``): the folder's files laid on
      the calendar for the climate years of the config. The folder holds one
      climate source: the history (reanalysis), or one climate model's
      projection under one emission scenario, whose years are the calendar's.
    - **A weather scenario** (``weather_scenario`` in the spec): one projected
      year of one climate model, which is what a TYNDP 2026 weather scenario is.
      ``weather_scenarios.csv`` in the input folder names the model and year of
      each scenario. The year's 8760 hours are written for every climate year of
      the config, as the other weather scenario processors do.

    Only the nodes ``nodedata`` carries are built. Water for a kind a zone has no
    plant of is not an absence to report; a plant with no water is.

    docs/hydro-pecd42.html is the documentation.

    Parameters
    ----------
    input_folder : str
        Folder holding the Copernicus CSV files, pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries the run includes.
    start_year, end_year : int
        First and last climate year.
    df_nodedata : pd.DataFrame
        Merged nodedata: which hydro nodes the model has.
    weather_scenario : str, optional
        A weather scenario of ``weather_scenarios.csv``, e.g. ``WS003``. Needs
        ``scenario_year``, which ProcessorRunner passes.
    zone_folding : dict, optional
        A model zone made of several zones of the files, summed:
        ``{'ITS0': ['ITCS', 'ITS1', 'ITCA', 'ITSI', 'ITSA']}``.
    zone_factors : dict, optional
        One factor per zone of the files, on every series, week and year of the
        zone, before folding: ``{'NOS1': 0.746, 'NOS3': 1.380}``. A zone without
        one is as served.

    Returns
    -------
    main_result : pd.DataFrame
        Long format ['grid', 'node', 'time', 'value'], hourly, MWh per hour.
    """

    #: Inflow is energy arriving.
    value_sign = "non_negative"

    #: nodedata answers which hydro nodes exist; nothing else is read from it.
    requires_source_data = {'nodedata': ('node',)}

    #: Every Copernicus file of the folder, and the weather scenario table.
    reads_input_files = ('*.csv',)

    #: The series code in a file name -> the grid its water goes to. The model has
    #: no pondage kind: those plants are run-of-river with a small pond.
    SERIES_GRID = {'HRI': 'reservoir', 'HRR': 'ror', 'HPI': 'ror', 'HOL': 'psOpen'}

    #: The grids whose nodes take inflow, and so are worth a line when they get none.
    INFLOW_GRIDS = ('reservoir', 'ror', 'psOpen')

    #: In the input folder: target_year, weather_scenario, climate_model, year.
    SCENARIO_FILE = 'weather_scenarios.csv'

    #: A projection file's name spells its climate model in its fourth part.
    FILE_NAME = re.compile(
        r'^(?P<stream>[HP])_[^_]+_[^_]+_(?P<model>[^_]+)_(?P<series>HRI|HRR|HPI|HOL)_'
        r'.*_S(?P<start>\d{8})\d{4}_E(?P<end>\d{8})\d{4}_.*\.csv$'
    )

    HOURS_A_WEEK = 168
    STANDARD_YEAR_HOURS = 8760

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        required_params = ['input_folder', 'country_codes', 'start_year', 'end_year', 'df_nodedata']
        missing_params = [param for param in required_params if param not in kwargs]
        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")
        for param in required_params:
            setattr(self, param, kwargs[param])

        self.weather_scenario = kwargs.get('weather_scenario')
        self.scenario_year = kwargs.get('scenario_year')
        self.zone_folding = read_zone_folding(kwargs.get('zone_folding'))
        self.zone_factors = read_zone_factors(kwargs.get('zone_factors'))

        self.start_date = pd.Timestamp(f"{self.start_year}-01-01")
        self.end_date = pd.Timestamp(f"{self.end_year}-12-31 23:00")

    # ------------------------------------------------------------------
    # The files
    # ------------------------------------------------------------------

    def _files(self, stream: str | None = None, model: str | None = None) -> list:
        """(path, grid, first week's Monday, last week's Monday) of the folder's files of one
        stream, or of every stream when none is named."""
        return [(path, grid, start, end)
                for path, grid, start, end, _ in self._sources(stream, model)]

    def _sources(self, stream: str | None = None, model: str | None = None) -> list:
        """As `_files`, each with the climate source it is of: (stream, model, scenario)."""
        found = []
        if not os.path.isdir(self.input_folder):
            return found
        for path in sorted(Path(self.input_folder).glob('*.csv')):
            name = self.FILE_NAME.match(path.name)
            if not name or (stream and name['stream'] != stream) or (model and name['model'] != model):
                continue
            parts = path.name[:-4].split('_')
            scenario = parts[17] if len(parts) == 22 else ''
            found.append((path, self.SERIES_GRID[name['series']],
                          pd.Timestamp(name['start']), pd.Timestamp(name['end']),
                          (name['stream'], name['model'] if name['stream'] == 'P' else 'ERA5', scenario)))
        return found

    def _read_file(self, path) -> pd.DataFrame:
        """One file as long rows ['week_start', 'zone', 'mwh'].

        The lines above the row starting ``Date`` are metadata. They state the
        unit, and anything but MWh stops the processor: the series would be
        written at the wrong size with nothing downstream able to tell.
        """
        header = []
        with open(path, encoding='utf-8', errors='replace') as handle:
            for line in handle:
                if line.startswith('Date'):
                    break
                header.append(line.strip())
        unit = next((header[i + 1].lstrip('# ').strip() for i, line in enumerate(header[:-1])
                     if line.lstrip('# ').strip() == 'Unit'), None)
        if unit != 'MWh':
            self._reject(
                f"[{path}] states the unit '{unit}', not MWh. The inflow would be written at "
                f"the wrong size. No GDX output will be written."
            )
        frame = self.read_input_csv(path, skiprows=len(header))
        frame = frame.rename(columns={frame.columns[0]: 'week_start'})
        frame['week_start'] = pd.to_datetime(frame['week_start'])
        long = frame.melt(id_vars=['week_start'], var_name='zone', value_name='mwh')
        long['zone'] = long['zone'].astype(str).str.strip().str.upper()
        long['mwh'] = pd.to_numeric(long['mwh'], errors='coerce')
        return long

    def _weekly(self, files: list, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        """The weeks that overlap [first, last] as rows ['week_start', 'zone', 'grid', 'mwh'].

        Run-of-river and pondage of one zone add up, a zone's factor multiplies
        its rows, and the source zones of a folded zone add up after that.
        """
        parts = []
        for path, grid, start, end in files:
            if end + pd.Timedelta(7, unit='D') <= first or start > last:
                continue
            parts.append(self._read_file(path).assign(grid=grid))
        if not parts:
            return pd.DataFrame(columns=['week_start', 'zone', 'grid', 'mwh'])
        weekly = pd.concat(parts, ignore_index=True)
        weekly = weekly.groupby(['week_start', 'zone', 'grid'], as_index=False)['mwh'].sum(min_count=1)
        if self.zone_factors:
            weekly['mwh'] = weekly['mwh'] * weekly['zone'].map(self.zone_factors).fillna(1.0)
            unknown = sorted(set(self.zone_factors) - set(weekly['zone']))
            if unknown:
                self.logger.log_status(
                    f"zone_factors names {len(unknown)} zone(s) the inflow files have no "
                    f"column for -- {summarise(unknown)}. Their factor is not used.",
                    level="warn",
                )
        weekly, missing = fold_zone_rows(weekly, self.zone_folding, zone_column='zone',
                                         key_columns=['week_start', 'grid'], value_columns=['mwh'])
        # A source zone the files do not have at all is said once. One that lacks a
        # kind is ordinary: it has no plant of that kind.
        zones = set(weekly['zone']) | {s for sources in self.zone_folding.values() for s in sources}
        absent = {zone: [s for s in sources if s not in zones] for zone, sources in missing.items()}
        absent = {zone: sources for zone, sources in absent.items() if sources}
        if absent:
            detail = '; '.join(f"{zone}: {', '.join(sources)}" for zone, sources in sorted(absent.items()))
            self.logger.log_status(
                f"The inflow files have no column for {sum(map(len, absent.values()))} source "
                f"zone(s) of a folded zone -- {detail}. The fold is made of the others.",
                level="warn",
            )
        return weekly

    def _hourly(self, weekly: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
        """MWh per hour for each hour, one column a node.

        An hour takes a 168th of the week it lies in; a week starts on a Monday.
        The days after the last week read, at most six at a year's end, take that
        week's value.
        """
        table = weekly.assign(node=weekly['zone'] + '_' + weekly['grid']).pivot_table(
            index='week_start', columns='node', values='mwh', aggfunc='sum')
        mondays = hours.normalize() - pd.to_timedelta(hours.dayofweek, unit='D')
        wanted = pd.DatetimeIndex(mondays.unique()).sort_values()
        table = table.reindex(table.index.union(wanted)).sort_index().ffill(limit=1).reindex(wanted)
        hourly = table.reindex(mondays) / self.HOURS_A_WEEK
        hourly.index = hours
        return hourly

    # ------------------------------------------------------------------
    # The two streams
    # ------------------------------------------------------------------

    def _calendar(self):
        """(hourly frame over the climate years, what was read in words), or (None, None).

        The folder's files, of one climate source, on the calendar: the history's
        years or a projection's are the climate years read.
        """
        sources = self._sources()
        if not sources:
            self.logger.log_status(
                f"'{self.input_folder}' holds no PECD 4.2 hydro inflow file. No hydro inflow "
                f"can be built. download_timeseries.py fetches the folders a config reads; "
                f"see docs/climate-sources.html.",
                level="warn",
            )
            return None, None
        kinds = sorted({source for *_, source in sources})
        if len(kinds) > 1:
            named = ', '.join(f"{model} {scenario}".replace(' NA---', '') for _, model, scenario in kinds)
            self._reject(
                f"[{self.input_folder}] holds the inflow of {len(kinds)} climate sources ({named}), "
                f"and a year of one would follow a year of another. A folder holds one source; "
                f"see docs/climate-sources.html. No GDX output will be written."
            )
        stream, model, scenario = kinds[0]
        files = [(path, grid, start, end) for path, grid, start, end, _ in sources]
        weekly = self._weekly(files, self.start_date, self.end_date)
        hours = pd.date_range(self.start_date, self.end_date, freq='60min')
        hourly = self._hourly(weekly, hours)
        empty_years = [year for year in range(int(self.start_year), int(self.end_year) + 1)
                       if hourly[hourly.index.year == year].isna().all().all()]
        if empty_years:
            self.logger.log_status(
                f"'{self.input_folder}' has no inflow file for {len(empty_years)} climate "
                f"year(s) -- {summarise(empty_years)}. Their hours have no inflow.",
                level="warn",
            )
        what = ("history" if stream == 'H'
                else f"climate model {model} under {scenario.replace('SP', 'SSP', 1)}")
        return hourly, f"{what}, {self.start_year} to {self.end_year}"

    def _scenario(self):
        """(hourly frame over the climate years, what was read in words), or (None, None)."""
        nothing = "No hydro inflow can be built."
        table_file = os.path.join(self.input_folder, self.SCENARIO_FILE)
        if not os.path.isfile(table_file):
            self.logger.log_status(
                f"'{table_file}' is not there, so weather scenario {self.weather_scenario} "
                f"cannot be read as a climate model and year. {nothing}",
                level="warn",
            )
            return None, None
        table = self.read_input_csv(table_file)
        needed = ('target_year', 'weather_scenario', 'climate_model', 'year')
        absent = [column for column in needed if column not in table.columns]
        if absent:
            self.logger.log_status(
                f"'{table_file}' has no {', '.join(absent)} column. {nothing}", level="error")
            return None, None
        row = table[(table['target_year'] == int(self.scenario_year))
                    & (table['weather_scenario'].astype(str) == str(self.weather_scenario))]
        if len(row) != 1:
            self.logger.log_status(
                f"'{table_file}' has {len(row)} row(s) for weather scenario "
                f"{self.weather_scenario} of {self.scenario_year}; one is needed. {nothing}",
                level="warn",
            )
            return None, None
        model, year = str(row['climate_model'].iloc[0]), int(row['year'].iloc[0])

        first = pd.Timestamp(f"{year}-01-01")
        hours = pd.date_range(first, periods=self.STANDARD_YEAR_HOURS, freq='60min')
        files = [f for f in self._files('P', model)
                 if f[2] <= hours[-1] and f[3] + pd.Timedelta(7, unit='D') > first]
        if not any(f[2] <= first for f in files):
            self.logger.log_status(
                f"'{self.input_folder}' holds no PECD 4.2 hydro inflow file of climate model "
                f"{model} for {year}, which weather scenario {self.weather_scenario} of "
                f"{self.scenario_year} is. {nothing} copernicusAPI/query-pecd.py fetches them: "
                f"hydro_inflow - szon {year} <folder> --model {model}.",
                level="warn",
            )
            return None, None
        standard = self._hourly(self._weekly(files, first, hours[-1]), hours)

        # A weather scenario has no calendar year of its own: its 8760 hours are
        # written for every climate year, and a leap year takes the last day twice.
        blocks = []
        for climate_year in range(int(self.start_year), int(self.end_year) + 1):
            values = standard.to_numpy()
            if calendar.isleap(climate_year):
                values = np.concatenate([values, values[-24:]])
            blocks.append(values)
        hourly = pd.DataFrame(np.concatenate(blocks), columns=standard.columns,
                              index=pd.date_range(self.start_date, self.end_date, freq='60min'))
        return hourly, f"weather scenario {self.weather_scenario}, climate model {model}, {year}"

    # ------------------------------------------------------------------

    def process(self) -> pd.DataFrame:
        """
        Returns
        -------
        pd.DataFrame
            Long format ['grid', 'node', 'time', 'value'], hourly, MWh per hour.
        """
        empty = pd.DataFrame(columns=['grid', 'node', 'time', 'value'])
        suffixes = tuple('_' + grid for grid in self.INFLOW_GRIDS)
        countries = {str(code).strip().upper() for code in self.country_codes}
        model_nodes = {node for node in nodes_present_in_nodedata(self.df_nodedata, suffixes=suffixes)
                       if node.split('_')[0].upper() in countries}
        if not model_nodes:
            self.logger.log_status(
                "No configured country has a hydro node that takes inflow. Nothing to build.",
                level="info",
            )
            self.nothing_to_build = True
            return empty

        hourly, what = self._scenario() if self.weather_scenario else self._calendar()
        if hourly is None:
            return empty

        built = sorted(node for node in hourly.columns if node in model_nodes)
        without = sorted(model_nodes - set(built))
        scaled = (", zones scaled: " + ", ".join(f"{zone} x{factor:g}"
                                                for zone, factor in sorted(self.zone_factors.items()))
                  if self.zone_factors else "")
        self.logger.log_status(
            f"Hydro inflow from PECD 4.2, {what}: {len(built)} node(s){scaled}.", level="info")
        if without:
            self.logger.log_status(
                f"No inflow for {len(without)} hydro node(s) the model has -- "
                f"{summarise(without)}: PECD 4.2 has no series for the zone and kind. "
                f"They reach GAMS without inflow.",
                level="warn",
            )
        if not built:
            return empty

        result = hourly[built].reset_index(names='time').melt(
            id_vars=['time'], var_name='node', value_name='value')
        result['grid'] = result['node'].str.split('_').str[1]
        return result[['grid', 'node', 'time', 'value']]
