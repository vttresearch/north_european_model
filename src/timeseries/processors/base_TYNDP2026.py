"""
What the processors that read TYNDP 2026's weather scenario files share.

A module named ``base_*.py`` in this folder holds a base class for a family of
processors, not a processor. Two things follow from the name, and nothing else has to
know the file exists: the cache watches every ``base_*.py`` and reruns the
timeseries phase when one changes (a processor is hashed by its own file, never by
what it inherits from), and the tests that sweep the folder for processors skip it.
``base_processor.py`` is the first of them, the base of every processor.

This family reads a file with one row per hour of a target year and weather
scenario, and one column per model zone:

    target_year, weather_scenario, hour, <zone>, <zone>, ...

`WeatherScenarioProcessor` picks the scenario year's rows of one weather scenario,
proves they are the hours 1 to 8760 once each, and repeats them for every climate
year of the config. `WeatherScenarioDemand` adds the demand table: which nodes a
zone has, and the loop that turns each zone's column into its nodes' series.

    WeatherScenarioProcessor      VRE_TYNDP2026
        WeatherScenarioDemand     elec_demand_TYNDP2026, EV_charging_TYNDP2026

docs/tyndp2026-weather-timeseries.html and docs/ev-charging-timeseries.html are the
documentation of the processors themselves.
"""
import calendar
import os

import numpy as np
import pandas as pd

from src.timeseries.processors.base_processor import BaseProcessor
from src.utils import summarise


class WeatherScenarioProcessor(BaseProcessor):
    """
    Reads one weather scenario of one scenario year from a profile file.

    A weather scenario is a year of 8760 hours with no calendar year of its own, so
    the same hours are written for every climate year of the config.

    A subclass names its file and says how the messages speak of it, lists the
    kwargs it needs beside the shared ones in `REQUIRED`, and writes `process`.

    Parameters
    ----------
    input_folder : str
        Folder holding `PROFILE_FILE`, pre-joined by ProcessorRunner.
    country_codes : list of str
        Countries the run includes. The authority on spelling.
    start_year, end_year : int
        First and last climate year.
    scenario_year : int
        The file's `target_year` to read.
    weather_scenario : str, optional
        The file's `weather_scenario` to read, e.g. `WS003`. Needed when the file
        holds several for the scenario year. `history` reads instead one block
        a climate year, labelled `CY<year>` and holding that calendar year's
        own hours, 8784 in a leap year.
    """

    #: The `weather_scenario` that reads a block a climate year.
    HISTORY = 'history'

    #: The file read from `input_folder`. A subclass also lists it in
    #: `reads_input_files`, which is what the cache reads.
    PROFILE_FILE = ''
    #: How a message names the file, and the script that writes it.
    FILE_LABEL = 'profile file'
    WRITTEN_BY = ''
    #: Said after "holds no rows for the scenario year", with `{year}` filled in.
    EMPTY_YEAR_HINT = ''
    #: When set, an info line says which scenario was read: "<this> of 2030,
    #: weather scenario WS003."
    READ_NOTE = None

    #: The kwargs every processor of the family refuses to start without, and
    #: the ones a subclass adds.
    SHARED_REQUIRED = ('input_folder', 'country_codes', 'start_year', 'end_year',
                       'scenario_year')
    REQUIRED = ()

    #: The columns of the file that are not a zone.
    INDEX_COLUMNS = ('target_year', 'weather_scenario', 'hour')

    #: Hours in a weather scenario. It has no leap day; see `year_values`.
    STANDARD_YEAR_HOURS = 8760

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        required_params = [*self.SHARED_REQUIRED, *self.REQUIRED]
        missing_params = [param for param in required_params if param not in kwargs]
        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")
        for param in required_params:
            setattr(self, param, kwargs[param])

        self.weather_scenario = kwargs.get('weather_scenario')
        #: The weather scenario `read_profiles` read, once it has.
        self.used_scenario = None

        self.input_file = os.path.join(self.input_folder, self.PROFILE_FILE)
        self.start_date = pd.Timestamp(f"{self.start_year}-01-01")
        self.end_date = pd.Timestamp(f"{self.end_year}-12-31 23:00")

    # ------------------------------------------------------------------
    # The profile file
    # ------------------------------------------------------------------

    def read_profiles(self, nothing: str):
        """The file's rows for this scenario year and weather scenario, ordered by
        hour, or None having said why. `nothing` is the sentence that says what
        cannot be built as a result."""
        if not os.path.isfile(self.input_file):
            self.logger.log_status(
                f"The {self.FILE_LABEL} '{self.input_file}' is not there. {nothing} "
                f"{self.WRITTEN_BY} writes it.",
                level="warn",
            )
            return None

        df = self.read_input_csv(self.input_file)
        missing = [c for c in self.INDEX_COLUMNS if c not in df.columns]
        if missing:
            self.logger.log_status(
                f"'{self.input_file}' has no {', '.join(missing)} column. {nothing}",
                level="error",
            )
            return None

        df = df[df['target_year'] == int(self.scenario_year)]
        if df.empty:
            self.logger.log_status(
                f"'{self.input_file}' holds no rows for the scenario year "
                f"{self.scenario_year}. {nothing}"
                + self.EMPTY_YEAR_HINT.format(year=self.scenario_year),
                level="warn",
            )
            return None

        if self.history:
            return self._read_history(df, nothing)

        scenarios = sorted(df['weather_scenario'].astype(str).unique())
        wanted = self.weather_scenario
        if wanted is None:
            wanted = scenarios[0]
            if len(scenarios) > 1:
                self.logger.log_status(
                    f"'{self.input_file}' holds {len(scenarios)} weather scenarios for "
                    f"{self.scenario_year} and the spec names none. Using {wanted}; set "
                    f"weather_scenario in the spec to choose.",
                    level="warn",
                )
        elif wanted not in scenarios:
            self.logger.log_status(
                f"'{self.input_file}' holds no rows for weather scenario {wanted} in "
                f"{self.scenario_year}; it has {', '.join(scenarios)}. {nothing}",
                level="warn",
            )
            return None
        df = df[df['weather_scenario'].astype(str) == wanted].sort_values('hour')

        hours = df['hour'].to_numpy()
        expected = np.arange(1, self.STANDARD_YEAR_HOURS + 1)
        if len(hours) != len(expected) or not (hours == expected).all():
            self.logger.log_status(
                f"'{self.input_file}' does not hold the hours 1 to "
                f"{self.STANDARD_YEAR_HOURS} once each for {self.scenario_year} {wanted} "
                f"({len(hours)} row(s)). {nothing}",
                level="error",
            )
            return None

        self.used_scenario = wanted
        if self.READ_NOTE:
            self.logger.log_status(
                f"{self.READ_NOTE} of {self.scenario_year}, weather scenario {wanted}.",
                level="info",
            )
        return df.reset_index(drop=True)

    @property
    def history(self) -> bool:
        return str(self.weather_scenario or '').strip().lower() == self.HISTORY

    def _read_history(self, df: pd.DataFrame, nothing: str):
        """The blocks `CY<year>` of the config's climate years, one after another, or
        None having said which years the file lacks or holds wrongly."""
        labels = df['weather_scenario'].astype(str)
        blocks, faults = [], []
        for year in self.climate_years:
            block = df[labels == f"CY{year}"].sort_values('hour')
            hours = 8784 if calendar.isleap(year) else 8760
            if len(block) != hours or not (block['hour'].to_numpy() == np.arange(1, hours + 1)).all():
                faults.append(year)
                continue
            blocks.append(block)
        if faults:
            self.logger.log_status(
                f"'{self.input_file}' does not hold the hours of climate year(s) "
                f"{summarise([str(y) for y in faults])} once each, as blocks CY<year> of "
                f"{self.scenario_year}. {nothing}",
                level="error",
            )
            return None
        self.used_scenario = self.HISTORY
        if self.READ_NOTE:
            self.logger.log_status(
                f"{self.READ_NOTE} of {self.scenario_year}, a block a climate year.",
                level="info",
            )
        return pd.concat(blocks).reset_index(drop=True)

    def zone_columns(self, profiles: pd.DataFrame) -> dict:
        """Upper-cased zone code -> the file's column for it."""
        return {
            str(c).strip().upper(): c for c in profiles.columns if c not in self.INDEX_COLUMNS
        }

    # ------------------------------------------------------------------
    # From the scenario's year to the config's climate years
    # ------------------------------------------------------------------

    @property
    def climate_years(self) -> range:
        return range(int(self.start_year), int(self.end_year) + 1)

    @property
    def output_index(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start_date, self.end_date, freq='60min')

    def year_values(self, standard_year: np.ndarray, year: int) -> np.ndarray:
        """One calendar year of hourly values from the scenario's 8760.

        A weather scenario has no leap day. A leap year takes the last day a
        second time, the convention the demand profiles follow.
        """
        if calendar.isleap(year):
            return np.concatenate([standard_year, standard_year[-24:]])
        return standard_year

    def over_climate_years(self, standard_year: np.ndarray) -> np.ndarray:
        """The scenario's year once for every climate year of the config. History
        is already a block a climate year, and is returned as it is."""
        if self.history:
            return np.asarray(standard_year)
        return np.concatenate([self.year_values(standard_year, year)
                               for year in self.climate_years])

    # ------------------------------------------------------------------
    # Saying what was not built, and the output's shape
    # ------------------------------------------------------------------

    @staticmethod
    def unbuilt_detail(unbuilt) -> str:
        """`(name, reason)` pairs as "A, B, C: reason; D: other reason"."""
        by_reason = {}
        for name, reason in sorted(unbuilt):
            by_reason.setdefault(reason, []).append(name)
        return '; '.join(f"{summarise(names)}: {reason}"
                         for reason, names in sorted(by_reason.items()))

    def long_frame(self, columns: dict, key: str, value: str, *, negate: bool = False):
        """{node: hourly values} as the long frame [key, 'node', 'time', 'value']."""
        result = pd.DataFrame(columns, index=self.output_index).reset_index(names='time')
        result = result.melt(id_vars=['time'], var_name='node', value_name='value')
        if negate:
            result['value'] = -result['value']
        result[key] = value
        return result[[key, 'node', 'time', 'value']]


class WeatherScenarioDemand(WeatherScenarioProcessor):
    """
    A weather scenario file read as demand: `ts_influx`, negative.

    The demand table decides which nodes there are, and this class walks its
    zones. A subclass says in `build_zone` what a zone's column becomes for the
    zone's nodes, and in `report_built` what the build is told.

    Parameters, beside the family's
    ----------
    df_annual_demands : pd.DataFrame
        Demand rows already filtered to this processor's `demand_grid`.
    demand_grid : str
        The grid written into the output.
    """

    #: Demand is written as negative `ts_influx`.
    value_sign = "non_positive"

    #: The demand table column read by name; see
    #: source_workbook_shape.DERIVATION_INPUTS.
    reads_source_columns = ("twh/year",)

    #: demanddata reaches the processor as df_annual_demands, already filtered
    #: to its demand_grid by ProcessorRunner. These are the columns read from it.
    requires_source_data = {'demanddata': ('country', 'node', 'twh/year')}

    REQUIRED = ('df_annual_demands', 'demand_grid')

    #: How the "no column for its zone" reason names the file.
    FILE_WORD = 'file'

    def _column(self, df, name):
        """A column by case-folded name, or None. Headers keep the spelling of
        whichever workbook was read first."""
        for col in df.columns:
            if str(col).strip().lower() == name:
                return col
        return None

    def demand_rows_by_country(self):
        """Demand rows grouped by case-folded country code, or None when the
        table lacks a column this needs."""
        df = self.df_annual_demands
        columns = {name: self._column(df, name) for name in ('country', 'node', 'twh/year')}
        missing = [name for name, column in columns.items() if column is None]
        if missing:
            self.logger.log_status(
                f"The {self.demand_grid} demand table has no {' or '.join(missing)} column, "
                f"so its rows cannot be turned into nodes. Columns received: "
                f"{', '.join(str(c) for c in df.columns)}. No {self.demand_grid} demand can "
                f"be built.",
                level="error",
            )
            return None
        grouped = {}
        for _, row in df.iterrows():
            country = row[columns['country']]
            if pd.isna(country):
                continue
            grouped.setdefault(str(country).strip().lower(), []).append(
                {'node': str(row[columns['node']]), 'twh': row[columns['twh/year']]}
            )
        return grouped

    def build_zone(self, country, nodes, values, unbuilt) -> dict:
        """{node: hourly values over the climate years} for one zone.

        `nodes` are the zone's demand rows, `{'node', 'twh'}` each, and `values`
        the zone's column of the file. A node that cannot be built is appended to
        `unbuilt` as `(node, reason)`.
        """
        raise NotImplementedError

    def report_built(self, columns: dict) -> None:
        """The info lines about what was built, before any warning about what was not."""
        raise NotImplementedError

    def process(self) -> pd.DataFrame:
        """
        Returns
        -------
        pd.DataFrame
            Long format ['grid', 'node', 'time', 'value'], hourly, value negative.
        """
        empty = pd.DataFrame(columns=['grid', 'node', 'time', 'value'])
        rows_by_country = self.demand_rows_by_country()
        if rows_by_country is None:
            return empty

        countries = [
            code for code in self.country_codes
            if str(code).strip().lower() in rows_by_country
        ]
        if not countries:
            self.logger.log_status(
                f"No configured country has any {self.demand_grid} demand row. "
                f"Nothing to build.",
                level="warn",
            )
            self.nothing_to_build = True
            return empty

        profiles = self.read_profiles(f"No {self.demand_grid} demand time series can be built.")
        if profiles is None:
            return empty
        zone_columns = self.zone_columns(profiles)

        columns, unbuilt = {}, []
        for country in countries:
            nodes = rows_by_country[str(country).strip().lower()]
            column = zone_columns.get(str(country).strip().upper())
            if column is None:
                unbuilt.extend((row['node'], f"the {self.FILE_WORD} has no column for its zone")
                               for row in nodes)
                continue
            columns.update(self.build_zone(country, nodes, profiles[column], unbuilt))

        self.report_built(columns)
        if unbuilt:
            self.logger.log_status(
                f"No {self.demand_grid} demand for {len(unbuilt)} node(s) -- "
                f"{self.unbuilt_detail(unbuilt)}. These reach GAMS as zero demand.",
                level="warn",
            )
        if not columns:
            return empty
        return self.long_frame(columns, 'grid', self.demand_grid, negate=True)
