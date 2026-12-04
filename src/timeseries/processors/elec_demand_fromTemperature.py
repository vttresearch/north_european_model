import calendar
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.timeseries.processors.elec_demand_TYNDP2026 import elec_demand_TYNDP2026
from src.utils import summarise


class elec_demand_fromTemperature(elec_demand_TYNDP2026):
    """
    Hourly electricity demand of every climate year, from that year's temperature.

    A target year's base hours, TYNDP 2026's weather scenario with the largest
    weight, are moved hour by hour by how demand follows temperature:

        D_y(h) = D_base(h) + b_heat[hour of day] x (HDD_y - HDD_base)(h)
                           + b_cool[hour of day] x (CDD_y - CDD_base)(h)

    HDD and CDD are degrees of the trailing 24-hour mean of the zone's
    population-weighted temperature under its heating threshold, or over its
    cooling one. Day d of a climate year takes the base's day d, and a leap
    year's 29 February the base's 28th, so the weekdays are the base's. No hour
    falls below the zone's floor.

    The input folder holds what `TYNDP2026-scenario/extract_demand_history.py`
    measured on TYNDP's three weather scenarios of each target year: the base's
    hours (`demand_base.csv`) and their 24-hour mean temperature
    (`temperature_base.csv`), each zone's threshold, floor and coefficients
    (`demand_response.csv`), and the PECD zones a model zone's temperature is
    weighed from (`temperature_zones.csv`). The temperature is PECD 4.2's, from
    the spec's `temperature_sub_folder`: the build's climate source, history or
    a climate model's projection alike.

    The energy is the demand table's, as in `elec_demand_TYNDP2026`: the mean
    climate year of the build carries each node's `twh/year`, and a cold year
    more than a mild one. docs/tyndp2026-weather-timeseries.html is the
    documentation.

    Parameters, beside the family's
    ----------
    temperature_folder : str
        The folder of PECD 4.2 temperature files, pre-joined by ProcessorRunner
        from the spec's `temperature_sub_folder`.
    """

    PROFILE_FILE = 'demand_base.csv'
    TEMPERATURE_BASE_FILE = 'temperature_base.csv'
    RESPONSE_FILE = 'demand_response.csv'
    ZONES_FILE = 'temperature_zones.csv'
    #: The four files of the input folder, and every temperature file of the
    #: temperature folder: the cache reads the same patterns in both.
    reads_input_files = ('*.csv',)
    FILE_LABEL = 'base demand file'
    FILE_WORD = 'demand response'
    WRITTEN_BY = 'TYNDP2026-scenario/extract_demand_history.py'

    REQUIRED = ('df_annual_demands', 'demand_grid', 'temperature_folder')

    #: The trailing mean that stands in for buildings' thermal mass.
    SMOOTHING_HOURS = 24

    #: The `Date` column of every PECD CSV.
    DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    def __init__(self, **kwargs_processor):
        super().__init__(**kwargs_processor)
        #: What `read_profiles` used, for the line `report_built` writes.
        self._base = None
        self._first_temperature = None

    @property
    def history(self) -> bool:
        """The hours are a block a climate year, made here, never one year repeated."""
        return True

    # ------------------------------------------------------------------
    # The input folder
    # ------------------------------------------------------------------

    def _read_year(self, name: str, nothing: str):
        """One file of the input folder narrowed to the scenario year, or None having said why."""
        path = os.path.join(self.input_folder, name)
        if not os.path.isfile(path):
            self.logger.log_status(
                f"'{path}' is not there. {nothing} {self.WRITTEN_BY} writes it.", level="warn")
            return None
        frame = self.read_input_csv(path)
        if 'target_year' not in frame.columns:
            self.logger.log_status(f"'{path}' has no target_year column. {nothing}", level="error")
            return None
        frame = frame[frame['target_year'] == int(self.scenario_year)]
        if frame.empty:
            self.logger.log_status(
                f"'{path}' holds no rows for the scenario year {self.scenario_year}. {nothing} "
                f"{self.WRITTEN_BY} --years {self.scenario_year} writes them.", level="warn")
            return None
        return frame

    def _hours(self, frame: pd.DataFrame, name: str, nothing: str):
        """A file of 8,760 hours a zone as {zone: values}, or None having said why."""
        frame = frame.sort_values('hour')
        hours = frame['hour'].to_numpy()
        if len(hours) != self.STANDARD_YEAR_HOURS or not (hours == np.arange(1, len(hours) + 1)).all():
            self.logger.log_status(
                f"'{name}' does not hold the hours 1 to {self.STANDARD_YEAR_HOURS} once each for "
                f"{self.scenario_year}. {nothing}", level="error")
            return None
        return {str(c).strip().upper(): frame[c].to_numpy(dtype=float)
                for c in frame.columns if c not in ('target_year', 'hour')}

    # ------------------------------------------------------------------
    # Temperature
    # ------------------------------------------------------------------

    def _temperature_files(self) -> dict:
        """{year: path} of the temperature folder's PECD files of the climate years and the year before."""
        found = {}
        folder = Path(self.temperature_folder)
        if not folder.is_dir():
            return found
        wanted = range(int(self.start_year) - 1, int(self.end_year) + 1)
        for path in sorted(folder.glob('*.csv')):
            parts = path.name[:-4].split('_')
            if len(parts) != 22 or not parts[8].startswith('S'):
                continue
            year = int(parts[8][1:5])
            if year in wanted:
                found[year] = path
        return found

    def _read_temperature(self, pecd_zones, nothing: str):
        """PECD zones' hourly temperature from the year before the first climate year, or None."""
        files = self._temperature_files()
        missing = [y for y in self.climate_years if y not in files]
        if missing:
            self.logger.log_status(
                f"'{self.temperature_folder}' has no temperature file for {len(missing)} climate year(s) -- "
                f"{summarise([str(y) for y in missing])}. {nothing} download_timeseries.py fetches the "
                f"folders a config reads.", level="warn")
            return None
        frames = []
        for year, path in sorted(files.items()):
            with open(path, encoding='utf-8-sig', errors='replace') as handle:
                header = next(i for i, line in enumerate(handle) if line.startswith('Date'))
            frame = self.read_input_csv(path, skiprows=header)
            absent = [z for z in pecd_zones if z not in frame.columns]
            if absent:
                self.logger.log_status(
                    f"'{path.name}' has no column for {summarise(absent)}. {nothing}", level="warn")
                return None
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame['Date'], format=self.DATE_FORMAT))
            frames.append(frame[list(pecd_zones)])
        temperature = pd.concat(frames).sort_index()
        wanted = pd.date_range(f"{min(files)}-01-01", self.end_date, freq='60min')
        gaps = wanted.difference(temperature.index)
        if len(gaps) or temperature.index.duplicated().any():
            self.logger.log_status(
                f"'{self.temperature_folder}' misses {len(gaps)} hour(s) or holds one twice, first "
                f"{gaps[0] if len(gaps) else temperature.index[temperature.index.duplicated()][0]}. "
                f"{nothing}", level="error")
            return None
        self._first_temperature = min(files)
        return temperature.loc[wanted]

    @staticmethod
    def base_day_index(year: int) -> np.ndarray:
        """For each hour of a calendar year, the base's hour: day d takes the base's day d,
        and 29 February the 28th, every later day shifting back one."""
        days = 366 if calendar.isleap(year) else 365
        doy = np.arange(days)
        if calendar.isleap(year):
            doy = np.where(doy >= 59, doy - 1, doy)
        return (np.repeat(doy, 24) * 24 + np.tile(np.arange(24), days))

    # ------------------------------------------------------------------
    # The family's hook: the hours, a block a climate year
    # ------------------------------------------------------------------

    def read_profiles(self, nothing: str):
        """The demand of every climate year, as blocks CY<year> one after another, or None."""
        base = self._read_year(self.PROFILE_FILE, nothing)
        t_base = self._read_year(self.TEMPERATURE_BASE_FILE, nothing)
        response = self._read_year(self.RESPONSE_FILE, nothing)
        zones = self._read_year(self.ZONES_FILE, nothing)
        if any(frame is None for frame in (base, t_base, response, zones)):
            return None
        base = self._hours(base, self.PROFILE_FILE, nothing)
        t_base = self._hours(t_base, self.TEMPERATURE_BASE_FILE, nothing)
        if base is None or t_base is None:
            return None

        weights = {}
        for row in zones.to_dict('records'):
            weights.setdefault(str(row['zone']).strip().upper(), {})[str(row['pecd_zone']).strip()] = \
                float(row['weight'])
        rows = {str(row['zone']).strip().upper(): row for row in response.to_dict('records')}
        self._base = str(response['base'].iloc[0]) if 'base' in response.columns else None

        made = [zone for zone in base if zone in rows and zone in weights and zone in t_base]
        unmade = sorted(set(base) - set(made))
        if unmade:
            self.logger.log_status(
                f"{len(unmade)} zone(s) of the base demand lack a response, a temperature weight or a base "
                f"temperature in '{self.input_folder}' -- {summarise(unmade)}. Their nodes get no demand.",
                level="warn")
        pecd_zones = sorted({z for zone in made for z in weights[zone]})
        temperature = self._read_temperature(pecd_zones, nothing)
        if temperature is None:
            return None

        index = self.output_index
        hour_of_day = np.asarray(index.hour)
        columns = {}
        for zone in made:
            row = rows[zone]
            series = sum(temperature[z] * w for z, w in weights[zone].items())
            # The first hours of a source that starts with the climate years take
            # the mean of the hours there are.
            t24 = series.rolling(self.SMOOTHING_HOURS, min_periods=1).mean().loc[index].to_numpy()
            heat = np.clip(float(row['t_heat']) - t24, 0, None)
            cool = np.clip(t24 - float(row['t_cool']), 0, None)
            b_heat = np.array([float(row[f'heat_h{h:02d}']) for h in range(24)])[hour_of_day]
            b_cool = np.array([float(row[f'cool_h{h:02d}']) for h in range(24)])[hour_of_day]
            idx = np.concatenate([self.base_day_index(y) for y in self.climate_years])
            heat_base = np.clip(float(row['t_heat']) - t_base[zone], 0, None)[idx]
            cool_base = np.clip(t_base[zone] - float(row['t_cool']), 0, None)[idx]
            values = base[zone][idx] + b_heat * (heat - heat_base) + b_cool * (cool - cool_base)
            columns[zone] = np.maximum(values, float(row['floor_mw']))

        frame = pd.DataFrame(columns)
        frame.insert(0, 'hour', np.concatenate([np.arange(1, len(self.base_day_index(y)) + 1)
                                                for y in self.climate_years]))
        frame.insert(0, 'weather_scenario', np.concatenate([[f"CY{y}"] * len(self.base_day_index(y))
                                                            for y in self.climate_years]))
        frame.insert(0, 'target_year', int(self.scenario_year))
        self.used_scenario = self.HISTORY
        return frame

    def report_built(self, columns: dict) -> None:
        base = f"weather scenario {self._base}" if self._base else "the base"
        self.logger.log_status(
            f"{self.demand_grid} demand built for {len(columns)} node(s) of {self.scenario_year}: the hours of "
            f"{base} moved by the temperature of {self.start_year}-{self.end_year} in "
            f"{os.path.basename(os.path.normpath(self.temperature_folder))}, scaled from {self._file_twh:.1f} TWh "
            f"in their mean year to the demand table's {self._table_twh:.1f} TWh.",
            level="info",
        )
        if self._first_temperature is not None and self._first_temperature >= int(self.start_year):
            self.logger.log_status(
                f"The temperature starts with the climate years, so the 24-hour mean of the first "
                f"{self.SMOOTHING_HOURS - 1} hours of {self.start_year} is of the hours there are.",
                level="info",
            )
        if self._split:
            self.logger.log_status(
                f"{len(self._split)} zone(s) have several {self.demand_grid} demand nodes and share the zone's "
                f"demand by their twh/year.",
                level="info",
            )
