"""
The calendar of a run's hours: the hours themselves, and what each one is in a zone,
its day type, month and hour of day.

    run_hours(start_year, end_year)      the run's hours
    day_type_codes(index, zone)          each hour's day type, as its place in DAY_TYPES
    read_day_profiles(table, zone, year) a zone's day profiles from a day profile table
    lay_day_profiles(profiles, index, zone)
                                         those profiles laid over the hours

A day is a holiday when it is a public holiday of the zone's country in its own year,
whatever weekday it falls on; any other day is a weekday, a Saturday or a Sunday by its
date. The holidays are python-holidays' public holidays of the country.

Everything here takes the hours as an index, so a run's first hour can be any hour.

docs/timeseries.html, section "The calendar of a run".
"""
from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

#: The day types, in the order day_type_codes numbers them.
DAY_TYPES = ('weekday', 'saturday', 'sunday', 'holiday')
WEEKDAY, SATURDAY, SUNDAY, HOLIDAY = range(len(DAY_TYPES))

#: The value columns of a day profile table: the hours of a day, h01 being 00:00 to 01:00.
HOUR_COLUMNS = tuple(f"h{hour:02d}" for hour in range(1, 25))
MONTHS = range(1, 13)

#: A zone's first two letters, where they are not its country's ISO 3166 code.
COUNTRY_OF_PREFIX = {'UK': 'GB'}

#: The first year python-holidays is asked to know. A year before a country's own
#: first year gets the earliest rules the package has for it.
EARLIEST_RULES_FROM = 1900


# ----------------------------------------------------------------------
# The hours
# ----------------------------------------------------------------------

def run_hours(start_year, end_year) -> pd.DatetimeIndex:
    """The hours of a run: 1 January of `start_year` to the last hour of `end_year`."""
    return pd.date_range(f"{int(start_year)}-01-01", f"{int(end_year)}-12-31 23:00", freq='60min')


# ----------------------------------------------------------------------
# Day types
# ----------------------------------------------------------------------

def country_of_zone(zone) -> str:
    """The ISO 3166 code of a zone's country: 'FI' for FI00, 'GB' for UK00."""
    prefix = str(zone).strip().upper()[:2]
    return COUNTRY_OF_PREFIX.get(prefix, prefix)


@lru_cache(maxsize=None)
def _holiday_class(country: str):
    """python-holidays' class of a country, its rules reaching back to
    EARLIEST_RULES_FROM; None for a country the package does not know."""
    try:
        known = type(holidays.country_holidays(country))
    except NotImplementedError:
        return None
    return type(known.__name__, (known,), {'start_year': min(known.start_year, EARLIEST_RULES_FROM)})


def knows_country(zone) -> bool:
    """Whether the zone's country has holidays here."""
    return _holiday_class(country_of_zone(zone)) is not None


@lru_cache(maxsize=None)
def holiday_dates(country: str, year: int) -> frozenset:
    """The public holidays of a country in a year, as dates; none for an unknown country."""
    known = _holiday_class(country)
    if known is None:
        return frozenset()
    return frozenset(known(years=int(year)).keys())


def day_type_codes(index: pd.DatetimeIndex, zone) -> np.ndarray:
    """Each hour's day type in the zone, as its place in DAY_TYPES."""
    weekday = index.dayofweek.to_numpy()
    codes = np.full(len(index), WEEKDAY, dtype=np.int8)
    codes[weekday == 5] = SATURDAY
    codes[weekday == 6] = SUNDAY
    country = country_of_zone(zone)
    special = set()
    for year in np.unique(index.year):
        special |= holiday_dates(country, int(year))
    if special:
        codes[index.normalize().isin(pd.DatetimeIndex(sorted(special)))] = HOLIDAY
    return codes


# ----------------------------------------------------------------------
# Day profiles
# ----------------------------------------------------------------------

def read_day_profiles(table: pd.DataFrame, zone, year=None):
    """A zone's day profiles, a value per day type, month and hour of day.

    `table` has a row per profile: ``zone``, ``day_type``, ``h01`` to ``h24``, and
    optionally ``year`` and ``month``. The zone's rows of `year` are read when it has
    any, else its rows without a year. Of a day type, a row with a month holds for that
    month, and a row without one for the months that have none.

    Returns (profiles, None), profiles an array [day type, month - 1, hour], or
    (None, reason) when the zone's rows do not give every day type of every month once.
    """
    columns = {str(c).strip().lower(): c for c in table.columns}
    absent = [name for name in ('zone', 'day_type', *HOUR_COLUMNS) if name not in columns]
    if absent:
        return None, f"the table has no {', '.join(absent[:3])} column"
    rows = table[table[columns['zone']].astype('string').str.strip().str.upper()
                 == str(zone).strip().upper()]
    if 'year' in columns:
        years = pd.to_numeric(rows[columns['year']], errors='coerce')
        own = rows[years == pd.to_numeric(year, errors='coerce')]
        rows = own if not own.empty else rows[years.isna()]
    if rows.empty:
        return None, "the table has no rows for it" + (f" in {year}" if 'year' in columns else "")

    kinds = rows[columns['day_type']].astype('string').str.strip().str.lower()
    unknown = sorted(set(kinds.dropna()) - set(DAY_TYPES))
    if unknown or kinds.isna().any():
        return None, f"a day type is not one of {', '.join(DAY_TYPES)}"
    if 'month' in columns:
        months = pd.to_numeric(rows[columns['month']], errors='coerce')
        if (months.notna() & ~months.isin(list(MONTHS))).any():
            return None, "a month is not 1 to 12"
    else:
        months = pd.Series(np.nan, index=rows.index)
    values = rows[[columns[name] for name in HOUR_COLUMNS]].apply(pd.to_numeric, errors='coerce')
    if values.isna().any().any() or (values < 0).any().any():
        return None, "a profile holds an empty or negative value"

    profiles = np.full((len(DAY_TYPES), len(MONTHS), 24), np.nan)
    for code, kind in enumerate(DAY_TYPES):
        mine = kinds == kind
        for month in [np.nan, *MONTHS]:
            at = mine & (months.isna() if pd.isna(month) else months == month)
            if at.sum() > 1:
                return None, f"it has more than one {kind} row" + (
                    "" if pd.isna(month) else f" for month {int(month)}")
            if at.sum() == 1:
                target = slice(None) if pd.isna(month) else int(month) - 1
                profiles[code, target] = values[at].to_numpy(float)[0]
    missing = [kind for code, kind in enumerate(DAY_TYPES) if np.isnan(profiles[code]).any()]
    if missing:
        return None, f"no {' or '.join(missing)} profile for every month"
    return profiles, None


def lay_day_profiles(profiles: np.ndarray, index: pd.DatetimeIndex, zone) -> np.ndarray:
    """Day profiles of `read_day_profiles` laid over the hours, by each hour's day type
    in the zone, its month and its hour of day."""
    return profiles[day_type_codes(index, zone), index.month.to_numpy() - 1, index.hour.to_numpy()]
