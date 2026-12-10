"""The calendar of a run's hours: day types by date and country, and day profiles.

What can go quietly wrong:

- a holiday has to be the zone's country's, in the year its date is in, or one country's
  holidays land on another's and Easter stays where it was in some other year;
- a year before python-holidays covers a country has to get holidays all the same,
  or a 1985 climate year of Germany has none;
- a zone the package does not know has to be visible to the caller, which says so;
- a day profile table is read the same way by every processor: a zone's rows of the
  build's year before its rows without one, a month's row before the row for every
  month, and every day type of every month covered once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.timeseries import model_calendar as mc


def codes_on(day: str, zone: str) -> int:
    return int(mc.day_type_codes(pd.date_range(day, periods=1, freq="60min"), zone)[0])


class TestTheHours:
    def test_a_run_is_its_years_hours(self):
        hours = mc.run_hours(2015, 2016)
        assert len(hours) == 8760 + 8784
        assert hours[0] == pd.Timestamp("2015-01-01 00:00") and hours[-1] == pd.Timestamp("2016-12-31 23:00")


class TestDayTypes:
    @pytest.mark.parametrize("day, zone, kind", [
        ("2014-01-02", "FI00", mc.WEEKDAY),
        ("2014-01-04", "FI00", mc.SATURDAY),
        ("2014-01-05", "FI00", mc.SUNDAY),
        ("2014-01-06", "FI00", mc.HOLIDAY),     # Epiphany
        ("2014-01-06", "DE00", mc.WEEKDAY),     # not a holiday across Germany
        ("2014-06-06", "SE03", mc.HOLIDAY),     # Sweden's national day
        ("2014-06-06", "NOS1", mc.WEEKDAY),
        ("2014-12-26", "UK00", mc.HOLIDAY),     # UK00 is GB to the holiday package
        ("2018-04-02", "ITN1", mc.HOLIDAY),     # Easter Monday, every Italian zone
        ("2019-04-22", "ITS0", mc.HOLIDAY),
        ("2018-04-22", "ITS0", mc.SUNDAY),
    ])
    def test_a_day_is_its_dates_day_type_in_the_zones_country(self, day, zone, kind):
        assert codes_on(day, zone) == kind

    def test_a_holiday_on_a_weekend_is_a_holiday(self):
        assert codes_on("2016-12-25", "FI00") == mc.HOLIDAY      # a Sunday

    @pytest.mark.parametrize("zone, day", [("DE00", "1985-12-25"), ("ES00", "1985-12-25"),
                                           ("EE00", "1985-12-25"), ("LV00", "1985-06-24")])
    def test_a_year_before_the_packages_coverage_gets_its_earliest_rules(self, zone, day):
        assert codes_on(day, zone) == mc.HOLIDAY

    def test_a_country_the_package_does_not_know_has_no_holidays(self):
        assert not mc.knows_country("XX00") and mc.knows_country("UK00")
        assert codes_on("2014-01-01", "XX00") == mc.WEEKDAY

    def test_any_first_hour_works(self):
        hours = pd.date_range("1996-05-15", "1996-05-20 23:00", freq="60min")
        codes = mc.day_type_codes(hours, "FI00")[::24]
        # Wednesday 15 May, Ascension Day on Thursday 16 May, then Friday to Monday.
        assert list(codes) == [mc.WEEKDAY, mc.HOLIDAY, mc.WEEKDAY, mc.SATURDAY, mc.SUNDAY, mc.WEEKDAY]


def row(zone, day_type, value, *, year=None, month=None) -> dict:
    return {"zone": zone, "year": year, "day_type": day_type, "month": month,
            **{column: value for column in mc.HOUR_COLUMNS}}


def every_type(zone, value, **where) -> list:
    return [row(zone, kind, value, **where) for kind in mc.DAY_TYPES]


class TestReadingDayProfiles:
    def test_every_day_type_of_every_month(self):
        profiles, reason = mc.read_day_profiles(pd.DataFrame(every_type("FI00", 2.0)), "FI00")
        assert reason is None and profiles.shape == (4, 12, 24) and (profiles == 2.0).all()

    def test_a_month_row_wins_for_its_month(self):
        table = pd.DataFrame(every_type("FI00", 1.0) + [row("FI00", "sunday", 3.0, month=7)])
        profiles, _ = mc.read_day_profiles(table, "FI00")
        assert (profiles[mc.SUNDAY, 6] == 3.0).all() and (profiles[mc.SUNDAY, 5] == 1.0).all()

    def test_the_builds_year_wins_zone_by_zone(self):
        table = pd.DataFrame(every_type("FI00", 1.0) + every_type("FI00", 2.0, year=2030)
                             + every_type("SE03", 5.0))
        assert (mc.read_day_profiles(table, "FI00", 2030)[0] == 2.0).all()
        assert (mc.read_day_profiles(table, "FI00", 2040)[0] == 1.0).all()
        assert (mc.read_day_profiles(table, "SE03", 2030)[0] == 5.0).all()

    def test_a_file_without_year_and_month_columns_is_read(self):
        table = pd.DataFrame(every_type("FI00", 1.0)).drop(columns=["year", "month"])
        assert mc.read_day_profiles(table, "FI00", 2030)[1] is None

    @pytest.mark.parametrize("rows, says", [
        ([row("FI00", kind, 1.0) for kind in mc.DAY_TYPES[:3]], "no holiday profile"),
        (every_type("FI00", 1.0) + [row("FI00", "sunday", 1.0)], "more than one sunday row"),
        (every_type("FI00", 1.0) + [row("FI00", "sunday", 1.0, month=13)], "a month is not 1 to 12"),
        (every_type("FI00", 1.0) + [row("FI00", "workday", 1.0)], "a day type is not one of"),
        (every_type("FI00", -1.0), "empty or negative"),
        (every_type("SE03", 1.0), "no rows for it"),
    ])
    def test_a_zone_that_does_not_cover_its_year_once_says_why(self, rows, says):
        profiles, reason = mc.read_day_profiles(pd.DataFrame(rows), "FI00", 2030)
        assert profiles is None and says in reason


class TestLayingDayProfiles:
    def test_each_hour_takes_its_day_type_month_and_hour(self):
        profiles = np.zeros((4, 12, 24))
        profiles[mc.WEEKDAY, 0] = np.arange(24)
        profiles[mc.HOLIDAY, 0] = 100 + np.arange(24)
        laid = mc.lay_day_profiles(profiles, mc.run_hours(2014, 2014), "FI00")
        assert laid[:24] == pytest.approx(100 + np.arange(24))       # New Year's Day
        assert laid[24:48] == pytest.approx(np.arange(24))
        assert laid[31 * 24:].max() == 0                              # February on
