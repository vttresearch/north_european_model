
###
### ENTSO-E day-ahead prices of Finland, 2015-12-31 to the end of 2025
###
#
# The range is in Finnish time: the first price is the hour starting 2015-12-31 00:00 and
# the last one ends at 2026-01-01 00:00.
#
# Prices are hourly until SDAC moved to 15-minute periods on delivery day 2025-10-01,
# which starts at 01:00 in Finland, so the published series changes resolution there.
# Prices are EUR/MWh.
#
# Times are written in UTC and in Finnish time with its offset, because the Finnish
# labels of the autumn clock change repeat.
#
# Requires the packages of requirements.txt and your API key in API-key/API-key.txt
# next to this script; README.md says how to get one.
#
# Writes three files into the folder it is started from:
#  * <date>-dayAheadPrices_FI_<range>_published.csv   one row per published price
#  * <date>-dayAheadPrices_FI_<range>_hourly.csv      every hour of the range, quarters
#                                                     averaged, an hour without data empty
#  * <date>-dayAheadPrices_FI_<range>_status.csv      one row per query year
#

from entsoe.exceptions import NoMatchingDataError
from pathlib import Path
import pandas as pd
import time

import entsoe_key


###
### Input parameters
###

outDir = Path.cwd()

# the API sometimes drops the connection, the client retries those itself
client = entsoe_key.pandas_client(retry_count=3, retry_delay=30)

zone = 'FI'
tz = 'Europe/Helsinki'
start = pd.Timestamp('20151231', tz=tz)
end = pd.Timestamp('20260101', tz=tz)

# one query per calendar year, so a failed year shows up alone and costs only itself
blocks = [start] + [pd.Timestamp(f'{y}0101', tz=tz) for y in range(start.year + 1, end.year)] + [end]

pause_s = 1.0
tries = 5
retry_s = 30

today = pd.Timestamp.today().strftime('%Y-%m-%d')
dateRange = start.strftime('%Y%m%d') + '-' + (end - pd.Timedelta(days=1)).strftime('%Y%m%d')
csvStem = f'{today}-dayAheadPrices_{zone}_{dateRange}'


###
### Helpers
###

def clean_error(e):
    # requests puts the full URL, token included, into its error messages
    return entsoe_key.clean_error(e)


def write_prices(s, name):
    pd.DataFrame({
        'time_utc': s.index.tz_convert('UTC'),
        'time_fi': s.index.tz_convert(tz),
        'price_eur_mwh': s.values,
    }).to_csv(outDir / name, index=False)


###
### Querying
###

series = []
states = {}

for a, b in zip(blocks[:-1], blocks[1:]):
    # a server error such as HTTP 599 is not a dropped connection, so the client does not retry it
    for attempt in range(1, tries + 1):
        try:
            s = client.query_day_ahead_prices(zone, start=a, end=b)
        except NoMatchingDataError:
            states[a] = ('no data', '')
            break
        except Exception as e:
            states[a] = ('error', clean_error(e))
            print(f"{a:%Y-%m-%d} to {b:%Y-%m-%d}: attempt {attempt} failed: {states[a][1]}")
            time.sleep(retry_s)
        else:
            # the reply includes its end stamp, and lists hours without a price as empty rows
            series.append(s[(s.index >= a) & (s.index < b)].dropna())
            states[a] = ('data', '')
            break
    print(f"{a:%Y-%m-%d} to {b:%Y-%m-%d}: {states[a][0]}")
    time.sleep(pause_s)


###
### Writing
###

allHours = pd.date_range(start, end, freq='h', inclusive='left')

if series:
    published = pd.concat(series).sort_index()
else:
    published = pd.Series(index=pd.DatetimeIndex([], tz=tz), dtype=float)

byHour = published.tz_convert('UTC').resample('h')
hourly = byHour.mean().reindex(allHours.tz_convert('UTC'))
valuesPerHour = byHour.count().reindex(allHours.tz_convert('UTC'), fill_value=0)

status = []
for a, b in zip(blocks[:-1], blocks[1:]):
    h = hourly[(hourly.index >= a) & (hourly.index < b)]
    n = valuesPerHour[(valuesPerHour.index >= a) & (valuesPerHour.index < b)]
    status.append({
        'from': a.strftime('%Y-%m-%d'), 'status': states[a][0], 'detail': states[a][1],
        'hours': len(h), 'missingHours': int(h.isna().sum()),
        'publishedRows': int(n.sum()),
        'hoursWith1': int((n == 1).sum()), 'hoursWith4': int((n == 4).sum()),
        'hoursOther': int((~n.isin([0, 1, 4])).sum()),
        'mean': round(h.mean(), 2), 'min': h.min(), 'max': h.max(),
    })

write_prices(published, f'{csvStem}_published.csv')
write_prices(hourly, f'{csvStem}_hourly.csv')
pd.DataFrame(status).to_csv(outDir / f'{csvStem}_status.csv', index=False)

print(f"wrote {csvStem}_published.csv ({len(published)} rows), _hourly.csv ({len(hourly)} rows), _status.csv")
print(f"duplicate stamps in published: {int(published.index.duplicated().sum())}")
print(pd.DataFrame(status).drop(columns='detail').to_string(index=False))
