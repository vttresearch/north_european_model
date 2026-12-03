
###
### ENTSO-E monthly summary of one year: generation, load, flows, prices, reservoirs
###
#
# An availability probe for a validation year. For every area or border it stores
# monthly totals and the share of the month's hours that has data, not the hourly
# series itself:
#  * generation per production type (16.1.B&C)   GWh per month
#  * actual total load (6.1.A)                   GWh per month
#  * physical cross-border flows (12.1.G)        GWh per month, each direction separately
#  * day-ahead prices (12.1.D)                   EUR/MWh (PL in PLN, GB in GBP), monthly mean
#  * reservoir and hydro storage filling (16.1.D) GWh, monthly mean of the weekly values
#
# Sub-hourly values are averaged to hours first, so a 15-minute area and an hourly
# area are counted the same way.
#
# Requires the packages of requirements.txt and your API key in API-key/API-key.txt
# next to this script; README.md says how to get one.
#
# Writes two files into the folder it is started from:
#  * <date>-year<year>_monthly.csv   dataset, area, item, month, value, unit, coverage
#  * <date>-year<year>_status.csv    one row per query: data / no data / error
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

client = entsoe_key.pandas_client()

year = 2019
start = pd.Timestamp(f'{year}0101', tz='Europe/Brussels')
end = pd.Timestamp(f'{year + 1}0101', tz='Europe/Brussels')

# bidding zones as they were in 2019; Italy's Calabria zone only exists from 2021
zones = [
    'FI',
    'SE_1', 'SE_2', 'SE_3', 'SE_4',
    'NO_1', 'NO_2', 'NO_3', 'NO_4', 'NO_5',
    'DK_1', 'DK_2',
    'EE', 'LV', 'LT',
    'PL',
    'DE_LU',
    'NL', 'BE', 'FR',
    'GB',
    'ES',
    'IT', 'IT_NORD', 'IT_CNOR', 'IT_CSUD', 'IT_SUD', 'IT_SICI', 'IT_SARD',
    'CH', 'AT',
]

# Sweden's zones carry wind alone in 2019; hydro, nuclear and the rest are published
# only for the whole country
generationCountries = ['SE']

# reservoir filling is published per country
reservoirAreas = ['FI', 'SE', 'NO', 'ES', 'FR', 'IT', 'CH', 'AT', 'PL']

# every border between model zones, both directions are queried
borders = [
    ['FI', 'SE_1'], ['FI', 'SE_3'], ['FI', 'NO_4'], ['FI', 'EE'],
    ['SE_1', 'SE_2'], ['SE_2', 'SE_3'], ['SE_3', 'SE_4'],
    ['SE_1', 'NO_4'], ['SE_2', 'NO_4'], ['SE_2', 'NO_3'], ['SE_3', 'NO_1'],
    ['SE_3', 'DK_1'], ['SE_4', 'DK_2'], ['SE_4', 'DE_LU'], ['SE_4', 'PL'], ['SE_4', 'LT'],
    ['NO_1', 'NO_2'], ['NO_1', 'NO_3'], ['NO_1', 'NO_5'], ['NO_2', 'NO_5'],
    ['NO_3', 'NO_4'], ['NO_3', 'NO_5'],
    ['NO_2', 'DK_1'], ['NO_2', 'NL'], ['NO_2', 'DE_LU'], ['NO_2', 'GB'],
    ['DK_1', 'DK_2'], ['DK_1', 'DE_LU'], ['DK_2', 'DE_LU'], ['DK_1', 'NL'], ['DK_1', 'GB'],
    ['EE', 'LV'], ['LV', 'LT'], ['LT', 'PL'],
    ['PL', 'DE_LU'],
    ['DE_LU', 'NL'], ['DE_LU', 'BE'], ['DE_LU', 'FR'], ['DE_LU', 'CH'], ['DE_LU', 'AT'],
    ['NL', 'BE'], ['NL', 'GB'],
    ['BE', 'FR'], ['BE', 'GB'],
    ['FR', 'GB'], ['FR', 'ES'], ['FR', 'CH'], ['FR', 'IT_NORD'],
    ['CH', 'AT'], ['CH', 'IT_NORD'], ['AT', 'IT_NORD'],
    ['IT_NORD', 'IT_CNOR'], ['IT_CNOR', 'IT_CSUD'], ['IT_CSUD', 'IT_SUD'],
    ['IT_CNOR', 'IT_SARD'], ['IT_CSUD', 'IT_SARD'], ['IT_SUD', 'IT_SICI'],
]

# borders from model zones to areas outside the model, both directions are queried.
# Left out: NO_4-RU (no data), IT_CSUD-ME (opened December 2019) and IT_SUD-GR, which
# lands in an Italian production pole rather than a zone in 2019
externalBorders = [
    ['FI', 'RU'], ['EE', 'RU'], ['LV', 'RU'], ['LT', 'BY'], ['LT', 'RU_KGD'],
    ['PL', 'CZ'], ['PL', 'SK'], ['PL', 'UA'],
    ['DE_LU', 'CZ'], ['AT', 'CZ'], ['AT', 'HU'], ['AT', 'SI'],
    ['ES', 'PT'], ['GB', 'IE_SEM'],
    ['IT_NORD', 'SI'], ['IT_SICI', 'MT'],
]

# day-ahead prices are published in the zone's own currency, every other zone is in EUR
priceCurrency = {'PL': 'PLN', 'GB': 'GBP'}

# ENTSO-E allows 400 requests per minute per user; month-limited queries send 12 at once
pause_s = 1.0

today = pd.Timestamp.today().strftime('%Y-%m-%d')
csvName = outDir / (f'{today}-year{year}_monthly.csv')
statusName = outDir / (f'{today}-year{year}_status.csv')


###
### Monthly aggregation
###

def clean_error(e):
    # requests puts the full URL, token included, into its error messages
    return entsoe_key.clean_error(e)


hoursPerMonth = pd.Series(1, index=pd.date_range(start, end, freq='h', inclusive='left')) \
    .groupby(lambda t: t.month).sum()


def monthly(s, how):
    """Monthly value and coverage of one series at its native resolution, in the Brussels zone."""
    s = pd.to_numeric(s, errors='coerce').tz_convert('Europe/Brussels')
    s = s[(s.index >= start) & (s.index < end)]
    hourly = s.resample('h').mean()
    by_month = hourly.groupby(hourly.index.month)
    if how == 'energy':
        value = by_month.sum(min_count=1) / 1000   # MWh -> GWh
    else:
        value = by_month.mean()
    cover = by_month.count() / hoursPerMonth
    return pd.DataFrame({'value': value, 'coverage': cover.reindex(value.index)})


rows = []
status = []


def store(dataset, area, item, s, how, unit):
    m = monthly(s, how)
    for month, r in m.iterrows():
        rows.append({'dataset': dataset, 'area': area, 'item': item, 'month': month,
                     'value': r['value'], 'unit': unit, 'coverage': round(r['coverage'], 4)})
    return m


def run(dataset, area, query, handle):
    # handle() turns the reply into rows and returns a line for the log; an error in it
    # is logged like a failed query, so one odd reply does not stop the whole run
    try:
        line = handle(query())
    except NoMatchingDataError:
        status.append({'dataset': dataset, 'area': area, 'status': 'no data', 'detail': ''})
        print(f"{dataset} {area}: no data")
    except Exception as e:
        status.append({'dataset': dataset, 'area': area, 'status': 'error', 'detail': clean_error(e)})
        print(f"{dataset} {area}: error {clean_error(e)}")
    else:
        status.append({'dataset': dataset, 'area': area, 'status': 'data', 'detail': ''})
        print(f"{dataset} {area}: {line}")
    finally:
        time.sleep(pause_s)


def handle_generation(z):
    def handle(df):
        # the year is stitched from monthly replies: a month with any consumption column
        # names its columns (type, Actual Aggregated / Actual Consumption), a month without
        # names them by type alone, so one series can arrive split over two columns
        items = {}
        for col in df.columns:
            item = ' | '.join(col) if isinstance(col, tuple) else f'{col} | Actual Aggregated'
            items.setdefault(item, []).append(col)
        for item, cols in items.items():
            store('generation', z, item, df[cols].bfill(axis=1).iloc[:, 0], 'energy', 'GWh')
        return f"{len(items)} series"
    return handle


def handle_energy(dataset, area, item):
    def handle(s):
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        m = store(dataset, area, item, s, 'energy', 'GWh')
        return f"{m['value'].sum():.0f} GWh, coverage {m['coverage'].mean():.2f}"
    return handle


def handle_price(z):
    def handle(s):
        m = store('price', z, 'Day-ahead', s, 'mean', f"{priceCurrency.get(z, 'EUR')}/MWh")
        return f"mean {m['value'].mean():.1f}, coverage {m['coverage'].mean():.2f}"
    return handle


def handle_reservoir(c):
    def handle(s):
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        # weekly stored energy in MWh: a monthly mean, not a sum
        m = monthly(s, 'mean')
        for month, r in m.iterrows():
            rows.append({'dataset': 'reservoir', 'area': c, 'item': 'Stored energy', 'month': month,
                         'value': r['value'] / 1000, 'unit': 'GWh', 'coverage': None})
        return f"{len(m)} months"
    return handle


###
### Querying
###

for z in zones:
    run('generation', z, lambda: client.query_generation(z, start=start, end=end), handle_generation(z))
    run('load', z, lambda: client.query_load(z, start=start, end=end), handle_energy('load', z, 'Actual Load'))
    run('price', z, lambda: client.query_day_ahead_prices(z, start=start, end=end), handle_price(z))

for c in generationCountries:
    run('generation', c, lambda: client.query_generation(c, start=start, end=end), handle_generation(c))

for a, b in borders + externalBorders:
    for f, t in [(a, b), (b, a)]:
        run('flow', f'{f}>{t}', lambda: client.query_crossborder_flows(f, t, start=start, end=end),
            handle_energy('flow', f'{f}>{t}', 'Physical flow'))

for c in reservoirAreas:
    run('reservoir', c, lambda: client.query_aggregate_water_reservoirs_and_hydro_storage(c, start=start, end=end),
        handle_reservoir(c))

pd.DataFrame(rows).to_csv(csvName, index=False)
pd.DataFrame(status).to_csv(statusName, index=False)
print(f"wrote {len(rows)} monthly values to {csvName.name} and {len(status)} status rows to {statusName.name}")
