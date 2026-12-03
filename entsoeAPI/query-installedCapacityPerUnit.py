
###
### ENTSO-E installed generation capacity per unit (14.1.B)
###
#
# Queries documentType A71 / processType A33: the installed capacity of every
# production unit of 100 MW or more, published once a year for the year ahead.
# One request per area and year, so a missing year shows up as its own row in
# the status file.
#
# entsoe-py 0.8.1's parser for this query looks for an XML element the platform
# no longer sends (production_PowerSystemResources.highVoltageLimit, now
# voltage_PowerSystemResources.highVoltageLimit) and fails on every reply, so the
# raw XML is fetched with EntsoeRawClient and parsed here.
#
# Requires the packages of requirements.txt and your API key in API-key/API-key.txt
# next to this script; README.md says how to get one.
#
# Writes two files into the folder it is started from:
#  * <date>-installed_capacity_A71.csv          one row per area, unit and year
#  * <date>-installed_capacity_A71_status.csv   one row per area and year: data / no data / error
#

from entsoe.exceptions import NoMatchingDataError
from entsoe.mappings import PSRTYPE_MAPPINGS
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
import time

import entsoe_key


###
### Input parameters
###

outDir = Path.cwd()

client = entsoe_key.raw_client()

years = range(2017, 2027)

# Countries where the platform answers per country, bidding zones where it may not.
# DK and DE as countries return no data, DE_AT_LU is the German zone before October 2018.
areas = [
    'FI',
    'SE', 'SE_1', 'SE_2', 'SE_3', 'SE_4',
    'NO', 'NO_1', 'NO_2', 'NO_3', 'NO_4', 'NO_5',
    'DK_1', 'DK_2',
    'EE', 'LV', 'LT',
    'PL',
    'DE_LU', 'DE_AT_LU',
    'NL', 'BE', 'FR',
    'GB',
    'ES',
    'IT', 'IT_NORD', 'IT_CNOR', 'IT_CSUD', 'IT_SUD', 'IT_SICI', 'IT_SARD', 'IT_CALA',
    'CH', 'AT',
]

# ENTSO-E allows 400 requests per minute per user
pause_s = 0.2

today = pd.Timestamp.today().strftime('%Y-%m-%d')
csvName = outDir / (today + '-installed_capacity_A71.csv')
statusName = outDir / (today + '-installed_capacity_A71_status.csv')


###
### Parsing
###

def clean_error(e):
    # requests puts the full URL, token included, into its error messages
    return entsoe_key.clean_error(e)


def local(tag):
    # element name without its XML namespace
    return tag.rsplit('}', 1)[-1]


def find_text(elem, name):
    for e in elem.iter():
        if local(e.tag) == name:
            return e.text
    return None


def parse_units(xml_text):
    """One row per TimeSeries and Period: a unit's capacity for one year."""
    out = []
    root = ET.fromstring(xml_text)
    for ts in (e for e in root if local(e.tag) == 'TimeSeries'):
        psr = find_text(ts, 'psrType')
        unit = {
            'unit_id': find_text(ts, 'registeredResource.mRID'),
            'name': find_text(ts, 'registeredResource.name'),
            'psr_code': psr,
            'psr_name': PSRTYPE_MAPPINGS.get(psr, ''),
            'bidding_zone': find_text(ts, 'inBiddingZone_Domain.mRID'),
            'voltage_kV': find_text(ts, 'voltage_PowerSystemResources.highVoltageLimit'),
        }
        for period in (e for e in ts if local(e.tag) == 'Period'):
            start = pd.Timestamp(find_text(period, 'start'))
            out.append({
                **unit,
                'period_start': start.isoformat(),
                # periods start at local midnight on 1 January, i.e. 22:00 or 23:00 UTC the day before
                'period_year': (start + pd.Timedelta(days=1)).year,
                'MW': float(find_text(period, 'quantity')),
            })
    return out


###
### Querying
###

rows = []
status = []
for a in areas:
    for y in years:
        start = pd.Timestamp(f'{y}0101', tz='Europe/Brussels')
        end = pd.Timestamp(f'{y + 1}0101', tz='Europe/Brussels')
        try:
            xml_text = client.query_installed_generation_capacity_per_unit(a, start=start, end=end)
            units = [u for u in parse_units(xml_text) if u['period_year'] == y]
        except NoMatchingDataError:
            status.append({'area': a, 'year': y, 'status': 'no data', 'n_units': 0, 'MW': 0, 'detail': ''})
            print(f"{a} {y}: no data")
        except Exception as e:
            status.append({'area': a, 'year': y, 'status': 'error', 'n_units': 0, 'MW': 0, 'detail': clean_error(e)})
            print(f"{a} {y}: error {clean_error(e)}")
        else:
            mw = sum(u['MW'] for u in units)
            rows.extend({'area': a, 'year': y, **u} for u in units)
            status.append({'area': a, 'year': y, 'status': 'data' if units else 'no data',
                           'n_units': len(units), 'MW': round(mw), 'detail': ''})
            print(f"{a} {y}: {len(units)} units, {mw:.0f} MW")
        time.sleep(pause_s)

pd.DataFrame(rows).to_csv(csvName, index=False)
pd.DataFrame(status).to_csv(statusName, index=False)
print(f"wrote {len(rows)} unit rows to {csvName.name} and {len(status)} status rows to {statusName.name}")
