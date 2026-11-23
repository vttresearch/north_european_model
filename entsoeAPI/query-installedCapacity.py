
###
### ENTSO-E installed generation capacity per production type (14.1.A)
###
#
# Queries documentType A68 / processType A33: the aggregated installed capacity
# per production type, published once a year for the year ahead. One request
# per area and year, so a missing year shows up as its own row in the status file.
#
# Requires the packages of requirements.txt and your API key in API-key/API-key.txt
# next to this script; README.md says how to get one.
#
# Writes two files into the folder it is started from:
#  * <date>-installed_capacity_A68.csv          long format: area, year, psr_code, psr_name, MW
#  * <date>-installed_capacity_A68_status.csv   one row per area and year: data / no data / error
#

from entsoe.exceptions import NoMatchingDataError
from entsoe.mappings import PSRTYPE_MAPPINGS
from pathlib import Path
import pandas as pd
import time

import entsoe_key


###
### Input parameters
###

outDir = Path.cwd()

client = entsoe_key.pandas_client()

years = range(2015, 2028)

areas = [
    'FI',
    'SE', 'SE_1', 'SE_2', 'SE_3', 'SE_4',
    'NO', 'NO_1', 'NO_2', 'NO_3', 'NO_4', 'NO_5',
    'DK', 'DK_1', 'DK_2',
    'EE', 'LV', 'LT',
    'PL',
    'DE', 'DE_LU', 'DE_AT_LU',
    'NL', 'BE', 'FR',
    'GB', 'UK',
    'ES',
    'IT', 'IT_NORD', 'IT_CNOR', 'IT_CSUD', 'IT_SUD', 'IT_SICI', 'IT_SARD', 'IT_CALA',
    'CH', 'AT',
    'CZ', 'IE', 'PT',
]

# ENTSO-E allows 400 requests per minute per user
pause_s = 0.2

today = pd.Timestamp.today().strftime('%Y-%m-%d')
csvName = outDir / (today + '-installed_capacity_A68.csv')
statusName = outDir / (today + '-installed_capacity_A68_status.csv')

psrCodeByName = {name: code for code, name in PSRTYPE_MAPPINGS.items()}


###
### Querying
###

def clean_error(e):
    # requests puts the full URL, token included, into its error messages
    return entsoe_key.clean_error(e)


rows = []
status = []
for a in areas:
    for y in years:
        start = pd.Timestamp(f'{y}0101', tz='Europe/Brussels')
        end = pd.Timestamp(f'{y + 1}0101', tz='Europe/Brussels')
        try:
            df = client.query_installed_generation_capacity(a, start=start, end=end)
        except NoMatchingDataError:
            status.append({'area': a, 'year': y, 'status': 'no data', 'n_psr': 0, 'detail': ''})
            print(f"{a} {y}: no data")
        except Exception as e:
            status.append({'area': a, 'year': y, 'status': 'error', 'n_psr': 0, 'detail': clean_error(e)})
            print(f"{a} {y}: error {clean_error(e)}")
        else:
            # one row per year, columns are production type names. Areas stamp the
            # year in their own time zone, so keep the row nearest the year start
            # rather than filtering on an exact window.
            if len(df) > 1:
                nearest = abs((df.index - start).total_seconds()).argmin()
                df = df.iloc[[nearest]]
            for ts, rec in df.iterrows():
                for psrName, value in rec.items():
                    if pd.isna(value):
                        continue
                    rows.append({
                        'area': a,
                        'year': y,
                        'timestamp': ts.isoformat(),
                        'psr_code': psrCodeByName.get(psrName, ''),
                        'psr_name': psrName,
                        'MW': float(value),
                    })
            n = int(df.notna().sum(axis=1).max()) if len(df) else 0
            status.append({'area': a, 'year': y, 'status': 'data' if n else 'no data', 'n_psr': n, 'detail': ''})
            print(f"{a} {y}: {n} production types")
        time.sleep(pause_s)

pd.DataFrame(rows).to_csv(csvName, index=False)
pd.DataFrame(status).to_csv(statusName, index=False)
print(f"wrote {len(rows)} values to {csvName.name} and {len(status)} status rows to {statusName.name}")
