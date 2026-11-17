
###
### simplified ENTSO-E API example
###
#
# Most of the code is directly from https://github.com/EnergieID/entsoe-py
# Comments, examples, and further instructions added to create this simplified example. 
#
# This example requires three packages.
#  * Entsoe-py - install from https://github.com/EnergieID/entsoe-py. See installation instructions
#  * pandas - install with pip, conda, etc. Note: this is tested with pandas 2.0+ that has some differences to previous versions. 
#  * os - system package which does not require installing
#
# This example does include very quick error checking, that should be refined for prechecking wrong values, saving interim results, etc 
# which would be crucial in any actual application. ENTSO-E API query unfortunately sometimes terminates the connection.
# 

import entsoe_key
import pandas as pd
import os


###
### Input parameters
###

# The API key is read from API-key/API-key.txt next to this script, and from nowhere else:
# never write it into a script. README.md in this folder says how to get a key and how
# it is kept out of git.

# creating API client with EntsoePandasClient tool
client = entsoe_key.pandas_client()

# Initializing start and end time stamps. Format: yyyymmdd
start = pd.Timestamp('20241230', tz='Europe/Brussels') #yyyymmdd
end = pd.Timestamp('20250102', tz='Europe/Brussels') #yyyymmdd


# Creating dateRange (string) from the given start and end. 
# This is not required by EntsoePandasClient, but is used to create csv names.
dateRange = start.strftime('%Y%m%d') + "-" + end.strftime('%Y%m%d')

# output name
csvName = 'load' + "_" + dateRange + '.csv'

country_codes = [
#'DE_LU',
#'DE_AT_LU',
'DK_1',
'DK_2',
#'EE',
'FI',
#'GB',
#'NL',
'NO_1',
'NO_2',
'NO_3',
'NO_4',
'NO_5',
#'LT',
#'PL',
'SE_1',
'SE_2',
'SE_3',
'SE_4',
]
country_codes=['FI']


# setting frame for merged results: 1h index for the full data range
dfMerge = pd.DataFrame(index=pd.date_range(start=start, end=end, freq="1h"))

# querying countries: looping based on the country_codes table
for c in country_codes:
    print("querying:" + c + ", load for " + dateRange)
    try:
        df = client.query_load(c, start=start, end=end)
    except:
        print("failed: ", c)     
    else:
        # renaming column title to country_code
        df.rename(columns={df.columns[0]: c}, inplace=True)
        # merging new data to summary data frame 
        # Note: concat shoud work like this also before pandas 2.0, but did not test. 
        dfMerge = pd.concat([dfMerge, df], axis=1)

# writing merged data frame to csv
dfMerge.to_csv(csvName)




"""
### country codes / areas, process types, neighbours, etc 

# see full list of available parameters in EntsoePandasClient documentation
# https://github.com/EnergieID/entsoe-py/blob/master/entsoe/mappings.py


### List of queries available in EntsoePandasClient

# Full documentation of each query in https://github.com/EnergieID/entsoe-py/blob/master/entsoe/entsoe.py

# methods that return Pandas Series
client.query_day_ahead_prices(country_code, start=start,end=end)
client.query_net_position(country_code, start=start, end=end, dayahead=True)
client.query_crossborder_flows(country_code_from, country_code_to, start, end)
client.query_scheduled_exchanges(country_code_from, country_code_to, start, end, dayahead=False)
client.query_net_transfer_capacity_dayahead(country_code_from, country_code_to, start, end)
client.query_net_transfer_capacity_weekahead(country_code_from, country_code_to, start, end)
client.query_net_transfer_capacity_monthahead(country_code_from, country_code_to, start, end)
client.query_net_transfer_capacity_yearahead(country_code_from, country_code_to, start, end)
client.query_intraday_offered_capacity(country_code_from, country_code_to, start, end,implicit=True)
client.query_offered_capacity(country_code_from, country_code_to, start, end, contract_marketagreement_type, implicit=True)
client.query_aggregate_water_reservoirs_and_hydro_storage(country_code, start, end)

# methods that return Pandas DataFrames
client.query_load(country_code, start=start,end=end)
client.query_load_forecast(country_code, start=start,end=end)
client.query_load_and_forecast(country_code, start=start, end=end)
client.query_generation_forecast(country_code, start=start,end=end)
client.query_wind_and_solar_forecast(country_code, start=start,end=end, psr_type=None)
client.query_intraday_wind_and_solar_forecast(country_code, start, end, psr_type=None)
client.query_generation(country_code, start=start,end=end, psr_type=None)
client.query_generation_per_plant(country_code, start=start,end=end, psr_type=None)
client.query_installed_generation_capacity(country_code, start=start,end=end, psr_type=None)
client.query_installed_generation_capacity_per_unit(country_code, start=start,end=end, psr_type=None)
client.query_imbalance_prices(country_code, start=start,end=end, psr_type=None)
client.query_contracted_reserve_prices(country_code, start, end, type_marketagreement_type, psr_type=None)
client.query_contracted_reserve_amount(country_code, start, end, type_marketagreement_type, psr_type=None)
client.query_unavailability_of_generation_units(country_code, start=start,end=end, docstatus=None, periodstartupdate=None, periodendupdate=None)
client.query_unavailability_of_production_units(country_code, start, end, docstatus=None, periodstartupdate=None, periodendupdate=None)
client.query_unavailability_transmission(country_code_from, country_code_to, start, end, docstatus=None, periodstartupdate=None, periodendupdate=None)
client.query_withdrawn_unavailability_of_generation_units(country_code, start, end)
client.query_physical_crossborder_allborders(country_code, start, end, export)
client.query_generation_import(country_code, start, end)
client.query_procured_balancing_capacity(country_code, start, end, process_type, type_marketagreement_type=None)
"""
