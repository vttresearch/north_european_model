# copernicusAPI

Scripts that fetch hourly wind, solar and solar thermal capacity factors, and weekly hydro
inflow, from the Copernicus Climate Data Store (CDS) into the folders the model's configs read. The data is the
Pan-European Climate Database, PECD 4.2, dataset `sis-energy-pecd`.

## In one minute

- **You need** a free CDS account, the dataset's licence accepted on its web page, and your
  personal key saved as one line in `API-key/API-key.txt`.
- **One command fetches the model's wind and solar folders**:
  `python -I fetch-model-weather.py`. It takes a few hours and can be run again after a stop.
- **Your key stays in its file.** Git ignores it, the scripts read it from there only, and
  they never print it.
- **The store is shared and strict.** ECMWF suspends accounts that send invalid requests or
  many at once, so the scripts check every request first and send one at a time.

| File | Does |
|---|---|
| `fetch-model-weather.py` | fetches the PECD 4.2 folders listed below into `src_files/timeseries/` |
| `query-pecd.py` | fetches one request of your own into a folder |
| `cds.py` | what both use: the key, the client, the request check, the fetch, a CSV reader |
| `API-key/API-key.txt` | your key. Not in git |
| `requirements.txt` | the two packages the scripts need |

## Contents

- [Setting up](#setting-up)
- [How the key is kept safe](#how-the-key-is-kept-safe)
- [Using the store responsibly](#using-the-store-responsibly)
- [The model's weather folders](#the-models-weather-folders)
- [A request of your own](#a-request-of-your-own)
- [PECD 4.2 request values](#pecd-42-request-values)
- [Licence](#licence)

## Setting up

1. **Create an account** at https://cds.climate.copernicus.eu.
2. **Accept the dataset's licence.** Open the download page of "Climate and energy related
   variables from the Pan-European Climate Database derived from reanalysis and climate
   projections" while logged in, and accept the terms at the bottom of the form. Without
   this the store refuses every request.
3. **Save your key.** https://cds.climate.copernicus.eu/how-to-api shows it once you are
   logged in. Put it into `API-key/API-key.txt`: one line, the key and nothing else.
4. **Check that git ignores it**, from the repository root:

       git check-ignore -v copernicusAPI/API-key/API-key.txt

   A line of output means it is ignored.
5. **Install the packages** of `requirements.txt` into an environment of your own. The
   model's environment does not have them, because no build calls these scripts.

A first try that costs the store little: one year of one technology.

    python -I query-pecd.py onshore 30 peon 2013 <an empty folder>

## How the key is kept safe

| Guard | What it does |
|---|---|
| One place | The key is read from `API-key/API-key.txt` next to `cds.py`, wherever the script is started from. There is no other way to pass it: no argument, no environment variable |
| Ignored by allowlist | In this folder git sees `*.py`, `README.md`, `requirements.txt` and `API-key/README.md`, and nothing else. A key under another name, a backup, a download or a log is ignored too |
| The reader stops | `cds.read_key` refuses a key file that git tracks, and says how to take it out |
| Scrubbed errors | The store's error messages can carry the key. `cds.clean_error` takes it out before anything is printed or logged |
| Logs | A fetch log holds a request's values and timing, never the key |
| A test | `tests/unit/test_api_keys.py` checks the ignore rules and that no tracked file holds a key that is on this machine |

If a key ever does reach a commit, replace it on the CDS site first, then clean the
repository.

## Using the store responsibly

`cds.fetch` is the only way these scripts send a request, and it:

- **checks the request against the dataset's own form** and sends nothing the form would
  refuse (status `invalid`);
- **holds `.fetch.lock`** while it runs, so a second fetch on this machine stops (status
  `locked`) instead of running beside the first. If no fetch runs and the lock is still
  there, delete it;
- **waits with growing pauses**, up to 30 s, and never resubmits on its own.

A request costs one per file, which is a year of one technology, and may cost at most 300.
One request for many years is far faster than one request a year. The store answers a
request it has answered before from its cache, in seconds.

## The model's weather folders

`fetch-model-weather.py` fetches these, each as one request, into `src_files/timeseries/`.
The names follow `<PECD version>-<main technology>-<sub technology>`.

| Folder | PECD technology | Zones |
|---|---|---|
| `PECD42-onshore-current` | 30, the existing onshore fleet | PEON |
| `PECD42-offshore-current` | 20, the existing offshore fleet | PEOF |
| `PECD42-offshore-future21`, `-future22` | 21 and 22, two future offshore turbines | PEOF |
| `PECD42-PV-rooftopIndustrial`, `-rooftopResidential` | 60 and 61 | SZON |
| `PECD42-PV-utilityFixed`, `-utilityTracking` | 62 and 63 | SZON |
| `PECD42-CSP-noStorage`, `-storage7h` | 41 and 43, solar thermal power as PECD dispatches it | PEON |
| `PECD42-CSP-noStoragePreDispatch`, `-storage7hPreDispatch` | 40 and 42, the same before dispatch | PEON |

    python -I fetch-model-weather.py --list                 the folders and what each holds
    python -I fetch-model-weather.py                        fetch what is missing, 1980-2025
    python -I fetch-model-weather.py --only PECD42-PV-utilityFixed
    python -I fetch-model-weather.py --check                say what is there, fetch nothing

- **A complete folder is skipped**, so a second run picks up where the first stopped.
- **A folder holding something else is left alone** and reported.
- **The script stops at the first request that fails.**
- **The existing offshore fleet has values only where a park stood in 2020.** A zone without
  one is empty in every hour, which is why the future turbines are fetched as well.
- **A config points at a folder** with `input_sub_folder` in its `timeseries_specs`;
  `docs/vre-timeseries.html` has the rest.

## The temperature file

District heating reads `src_files/timeseries/temperature_PECD42.csv`: each bidding zone's
population-weighted temperature, and six Finnish cities'. `temperature-file.py` joins the
download into it; its docstring holds the two fetch commands, run one after the other. They
are not in `fetch-model-weather.py` because the zones' temperature comes in two file versions,
`fv2` up to 2021 and `fv1` from 2022, and a 1980 start needs the last day of 1979. PECD's own
city points are 54 cities of North Africa and the Middle East, so the cities' daily means come
from FMI, through `FMI-API/fetch_city_daily_temps.py`, run before this script.

    python -I temperature-file.py --check      what the two folders hold, nothing written
    python -I temperature-file.py              write the file, 1980-2025

## A request of your own

    python -I query-pecd.py <kind> <technologies> <spatial> <years> <out_dir>
    python -I query-pecd.py onshore 30 peon 1980-2025 <out_dir>
    python -I query-pecd.py pv 60,61,62,63 szon 2019-2024 <out_dir>
    python -I query-pecd.py hydro_inflow - szon 1980-2025 <out_dir>
    python -I query-pecd.py hydro_inflow - szon 2027 <out_dir> --model CMR5

It appends a row to `pecd_fetch_log.csv` in the folder that holds `<out_dir>`.

- **Hydro has no technology**: write `-`. `hydro_inflow` is the four inflow series and
  `hydro_generation` the three generation series; one series alone goes by its key in
  `cds.VARIABLES`.
- **`--version` asks for a file version other than `fv1`.** The form decides which years
  a version holds; the client's check before sending says when a year is not in it.
- **`--model` fetches a climate model's projection instead of history**, under
  `--scenario`, `ssp2_4_5` unless given. `CMR5`, `ECE3` and `MEHR` are the three models
  of TYNDP 2026's weather scenarios; its `WS003` of 2030 is `SSP245_CMR5_2027`.

- **On Windows, keep `<out_dir>` short.** A PECD file name is 125 characters, and Windows
  stops a path at 260. A longer one fails at unpacking, after the request has run: the
  status is `error`, and `download.zip` stays in the folder to be unpacked somewhere else.

## PECD 4.2 request values

The historical stream: origin `era5_reanalysis`, years 1950 to the present.

| Kind | Variable | Technologies | Zones |
|---|---|---|---|
| `onshore` | `wind_power_onshore_capacity_factor` | 30 existing; 31-39 future turbines | `peon`, `p2on` |
| `offshore` | `wind_power_offshore_capacity_factor` | 20 existing; 21-22 future turbines | `peof`, `p2of` |
| `pv` | `solar_photovoltaic_generation_capacity_factor` | 60 industrial rooftop, 61 residential rooftop, 62 utility fixed, 63 utility 1-axis tracking | `szon`, `peon`, `p2on`, `nuts_0`, `nuts_2` |
| `csp` | `concentrated_solar_generation_capacity_factor` | 40 and 41 without storage, 42 and 43 with seven hours of it; 40 and 42 before dispatch, 41 and 43 dispatched | `peon`, `p2on` |
| `hydro_inflow` | `hydropower_reservoir_inflow`, `hydropower_run_of_river_inflow`, `hydropower_run_of_river_with_pondage_inflow`, `hydropower_open_loop_pumped_storage_inflow` | none | `szon` |
| `hydro_generation` | `hydropower_reservoir_generation`, `hydropower_run_of_river_generation`, `hydropower_run_of_river_with_pondage_generation` | none | `szon` |

- **Wind takes an energy scenario**, a resource grade: B for existing turbines, A or B for
  future ones. Solar, solar thermal power and hydro take none.
- **Hydro is weekly energy in MWh per zone**, one file a series and year, 52 or 53 rows
  from the Monday on or before 1 January. The series is the code in the file name:
  `HRI` reservoir, `HRR` run-of-river, `HPI` pondage, `HOL` open-loop pumped storage.
- **PEON and PEOF are the zones of ERAA 2025, P2ON and P2OF those of ERAA 2026.** P2ON
  redraws France, Austria and Norway, partly under the same codes.
- **Future turbines are named by specific power and hub height**: SP316 HH155 is 316 W/m²
  at 155 m. `cds.TECHNOLOGIES` lists them.
- **The same dataset still serves PECD 4.1** as `pecd_version: deprecated`, for 1980-2021.
- **The store's catalogue is readable without a key**:
  `https://cds.climate.copernicus.eu/api/catalogue/v1/collections/sis-energy-pecd` links
  the dataset's form and its constraints, the valid combinations, as JSON.

## Licence

PECD on the CDS is under Creative Commons Attribution 4.0 International. Cite it as
DOI 10.24381/cds.f323c5ec; the file headers add that the intellectual property belongs to
the EU Copernicus programme. The scripts here are part of this repository and carry its
licence.
