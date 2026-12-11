# entsoeAPI

Scripts that fetch observed data from the ENTSO-E transparency platform: load, day-ahead
prices, scheduled exchanges, installed capacity, and a monthly summary of a year. They are
small and meant to be edited: each has its areas and dates at the top.

## In one minute

- **You need** an account on the transparency platform with API access, and your personal
  key saved as one line in `API-key/API-key.txt`.
- **Run a script from the folder you want its files in.** Every script writes CSV files
  into the folder it is started from.
- **Your key stays in its file.** Git ignores it, the scripts read it through
  `entsoe_key.py` only, and they never print it.

| File | Fetches |
|---|---|
| `query-load.py` | hourly load per area |
| `query-dayAheadPrices.py` | day-ahead prices per area |
| `query-dayAheadPrices-FI.py` | Finland's day-ahead prices over ten years, with the change to 15-minute prices handled |
| `query-scheduledExchanges.py` | scheduled exchanges per border |
| `query-scheduledExchanges-NEBB.py` | the same for the borders of the North European model |
| `query-installedCapacity.py` | installed capacity per production type, area and year |
| `query-installedCapacityPerUnit.py` | installed capacity of every unit of 100 MW or more |
| `query-year-summary.py` | a year by month: generation, load, flows, prices, reservoirs, and how complete each is |
| `entsoe_key.py` | nothing: it reads the key and builds the client the others use |

## Setting up

1. **Create an account** on the transparency platform, https://transparency.entsoe.eu, by
   clicking login at the top right.
2. **Ask for API access**: an e-mail to transparency@entsoe.eu with "Restful API access" in
   the subject line.
3. **Save your key.** After the confirmation e-mail it is in your account settings as "Web
   API security token". Put it into `API-key/API-key.txt`: one line, the key and nothing
   else.
4. **Check that git ignores it**, from the repository root:

       git check-ignore -v entsoeAPI/API-key/API-key.txt

   A line of output means it is ignored.
5. **Install the package** into the model's environment, in the Miniforge Prompt:

       conda install -n northEuropeanModel -c conda-forge "entsoe-py=0.8"

   `environment.yml` does not list it, because no build calls these scripts. They were
   written on entsoe-py 0.8; 1.0 has not been tried with them.

## Running a script

    cd <the folder the files should go to>
    python <path to>/entsoeAPI/query-load.py

- **Areas and dates are set at the top of each script.** Edit them there.
- **The four scripts with a status file** (`query-dayAheadPrices-FI.py`, both installed
  capacity scripts and `query-year-summary.py`) send one request per area and year and
  write a row for each: data, no data, or the error. The four simple ones only say which
  area failed.
- **The platform sometimes drops a connection.** Run the script again for what is missing.

## How the key is kept safe

| Guard | What it does |
|---|---|
| One place | The key is read from `API-key/API-key.txt` next to `entsoe_key.py`, wherever the script is started from. There is no other way to pass it, and no script holds it |
| Ignored by allowlist | In this folder git sees `*.py`, `README.md`, `requirements.txt` and `API-key/README.md`, and nothing else. A key under another name, a backup or a result file is ignored too |
| The reader stops | `entsoe_key.read_key` refuses a key file that git tracks, and says how to take it out |
| Scrubbed errors | The platform takes the key as part of the request address, so an error message can carry it. `entsoe_key.clean_error` takes it out before anything is printed or written to a status file |
| A test | `tests/unit/test_api_keys.py` checks the ignore rules and that no tracked file holds a key that is on this machine |

If a key ever does reach a commit, replace it in your account first, then clean the
repository.

## A script of your own

    import entsoe_key
    client = entsoe_key.pandas_client()        # entsoe-py's EntsoePandasClient
    try:
        load = client.query_load("FI", start=start, end=end)
    except Exception as e:
        print(entsoe_key.clean_error(e))       # never print the exception itself

The queries are entsoe-py's: https://github.com/EnergieID/entsoe-py.

## What the platform's data holds

What these scripts met in autumn 2026, with entsoe-py 0.8.1. The platform changes, so
read each as a thing to check, not as a rule.

**Requests**

- **A server error such as HTTP 599 comes and goes.** entsoe-py retries a dropped
  connection only, so loop around the query, as `query-dayAheadPrices-FI.py` does.
- **The raw client waits for ever** unless it is given `timeout=`.
- **400 requests a minute** is what the platform allows one user.
- **Denmark and Germany answer by bidding zone** where they return nothing as countries:
  `DK_1`, `DK_2`, `DE_LU`. Northern Ireland is `NIE`.

**Prices and exchanges**

- **A price is in its zone's own currency**: PLN for Poland, GBP for Great Britain, EUR
  for the rest.
- **Day-ahead prices are hourly until delivery day 2025-10-01 and 15-minute after.**
  entsoe-py returns both in one series and includes the end stamp: filter with `< end`.
- **A negative price can be real.** Finland's -500 EUR/MWh for ten hours on 2023-11-24
  was a trading error, and is the published price.
- **`NO_4`-`FI` has physical flows and no scheduled exchanges.**

**Generation and reservoirs**

- **A generation query limited to a month can return one series in two columns**, a plain
  one and a (type, Actual Aggregated) one.
- **"Actual Consumption" on a type that is not storage is not pumping.**
- **Great Britain has no wind since 2021.** NESO's historic generation mix has it, as
  `WIND` and `WIND_EMB`.
- **Reservoir filling is weekly energy, with no storage size**, and is published for AT,
  CH, ES, FI, FR, IT, LT, LV, NO, PT, SE and SI, with the zones of IT, NO and SE; not for
  BE, CZ, DE, DK, EE, GB, IE, NL, PL or SK.

**Installed capacity**

- **Capacity per production type undercounts small units**: Finland's solar for 2024 is
  27 MW, against about 1 GW in Fingrid's own register. Sweden reports all its thermal
  capacity as "Other".
- **entsoe-py cannot read the per-unit reply**, whose field names changed, so
  `query-installedCapacityPerUnit.py` reads the XML itself. A year's reply holds two
  periods, that year and the one before.
- **A unit's year stamp is not its history.** A unit can be listed years before it starts
  and a year after it closes, some countries send one unchanged list every year, and a
  whole list can come twice in one year: drop the repeats by unit id.

## Licence

The data belongs to the transparency platform's data owners and is used under the
platform's terms. The scripts here are part of this repository and carry its licence.
