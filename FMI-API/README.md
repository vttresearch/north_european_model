# Helsinki-area hourly air temperatures (FMI open data), 2015–2026

Hourly 2 m air temperature for 10 FMI weather stations around Helsinki,
built from FMI's 10-minute observations (keyless open data WFS).

## Files

| File | What it is |
|---|---|
| `helsinki_temps_hourly_2015-2026.csv` | Hourly means, one column per station. Gaps left as blanks. |
| `helsinki_temps_hourly_2015-2026_cured.csv` | Same, with interior gaps of up to 3 h linearly interpolated. |
| `helsinki_temps_hourly_2015-2026_cured_6h.csv` | Same, with interior gaps of up to 6 h interpolated. |
| `fetch_helsinki_temps.py` | Downloads the 10-min data and builds the hourly CSV. |
| `cure_helsinki_temps.py` | Fills short gaps in the hourly CSV. |
| `FMI-documentation/` | FMI WFS capabilities and stored-query listings (saved 2026-06-22) for reference. |

Coverage: 2015-01-01 00:00 UTC to 2026-05-31 23:00 UTC, 100,056 hourly rows.
Stations: Helsinki Kaisaniemi, Kumpula, Harmaja, Malmi airport, Vuosaari harbour;
Espoo Tapiola, Nuuksio; Vantaa Helsinki-Vantaa airport; Sipoo Itätoukki; Porvoo Kilpilahti harbour.

## Data format

- `time_local` is Europe/Helsinki time with an explicit offset, e.g.
  `2025-01-01 02:00:00+02:00` (winter) and `...+03:00` (summer), so DST changes are unambiguous.
- Each value is the mean of the 10-min samples in that hour (hour-beginning: `HH:00` covers HH:00–HH:59).
- °C, 2 decimals. The files are UTF-8 with BOM, so Excel shows ä/ö correctly.
- The gap filling only touches gaps with real observations on both sides. Each gap is
  filled completely or not at all. Periods before a station came online or after it went
  offline stay blank.

Reading in pandas (the mixed +02/+03 offsets need `utc=True`):

```python
import pandas as pd
df = pd.read_csv("helsinki_temps_hourly_2015-2026_cured.csv")
idx = pd.to_datetime(df["time_local"], utc=True).dt.tz_convert("Europe/Helsinki")
df = df.drop(columns="time_local").set_index(idx)
```

## Daily means of the model's Finnish cities, 1979-2025

`fetch_city_daily_temps.py` fetches FMI's daily mean temperature (`tday`) at one long-record
station in each Finnish city with a district heating node of its own, and a second station
for the airports' gaps, one request a station and year (about 420 in all, two minutes), into
`cache_daily/`, then writes `city_daily_temps_1979-2025.csv`. Standard library and pandas only.
`copernicusAPI/temperature-file.py` lays these means on PECD's hourly zone temperature.

Why daily: the open data holds hourly temperature only from about 2000 at Helsinki Kaisaniemi
and 2005 at Helsinki-Vantaa, none at the Turku, Oulu and Jyväskylä airports, and three
observations a day at Kaisaniemi before 2000. Jyväskylä's airport has daily means only from 1998.

    python fetch_city_daily_temps.py            fetch what is missing, write the CSV
    python fetch_city_daily_temps.py --check    what the cache holds

Why FMI's daily mean, tested on Helsinki Kaisaniemi (`compare_city_methods.py`, readings from
`fetch_station_hourly.py 100971 1979-2025`, a week a request, about 20 minutes): FMI's daily value sits
0.52 C under the mean of the 06/12/18 UTC readings both in 1980-1999 and in 2005-2025, with the same
monthly pattern (-0.1 C in winter to -1.1 C in summer), so the old values are corrected to the whole
day, not one reading. Laid on PECD's hourly FI00, they give a 24-hour mean within 0.34 C (RMS) of the
readings of 2006-2025 and heating degree-hours within 0.1 %; the day computed from the three readings
alone misses by 0.52 C and 1.4 %.

## Reproducing

```bash
pip install -r requirements.txt
python fetch_helsinki_temps.py all            # download into ./cache, then aggregate
python cure_helsinki_temps.py                 # -> *_cured.csv (gaps <= 3 h)
python cure_helsinki_temps.py --max-gap 6 --out helsinki_temps_hourly_2015-2026_cured_6h.csv
```

The download takes about 600 weekly requests to FMI. It can be resumed: chunks already in
`./cache` are skipped, so you can re-run it after an interruption.
Run `python fetch_helsinki_temps.py --help` for all options.
