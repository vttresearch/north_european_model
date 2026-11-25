# Hydro inflow from PECD 4.2, and level limits from shares

Two processors that give a hydro fleet its water and its seasonal storage band
from published tables, without repairing either: `hydro_inflow_PECD42` and
`hydro_storage_limits_shares`. See [Timeseries](timeseries.md) for the parts
shared by every source and [Hydro data](hydro.md) for the four hydro types.

## One minute summary

- **The inflow is Copernicus's, as served.** PECD 4.2 has a week's energy per zone
  for four kinds of plant. An hour gets a 168th of its week.
- **A zone may take one factor**, where the spec gives it: its observed water over
  Copernicus's for the same years. Norway's five zones have one, because Copernicus
  books water east of where Norway's plants turn it into power. It is the only
  change to a value.
- **History or a projected year, by the spec.** Without `weather_scenario` the
  reanalysis files are laid on the calendar for the config's climate years. With
  it, one projected year of one climate model is written for every climate year.
- **Nothing is repaired.** A week of zero inflow is the source's own value and
  stays zero.
- **The level limits are shares of the storage's size**, a floor and a ceiling for
  each week of a year, read from a table. The size is the node's `upwardLimit` in
  `nodedata`, so the table and the fleet cannot disagree about it.
- **Only what the model has is built.** Water for a kind of plant a zone does not
  have is passed over; a plant without water is named in the build.

| Quantity | Comes from | Unit |
|---|---|---|
| inflow | the Copernicus files in the spec's `input_sub_folder` | MWh a week, one column per zone |
| which projected year | `weather_scenarios.csv` in that folder, by `weather_scenario` and the scenario year | - |
| level floor and ceiling | `hydro_level_limits.csv` in its spec's `input_sub_folder` | share of the storage's size |
| storage size | `nodedata`, `upwardLimit` | MWh |

Output is `ts_influx` in MWh per hour on the grids `reservoir`, `ror` and `psOpen`,
and `ts_node` `upwardLimit` and `downwardLimit` in MWh. A MWh of inflow is a MWh of
electricity: see [Inflow is electricity](hydro.md#inflow-is-electricity).

## Contents

- [The inflow files](#the-inflow-files)
- [From weeks to hours](#from-weeks-to-hours)
- [History and weather scenarios](#history-and-weather-scenarios)
- [Zone factors](#zone-factors)
- [What is not done to the inflow](#what-is-not-done-to-the-inflow)
- [Level limits from shares](#level-limits-from-shares)
- [What a build says](#what-a-build-says)
- [In the config](#in-the-config)
- [Where it is defined](#where-it-is-defined)

## The inflow files

PECD 4.2, the Pan-European Climate Database on the Copernicus Climate Data Store,
has four hydro inflow series per zone. One file is one series and one year.

| Code in the file name | Kind of plant | Grid here |
|---|---|---|
| `HRI` | reservoir | `reservoir` |
| `HRR` | run-of-river | `ror` |
| `HPI` | run-of-river with pondage | `ror` |
| `HOL` | open-loop pumped storage | `psOpen` |

- **The two river series are added.** The model has no pondage kind: such a plant is
  a river plant, with a small storage where the fleet data gives it one.
- **A file starts on the Monday on or before 1 January** and has 52 or 53 rows, a
  week each. The next year's file starts where it ends, so the files of
  consecutive years join without a gap or an overlap.
- **A file states its unit**, in the lines above the table. Anything but MWh stops
  the processor: the series would reach the model at the wrong size with nothing
  downstream able to tell.
- **The stream is in the name too**: `H_` for the reanalysis of past years, `P_` for
  a climate model's projection, with the model's code as the fourth part, `CMR5`
  in `P_CMI6_CMCC_CMR5_HRI_...`.

`copernicusAPI/query-pecd.py` fetches them; [its README](../copernicusAPI/README.md)
has the commands and the licence.

## From weeks to hours

**An hour takes a 168th of the week it lies in.** The inflow is flat inside a week
and steps at Monday midnight. A storage smooths the step; a river plant follows it.

**A calendar year is cut from the weeks, not from one file.** Its first days come
from the file of its own year, whose first week began in December. Its last days
belong to the next year's first week and are read from that file. Where the next
file is not in the folder, those days, six at most, take the last week's value.

**A model zone made of several source zones is their sum**, by `zone_folding` in
the spec: [Timeseries](timeseries.md#a-model-zone-made-of-several-source-zones)
has the rule. A source zone the files have no column for is named once in the build.

## History and weather scenarios

**History** is the default. The reanalysis files are laid on the calendar, so
climate year 1996 holds the weeks of 1996 and a leap year has its 366 days. A
climate year with no file in the folder has no inflow, and the build says so.

**A weather scenario** is one projected year of one climate model. The spec names
it with `weather_scenario`, and `weather_scenarios.csv` in the input folder says
which model and year that is:

| Column | Holds |
|---|---|
| `target_year` | the scenario year the row is for |
| `weather_scenario` | the name the spec gives, `WS003` |
| `climate_model` | the code in the file names, `CMR5` |
| `year` | the projected year |

- **The year's 8760 hours are written for every climate year of the config**, as
  the other weather scenario processors do. The climate year is then a label, and
  [TYNDP 2026 weather timeseries](tyndp2026-weather-timeseries.md) says what it is for.
- **A leap climate year takes the last day twice.**
- **One row has to match** the spec's scenario and the scenario year. No row, more
  than one, or no file for the row's model and year: no inflow is built and the
  build says which.

## Zone factors

**A spec may give a zone one factor.** It multiplies everything the files hold for
that zone, as the files name it: every kind, every week and every year, history and
weather scenarios alike, before any folding. A zone without a factor is as served.

**What it is for: water booked in another zone than the plants that use it.**
Copernicus places water where it falls. A model zone needs it where its turbines
are, and a mountain plateau's water can run through tunnels to plants in the next
zone. Then one zone has more water than its plants can pass and its neighbour too
little for its storage, in every year alike. A factor moves the zone's mean and
keeps the source's weeks and its wet and dry years.

**A factor is the zone's observed water over Copernicus's, over the same years.**
The observed water of a zone and year is what its plants used:

    hydro generation - pumping x 0.75 + change in stored energy over the year

Spill is not published, so it is a lower bound. Years are counted as the files
count them: a week belongs to the year of its Sunday.

**Norway's five zones**, from 2015 to 2025. The ratio per year shows that each
zone's gap is the zone's, not a year's:

| Zone | Bidding zone | Factor | Observed water, TWh a year | Copernicus, TWh a year | Ratio, lowest to highest year |
|---|---|---|---|---|---|
| `NOS1` | NO1, east | 0.746 | 17.9 | 24.0 | 0.68 to 0.85 |
| `NOS2` | NO2, south-west | 1.029 | 47.6 | 46.3 | 0.95 to 1.08 |
| `NOS3` | NO5, west | 1.380 | 30.6 | 22.1 | 1.26 to 1.53 |
| `NOM1` | NO3, middle | 1.211 | 18.8 | 15.6 | 1.00 to 1.31 |
| `NON1` | NO4, north | 1.023 | 23.2 | 22.6 | 0.92 to 1.09 |
| Norway | | | 138.0 | 130.6 | 0.97 to 1.13 |

- **Sources.** Generation and pumping: ENTSO-E transparency platform, actual
  generation per production type (16.1.B&C), the hydro types summed per bidding
  zone, because the platform moves output between "reservoir" and "run-of-river" in
  2022. Stored energy: NVE's reservoir statistics, weekly per bidding zone, which
  are the figures ENTSO-E publishes as reservoir filling (16.1.D).
- **NO1 and NO5 swap water.** Together they have 0.95 of their observed water, as
  Norway has; apart, NO1 has 1.34 times its own and NO5 0.72. About 7 TWh a year
  of NO5's water is booked in NO1.
- **Copernicus's years are right for Norway.** Its yearly totals follow the
  observed water at a correlation of 0.90 for the same year and -0.49 for the next,
  and its weeks at 0.96.
- **Checked over every climate year**, 46 of history and 20 projected, on
  ENTSO-E's turbines with NVE's storage and weekly filling band: with the factors
  no year falls short of a level floor and no water is forced over a ceiling. As
  served, `NOS1`'s reservoir has more water than its turbines pass in a wet year and
  `NOS3`'s open loop cannot follow its floor in a dry one.
- **What a factor cannot change: the timing within a year.** NO5's plants use 0.12
  to 0.18 TWh a week in January to March; Copernicus gives 0.03 to 0.05 and the
  factor 0.04 to 0.07, while June gets more than observed. About 1.5 to 2 TWh a
  year arrives in summer instead of winter, and NO5's storage carries it.

The same five numbers serve every scenario: they belong to the water and the
bidding zones, not to a fleet or a target year.

## What is not done to the inflow

- **No fitting.** The series is not fitted to a fleet, to a yearly total or to
  another study. A zone factor brings a zone to its own observed water and is the
  same in every year. A fleet whose power cannot use a zone's water spills it, and
  that is where a mismatch between fleet and inflow shows.
  `tools/check_hydro_sources.py` measures it before a build.
- **No repair of zero weeks.** Some zones have weeks of exactly zero in the source,
  every winter in the coldest of them. They are what the source says and are
  written as zero.
- **No forecast of its own.** Forecast branches, where a config has them, are made
  from the written series like any other.

## Level limits from shares

`hydro_storage_limits_shares` reads one table, `hydro_level_limits.csv`:

| Column | Holds |
|---|---|
| `zone`, `grid` | the storage node, `ZONE_grid` |
| `week` | 1 to 52 |
| `floor`, `ceiling` | the lowest and highest level at the beginning of the week, as shares of the storage's size |
| `source` | free text for the reader of the file; not read |

- **A share times the size is stored energy.** The size is the node's `upwardLimit`
  in `nodedata`. A node the table names and `nodedata` gives no size is named in
  the build and keeps its constant bounds.
- **Between two weeks the limit moves in a straight line**, and from week 52 on to
  week 1, so a year ends where the next begins. A band that stepped once a week
  would ask a full storage to release a week's change in an hour.
- **The same 52 weeks are written for every climate year.** A band is a pattern of
  operation, not weather.
- **A floor can look a week ahead in the table itself**, as NationalTrends2026's does for
  France's reservoir: each week's floor is the higher of its own and the next week's,
  never above the ceiling, and its `source` says so. A solve that averages a rising
  week into one step then still meets the floor at the week's end.
- **A floor of zero all year writes no series.** The node's constant says the same.
- **A node without rows keeps the constant bounds of `nodedata`** and is not
  mentioned: which storages have a seasonal band is a property of the table.
- **A node whose shares cannot be a band is refused whole**: a share outside 0 to 1,
  a floor above its ceiling, or fewer than 52 weeks.

The processor also tells the workbook which bounds came out as a series, as
`useTimeseries` in `p_gnBoundaryPropertiesForStates`. Without that Backbone reads
the constant and never looks at the series.

A storage with a band starts at a share of it:
[Hydro data](hydro.md#start-levels) has the rule.

## What a build says

| Line | Means |
|---|---|
| `Hydro inflow from PECD 4.2, <what was read>: N node(s).` | the ordinary line; `, zones scaled: NOS1 x0.746, ...` where the spec gives factors |
| `zone_factors names N zone(s) the inflow files have no column for -- ...` | a factor that changes nothing: the zone code is not one of the files' |
| `No inflow for N hydro node(s) the model has -- ...` | a plant whose zone and kind the files have no series for. It reaches GAMS without water |
| `... has no inflow file for N climate year(s) -- ...` | history files missing for years the config asks for |
| `The inflow files have no column for N source zone(s) of a folded zone -- ...` | the fold is made of the others |
| `Seasonal storage limits from weekly shares: N node(s).` | the ordinary line |
| `No seasonal storage limits for N node(s) the table names -- ...` | no size in `nodedata`, missing weeks, or shares that cannot be a band |

## In the config

```
'hydro inflow': {
    'processor_name': 'hydro_inflow_PECD42',
    'bb_parameter': 'ts_influx',
    'bb_parameter_dimensions': ['grid', 'node', 'f', 't'],
    'gdx_name_suffix': 'hydro',
    'input_sub_folder': 'PECD42-hydro-inflow/',
    'zone_factors': {'NOS1': 0.746, 'NOS2': 1.029, 'NOS3': 1.380, 'NOM1': 1.211, 'NON1': 1.023},
    },
'hydro_storage_limits': {
    'processor_name': 'hydro_storage_limits_shares',
    'bb_parameter': 'ts_node',
    'bb_parameter_dimensions': ['grid', 'node', 'param_gnBoundaryTypes', 'f', 't'],
    'gdx_name_suffix': 'hydro_storage_limits',
    'input_sub_folder': 'TYNDP2026-hydro-levels/',
    },
```

| Key of the inflow spec | Does |
|---|---|
| `weather_scenario` | reads one projected year, by `weather_scenarios.csv`. Left out: history |
| `zone_folding` | `{'ITS0': ['ITCS', 'ITS1', 'ITCA', 'ITSI', 'ITSA']}`: a model zone as the sum of source zones |
| `zone_factors` | `{'NOS1': 0.746, 'NOS2': 1.029, 'NOS3': 1.380, 'NOM1': 1.211, 'NON1': 1.023}`: one factor per zone of the files, before folding. A factor above zero; the config check refuses anything else, and the key on any other processor |

**A folder may hold history and the projections of several climate models**,
because a file's name says which it is. **It may not hold one series and year
twice**: both files would be read and added.

## Where it is defined

- `src/timeseries/processors/hydro_inflow_PECD42.py`
- `src/timeseries/processors/hydro_storage_limits_shares.py`
- `copernicusAPI/query-pecd.py`: fetches the inflow files, `hydro_inflow - szon <years> <folder>`
- `tools/check_hydro_sources.py`: whether a fleet, an inflow and a set of limits fit
  each other, before anything is built

Data: PECD 4.2, Copernicus Climate Change Service, CC BY 4.0.

## See also

- [Hydro data](hydro.md): the four types, start levels, minimum generation
- [Timeseries](timeseries.md): the shared pipeline, zone folding, forecast branches
- [TYNDP 2026 weather timeseries](tyndp2026-weather-timeseries.md): what a weather
  scenario is
