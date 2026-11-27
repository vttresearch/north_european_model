# TYNDP 2026 weather timeseries

Wind, solar and electricity demand from TYNDP 2026's own weather scenarios, built by
`VRE_TYNDP2026` and `elec_demand_TYNDP2026` for the
[TYNDP 2026 scenario](tyndp2026-scenario.md). They let a run see the weather TYNDP's
own run saw, which is what a comparison with TYNDP's results needs. See
[Timeseries](timeseries.md) for the parts shared by every source.

## One minute summary

- **A weather scenario is a projected year, not a history year.** TYNDP 2026 has 30
  per target year, from three climate models, and runs three of them with weights.
- **Those three are what the files hold**: an hourly capacity factor per zone for
  wind, solar and solar thermal power, and an hourly demand per zone, for each
  target year and weather scenario.
- **The zones are folded when the files are written**, by scripts that read the
  TYNDP 2026 package. The processors only pick a target year and a scenario.
- **Demand is written as it is, not scaled.** A weather scenario has a yearly demand
  of its own; the demand table holds the weighted mean of the three.
- **Every climate year gets the same 8760 hours**, so a run of one climate year
  looks ahead into the same weather again.
- **Water is the same projected year's.** PECD 4.2 has the inflow of a scenario's
  climate model and year: [Hydro inflow from PECD 4.2](hydro-pecd42.md).

| Quantity | Comes from | Unit |
|---|---|---|
| capacity factor | `capacity_factors.csv` in the folder `input_sub_folder` names | MW/MW, one column per zone |
| electricity demand | `src_files/timeseries/elec_demand_TYNDP2026.csv` | MW, one column per zone |
| which block of a file | the scenario year, and `weather_scenario` in the spec | - |
| which nodes get a capacity factor | the nodes `unitdata` attaches a unit of the flow to | - |
| which nodes get demand | the rows of `demanddata` for the spec's `demand_grid` | - |

Output is `ts_cf` on the spec's flow and negative `ts_influx` on grid `elec`.

## Contents

- [What a weather scenario is](#what-a-weather-scenario-is)
- [Wind and solar](#wind-and-solar)
- [Demand](#demand)
- [What the processors do](#what-the-processors-do)
- [Water of the same year](#water-of-the-same-year)
- [What this does not model](#what-this-does-not-model)
- [Where it is defined](#where-it-is-defined)

## What a weather scenario is

TYNDP 2026 runs on projected climate: PECD 4.2's future stream under the emission
scenario SSP2-4.5, from three climate models. Each target year has 30 candidate
years, ten around it from each model. Three are picked as representative, each with a
weight, and TYNDP's results are the weighted mean of three runs.

- **A code belongs to one target year.** `WS003` is one of 2030's; 2040 has others.
- **Wind and solar exist for all 30, demand and results for the three.** The files
  here hold the three.
- **A scenario has 8760 hours and no calendar year.**

## Wind and solar

`TYNDP2026-scenario/extract_weather.py` writes one file per technology, into the
folders the specs name:

| Folder | Holds |
|---|---|
| `TYNDP2026-onshore-fleet/` | onshore wind |
| `TYNDP2026-offshore-fleet/` | offshore wind, hubs counted with their home zone |
| `TYNDP2026-PV-fleet/` | solar, one series a zone |
| `TYNDP2026-CSP-noStorage/` | solar thermal power without storage |

- **"Fleet" is the fleet TYNDP's data assumes**, zone by zone. TYNDP does not say
  what a zone's series stands for, and it differs: some zones equal PECD 4.2's
  existing turbines, others are well above them.
- **A zone made of several TYNDP nodes** takes the mean of their series, weighted by
  each node's capacity in the target year.
- **Solar is the mean of TYNDP's rooftop and utility series**, weighted by rooftop
  capacity and by the rest of the node's solar. The model has one solar unit a zone.
- **Norway and Estonia have no solar series in the package.** Norway's zones take
  Sweden's and Estonia takes Latvia's.
- **Portugal has no solar thermal series in the package**, and takes Spain's.
- **A node with capacity and no series is left out** of its zone's mean. The script
  lists them.

## Demand

`TYNDP2026-scenario/extract_demand_profiles.py` reads TYNDP's hourly results and
writes each zone's demand in MW: native demand on the market zone and on its
household zone, the market zone's fixed demand, and the electricity of hybrid heat
pumps. These are the parts the scenario's yearly demand is made of, and the script
checks it: weighted as TYNDP weights its three scenarios, a year of the file equals
the workbook's `TWh/year` for every zone.

- **Electric vehicles are not in it** where they have a demand node of their own.
  In the option `timeseries`, [EV charging](ev-charging-timeseries.md) reads the
  same weather scenario.
- **A weather scenario's year differs from the table's by its weather**, by about a
  percent. The build says both numbers.

## What the processors do

1. **Read one block**: the scenario year and the spec's `weather_scenario`. A file
   holding several scenarios with none named is read at its first, with a warning.
2. **Repeat it for every climate year** of `climate_data`. A leap year takes the
   last day twice, as the other demand profiles do.
3. **Write it as it is.** Capacity factors go to the nodes that have a unit of the
   flow. Demand goes to the zone's demand node; a zone with several demand nodes
   shares it by their `twh/year`.

Each warns about a node it should serve and cannot, and about a missing file, and
names the script that writes the file.

## Water of the same year

A weather scenario is one year of one climate model, and PECD 4.2 has that year's
hydro inflow as well. `hydro_inflow_PECD42` reads it by the same `weather_scenario`
key, so the wind, sun, demand and water of a run are one weather:
[Hydro inflow from PECD 4.2](hydro-pecd42.md).

- **The climate years of such a config are labels.** Each holds the scenario's 8760
  hours, whatever year it is called. The TYNDP 2026 scenario uses one label for every
  weather scenario, 1982.
- **A config names two, and a run takes the first.** The second holds the same hours
  and is what the run's look-ahead sees past the year's end. Neither should be a leap
  year, or the last day is there twice.

## What this does not model

- **No forecast branches.** Three scenarios are not a climatology, and the scenario
  is built without branches.
- **No technology choice.** The series are TYNDP's as given; the PECD folders of
  [Wind and solar timeseries](vre-timeseries.md) are where a technology is chosen.
- **No solar by kind.** Rooftop and utility are one series a zone.

## Where it is defined

- `src_files/timeseries/TYNDP2026-*/capacity_factors.csv` and
  `src_files/timeseries/elec_demand_TYNDP2026.csv`: the files, columns `target_year`,
  `weather_scenario`, `hour` and one per zone.
- `src/timeseries/processors/VRE_TYNDP2026.py` and `elec_demand_TYNDP2026.py`: the
  processors.
- `TYNDP2026-scenario/TYNDP2026-NT-base.ini`: the config that uses them, and the base
  of every other scenario year and weather scenario.
- `TYNDP2026-scenario/extract_weather.py` and `extract_demand_profiles.py`: write
  the files. They read the TYNDP 2026 package, which is not part of the repository.

Data: TYNDP 2026 Scenarios, ENTSO-E and ENTSOG, CC BY 4.0.

## See also

- [The TYNDP 2026 scenario](tyndp2026-scenario.md): the weather sets, and how a build
  picks one
- [Wind and solar timeseries](vre-timeseries.md): PECD folders, on history years
- [EV charging timeseries](ev-charging-timeseries.md): the third series of a weather
  scenario
- [Hydro inflow from PECD 4.2](hydro-pecd42.md): its water
- [Timeseries](timeseries.md): climate years, windows and forecast branches
