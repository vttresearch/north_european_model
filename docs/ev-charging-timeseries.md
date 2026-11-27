# EV charging timeseries

Hourly charging demand of electric vehicles, built by `EV_charging_TYNDP2026` for
the [TYNDP 2026 scenario](tyndp2026-scenario.md). The yearly energy comes from the
demand table; the hours come from TYNDP 2026's own run. See
[Timeseries](timeseries.md) for the parts shared by every source.

This is the option `timeseries` of the workbook's variant `ev`, which a build has to
name: the build `ev-timeseries` of `config_NT2026.ini` has it in every zone. The
default, `1fleet`, gives a zone a flexible fleet in its place:
[Electric vehicle fleets](ev-fleets.html).

## One minute summary

- **The shape is TYNDP's decision, not ours.** TYNDP 2026's run decides when
  vehicles charge, and its hourly results hold what it decided. That is the profile.
- **The energy is the demand table's.** Each node's `twh/year` is spread over the
  year in that shape, so the model carries the table's energy exactly.
- **Every climate year gets the same 8760 hours.** The profile belongs to one of
  TYNDP's weather scenarios, which the spec names, and does not follow the climate
  year.
- **An hour of giving back counts as no charging.** The charger that serves the
  node only takes. The year's energy is kept.

| Quantity | Comes from | Unit |
|---|---|---|
| yearly charging energy | `demanddata`, grid `EV`, `twh/year` | TWh |
| hourly shape | `src_files/timeseries/EV_charging_TYNDP2026.csv` | MW, one column per zone |
| which block of the file | the scenario year, and `weather_scenario` in the spec | - |
| node name | the demand row's node, `ZONE_EV` | - |

Output is negative `ts_influx` on grid `EV`, one series per node. A node of the grid
with a suffix, `ZONE_EV_fixed` or `ZONE_EV_fleet`, is a fleet's and is left to
`EV_fleet_demand`.

## Contents

- [Where the profile comes from](#where-the-profile-comes-from)
- [What the processor does with it](#what-the-processor-does-with-it)
- [What this does not model](#what-this-does-not-model)
- [Where EV charging is defined](#where-ev-charging-is-defined)

## Where the profile comes from

TYNDP 2026 publishes its hourly results as one workbook per country, target year
and weather scenario. Each holds six charging and six discharging series per zone:
commuters, non-commuters and fixed charging, at street chargers on the market zone
and at home on the household zone.

`TYNDP2026-scenario/extract_ev_profiles.py` reads those workbooks once and writes
the profile file: for each hour of a target year and weather scenario, and for
each model zone, charging less discharging, summed over the six kinds and over the
TYNDP zones folded into the model zone.

- **Three weather scenarios per target year**, the three TYNDP runs. A config names
  the one to read in `weather_scenario`: the one its wind, solar, demand and water
  are of.
- **A zone with no series has no column.** TYNDP keeps the vehicles of the United
  Kingdom, Norway and Latvia inside ordinary demand.
- **Italy in 2050 is one series in TYNDP's results.** It is split over the three
  Italian zones by each zone's share of demand, so they share one shape that year.

## What the processor does with it

1. **Reads the block** for the scenario year and weather scenario: 8760 hours.
2. **Counts an hour of net giving back as zero.** In TYNDP's run, vehicles on some
   zones return more than they take in a few hundred hours a year: 3 % of the
   Netherlands' charging energy, 1 % of Germany's, less elsewhere. A charger cannot
   carry that.
3. **Scales the shape to `twh/year`**, so that the mean calendar year of the run
   carries the table's energy.
4. **Repeats it for every climate year.** The file has no leap day: a leap year
   takes the last day twice, as the electricity demand profiles do.

The build says which block it read and how many nodes it built. It warns about a
node whose zone has no column, and about a file that lacks the scenario year, and
names the script that writes it. In a build where every zone's vehicles are a fleet
it has nothing to build, and says so without a warning.

## What this does not model

- **No flexibility.** Charging follows the profile hour by hour. The default
  option, `1fleet`, has it: [Electric vehicle fleets](ev-fleets.html).
- **No link to the climate year.** TYNDP's charging follows its own prices, which
  follow its own wind and sun for that weather scenario. A build on that weather
  scenario has the same weather; a build on history years has another.
- **No vehicle-to-grid.** What vehicles give back is netted over the year.
- **No weekday alignment.** TYNDP's charging shows no weekly rhythm to align.

## Where EV charging is defined

- `src_files/timeseries/EV_charging_TYNDP2026.csv`: the profile, columns
  `target_year`, `weather_scenario`, `hour` and one per zone.
- `src/timeseries/processors/EV_charging_TYNDP2026.py`: the processor.
- `TYNDP2026-scenario/TYNDP2026-NT-base.ini`: the `EV charging` entry in
  `timeseries_specs`.
- `TYNDP2026-scenario/extract_ev_profiles.py`: writes the profile file. It reads
  TYNDP 2026's hourly result workbooks, which are not part of the repository.

Data: TYNDP 2026 Scenarios, ENTSO-E and ENTSOG, CC BY 4.0.

## See also

- [The TYNDP 2026 scenario](tyndp2026-scenario.md): the EV nodes and chargers
- [Timeseries](timeseries.md): climate years, windows and forecast branches
- [Electricity demand timeseries](elec-demand-timeseries.md): the demand the EV
  energy is taken out of
