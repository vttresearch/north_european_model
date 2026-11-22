# Unit availability and minimum by month

One processor, `unit_limits_monthly`, gives units a maximum and a minimum that change
over the year: maintenance outside the peak season, a must-run that follows the season,
or both. It reads a table of monthly shares and writes Backbone's own series for them.
See [Timeseries](timeseries.md) for the parts shared by every source.

## One minute summary

- **A table of shares, per zone, unit type and month**: the share of capacity that is
  available, and the share of the available capacity that must run.
- **Two specs, one processor.** `limit = 'availability'` writes `ts_unit` availability;
  `limit = 'minGen'` writes the minimum generation as `ts_gnu_io` `minGen`, in MW.
- **The minimum follows the availability.** Backbone does not scale a minimum by
  availability, so the processor writes must-run x availability x capacity. A unit in
  maintenance loses its must-run with it, and a minimum never stands above what the unit
  can make.
- **A row reaches every unit of its type in its zone**, whatever the unit's name prefix.
  The units, their capacities and their nodes come from `unitdata`, never from the
  table.
- **A unit the table does not name keeps what it has**: its constant availability and no
  minimum. That is not reported.

| Quantity | Comes from | Unit |
|---|---|---|
| availability, must-run | `unit_limits.csv` in the spec's `input_sub_folder` | share |
| which units | `unitdata`: `unit`, `country`, `unittype` | - |
| the minimum's grid, node and size | `unitdata`: `grid_output1`, `node_output1`, and the first output's capacity (`capacity`, as the source stage names it) | MW |

## Contents

- [The table](#the-table)
- [The two specs](#the-two-specs)
- [From months to hours](#from-months-to-hours)
- [What a build says](#what-a-build-says)
- [Why the minimum is written from the availability](#why-the-minimum-is-written-from-the-availability)

## The table

`unit_limits.csv`, one row per zone, unit type and month:

| Column | Meaning |
|---|---|
| `year` | optional: the scenario year the row holds for. A row without one holds for every year, and a row for the build's year wins over it |
| `zone` | the unit's `country` in `unitdata` |
| `unittype` | the unit's type |
| `month` | 1 to 12 |
| `availability` | the share of capacity that can run, 0 to 1 |
| `must_run` | the share of the *available* capacity that must run, 0 to 1 |
| `source` | free text, for the reader of the file |

A zone and type needs all twelve months of availability. Its must-run is either given
for all twelve months or left empty, which means no minimum.

## The two specs

```
'unit availability': {
    'processor_name': 'unit_limits_monthly',
    'bb_parameter': 'ts_unit',
    'bb_parameter_dimensions': ['unit', 'param_unit', 'f', 't'],
    'gdx_name_suffix': 'unit_availability',
    'input_sub_folder': '<folder>/',
    'limit': 'availability',
    'rounding_precision': 4,
    },
'unit minimum': {
    'processor_name': 'unit_limits_monthly',
    'bb_parameter': 'ts_gnu_io',
    'bb_parameter_dimensions': ['grid', 'node', 'unit', 'input_output', 'param_gnu', 'f', 't'],
    'gdx_name_suffix': 'unit_minimum',
    'input_sub_folder': '<folder>/',
    'limit': 'minGen',
    'rounding_precision': 2,
    },
```

- **`availability`** writes the share for every hour, and tells `unitdata` that each unit
  it wrote uses it: `useTimeseriesAvailability = 1`. Without that flag Backbone notes the
  series and keeps the constant. A flag written in a workbook wins over the processor's.
- **`minGen`** writes must-run x availability x capacity on the unit's first
  output. A zone and type whose must-run is zero in every month gets no series. The
  minimum's price is the row's `minGenPenalty` in `unitdata`, as for a constant minimum;
  see Backbone's `docs/features/minimum-generation.md`.
- **Use the two together.** The minimum is computed with the table's availability, so a
  unit whose own availability stays a lower constant can be asked for more than it can
  make, and the run pays for the shortfall.
- **Give `rounding_precision`.** Its default, 0, would round a share to 0 or 1. A
  minimum is rounded down to it, so that a must-run of 1 stays at or under its maximum.
  Write the table's availability with no more decimals than the availability spec
  keeps: the minimum is computed from the table's value, the maximum from the written one.

## From months to hours

A month's value holds from its first hour to its last. A change of season is a step,
because maintenance and a monthly must-run are steps. The same twelve months are written
for every climate year, leap days included, since the limits are a plan, not weather.
With forecasts, every climate window is the same, so the branches carry the realized
series.

## What a build says

- **The table covers its units**: one line with the number of units.
- **A row cannot be used**: a warning naming the first three zone and type pairs and
  counting the rest. That is a month without availability, a share outside 0 to 1, a
  must-run missing in some months, or, for the minimum, a unit without a capacity, grid
  or node in `unitdata`.
- **No table**: a warning, and every unit keeps its constant availability.
- **A row for a unit type the zone does not have, or for a zone the run leaves out**:
  nothing. Absence is not a defect.

## Why the minimum is written from the availability

Backbone's `minGen` holds in every step where a unit's availability is above zero, and
availability does not scale it: with one turbine of four in maintenance the whole minimum
still holds. That suits a river's minimum flow. A plant's must-run is the other case:
TYNDP's units, for one, must run only while they are available. Written as must-run x
availability(t) x capacity, the minimum falls with the maintenance and can never stand
above the maximum.
