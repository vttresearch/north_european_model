# The TYNDP 2026 scenario

`NationalTrends2026` is ENTSO-E and ENTSOG's TYNDP 2026 National Trends+ scenario,
June 2026 draft, as input for this model: its capacities, demands, grids, prices and
weather for 2030, 2035, 2040 and 2050, in 30 zones of 20 countries. This page says
what a build of it carries from TYNDP as it is, where it differs and why, and how it
is built, run and checked.

## One minute summary

- **TYNDP's inputs are carried as TYNDP states them.** One generated workbook holds
  them for all four years: `src_files/data_files/TYNDP-2026_National_Trends.xlsx`. A
  script writes it and nobody edits it.
- **Every difference from TYNDP has one of four reasons**: the model cannot do it
  TYNDP's way, two sources have to fit each other, it is a measuring aid while the
  scenario is validated, or it is our own choice.
  [What differs from TYNDP 2026, and why](#what-differs-from-tyndp-2026-and-why)
  lists them all.
- **It is TYNDP 2026's own view of the system.** No district heating and no industry
  data of our own are read.
- **30 zones.** TYNDP's nodes are folded into the model's zones; Norway is TYNDP's
  five. Slovenia, Hungary, Slovakia and the countries beyond are outside the model.
- **It runs on TYNDP's own weather**: one of a scenario year's three weather
  scenarios gives the wind, sun, demand and water of a run. PECD 4.2's history years
  are the second weather set, for more climate years than three.
- **No forecast branches.** TYNDP 2026 runs on perfect foresight, so every solve sees
  the realized weather to the end of its horizon.
- **Hydrogen and electric vehicles are modelled**, not folded into electricity
  demand. A zone's flexible cars are one fleet that charges when the run chooses.
- **Synthetic fuels pause when hydrogen is dear**, as in TYNDP's run: they sell at
  TYNDP's import price, under its yearly cap on biogenic CO2.
- **Large storages end the year where they start**, hydrogen and hydro alike, as in
  TYNDP's own run. It needs a horizon of 52 weeks. A hydro storage starts where its
  zone's measured filling typically stands; the variant `hydro-start: half` starts it
  at half its size, where TYNDP's run starts it.
- **A year is run in two runs**: a plan of the whole year in one coarse solve, then
  the rolling run with its long storages held to the plan's weekly levels
  (`run_model.py --tracker`, [mod-storage-tracker](mod-storage-tracker.md)). A rolling
  run alone sees its far horizon in weekly steps and undervalues stored energy.
- **Hydro is flexible**: no minimum generation, no ramp limit and no availability
  below one.
- **Thermal plants follow the month**: each zone's own outage rates and must-run from
  TYNDP's tables, with maintenance outside November to March. Nuclear is one unit a
  zone, free between its must-run and what is available. Oil plants and hydrogen
  turbines have no must-run.
- **Demand that cannot be met goes unserved**, at 3,000 EUR/MWh, TYNDP's price of
  lost load: the runs model normal operation, without emergency plants. A dummy
  anywhere else is a fault in the data, at 3,010.

| Part | Comes from | In the workbook as |
|---|---|---|
| Thermal plants, wind, solar, batteries | TYNDP 2026 capacities per node | `unitdata` |
| Other renewables, other non-renewables | TYNDP 2026 capacities per node | `unitdata`, `nodedata_plants` |
| Hydro fleet | TYNDP 2026; Norway from ENTSO-E and NVE | `unitdata_hydro`, `nodedata_plants` |
| Hydro inflow and level limits | PECD 4.2 from Copernicus; TYNDP 2026, NVE | two time series specs |
| Electricity demand | TYNDP 2026 results per zone | `demanddata` |
| Electricity grid | TYNDP 2026 reference grid | `transferdata` |
| Fuel and CO2 prices, CO2 factors | TYNDP 2026 price and factor tables | `nodedata`, `emissiondata` |
| Unit type costs and outages | TYNDP 2026 common data | `unittypedata` |
| Thermal availability and must-run by month | TYNDP 2026 values per zone and class | a table, two time series specs |
| Demand response | TYNDP 2026 price bands | `unitdata_demandResponse` |
| Electric vehicles | TYNDP 2026 results, hourly, and its vehicle parameters | `unitdata_EV`, `demanddata`, `nodedata_demand`, a profile file and two small tables |
| Hydrogen | TYNDP 2026 capacities, results, hydrogen grid | `*_hydrogen` sheets |
| Storage end levels, the CO2 cap of synthetic fuels | the level each storage starts from; TYNDP 2026's cap | `userconstraintdata` |
| Wind, solar and demand shapes | TYNDP 2026 weather scenarios | time series specs |

## Contents

- [Scenario years and zones](#scenario-years-and-zones)
- [What is carried from TYNDP 2026](#what-is-carried-from-tyndp-2026)
- [Hydro](#hydro)
- [Hydrogen](#hydrogen)
- [Electric vehicles](#electric-vehicles)
- [Storages end where they start](#storages-end-where-they-start)
- [Weather](#weather)
- [What differs from TYNDP 2026, and why](#what-differs-from-tyndp-2026-and-why)
- [Left out](#left-out)
- [Building and running](#building-and-running)
- [Checking a build and a run](#checking-a-build-and-a-run)
- [Where the scenario is defined](#where-the-scenario-is-defined)

## Scenario years and zones

TYNDP 2026 has four target years. The workbook holds all four, and a build reads the
rows of its year.

TYNDP has more nodes than the model has zones, so nodes are folded:

| TYNDP 2026 nodes | Model zone |
|---|---|
| `ITCS`, `ITS1`, `ITCA`, `ITSI`, `ITSA` | `ITS0`, the southern mainland with Sicily and Sardinia |
| `UK00`, `UKNI` | `UK00` |
| `FR00`, `FR15` (Corsica) | `FR00` |
| `DE00`, `LUG1`, `LUV1` (Luxembourg) | `DE00` |
| an offshore hub | the home zone of its country |

**Folding sums capacities and demand.** A line inside one model zone disappears, lines
between the same two zones are summed, and a line to a country outside the model is
dropped. Three cases need more than that:

- **A junction** has lines and nothing else. Its lines are joined end to end:
  Poland's import and export nodes, and the two cable junctions off Italy's coast.
- **Corsica** is folded into `FR00` and has no cable to the French mainland. Its
  line towards Italy is not carried: folding it would invent a line between France
  and Italy.
- **Luxembourg** is folded into `DE00`, as ENTSO-E's own data has it. Its two empty
  nodes towards Belgium and France and its hydrogen pipelines to those countries are
  not carried, for the same reason.

The workbook's sheet `check lines` says what happened to every line.

**One thing is thinner in 2050.** TYNDP's 2050 results hold Italy as one zone, while
its inputs keep every Italian node. Italy's demand and EV charging of 2050 are split
over the three model zones by each zone's share of demand in TYNDP's demand files.

## What is carried from TYNDP 2026

**Thermal plants** are one unit per TYNDP class and zone, on the model's unit types.

**Units that burn biofuel** are TYNDP's own marking: it marks whole units of a class
and gives the share of biofuel in their fuel. Those units are one unit here, at the
capacity TYNDP counts, burning the model's biomass: alone, or beside the class's own
fuel in TYNDP's ratio.

**Wind and solar** are TYNDP's totals per zone. Solar thermal power is a unit driven
by a capacity factor, in every zone that has it.

**Batteries** are one charger and one discharger per zone, with the zone's hours of
storage. Both are sized on the grid side at TYNDP's battery capacity, the charger's
intake and the discharger's output; the sides towards the storage follow from the
efficiencies. TYNDP's table also has a separate charging figure, different in a few
zones (half in Ireland and Northern Ireland), but its own run charges at the battery
capacity everywhere, so the model does too.

**Other renewables** are TYNDP's small biomass, geothermal, waste and marine plants,
pooled into one unit per zone that delivers TYNDP's yearly output.

**Other non-renewables** are TYNDP's lump of small thermal plants, most of them
combined heat and power, given in price bands with a yearly energy each. Every band
is a unit that draws from a node of its own. The node receives the band's yearly
energy as a steady inflow and can store a year of it. It starts half full and ends the
year where it started (see [Storages end where they start](#storages-end-where-they-start)),
so the inflow is the yearly cap, a band spends it in any season, and it spills what it
leaves. A band pays its CO2 and the variable cost TYNDP gives its class.

**Electricity demand** per zone is TYNDP's market and household demand, the fixed
load on the market zone, and the electricity of hybrid heat pumps.

**Unit types** keep `unittypedata_compilation.xlsx` and take from TYNDP's common data
what it has for a class: the variable cost, the efficiency where it differs, and an
availability from its outage rates, `(1 - forced rate) x (1 - planned days / 365)`.
That constant is what a unit falls back on when no availability series is built.

**Thermal availability and must-run by month** come from TYNDP's own values for each
zone and class, its forced outage rate, planned days and monthly must-run. The same
script that writes the workbook writes them as
`src_files/timeseries/TYNDP2026-unit-limits/unit_limits.csv`, and the processor
`unit_limits_monthly` turns it into two series:
[Unit availability and minimum by month](unit-limits-timeseries.md).

- **The maximum**: the forced share is lost in every hour, and every planned day falls
  in April to October. Finland's nuclear can run at 0.97 of its capacity in winter
  and 0.86 in summer.
- **The minimum**: TYNDP's must-run, as a share of what is available, so a unit in
  maintenance loses its must-run with it. In 2030 that is 12 GW of nuclear in every
  month (Finland, Switzerland, France, Spain, Czechia) and 7 to 15 GW of other plants,
  most in winter: TYNDP's stand-in for plants that run because of heat. It leaves when
  our own district heating comes back.
- **Oil plants and hydrogen turbines have no minimum.** TYNDP's own run does not hold
  theirs either: its oil makes 0 to 2 GWh a year where the must-run asks 45 to 247, and
  Germany's hydrogen turbines go down to 0 MW.
- **Gas and coal keep the minimum of TYNDP's data**, also where TYNDP's own run goes
  under it: southern Italy's gas, the Netherlands' gas and Germany's coal make more than
  in its run. The build follows TYNDP's inputs, not its results.
- **Nuclear is one unit a zone**, free between the two, at the ramp costs of our
  load-following unit type, 5 EUR/MW up and 45 down.
- **A minimum missed costs 250 EUR/MWh**, as a storage pin does.

**Carbon capture classes** draw from a fuel grid of their own, priced as the fuel and
carrying TYNDP's captured CO2 factor, a tenth of the fuel's.

**Demand response** is TYNDP's price bands, one unit per band and zone at the band's
price. A band that TYNDP lets run only some hours a day draws from a node that holds
the day's energy.

**Fuel prices, CO2 factors and the CO2 price** are TYNDP's tables of the year.

**Perfect foresight** is TYNDP's too: the build writes no forecast files, and a run
has the realized weather alone. `energy_quantiles`, `forecast_weights` and
`forecast_branches` are empty in the config, the deterministic mode of
[Timeseries](timeseries.md#what-you-set).

## Hydro

Hydro's parts are wired together: a fleet, its water, and the levels its storages
may hold. Each part is one source taken as it is, chosen so that the three fit each
other, with one correction from observation: Norway's water per zone.

| Part | Source |
|---|---|
| Fleet | TYNDP 2026 per zone, kind and year: turbines, pumps, storage size. Turbines and pumps on the grid side, what they give and take as electricity, as TYNDP's figures are; the pump's side into the storage follows from its efficiency, 0.75. Norway's five zones: ENTSO-E's installed capacity of 2025 with NVE's reservoir sizes, the same in every year |
| Inflow | PECD 4.2 from Copernicus, as served. A weather scenario's water is the projected year of its own climate model. Norway's five zones take one factor each, the water their plants used in 2015-2025 over Copernicus's for those years: NO1 0.746, NO2 1.029, NO5 1.380, NO3 1.211, NO4 1.023 |
| Level limits | a floor and a ceiling per week, as shares of the storage's size: TYNDP's where it has them, NVE's lowest and highest filling for Norway, today's curve for Finland |

- **The four kinds are the model's**: reservoir, run-of-river, open-loop and
  closed-loop pumped storage. TYNDP's pondage is run-of-river with a small pond.
- **Hydro is flexible.** No unit has a minimum generation, a ramp limit or an
  availability below one. Limits come once clean runs have shown what they have to
  cure.
- **Where a reservoir or open-loop storage starts is a choice of two**: the variant
  `hydro-start` on the workbook's `variantdata` sheet, each option with end pins of
  its own. Both are a share of the storage's band at the run's first hour, which
  Backbone turns into a level, so a share holds whatever storage size a source gives.
  - `typical`, the default: where the zone's measured filling typically stands in
    the week, (median - lowest) / (highest - lowest) of that week over the years
    measured, NVE's statistics for Norway and ENTSO-E's for the rest, smoothed over
    five weeks. `src_files/timeseries/TYNDP2026-hydro-levels/hydro_start_shares.csv`
    has every week, for runs that start on another date than 1 January. Germany,
    Czechia and Poland have no measured filling and start in the middle of their band.
  - `half`: half the storage, where TYNDP's run starts and ends its storages. TYNDP
    does not publish it; its own flows fit inside its own level limits from about
    half and no lower. In Norway, whose level limits are NVE's measured ones, half
    leaves northern Norway at NVE's May floor before its melt.

  The runs set beside TYNDP's results take the default too: they validate what is
  built. TYNDP's own line in them starts at half, so a different start shows.
- **France's reservoir floor looks a week ahead**: in the level limits, each week's
  floor is the higher of its own and the next week's, never above the ceiling. France's
  floor rises through spring and early summer, and a solve that averages a rising week
  into one step plans below it at the week's end; its reservoir was then given water
  in June as a balance dummy. The floor rises up to a week earlier than TYNDP's, in
  weeks 14 to 30.
- **Norway's water is where its plants are.** Copernicus books about 7 TWh a year of
  NO5's water in NO1, where 1.4 GW of reservoir turbines cannot pass it in a wet
  year, and leaves NO5 short of its band in a dry one. The factors come from
  ENTSO-E's generation and NVE's stored energy, and they hold in every climate year
  there is, 46 of history and 20 projected: [Zone factors](hydro-pecd42.md#zone-factors).
  They are the same in every scenario.

[Hydro inflow from PECD 4.2](hydro-pecd42.md) has the two processors, and
`tools/check_hydro_sources.py` tells whether a fleet, an inflow and a set of limits
fit each other before anything is built.

## Hydrogen

TYNDP has one hydrogen market zone per country. Here every zone with an electrolyser
or a hydrogen turbine has a hydrogen node, and the nodes of one country are joined by
a line wide enough never to bind. What belongs to the country as a whole sits on its
largest zone: demand, storage, gas reforming, imports and pipelines.

| Part | Rule |
|---|---|
| Demand | TYNDP's hydrogen demand, plus the hydrogen its run burns for heat. The same in every hour |
| Synthetic fuels | a unit per kind and country, e-liquids and synthetic methane, at TYNDP's synthesis capacity, from hydrogen to a price node at TYNDP's import price of the year: 205 / 182 / 165 / 150 EUR per MWh of hydrogen for e-liquids, 182 / 161 / 146 / 131 for synthetic methane |
| Biogenic CO2 | the synthesis units' CO2, at TYNDP's tonnes per MWh of hydrogen of each kind, held under TYNDP's yearly cap: 8.3 / 33.2 / 52.3 / 85.8 Mt, less what its run used outside the model |
| Electrolysers | every kind TYNDP has, summed per zone, at the efficiency of TYNDP's run: 0.69 / 0.70 / 0.71 / 0.74, the same in every zone. 0.69 is the unit type's for every scenario, and `unittypedata_compilation.xlsx` has rows of this scenario for the other three years |
| Gas reforming | TYNDP's reformers with carbon capture, per country, on gas at the captured share of its CO2 |
| Storage | energy and power per country. It starts at 70 % of its size |
| Pipelines | TYNDP's hydrogen grid, folded like the electricity grid |
| Imports | one unit per kind of route and price band, at the band's price |
| Turbines | TYNDP's hydrogen plants and fuel cells, drawing from the node |

- **Synthetic fuels are made only while the country's hydrogen is cheaper than the
  import.** TYNDP has two EU-wide nodes, e-liquids and synthetic methane, each with a
  flat demand and an unlimited import at a fixed price; a country makes the fuel from
  its hydrogen up to its synthesis capacity. Its demand is more than twice the EU's
  capacity, so the import runs in every hour and sets the price a country's synthesis
  earns. In a tight hour the synthesis stops and the import takes over. Here a price
  node at the import price stands for TYNDP's node.
- **The CO2 cap binds in 2030 in TYNDP's run**, which uses all 8.3 Mt, and later it
  does not. Backbone has no yearly limit in a rolling run, so the cap is a user
  constraint over each solve's horizon, at the year's cap scaled to the 52 weeks: keep
  `bb_horizon_weeks` at 52.
- **Reforming without carbon capture is left out.** TYNDP keeps it in a closed zone
  beside its own demand, apart from the hydrogen market.
- **Methane pyrolysis is left out.** The package does not say what CO2 it carries.
- **Ireland's hydrogen of 2030 goes unserved**, 2.1 TWh; TYNDP's own results make it
  with adequacy units alone: it has a demand and no electrolyser, pipeline or import
  that year.

## Electric vehicles

A zone's vehicles are built in one of two ways, the options of the workbook's variant
`ev`, which a build chooses per country:

- **`1fleet`**, the default. The cars TYNDP has on a fixed profile charge on the
  zone's fixed shape, on a node of their own. TYNDP's flexible cars, four fleets a
  zone there, are one battery here, which the cars drive from and a charger fills
  when the run chooses, as far as cars are connected. It keeps TYNDP's battery and a
  minimum charge, and gives nothing back to the grid:
  [Electric vehicle fleets](ev-fleets.html).
- **`timeseries`**. Each zone has an EV node that carries the zone's charging as a
  demand, and a charger unit from the electricity node that serves it. The yearly
  energy is TYNDP's charging less what vehicles give back, and the hourly shape is
  the one TYNDP's run decided, in the weather scenario its spec names:
  [EV charging timeseries](ev-charging-timeseries.md).

The United Kingdom, Norway and Latvia have no EV node. TYNDP keeps their vehicles
inside ordinary demand.

## Storages end where they start

A hydrogen storage, a hydro storage that holds a week or more of its turbines'
output, and an other non-renewable band's node end the year at the level they start
from. TYNDP's own run does the same: a reservoir's generation of a year is its inflow
of the year, and a band's is at most its yearly energy.

Each is a user constraint in the workbook's `userconstraintdata` sheet: the state at
`t008736`, the last hour of 52 weeks, equals the start level.

- **A run solves a week at a time** (`bb_t_jump = 168` in the base config). Every
  week from a solve's start then ends on a step edge, so Backbone holds the pin on
  exactly its hour in every solve, with no rule of the scenario's own. A year run
  models 52 weeks, 364 days: 31 December is not in the results.
- **A solve sees the pin once its horizon reaches that hour**, so `bb_horizon_weeks`
  is 52: the first solve is steered by it. With a shorter horizon a run drains its
  storages first and refills them late.
- **It is soft**, at 250 EUR per MWh missed, a penalty of its own in each group: low
  enough to read as a limit the run tries to reach rather than one it must, so a
  storage that cannot refill from the year's water shows a missed pin instead of
  water bought at its node's balance penalty. A storage that misses its pin shows in
  the run's dummies; see [Checking a build and a run](#checking-a-build-and-a-run).
- **Why a week a solve.** At a day a solve the weekly steps slide a day per solve, and
  Backbone holds a pin at the end of the step that contains its hour, one to six days
  into January in six solves of seven. A storage that fills over those days reaches its
  pin in a plan that counts inflow the year never gets, and one that draws down does
  the opposite; neither rule of the scenario's own that was tried held both. Over the
  four years a week a solve misses 0 / 146 / 0 / 301 GWh of the pins, where a day a
  solve missed 728 / 347 / 120 / 2,036. It nearly ends the December spill, steadies
  the autumn prices, and runs in 13 to 23 minutes a year instead of 23 to 25
  (`TYNDP2026-scenario/trials/2026-11-22-year-end-pin/` and `2026-11-23-weekly/`).

## Weather

A build stands on one weather set.

| Weather set | Wind, solar, demand | Water | Climate years |
|---|---|---|---|
| A TYNDP 2026 weather scenario, `WS###` | TYNDP's own series of that scenario | PECD 4.2, the projected year the scenario is | one label, see below |
| PECD 4.2 history, `PECD42` | PECD 4.2 wind and solar, TYNDP 2024 demand profiles scaled to the new yearly demand | PECD 4.2 history | 1982-2016 |

- **TYNDP runs three weather scenarios a target year**, with weights. A year's
  default here is the one with the largest weight: `WS003`, `WS037`, `WS077` and
  `WS092` for 2030, 2035, 2040 and 2050.
- **The scenario is validated on TYNDP's own weather**: a run and TYNDP's results of
  the same weather scenario differ by the model and the data, not by the weather.
- **A weather scenario has no calendar year.** Every build on one is made under the
  climate year label 1982, and a run takes `--year 1982`. The label says nothing
  about the weather. The config names 1983 as well, with the same hours: that is
  what a solve's look-ahead sees past the year's end.
- **PECD 4.2 is for more climate years than TYNDP's three.**
- **Vehicles do not follow the weather set.** A fleet drives the same week all year,
  and the fixed share's shape is the same in a year's three weather scenarios. The
  option `timeseries` is the exception: its charging is one weather scenario's.

[TYNDP 2026 weather timeseries](tyndp2026-weather-timeseries.md) has the processors.

## What differs from TYNDP 2026, and why

Everything here is on purpose, and each row has one reason. A difference that fits
none of the four is a candidate to drop.

**The model cannot do it TYNDP's way.**

| Difference | What is done instead |
|---|---|
| TYNDP has more nodes | nodes are folded into zones; see [Scenario years and zones](#scenario-years-and-zones) |
| Rooftop and utility solar are two series a node | one solar unit a zone, on their mean weighted by capacity |
| Demand response bands with a limit on hours a day | a node that holds the day's energy: it limits the energy of a day, not the count of hours |
| Other non-renewables have a yearly energy | a storage node per band with a steady inflow and a year of storage, pinned back to its start at the year's end |
| Start costs, minimum up and down times | none: the build is linear |
| A zone's units can each have a biofuel price | one biomass price a zone: the mean of TYNDP's own prices, weighted by capacity. Denmark's two zones have them |
| In the option `timeseries`, vehicles give back more than they take in some hours | such an hour counts as no charging; the year's energy is kept |
| A yearly cap on the biogenic CO2 of synthetic fuels | a cap over each solve's 52-week horizon: Backbone has no yearly limit in a rolling run |
| Two EU-wide synthetic fuel nodes with a flat demand and an import | a price node per country at the import price, the same while TYNDP's nodes import in every hour; synthetic methane in 2030 has 0.50 GW of demand against 0.54 GW of capacity, the one exception |

**Two sources have to fit each other.**

| Difference | Why |
|---|---|
| Hydro inflow is PECD 4.2 as Copernicus serves it, not TYNDP's inflow files | TYNDP's files are the same series with a part of it scaled by a factor per zone and kind, to meet its fleet. An inflow taken as it is, on a fleet taken as it is, shows a mismatch as spill instead of hiding it |
| Norway's five zones take a factor on that inflow | Copernicus books water in NO1 that NO5's plants use. The factor brings each zone to the water its plants used in 2015-2025, ENTSO-E's generation and NVE's stored energy, and keeps the source's weeks and years. TYNDP's factors move the same water the other way: its NO1 has 2 to 3 times Copernicus's water, where its plants used 0.75 |
| Norway's fleet is ENTSO-E's and NVE's | TYNDP has Norway's reservoirs in other zones than they stand in, and fits the water to them. From 2035 it adds 8.7 GW of river plants with their own water, which ENTSO-E's capacity, growing 0.3 GW a year, does not point to. Norway has less water here than in TYNDP's run for it, 6 to 48 TWh a year on the default weather scenarios |
| Finland's level limits are today's curve | TYNDP 2026 has none for Finland |
| Behind-the-meter solar of Austria and Switzerland is solar capacity | TYNDP keeps it outside its capacity tables, as a negative fixed load; as capacity it keeps a solar shape |
| Norway's and Estonia's solar series are a neighbour's, Portugal's solar thermal series is Spain's | the package has the capacity and no series |

**A measuring aid while the scenario is validated.**

| Difference | What it measures |
|---|---|
| Hydro without minimum generation, ramp limits or lower availability | what the fleet, the water and the level limits do on their own, before limits are added |

**Our own choice.**

| Difference | Choice |
|---|---|
| Shortfalls | no adequacy units. Demand an electricity or hydrogen node cannot meet is that node's balance dummy at 3,000 EUR/MWh, the price TYNDP's adequacy units run at, spread by zone as every cost is. TYNDP adds those units in its results, sized to its weather and called virtual units without physical realism; a run here models normal operation and reports a shortfall as unserved demand. Every other node's dummy, and Backbone's base penalty (`bb_penalty`), is 3,010: above the price of lost load, so no storage serves load from a dummy and vehicle charging is shed through the charger, on the electricity node, where a lack of electricity shows as the grid's adequacy; an EV dummy says the EV modelling fails. It is under the price of lost load divided by any storage's charging efficiency, so a storage that cannot hold its own limits shows on itself. Every conversion between electricity and hydrogen loses energy, so a shortfall of one is never booked on the other. A storage's start costs 3,311, and the synthetic fuels' CO2 cap 3,010 EUR/t, above the 1,169 a tonne earns at most |
| Lines | no loss, and a cost: a base of 1 EUR/MWh on an electricity line and 1.5 on a hydrogen link, so that the two never cost the same, plus the zone spread below. TYNDP's lines have no loss either, and a charge of 0.01 EUR/MWh; its grid losses are in its demand |
| Costs spread by zone | every variable cost, the fuel price of other renewables and every transfer cost moves a little with its zone's GDP per head, so that no decision costs what the same decision costs in another zone. Such ties give the solver many equal answers to choose between, and its hardest solves get easier without them. A zone's multiplier m is 1 + log10(GDP per head / the EU's) times a region multiplier, from 0.69 in Poland to 1.46 in Switzerland. A cost becomes cost - 1 + m: it moves by under 0.5 EUR/MWh, all of a zone's costs move together, and none is taken under 1 EUR/MWh. A transfer costs its base + the product of its two zones' multipliers |
| Planned maintenance | every planned day in April to October, none in November to March, the same months in every zone. TYNDP gives a share of the days in winter without saying what winter is; spread evenly over winter it would put maintenance on the peak, where TYNDP's own run has its fleets whole. November counts as winter because it can be cold in the Nordics |
| Peaking plants' must-run | none for oil plants and hydrogen turbines, whose must-run TYNDP's own run does not hold |
| Forced outages | a constant share of every hour. TYNDP draws one fixed pattern of whole units out and does not publish it; a pattern of our own would decide which week of the year a unit is lost |
| France's nuclear | its row has no planned days, because TYNDP keeps France's maintenance in a series of its own that it does not publish, so it takes its class's 54 days: 0.955 in winter and 0.714 in summer, a valley shallower than history's for a fleet that will run differently with the demand of the scenario |
| Nuclear's ramp costs | those of our load-following unit type, 5 and 45 EUR/MW, since the must-run now holds the steady part |
| Luxembourg | part of `DE00` |
| Variable costs that would tie | a few are moved so that no two unit types share a marginal cost; `tools/check_marginal_costs.py` checks it |
| Hydrogen import bands that TYNDP offers at zero | 2 EUR/MWh, so that the decision to import has a cost |
| Battery round trip | 0.90 in every zone, all of the loss on charging, the model's unit types. TYNDP's is the zone's own, 0.71 to 0.95; weighted by capacity over the model's zones it is 0.90 to 0.91 in every year. One round trip for all avoids fitting each zone |
| Battery storage | a battery can use all of its storage. TYNDP's run uses 80 % of it, in every zone and year: its batteries hold a fifth less than their stated size |
| Flexible vehicles | one fleet a zone for TYNDP's four, a minimum charge that is one share for every hour instead of a value an hour, and nothing given back to the grid. The run steers the fleet with all its horizon shows, where TYNDP's fleets act as if they saw about two days. [Electric vehicle fleets](ev-fleets.html#assumes) has each part beside TYNDP's |
| Where hydro storage starts | the zone's measured filling, its typical share of the band on 1 January (`hydro-start` `typical`), because the build serves other scenarios too, and the runs set beside TYNDP's results take it as well. TYNDP's run starts at half the storage, which in Norway and Sweden is the dry end of 2015-2025's 1 January |
| France's reservoir floor | a week ahead of TYNDP's: each week's floor is the higher of its own and the next week's, so that a solve averaging a rising week meets it at the week's end |
| How a year is run | a plan of the year in one solve of 8 h steps, then the rolling run held to its weekly storage levels (`--tracker`). TYNDP's own run solves its year in one go |

**Two prices follow TYNDP's run, because its tables give none.** Both are read from
its hourly prices in the hours such a plant is the last one running, and both are
kept on purpose:

- **Biomass costs what hard coal costs.** TYNDP publishes no price for solid
  biomass, and its run brings units on biofuel on at hard coal's price. That is
  about half of what wood chips trade for.
- **Other non-renewables pay no fuel**, only their CO2 and their class's variable
  cost.

**Four inputs are TYNDP's results**, not its input tables, because the tables do not
hold them:

- **Electricity demand per zone**, and with it the electricity of hybrid heat pumps.
- **When the cars on a fixed profile charge**, and every car's hours in the option
  `timeseries`.
- **Hydrogen burnt for heat**, per country.
- **The electrolysers' efficiency**, one value a year. PEMMDB has a value per zone,
  and TYNDP's run does not use it.

## Left out

| Left out | Why |
|---|---|
| District heating and industry of our own | the scenario is TYNDP's view first; they come back as an add-on |
| Minimum stable power of thermal classes | it needs units that switch on and off; TYNDP's own model is linear and has none either |
| The hourly shape of hydrogen demand | the demand is the same in every hour. TYNDP's is flat in most countries and higher in winter where it heats: Germany 1.1 to 1.2 times its summer, Austria and Poland 2 to 4.6 times |
| Synthetic fuels made outside the model | Greece's, in TYNDP's run; the 0.07 to 1.8 Mt of CO2 a year it uses is taken off the cap |
| Wind and solar that TYNDP ties to electrolysers | they are ordinary capacity in their zone, so they sell to the grid |
| Trade with countries outside the model | their lines and pipelines are dropped; the workbook lists them |
| Hydro's weekly minimum and maximum power | hydro is flexible until its limits are added |
| Behind-the-meter batteries in Austria, Switzerland and Germany | TYNDP runs them on a fixed profile outside its capacity tables |
| Reserves | the build writes no reserve data |
| The storage of solar thermal plants | they run on the profile of a plant without storage |

## Building and running

The workbook `src_files/data_files/TYNDP-2026_National_Trends.xlsx` and the config
`src_files/config_NT2026.ini`, 2030 on `WS003`, are in the repository. The time series
the config reads are not yet: about 123 MB in `src_files/timeseries/`, to be published
with the scripts that make them. They are eight folders, `TYNDP2026-CSP-noStorage/`,
`TYNDP2026-EV/`, `TYNDP2026-PV-fleet/`, `TYNDP2026-hydro-levels/`,
`TYNDP2026-offshore-fleet/`, `TYNDP2026-onshore-fleet/`, `TYNDP2026-unit-limits/` and
`PECD42-hydro-projection/`, and two files, `elec_demand_TYNDP2026.csv` and
`EV_charging_TYNDP2026.csv`. Where they are, from the model folder:

```
python build_input_data.py src_files config_NT2026.ini
python run_model.py input_tyndp2026_NationalTrends2026_2030 --year 1982 --days 364 --tracker
```

- **The config has two builds**, and the first command writes both. The folder above
  is the default, a zone's vehicles as a fixed share and one flexible fleet.
  `input_tyndp2026_NationalTrends2026_2030_ev-timeseries` has every vehicle on TYNDP's
  charging profile, and runs with the same command. `--variant ev-timeseries` after
  the config's name builds that one alone, and `--variant ""` the default alone.
- **`--tracker` makes the year two runs**: the plan into
  `results/input_tyndp2026_NationalTrends2026_2030-1982-364d-plan`, then the run into
  `results/input_tyndp2026_NationalTrends2026_2030-1982-364d`. Without it the run is a
  plain rolling run, whose storages follow its weekly far horizon. [The
  mod's page](mod-storage-tracker.md) has the settings and the commands for GAMS alone.
- **The hydro storages start at their measured typical filling**, the workbook's
  default. TYNDP's start, half the storage: give a build of the config's `variants`
  the choice `'hydro-start': {'all': 'half'}`.
- **Another scenario year** is the same config with its `scenario_years` and the
  `weather_scenario` of every spec changed to the year's weather scenario: 2035
  `WS037`, 2040 `WS077`, 2050 `WS092`. Its header says so.

The workbook and the time series are made from the TYNDP 2026 package by scripts in
`TYNDP2026-scenario/`, which is not yet part of the repository. Its build helper,
`TYNDP2026-NT-build.py <year | all> [--weather WS### | PECD42] [--variant <build>]`,
writes the config of any year and weather set and builds one of its builds into
`input-<weather>_NationalTrends2026_<year>[_<build>]`, the same folder
`build_input_data.py` writes from that config.

## Checking a build and a run

| Question | Where |
|---|---|
| Does the workbook match TYNDP 2026? | its `check ...` sheets: each total beside TYNDP's own, with the difference and its reason |
| Did the numbers survive the build? | `python TYNDP2026-scenario/check_built_folder.py --all` |
| Do two unit types share a marginal cost? | `python tools/check_marginal_costs.py <input folder>` |
| Did a run hold its constraints? | `python TYNDP2026-scenario/analysis/dummies.py results/<tag>` |
| Is a year run near TYNDP's own results? | `TYNDP2026-scenario/analysis/`: the health study, the comparison with TYNDP, and a report page per set of runs |

**A dummy is where a run could not hold a constraint** and broke it at a penalty: a
storage that missed its end level, energy added to a node. `dummies.py` lists those
of the hours a run realized. Demand unserved is one of them, listed apart: a result
priced at lost load. Backbone writes it as a note, as it does a missed end pin, and
energy added to any other node as a warning. A run made with `--diag=yes` also records what each
solve gave way on further out in its horizon, which no result table shows otherwise:

```
python run_model.py <input folder> --year 1982 --days 364 -- --diag=yes
```

`build_input_summary.py` reads a built folder like any other.

## Where the scenario is defined

- `src_files/data_files/TYNDP-2026_National_Trends.xlsx`: TYNDP's data, with a
  `readme` sheet and the check sheets.
- `src_files/timeseries/EV_charging_TYNDP2026.csv`, `elec_demand_TYNDP2026.csv` and
  `TYNDP2026-*/`: TYNDP's own weather scenarios, its level limits for hydro, and the
  thermal units' availability and must-run by month (`TYNDP2026-unit-limits/`).
- `src_files/timeseries/PECD42-*/`: PECD 4.2, fetched by `copernicusAPI/`.
- `src_files/timeseries/TYNDP2026-EV/`: the fixed fleets' charging shape per zone and
  year, and the week a flexible fleet drives and is connected in.
- `src/timeseries/processors/`: `EV_charging_TYNDP2026.py`, `EV_fleet_demand.py`,
  `EV_fleet_availability.py`, `VRE_TYNDP2026.py`, `elec_demand_TYNDP2026.py`,
  `hydro_inflow_PECD42.py`, `hydro_storage_limits_shares.py` and
  `unit_limits_monthly.py`.
- `TYNDP2026-scenario/nt2026/`: what the workbook's script decides, each table with
  its reason: `zones.py` for the zones, `rules.py` for the rest.

Data: TYNDP 2026 Scenarios, ENTSO-E and ENTSOG, CC BY 4.0. Copernicus Climate Change
Service, PECD, CC BY 4.0. ENTSO-E Transparency Platform. NVE, reservoir statistics.

## See also

- [Timeseries](timeseries.md): the shared pipeline, and zone folding
- [TYNDP 2026 weather timeseries](tyndp2026-weather-timeseries.md)
- [Hydro inflow from PECD 4.2](hydro-pecd42.md)
- [Electric vehicle fleets](ev-fleets.html): the option `1fleet`, the default
- [EV charging timeseries](ev-charging-timeseries.md): the option `timeseries`
- [Wind and solar timeseries](vre-timeseries.md): the PECD folders
- [Source workbook conventions](source-workbook-conventions.md): how the workbook is
  read
