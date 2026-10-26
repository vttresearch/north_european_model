# Simplifying the model for speed

`mod-simplify-NEBB/` is a Backbone mod that makes this model (NEBB for short) cheaper
to solve. It writes the model's problem with fewer equations and variables: one
variable per simple conversion unit, the large hydro storages balanced day by day,
Poland's hydro storages as one, and balance dummies on hydro inflow nodes only.
Measured on a laptop, runs with it took 15-20 % less time, with results close to
those of a run without it. It leaves the input files untouched and has one switch.

## One minute summary

- **Load it as a mod**, after the bare `--` of `run_model.py`:

  ```
  python run_model.py input_ObservedTrends_2030 --year 1998 --days 3 -- --mod1_dir=north_european_model/mod-simplify-NEBB
  ```

  The path is relative to the Backbone checkout above this project. Everything it
  does is on whenever it is loaded.
- **15-20 % less time**, measured on OT2030 builds on a laptop with CPLEX, in three-day
  and year-long runs. The solver works less, and so does GAMS in building each solve's
  problem. Other solvers and machines have not been measured.
- **What it does, and what each part moves in the results:**

  | part | what moves in the results |
  |---|---|
  | one variable per simple unit | nothing beyond the solver's tolerance |
  | the large hydro storages balanced day by day | hydro spills about a sixth less over a year |
  | Poland's four hydro storages as one | Poland's price, around 1.5 EUR/MWh on average; the Baltic states' 0.4-0.7 |
  | balance dummies on hydro inflow nodes only | nothing, as long as no other node would have needed one |

  Elsewhere prices move by 0.3 EUR/MWh or less on average, and over a year total
  cost and emissions by hundredths of a percent.
- **To see that it ran**, look for three lines starting `mod-simplify-NEBB:` in the
  run's `backbone.log`, and for `q_balance`, `q_genRamp` and `q_minGen` under the
  mod's slot (`mod1` when loaded as `--mod1_dir`) in the `r_info_removedEquations`
  result table.
- **`--msn_keepDummies=yes` keeps every balance dummy**, for input data that is new
  or changed: see [If a run turns infeasible](#if-a-run-turns-infeasible). It goes
  after `--` like the mod, and takes `yes` only.
- **It stops before the first solve**, with a line starting `mod-simplify-NEBB:`,
  on what it does not handle: user constraints, reserves, capacity margins, emission
  caps and the other group policies; nonanticipativity; a forecast branch whose
  `'end'` is `'bound'` in the config's `forecast_branches`; and a `t_jump` other than
  24 in `src_files/GAMS_files/scheduleInit.gms`. The
  [README](../mod-simplify-NEBB/README.md) lists every check.
- **It is for schedule runs**, which it was built and measured on. Any other run type
  stops at the start.

## Contents

- [When to use it](#when-to-use-it)
- [If a run turns infeasible](#if-a-run-turns-infeasible)
- [What each part does](#what-each-part-does)
- [What it changes in the results tables](#what-it-changes-in-the-results-tables)
- [Maintaining it](#maintaining-it)

## When to use it

Use it for production runs on input data that has already run without it: long
runs, sweeps, many climate years. While the data is changing, leave it out or run it
with `--msn_keepDummies=yes`. Leave it out when Poland's hydro, or the hour-by-hour
path of a large reservoir, is what a study is about.

## If a run turns infeasible

A solve whose balances cannot be met stops the run there, with a model status other
than optimal in `r_info_solveStatus` (see [Did it work?](running-the-model.md#did-it-work)).
With the mod, that happens where a run without it would have used a balance dummy on
a node that has lost its dummies. Run the same period again with
`-- --mod1_dir=north_european_model/mod-simplify-NEBB --msn_keepDummies=yes`: the
dummies then take up the shortfall, and `r_qGen_gn` names the node that needed one.
Dummies used only in the forecast branches show up in the debug file of a run with
`--debug=2`. Fix the data, and run without the switch again.

## What each part does

### Poland's hydro storages as one

Poland's reservoir, run-of-river and closed pumped storage each have turbines under
4 % of Poland's peak demand. The mod joins them to the open pumped storage: turbines
join its turbine and pumps its pump, capacities and inflows add up, and ramp limits
and costs are averaged by capacity. Poland's price is where the mod moves results
most, as the table above says. Similar units elsewhere stay as they are: in a
smaller system, such as Lithuania's, the same size matters. The merge is written
into the mod (`changes.inc`) by node and unit name; a build without these nodes
merges nothing.

### Balance dummies on hydro inflow nodes only

Every energy balance in Backbone has two dummy variables, extra energy in and out at
a very high price, so that a solve always has an answer even when the data cannot be
met. They are what makes a data error show up in the results instead of stopping the
run. In a model that runs cleanly almost none of them is ever used, but each is a
variable the solver carries in every step of every solve.

The mod keeps them on the hydro storages with inflow: reservoirs, run-of-river and
open pumped storage. A dry forecast branch can hold a reservoir to a level its
inflow cannot reach, and the dummy is what keeps that solve feasible. Every other
balance node loses both of its dummies, closed pumped storage included, which has no
inflow in this model's data. This part saves the most solver work, and it is the one
`--msn_keepDummies=yes` turns off.

### Large hydro storages balanced day by day

A storage that holds at least ten days of its turbines' full use is balanced once
per day of a solve, from the end of one day to the end of the next, instead of once
per time step: mostly the seasonal reservoirs of the Nordic countries, the Alps and
Iberia. The ten days are fixed in the mod. The inflow, the turbines and the pumps
keep every step; only the storage level is written once a day, so the storage limits
hold at the end of each day and not in between. Ponds and pumped storage that a day
could fill or empty keep their hourly balance, and so does a storage whose spill
limits are a time series. Weeks, the longest steps of a forecast, are a block of
their own.

Within a day a storage can therefore go outside its limits and be back within them
by the day's end. That is why such storages spill less with the mod: over a year
about a sixth less, most of it in the Nordic reservoirs. Splitting a solve into days
needs a day between solves, `t_jump = 24` in `src_files/GAMS_files/scheduleInit.gms`,
which this project sets.

### One variable per simple unit

Backbone gives each flow of a unit its own variable, an input and one or two outputs,
and ties them together with an equation per time step: the efficiency, and for a CHP
plant the ratio of power to heat. When the flows are fixed multiples of one another,
one variable is enough and those equations are not needed. The mod writes such a
unit with one variable, `v_act_msn`, its main output in MW, and every other flow as
a fixed multiple of it.

This covers most units: condensing and nuclear plants, boilers, heat pumps,
batteries and heat storages, hydro turbines and pumps, and CHP plants with a fixed
power-to-heat ratio (`cb`). CHP plants that can vary the ratio (`cv`), units that
can be invested in, and units whose fuel, emission or variable cost is a time series
keep their own variables. In the OT2030 build every unit's costs are constant. Alone, this part takes about two fifths
of the rows out of the problem GAMS builds. The solver barely notices, as its own
preprocessing makes the same reduction; the time it saves is in GAMS building each
solve.

## What it changes in the results tables

The tables look as they do without the mod. Unit flows are written for every unit
and every flow, the one-variable units included. A storage balanced day by day
reports, for every hour of a day, that day's end level, its marginal value and one
spill rate. Poland's merged storages and units are absent; their energy is in
`PL00_psOpen` and its units. In the debug file, the storage level of a day-balanced
storage between day ends belongs to no equation and means nothing.

## Maintaining it

The mod replaces three of Backbone's equations and one of its cost terms with copies,
each marked in the code, and it rewrites some of Backbone's internal sets. An update
of Backbone can change any of them without an error, so a run on an updated Backbone
proves nothing until the copies are checked. The mod's
[README](../mod-simplify-NEBB/README.md) lists them with the Backbone version they
were taken from.
