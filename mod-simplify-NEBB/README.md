# mod-simplify-NEBB

A Backbone mod that makes the North European Model cheaper to solve, with results
close to those of a run without it. What it does and what it changes in the results
is in [docs/mod-simplifying-NEBB.html](../docs/mod-simplifying-NEBB.html); this page is
for whoever maintains it. The mod is for schedule runs at a day a solve: it stops on the
folders `src_files/config_NT2026-ERA5-1980-2025.ini` builds, and that page says where and why.

## Loading it

    --mod1_dir=north_european_model/mod-simplify-NEBB

relative to the Backbone checkout. With `run_model.py`, after `--`. Everything is on
whenever the mod is loaded. One switch:

- `--msn_keepDummies=yes` keeps every balance dummy, for runs on new or changed input
  data. Without it, only hydro storages with inflow keep theirs, closed pumped
  storage excepted. Any other value stops the run.

## Copies of core

The mod replaces three of Backbone's equations (`remove_constraints.inc`) and one of
its cost terms with copies, changed only where it needs, and restates a few of core's
rules. Each is from Backbone `832282fd` (2026-10-23). After a Backbone upgrade, diff
them against core and carry over any change:

| in the mod | from core | changed |
|---|---|---|
| `q_balance_msn`, `add_constraints.inc` | `q_balance`, `inc/2d_constraints.gms` | not written for aggregated storages; units on `v_act_msn` enter as `msn_coef * v_act_msn` |
| `q_balanceAgg_msn`, `add_constraints.inc` | the terms of `q_balance` an aggregated storage has | summed over a block; one spill variable per block |
| `q_minGen_msn`, `add_constraints.inc` | `q_minGen`, `inc/2d_constraints.gms` | `v_act_msn` for units on it |
| `q_genRamp_msn`, `add_constraints.inc` | `q_genRamp`, `inc/2d_constraints.gms` | `v_act_msn` for units on it |
| the term in `add_objective_terms.inc` | the first unit cost term of `q_obj`, `inc/2c_objective.gms` | over the units on `v_act_msn` |
| `msn_slope`, `changes_loop.inc` | the directOff slope, `inc/3a_periodicInit.gms` | read, not copied: `p_effUnit` |
| `msn_coef` of a second output, `changes_loop.inc` | the `cb` row, `inc/1e_inputs.gms` | read from `p_unitConstraintNode` |
| `msn_actCap`, `changes_loop.inc` | the `v_gen` capacity bounds, `inc/3d_setVariableLimits.gms` | the tightest of them, over `msn_coef` |
| `msn_rolling` and its fix, `add_outputVariants.inc` and `changes_loop.inc` | `p_rolling_gen` and the fix of `v_gen` before each solve, `inc/4a_outputVariant.gms` and `inc/3d_setVariableLimits.gms` | for `v_act_msn` |

## Core symbols it reads or rewrites

These are Backbone internals, which can change meaning between versions; re-verify
the mod after an upgrade that touches them.

- Rewritten in the input data, in `changes.inc`, by the Polish merge: `isActive` in
  `p_gn` and `p_unit`; `availability` in `p_unit`; `capacity`, `minGen`,
  `minGenPenalty`, the ramp limits and costs and `vomCosts` in `p_gnu_io`; the
  `upwardLimit`, `maxSpill`, `reference` and `relative` constants in
  `p_gnBoundaryPropertiesForStates`; and `ts_influx`. The merge relies on
  `inc/1e_inputs.gms` dropping a deactivated node or unit with its data.
- Rewritten on every solve, in `changes_loop.inc`: `eff_usft` (the units on
  `v_act_msn` lose their conversion rows) and `gnu_vomCost` (the same units are out of
  it while a solve is generated; `add_outputVariants.inc` puts them back).
- Rewritten on the first solve: `unitConstraint` (their `cb` rows),
  `dropVqGenInc_gn` and `dropVqGenDec_gn` (the dummy drops).
- Read: `p_effUnit`, `p_unitConstraintNode`, `p_vomCost`, `p_vomCostNew`, `gnu_cb`,
  `gnu_ramp`, `gnu_timeseries`, `gnu_vomCost`, `p_forecast`, `dt`, `dt_next`, `df`,
  `ft_start` and the other sets core builds for a solve.
- Written after each solve, in `add_outputVariants.inc`: `v_gen.l` of the units on
  `v_act_msn`, and `r_gen_gnuft`, `r_balance_marginalValue_gnft`, `r_state_gnft`,
  `r_spill_gnft` and `r_state_gnsft` where core's values come from what the mod
  replaced.

## What it refuses

Each stops the run with a line starting `mod-simplify-NEBB:`.

- **Any run but a schedule run** (`modInit.inc`).
- **Features whose equations would still read the `v_gen` of a unit on
  `v_act_msn`** (`changes_loop.inc`, first solve): user constraints, reserves,
  capacity margins, emission caps, energy and share limits, inertia rules, and
  nonanticipativity.
- **What the 24 h blocks need**, checked only when some storage is on them:
  `t_jump = 24` and `stepLengthInHours = 1` (`modInit.inc`), and forecast branches
  not bound to the central one, `boundForecastEnds 1` (`changes_loop.inc`). An
  aggregated storage cannot have self-discharge, diffusion, a state bound to another
  node, a transfer link, delayed units, units with start-up or investment energy,
  units with reserves, a superposed state, a bound across samples, or a ceiling
  written as an equation.
- **What the Polish merge cannot add up** (`changes.inc`): storage limits or start
  levels given as series, a constant inflow, a nonzero floor, a storage without a
  start level, efficiencies that differ, ramp limits or costs set on one side of a
  merge only, or a unit of a merged storage with no unit to join. The merge finds
  its storages and units by name, so a build without them merges nothing.

Without refusing anything, a unit that does not fit `v_act_msn` stays on `v_gen`:
among others, units with `cv`, investment, a cost series, or a unit constraint other
than its `cb` row. A storage whose spill limits are series keeps its hourly balance.

## What the trials behind it found

Each part was tried on its own before the mod was written, on three-day and one-year
schedule runs of the scenario the repository held in October 2026. The findings are why
the mod is built as it is:

- **One variable per unit saves GAMS time, not solver work.** The solver's presolve
  already reduces a simple unit to the same LP, so its effort hardly moves. What is saved
  is the time GAMS takes to write each solve, a large part of a rolling run.
- **`v_act_msn` is scaled as `v_gen` is.** Unscaled, it cost about a fifth more solver
  effort in every case tried: `scaling_changes.inc`.
- **Units on `v_act_msn` beside units on `v_gen` cost nothing**, so a unit that does not
  fit stays where it was.
- **No scaling of hydro storages.** A storage scaled more coarsely than the flows of its
  own turbines made the solves slower, the more so the wider the gap, and no combination
  beat the build's default.
- **Blocks of 24 h, on the large storages only.** Blocks shorter than 12 h saved nothing
  that could be measured: the gain is in the longer steps after the first days of a
  solve. Blocks on every hydro storage saved about twice as much and moved prices by more
  than a euro per MWh in a run of three days.
- **Day blocks look neutral over three days and are not over a year**: reservoirs spill
  less and end fuller. Judge a change to them by a year's run.
- **Hydro storages with inflow keep their dummies.** A dry forecast branch can need one,
  and a run without them turned infeasible. A shorter list picked by hand held in one
  year and failed in another, and no list can be promised for data a user has changed.
- **Dropping the other balance dummies was the largest gain that changed no result.**

## Files

| file | what it does |
|---|---|
| `add_new_components.inc` | declares `v_act_msn` and the mod's sets and parameters |
| `changes.inc` | merges Poland's hydro, and picks the storages for 24 h blocks |
| `modInit.inc` | picks the nodes that keep their dummies, and the startup checks |
| `add_variables_list.inc` | clears `v_act_msn` before every solve, as core clears `v_gen` |
| `remove_constraints.inc` | takes `q_balance`, `q_genRamp` and `q_minGen` out |
| `add_equations.inc`, `add_equations_list.inc`, `add_constraints.inc` | the four equations that replace them |
| `add_objective_terms.inc` | the costs of the units on `v_act_msn` |
| `changes_loop.inc` | the first-solve checks; the units on `v_act_msn` and their multiples; the dummy drops; the bounds and the handover between solves; the day blocks |
| `scaling_changes.inc` | the scaling of `v_act_msn` and the two balances |
| `add_outputVariants.inc` | the results above |
