# A planned year

`mod-storage-tracker/` is a Backbone mod that runs a year with seasonal storage in two
runs. The first, the plan, solves the whole year at once in coarse steps and writes
where every storage stands at the end of each week. The second is the ordinary rolling
run, a week a solve, with its long storages held to those levels. A rolling run alone
sees the far end of its horizon in steps of a week, which average away the daily cycle
of solar and undervalue what a storage holds there; the plan sees the year at once.

## One minute summary

- **One flag:** `python run_model.py <input folder> --year 1982 --days 364 --tracker`.
  The plan goes to `results/<tag>-plan/`, the run to `results/<tag>/`.
- **Without the flag the run is the ordinary one.** The mod changes nothing in the
  input folder, and nothing of it is loaded.
- **No names:** a storage is held when it holds at least a week of what its units
  draw at full capacity. Hydro reservoirs, hydrogen caverns and any yearly energy
  allowance qualify; batteries, demand response and pumped storage that cycles daily
  do not.
- **Defaults** that need no switch: the plan in steps of 8 h, a level every 168 h,
  storages of at least 168 h, 20 EUR per MWh off a level, no band.
- **Measured on NationalTrends2026** (four years against the hourly year solved in one
  go, `TYNDP2026-scenario/trials/2026-11-24-tracker/`): cost within 0-3 %, zone prices
  0.5-1.3 EUR/MWh apart on average, in 11-13 minutes and about 1 GB a year, where the
  hourly year took 30-46 minutes and 27 GB.
- **One setting decides it:** the least hours. A storage under it is not held and
  drifts as in a plain rolling run, so keep it under the shortest storage that carries
  energy from week to week.
- **For schedule runs of a year**, or any run long enough that its far horizon is
  in long steps. A run of a few weeks gains nothing from a plan.

## Contents

- [How to run it](#how-to-run-it)
- [The settings](#the-settings)
- [What the two runs do](#what-the-two-runs-do)
- [How close it comes, and what moves it](#how-close-it-comes-and-what-moves-it)
- [What to look for](#what-to-look-for)
- [Maintaining it](#maintaining-it)

## How to run it

With the runner, from the model folder:

```
python run_model.py input_tyndp2026_NationalTrends2026_2030 --year 1982 --days 364 --tracker
python run_model.py input_tyndp2026_NationalTrends2026_2030 --year 1982 --days 364 --tracker -- --trk_cost=60
```

The runner gives both runs the same arguments, adds the mod in the lowest free
`--modN_dir` slot, and hands the second run the plan's file. It holds the input folder's
lock for both, and stops before the second run if the plan fails or writes no file.

With GAMS, from the Backbone checkout, the same two runs by hand:

```
gams Backbone.gms --input_dir=north_european_model/<input folder> --input_file_excel=inputData.xlsx --climateYear=1982 --modelledDays=364 --output_dir=<plan folder> --mod1_dir=north_european_model/mod-storage-tracker --trk_mode=plan
gams Backbone.gms --input_dir=north_european_model/<input folder> --input_file_excel=inputData.xlsx --climateYear=1982 --modelledDays=364 --output_dir=<run folder> --mod1_dir=north_european_model/mod-storage-tracker --trk_mode=follow --trk_file=<plan folder>/stateTargets.gdx
```

The plan and the run model the same days of the same climate year.

## The settings

| switch | default | what |
|---|---|---|
| `--trk_step` | 8 | the plan's step in hours; it divides `--trk_every` and the run's length |
| `--trk_every` | 168 | hours between levels: a week, the rolling run's jump |
| `--trk_minHours` | 168 | least hours at full draw of a storage held |
| `--trk_cost` | 20 | EUR per MWh a storage is off its level |
| `--trk_band` | 0 | half-width of a band around a level, a share of the storage's range |

## What the two runs do

**The plan** is the input folder's run made one solve of its whole length, every step
`--trk_step` hours long, with no horizon discount. When it is solved, it writes into
its own output folder, `stateTargets.gdx`: for every storage with units drawing from
it, its range (the highest ceiling less the lowest floor, as Backbone takes it for
full cycles), its hours at full draw (that range over what the units take at full
capacity), and its level at the end of every week but the last.

**The run** is the ordinary rolling run. Every storage of at least `--trk_minHours` at
full draw is held at the plan's level at the end of each week in every solve's
horizon, by two rows: the state at least the level, or the shortfall paid at
`--trk_cost`; at most the level, or the excess paid. A week's end is a step's end in
every solve at a week a solve, so each level falls on a step. The price is in the
objective only, in no cost table.

## How close it comes, and what moves it

On NationalTrends2026, against the year solved hourly in one go, each setting changed
one at a time from the defaults:

| setting | what it does to the results |
|---|---|
| the defaults | the hourly year's cost, prices and fleet within a few percent; the levels follow the plan |
| a price of 60 | the same as 20 |
| a price of 5 | the levels drift off the plan; in 2050 the zones' prices 4.6 EUR/MWh from the hourly year's on average, against 1.3 |
| a band of 2 % | no gain; prices further off |
| a plan in 12 or 24 h steps | worse: storages that serve the price peaks are planned too little |
| least hours 672 | the hydrogen caverns, at 169-800 h, are not held: 2050's cost is 4.2 billion EUR further off |

**What is left is the plan's own error.** The run follows the plan to within 2 % of a
storage's range on average; the plan in 8 h steps differs from the hourly year by a few
percent of a reservoir's range, and draws less from energy allowances that run in the
price peaks, since 8 h steps average the peaks away.

**The least hours are a threshold**, so the results jump where a kind of storage falls
under it. On NationalTrends2026 everything that cycles within a solve's own hourly week
holds 75 hours or less, and everything that carries energy over weeks 117 hours or
more.

## What to look for

In `backbone.log`, lines starting `mod-storage-tracker:`: in the plan, `plan, one solve
of ...` and `plan wrote N hours of levels of M storages`; in the run, `follow, N of M
storages hold at least ...` and `the first solve holds N levels`. A line `leaves out N
levels whose hour falls inside a step` means a level fell on no step's end in that
solve, as it would at a day a solve.

## Maintaining it

The mod's `README.md` lists its files and what each does. It reads a few of Backbone's
internal sets (`sft`, `ft_realizedNoReset`, `t_startp`) and copies the range formula of
Backbone's full cycles result; after a Backbone upgrade, a short tracked run and a
look at the log lines above tell whether it still works.
