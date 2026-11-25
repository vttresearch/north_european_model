# mod-storage-tracker

A Backbone mod for schedule runs that solve a year in many rolling solves. A rolling
solve sees its far horizon in long steps, which average away the daily cycle of solar
and undervalue stored energy there. This mod lets one coarse solve of the whole year
decide where every long storage should be at each week's end, and the rolling run
follow it. All GAMS, with no names of grids or nodes: a storage is held when it can
supply its own draw at full capacity for long enough.

## One minute summary

- **Two runs of the same input folder.** The plan (`--trk_mode=plan`) solves the run's
  whole length once, in 8 h steps, and writes every storage's level at each week's end
  into its own output folder. The follow run (`--trk_mode=follow --trk_file=...`) is the
  ordinary rolling run, with those levels held at a price.
- **Without the mod, the run is the ordinary run.** Nothing in the input folder changes.
- **Defaults**, each set with a switch after the bare `--` of `run_model.py`:

  | switch | default | what |
  |---|---|---|
  | `--trk_step` | 8 | the plan's step, hours; it divides `--trk_every` and the run's length |
  | `--trk_every` | 168 | hours between levels, a week |
  | `--trk_minHours` | 168 | least hours a storage holds at full draw to be held |
  | `--trk_cost` | 20 | EUR per MWh outside the band |
  | `--trk_band` | 0 | half-width of the band, a share of the storage's range |

- **Measured on NationalTrends2026** (2030-2050, `TYNDP2026-scenario/trials/2026-11-24-tracker/`):
  against the hourly year in one solve, cost within 0-3 %, zones' prices 0.5-1.3 EUR/MWh
  apart on average, in 11-13 min and about 1 GB a year where the hourly year takes 30-46
  min and 27 GB. A price of 20 to 60 gives the same results. The least hours decide which
  storages are held, and a storage left out drifts as in a plain rolling run: keep them
  below the shortest storage that carries energy from week to week.

## How to run it

From the model folder, with the runner:

```
python run_model.py <input folder> --year 1982 --days 364 --tag plan-2030 -- --mod1_dir=north_european_model/mod-storage-tracker --trk_mode=plan
python run_model.py <input folder> --year 1982 --days 364 --tag run-2030 -- --mod1_dir=north_european_model/mod-storage-tracker --trk_mode=follow --trk_file=north_european_model/results/plan-2030/stateTargets.gdx
```

From the Backbone checkout, with GAMS:

```
gams Backbone.gms --input_dir=north_european_model/<input folder> --input_file_excel=inputData.xlsx --climateYear=1982 --modelledDays=364 --output_dir=<plan folder> --mod1_dir=north_european_model/mod-storage-tracker --trk_mode=plan
gams Backbone.gms --input_dir=north_european_model/<input folder> --input_file_excel=inputData.xlsx --climateYear=1982 --modelledDays=364 --output_dir=<run folder> --mod1_dir=north_european_model/mod-storage-tracker --trk_mode=follow --trk_file=<plan folder>/stateTargets.gdx
```

Paths are relative to the Backbone checkout, or absolute. The plan and the run have to
model the same days of the same climate year.

## Plan

`modInit.inc` makes the run one solve of its whole length (`t_end - t_start + 1`), every
step `--trk_step` hours in one block, no horizon discount, one efficiency level, and the
forecast settings the init file derives from the jump follow it. After the results,
`post_process.inc` writes `stateTargets.gdx` into the run's output folder:

| symbol | what |
|---|---|
| `trk_node(grid, node)` | every storage with units drawing from it |
| `p_trk_range(grid, node)` | its largest ceiling less its lowest floor, as Backbone takes it for full cycles (v_state units) |
| `p_trk_hours(grid, node)` | that range over what the units drawing from it take at full capacity (h) |
| `trk_hours(t)` | the last hour of every step that ends on a multiple of `--trk_every` hours, but the run's last |
| `p_trk_level(grid, node, t)` | the storage's state at the end of that hour |

## Follow

`changes.inc` reads the file and holds every storage of at least `--trk_minHours` at full
draw. On every solve, `changes_loop.inc` places each level on the step whose last hour is
the level's hour (a step's state is the level at its end), and two rows hold the state:

```
v_state + v_trk_below >= level - band x range
v_state - v_trk_above <= level + band x range
```

The objective pays `--trk_cost` for each unit of `v_trk_below` and `v_trk_above`, weighed
as core weighs its fixed state dummies: probability, discount and horizon discount, no
step length. The term is in `v_obj` only; no `r_cost_*` table counts it. A level whose hour
falls inside a step, short of its end, holds nowhere in that solve, and the log counts
them; with a week a solve and a level every 168 hours, none does.

## What to look for

`backbone.log`: `mod-storage-tracker: plan, one solve of ...` and `plan wrote N hours of
levels of M storages` in the plan; `follow, N of M storages hold at least ...` and `the
first solve holds N levels` in a follow run.

## Checks

The run stops without `--trk_mode`, in follow mode without `--trk_file` or when the file is
not there, when `--trk_step` does not divide `--trk_every` or the run's length, and
`$loaddc` stops it on a grid, node or hour the run does not have.
