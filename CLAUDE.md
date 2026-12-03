# CLAUDE.md -- North European Energy System Model

This repository builds the input data of a Backbone model of the European power system, with
district heating, hydrogen and electric vehicles: it reads a scenario's Excel workbooks and
hourly sources, and writes a folder with everything a run needs.

How it works is in `docs/`, HTML pages that start at `docs/index.html`. This file holds only
what an assistant has to do here, or must not do.


## Scope

Actively developed code and data definitions live in four folders:

- `src/` -- the Python pipeline
- `src_files/` -- configs (`config_*.ini`), source workbooks, GAMS templates, time series
- `tools/` -- standalone scripts that answer a question about a build. Each documents itself
  in its module docstring, and `README.md` lists them. **Look there before writing a
  throwaway script.**
- `dev/` -- early developer functions and local reference artifacts. Untracked, and large.

Every other subfolder is generated output or ad-hoc analysis: skip it. `.cmd` files are the
user's run scripts: do not rewrite one unless asked.


## Editing this file

**A change to this file needs its own approval, asked for and given on its own.** Not
folded into a plan, not a step inside a larger task, not a tidy-up alongside a code
change: propose the edit by itself, show what the text would become, and wait for a yes.
A plan that contains an edit to this file is a plan that has to be split.


## The build

`python build_input_data.py <input_folder> <config.ini>` runs, for each scenario, year and
build of the config: the cache check (`CacheManager`), the source data phase
(`SourceDataPipeline`), the time series phase (`TimeseriesPipeline`), the input Excel
(`BBExcelPipeline`) and the GAMS templates. See `docs/index.html`.


## Zero, NA and NaN

GAMS has no NaN, and a plain `0` **is** empty. Python is precise about types; GAMS is not.
Nearly every bug in this project's history lives at that seam, so be explicit about which side
of it you are on. `0 = NA = None = "not set"` governs written GDX files as well as
`inputData.xlsx`.

- **Source data** (`SourceDataPipeline`): `pd.NA` and `0` are distinct. NA is an empty cell
  and 0 an explicit zero, which lets `method=replace-partial` overwrite a value with zero and
  leave it alone where the cell is empty. Plain `replace` always replaces the whole row.
- **Input Excel** (`BBExcelPipeline`): `0 = NA = None`. `fill_all_na` and `fill_numeric_na`
  (`src/utils.py`) are the crossing point.
- **Time series**: NaN means "no data" through the whole processor and curing chain, and
  `GDX_exchange.prepare_values_for_gdx` is the one place it becomes 0. **Never add a
  `fillna(0)` upstream of it.**
- **A missing row is not a missing value.** A gap in `value` is legal. An absent row pulls
  every later hour one t-label earlier, so `ProcessorRunner` refuses it
  (`timeseries_helpers.find_time_axis_defects`), with no config override.

See "Why zero is the hard case" in `docs/timeseries.html`, "Zero is not a number here" in
`docs/input-excel.html`, and `tests/README.md`.

### Dtypes

`utils.standardize_df_dtypes` leaves only `Float64`, `object` and `string`, and an **all-NA
column is `object`, never `Float64`**: no assumption has been made about it. A consumer
tolerates an all-NA `object` column where it expects `Float64`. Never write a
`{column: dtype}` map: state dtype rules as properties. Object columns use `pd.NA` for
missing, never `None` and never `float('nan')`. `tests/_common/contracts.py` enforces this.


## Errors and messages

- **Before the logger exists** (config, argument parsing): raise and abort.
- **After it** (the pipeline phases): never raise. Log a warning and continue with a safe
  default.
- **A warning asks its reader to change something.** Absence is not a defect: a country with
  no district heating is silent. Partial or contradictory data earns one line, which names
  the first three offenders and counts the rest (`utils.summarise`). What is expected and
  handled costs a count, never names or reasons. A check that fires on correct data every
  run is broken, not strict. See "What a build says" in `docs/timeseries.html`.


## Documentation

`docs/` is for a person: a page holds what no code and no log line shows, and the code is the
specification. See "Writing for these pages" in `docs/components.html`. Two of its rules bind
code as well:

- **Code points at a page, and says no more.** A comment, a docstring or a message names the
  page and at most one section by its title. It never says what the page holds.
- **A title that code quotes keeps its words.** When a section is renamed, its citations are
  updated by hand in the same change.


## Running things here

**Never guess an interpreter or a command.** What has been proven on this machine is in two
places, and only there:

- `local-setup.txt` at the repository root, gitignored: the interpreter as a full path, called
  with no activation step, and the commands proven here, each dated. Read it first.
- the `python-env` and `test-command-shape` memory blocks: the same facts, and the
  permission-rule shape that lets a command run without a prompt.

**Machine specifics belong in those two places and nowhere else.** Never an interpreter path,
an environment name, a GAMS version, a solver choice or one machine's timing in `README.md`,
`environment.yml`, `docs/`, `tests/` or this file.

- **Python.** `python -m pytest`, not bare `pytest`. The run header prints
  `gams.transfer: real API` or `STUBBED`, and only that line reveals a green run that skipped
  every GAMS test. A bare `python` on PATH has no pandas: never install into it. A command led
  with `cd`, `$env:` or a variable assignment prompts where the same command otherwise would
  not.
- **GAMS needs no configuration here, and this project does not reason about it**: no solver
  selection, no fallback, no licence arithmetic. The Backbone checkout above owns that. When
  something GAMS-shaped is broken, or both places above are empty, its `backbone-quickstart`
  skill (`../.claude/skills/backbone-quickstart/`, with `scripts/check_env.py` as the probe)
  is where to go. When the probe and `local-setup.txt` disagree, the probe is right.
- **Running the model** is `run_model.py <input folder>`, which hands off to
  `../scripts/run_backbone.py`. See `docs/running-the-model.html`. The checkout's skills are
  not discoverable from this folder: read `../.claude/skills/backbone-scenario-runner/` and
  `../.claude/skills/backbone-result-reader/` by path. Say whether a run is a schedule run or
  an investment run before choosing how to run it. Both run on one solver thread, and no
  investment init file is shipped yet.
- **A build needs source data the repository does not ship.** Whether a build can run at all
  is a fact about the machine, and `local-setup.txt` answers it. When the data is missing, say
  so: do not synthesise inputs, and do not narrow the config until something passes. The
  pytest suite is then the only check there is.
- **Ask before anything heavy**: the full test suite, an input-data build, a GAMS run. A build
  followed by a short run is the only check that proves the whole chain.


## Inside the Backbone checkout

The parent folder `../` is the Backbone repository, a separate git repository.

- **Read freely** from `../`. `../docs/dictionary.md` and `../docs/features.md` are the
  authority on parameters and features, and `../inc/` is Backbone's core.
- **Editing anything under `../` needs the user's confirmation before the edit is planned**,
  not only before it is made. It should be rare.
- **Other sessions may be working in the Backbone repository**, in folders that change from
  day to day. Ask before touching it at all.
- **Never write to `../input` or `../output`.**
- **Never launch GAMS unprompted, and check that a dry run is dry.** A run from here can
  collide with another stream's, and a wrapper that mis-parses its own arguments can solve
  while looking as if it only printed.
