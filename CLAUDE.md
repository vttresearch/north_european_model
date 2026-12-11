# CLAUDE.md -- North European Energy System Model

This repository builds the input data of a Backbone model of the European power system, with
district heating, hydrogen and electric vehicles. How it works is in `docs/`, starting at
`docs/index.html`. This file holds only what an assistant must do here, or must not do.

**A change to this file needs its own approval**: propose it alone, show the new text and wait
for a yes. It is never a step inside a larger plan.


## Scope

Developed here, and tracked: `src/` (the pipeline), `src_files/` (configs, source workbooks,
GAMS templates, time series), `tests/`, `docs/`, and `tools/`, scripts that answer a question
about a build, listed under "Tools" in `README.md`. **Look there before writing a throwaway
script.** The `mod-*` folders are Backbone mods; `copernicusAPI/`, `entsoeAPI/` and `FMI-API/`
download source data. Untracked folders are local output or analysis: skip them unless the task
is about one. Do not edit git tracked files without permission.

`python build_input_data.py <input_folder> <config.ini>` runs, for each scenario, year and
build: `CacheManager`, `SourceDataPipeline`, `TimeseriesPipeline`, `BBExcelPipeline`, then the
GAMS templates.


## Zero, NA and NaN

GAMS has no NaN and reads a plain `0` as empty; Python keeps them apart. Most bugs here live at
that seam, so know which side of it you are on. In `inputData.xlsx` and in every GDX file,
`0 = NA = None = "not set"`.

- **Source data**: `pd.NA` is an empty cell and `0` an explicit zero, so
  `method=replace-partial` can write a zero and leave empty cells alone. `replace` replaces the
  whole row.
- **Input Excel**: `0 = NA = None`. `utils.fill_all_na` and `utils.fill_numeric_na` are the
  crossing point.
- **Time series**: NaN means "no data" through every processor and curing step, and
  `GDX_exchange.prepare_values_for_gdx` is the one place it becomes 0. **Never add a
  `fillna(0)` upstream of it.**
- **A missing row is not a missing value.** A gap in `value` is legal. An absent row pulls
  every later hour one t-label earlier, so `ProcessorRunner` refuses it
  (`timeseries_helpers.find_time_axis_defects`), with no override.
- **Dtypes**: `utils.standardize_df_dtypes` leaves only `Float64`, `object` and `string`. An
  all-NA column is `object`, never `Float64`, and a consumer accepts that. Missing in an
  object column is `pd.NA`, never `None` or `float('nan')`. State dtype rules as properties,
  never as a `{column: dtype}` map. `tests/_common/contracts.py` enforces this.

See "Why zero is the hard case" in `docs/timeseries.html`, "Zero is not a number here" in
`docs/input-excel.html`, and `tests/README.md`.


## Errors, messages and docs

- Before the logger exists (config, arguments): raise and abort. After it: never raise; log a
  warning and continue with a safe default.
- **A warning asks its reader to change something.** Absence is silent: a country with no
  district heating says nothing. Partial or contradictory data earns one line that names the
  first three offenders and counts the rest (`utils.summarise`); what is expected and handled
  earns a count only. A check that fires on correct data every run is broken, not strict. See
  "What a build says" in `docs/timeseries.html`.
- `docs/` is for a person, and the code is the specification. **Code points at a page and says
  no more**: a comment, docstring or message names the page and at most one section title.
  When a quoted title is renamed, update its citations by hand in the same change. See
  "Writing for these pages" in `docs/components.html`.


## Running things

**Never guess an interpreter or a command.** Two gitignored files hold this machine's facts.
`local-setup-nebb.txt` at the model root has the model's Python environment and what a command
needs added here. `../local-setup.txt` has how Backbone runs: GAMS, solver, licence,
processors; the checkout's skills mean that one by "at the repository root". If the first is
missing, say so and ask: `local-setup-nebb.template.txt` is its form. Change a line of it in
place, and add no build, run, timing or dated entry. When either disagrees with
`../.claude/skills/backbone-quickstart/scripts/check_env.py`, the probe is right. Machine
specifics live in those two only, never in a tracked file.

- **Python**: never install into a base interpreter. Start a command with the interpreter or
  the tool itself, never with `cd`, `$env:` or a variable assignment: the session already
  starts in the model folder, `force_utf8_output` makes `PYTHONIOENCODING` unnecessary, and a
  permission rule matches only the start of a command.
- **Tests**: `python -m pytest`, not bare `pytest`. Only the header line
  `gams.transfer: real API` or `STUBBED` shows a green run that skipped every GAMS test.
- **A build needs source data the repository does not ship.** When it is missing, say so: do
  not synthesise inputs or narrow the config until something passes. The test suite is then
  the only check.
- **API keys**: `copernicusAPI/API-key/API-key.txt` and `entsoeAPI/API-key/API-key.txt` are
  personal. Never open, print, copy or commit one, and never put a key into a command: the
  scripts read the file themselves. Check one only with `git check-ignore -v <path>`, and show
  a script's error only as the script printed it.
- **The model**: `run_model.py <input folder>` hands off to `../scripts/run_backbone.py`; see
  `docs/running-the-model.html`. Say whether a run is a schedule or an investment run before
  choosing how to run it. Both use one solver thread, and no investment init file is shipped
  yet. The checkout's skills are not found from here: read
  `../.claude/skills/backbone-scenario-runner/` and `backbone-result-reader/` by path.
- **GAMS is not configured or reasoned about here**: no solver choice, fallback or licence
  arithmetic. When something GAMS-shaped breaks, go to `../.claude/skills/backbone-quickstart/`.
- **Ask before anything heavy**: the full test suite, a build, a GAMS run. Never launch GAMS
  unprompted, and check that a dry run is dry: a run can collide with another session's, and a
  wrapper that mis-parses its arguments can solve while looking as if it only printed. A build
  followed by a short run is the only check of the whole chain.


## The Backbone checkout above

`../` is a separate git repository, and other sessions work in it. Read it freely:
`../docs/dictionary.md` and `../docs/features.md` are the authority on parameters and features,
and `../inc/` is the core. Anything more needs the user's yes before it is even planned, and
should be rare. Never write to `../input` or `../output`.
