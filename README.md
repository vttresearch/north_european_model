# North European energy system model

A model of the European power system, with district heating, hydrogen and electric vehicles,
for the [Backbone](https://gitlab.vtt.fi/backbone/backbone) modelling framework. This
repository builds the model's input data: a config names a scenario, its source workbooks and
its hourly sources, and `build_input_data.py` writes a folder that Backbone runs. The scenario
shipped is TYNDP 2026 National Trends+, scenario year 2030.

- [Documentation](#documentation)
- [Installing](#installing) and [updating](#updating)
- [Time series data](#time-series-data), with [accounts and keys](#accounts-and-keys)
- [Building the input data](#building-the-input-data)
- [Running the model](#running-the-model)
- [Spine Toolbox](#spine-toolbox-optional) · [Scripts and assistants](#scripts-and-assistants) · [Tools](#tools)
- [Authors, licence and citation](#authors)


## Documentation

**[Open the documentation](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/index.html)**

The documentation is a set of HTML pages in [docs/](docs/): how a build works, what to write so
that it does what you mean, what a build says when it does not, and how to run the result.
[docs/README.md](docs/README.md) lists the pages. In a clone, open `docs/index.html` in a
browser: the pages work offline.

Backbone's own parameters are documented in the Backbone repository, `docs/dictionary.md` and
`docs/features.md`.


## Installing

You need GAMS with a solver licence, Git (for example
[TortoiseGit](https://tortoisegit.org/docs/tortoisegit/tgit-intro-install.html)) and
[Miniforge](https://github.com/conda-forge/miniforge). These instructions install Backbone to
`c:\backbone` and this model under it; other folders work as well.

1. **Backbone**: install Backbone's `master` branch to `c:\backbone` by following Backbone's
   [quick start](https://gitlab.vtt.fi/backbone/backbone/-/blob/master/docs/getting-started/quick-start.md).
2. **This model**: clone `https://github.com/vttresearch/north_european_model` into
   `c:\backbone\north_european_model`. With TortoiseGit, right-click the Backbone folder, choose
   *Git Clone*, and check that the directory is not `...\north_european_model\north_european_model`.
3. **The Python environment**: open the Miniforge Prompt and type

   ```
   cd /d c:\backbone\north_european_model
   conda env create -f environment.yml
   conda activate northEuropeanModel
   pip install gamsapi[transfer]==xx.y.z
   ```

   where `xx.y.z` is your GAMS version (GAMS Studio: *Help* → *GAMS Licensing* → GAMS
   Distribution). `gamsapi` exists for GAMS 45 and newer; with an older GAMS, install a GAMS 45 or
   newer beside it for reading and writing GDX files, which needs no licence. The build uses the
   GAMS whose major version matches the `gamsapi` you installed.

   The build also looks for the `gams` program on the PATH and stops with `GAMS not found in
   PATH` without it. `where gams` in the Miniforge Prompt prints its path when it is there;
   otherwise add the GAMS folder to the PATH in Windows' environment variables.

Miniforge is recommended because it uses conda-forge alone, as `environment.yml` asks. Miniconda
and Anaconda stop `conda env create` at a Terms of Service prompt for Anaconda's own channels.

### Updating

- Pull Backbone's `master` and this repository's `main` (TortoiseGit: right-click → *Pull*). A
  pull stops on local edits to tracked files: revert them first, keeping copies of what you
  need. That is why your own configs belong in copies (see below).
- Update the environment in the Miniforge Prompt:
  `conda env update -n northEuropeanModel --file environment.yml`. If
  `conda list -n northEuropeanModel numpy` does not say `conda-forge`, the environment came from
  Anaconda's channels: remove it (`conda env remove -n northEuropeanModel`) and create it again
  as above.


## Time series data

**At the moment, the input data cannot be built from the files in git alone.** Some of the
time series it needs are not available yet; see [The other time series](#the-other-time-series)
below.

The model needs hourly data, called time series: how strongly the wind blows and the sun
shines in each hour, how much water flows into the hydro reservoirs, how warm it is outside
(which changes electricity demand), and more. These files are too large to keep in git, so they
are downloaded separately into the folder `src_files/timeseries/`.

### Weather data from Copernicus

Wind, solar, hydro and temperature data come from Copernicus, the EU's climate data service,
in its Pan-European Climate Database (PECD 4.2).

You do not need to download these by hand. When you build the input data (next section), the
build first checks which weather files it needs and whether they are already on your computer.
If some are missing, it lists them and asks whether to download them now:

- Answer `y` to download them. Each folder in the list takes about ten minutes. The build then
  continues on its own.
- Answer anything else, or nothing within a minute, and the build stops. It tells you the
  command that downloads the files later.

Before the first download you need a free Copernicus account and a personal key:
[Accounts and keys](#accounts-and-keys) below.

The data that can be downloaded, such as the types of wind turbine, is listed in
[`src_files/timeseries_sources.csv`](src_files/timeseries_sources.csv). You can add rows for
other data you need:
[Climate sources](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/climate-sources.html)
explains how.

### Accounts and keys

Two data services ask for a free account and give you a personal key: a long code that says
who is asking when a script requests data. The repository has a small client for each, in a
folder of its own.

| Folder | Service | What needs it | Where your key goes |
|---|---|---|---|
| `copernicusAPI/` | Copernicus Climate Data Store | a build, when it downloads the weather data above | `copernicusAPI/API-key/API-key.txt` |
| `entsoeAPI/` | ENTSO-E transparency platform | no build: scripts that fetch observed load, prices, exchanges and capacities, for comparisons of your own | `entsoeAPI/API-key/API-key.txt` |

Each folder's `README.md` says how to open the account and where the service shows your key:
[copernicusAPI/README.md](copernicusAPI/README.md) and
[entsoeAPI/README.md](entsoeAPI/README.md). Both keys are handled the same way:

- **One file for each service.** Save the key as the only line of `API-key.txt` in the
  client's `API-key` folder. The scripts read it from there and from nowhere else, and never
  print it. Do not write a key into a script, a config or a command.
- **Git does not see it.** In the two folders git takes the scripts and their instructions
  and ignores everything else, so a commit or a push cannot carry a key. Check once after
  saving, in the model folder: `git check-ignore -v copernicusAPI/API-key/API-key.txt` prints
  a line when the file is ignored.
- **A copy of the folder does carry it.** A zip, a memory stick or a shared drive takes the
  key file along with everything else. To pass the model on, give the repository's address,
  or delete both `API-key.txt` files from the copy first.
- **The key is personal.** A request made with it is made in your name, and a service
  suspends an account that is misused. If a key gets out, replace it in your account on the
  service's site before anything else.

### The other time series

The model also needs time series that do not come from Copernicus: electric vehicles, the
limits of hydro storages, how much of each type of power plant is available in each month, and
how electricity demand follows temperature. Instructions for getting these will arrive later.
Until then, the build cannot be completed from the files in git.


## Building the input data

Backbone reads its input from one folder. The folder holds an Excel file, `inputData.xlsx`, with
the power plants, storages, grids and demands; the time series as GDX files; and a few GAMS files
that control the run. The script `build_input_data.py` makes this folder from the data in
`src_files/`.

What it makes is set in a **config file**, a text file in `src_files/`. It names the scenario, the
years, the countries and the weather. The repository has four config files. All four build the
same scenario, TYNDP 2026 National Trends+, the European grid operators' scenario based on the
countries' own energy and climate plans. They differ in the weather:

| Config file | Weather | The folder it makes |
|---|---|---|
| `config_NT2026-ERA5-1980-2025.ini` | the past weather of 45 years, each from 1 July: July 1980 to June 2025 | `input-ERA5_NationalTrends2026_2030` |
| `config_NT2026-CMR5-2025-2050.ini` | future weather of 2025-2050 from the climate model CMR5, with medium emissions (SSP2-4.5), each year from 1 July: July 2025 to June 2050 | `input-CMR5-SSP245_NationalTrends2026_2030` |
| `config_NT2026-ECE3-2025-2050.ini` | the same from another climate model, EC-Earth3 | `input-ECE3-SSP245_NationalTrends2026_2030` |
| `config_NT2026-replication.ini` | the weather TYNDP 2026 itself used, to replicate TYNDP's run and compare the model with its results | one folder for each of 2030, 2035, 2040 and 2050: `input-replication_NationalTrends2026_2030` and so on |

**To build:**

1. Open the Miniforge Prompt.
2. Go to the model folder: `cd /d c:\backbone\north_european_model`
3. Switch on the environment: `conda activate northEuropeanModel`
4. Run the build with the config file you chose:

   ```
   python build_input_data.py src_files config_NT2026-ERA5-1980-2025.ini
   ```

The build shows what it is doing, and takes a few minutes for each folder. When it is done, the
new folder is in the model folder, for example `c:\backbone\north_european_model\input-ERA5_NationalTrends2026_2030`.
With 46 years of weather it takes about 2 GB of disk. Its `summary.log` repeats what the build
said, warnings included.

**Two folders from one config.** The three Copernicus configs each make two folders. In the
first, some of the electric cars charge when it is cheapest for the system. In the second, whose
name ends in `_ev-fixed`, every car charges as it arrives, on one fixed hourly profile. To make
only one of them, add `--variant ev-fixed`, or `--variant ""` for the first, at the end of the
command.
[Electric vehicle fleets](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/ev-fleets.html)
explains the difference.

**See what you built.** This writes a report with charts about the folder (capacities, demand,
storages, connections between countries) into its subfolder `summary`:

```
python build_input_summary.py input-ERA5_NationalTrends2026_2030
```

Open `summary/report.html` in a browser. It is one file and can be sent on as it is. Its top
bar switches between countries and bidding zones and picks the ones to show.

**Make your own version.** Do not edit the config files that come with the repository: your
changes would clash with the next update from git. Copy one, give the copy a new name, and edit
the copy. The comments in a config file point to the documentation page of each part.

**Editing the GAMS files.** The GAMS files in the built folder, such as `1_options.gms` for the
solver settings, can be edited there. A later build may overwrite them, though: it copies them
again from `src_files/GAMS_files/` when those have changed, or when it rebuilds everything. Keep a
copy of your edits.


## Running the model

`run_model.py` runs Backbone from the checkout this model sits in, one run per input folder:

```
python run_model.py --list
python run_model.py input-ERA5_NationalTrends2026_2030 --year 1998 --days 7
python run_model.py input-ERA5_NationalTrends2026_2030 --year 1998 --days 364 --tracker
```

`--days 7` is one solve, the quickest check that the whole chain works. `--tracker` makes a year
two runs, a plan of the whole year and the rolling run held to it, so that seasonal storages are
not left to the rolling run's weekly horizon
([A planned year](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/mod-storage-tracker.html)).
A replication folder takes `--year 1982`. A run that finishes is not yet a run to trust:
[Running the model](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/running-the-model.html)
says where the output goes and how to tell whether it worked.

**See what the run gave.** This writes a report of the run into its subfolder `summary`: the
checks that say whether the run is one to use, then energy, prices, storage levels and fuel
by bidding zone, on a map:

```
python tools/build_results_summary.py results/input-ERA5_NationalTrends2026_2030-1998-7d
python tools/build_results_summary.py results/base results/more-wind --name more-wind
```

Open `summary/report.html` in a browser. It is one file and can be sent on as it is. The
second command sets two to four runs side by side on one page, in `results_summary/more-wind/`.
[Reading a run](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/results-summary.html)
says what the checks ask and how the page is read.

**By hand in GAMS**, run `Backbone.gms` in the Backbone folder with, for example,

```
--input_dir=".\north_european_model\input-ERA5_NationalTrends2026_2030" --input_file_excel=inputData.xlsx --climateYear=1998 --modelledDays=7
```

`--climateYear` picks one of the folder's climate years, `--modelledDays` the length and
`--forecasts` the number of forecast branches; `src_files/GAMS_files/changes.inc` declares them
with their defaults. Write paths with double quotes. Backbone's
[command-line parameters](https://gitlab.vtt.fi/backbone/backbone/-/blob/master/docs/running-backbone/command-line-parameters.md)
lists the rest.


## Spine Toolbox (optional)

The model folder is a [Spine Toolbox](https://github.com/spine-tools/Spine-Toolbox) project, for
those who manage the workflow there.

1. Install it with pipx: `python -m pip install --user pipx`, `python -m pipx ensurepath`,
   restart the terminal, then `python -m pipx install spinetoolbox`. Start it with `spinetoolbox`.
2. *File* → *Open project* → the `north_european_model` folder, not the Backbone folder.
3. Give it the environment: `pip install ipykernel` with `northEuropeanModel` active, then
   double-click `build_input_data` in the Design View and choose the `northEuropeanModel` kernel
   under *Jupyter Console*.
4. Copy `BB_data_template.sqlite` from `backbone/.spinetoolbox/items/bb_data_template` to a
   place of your own, and choose it in the `Input_data` item's properties.


## Scripts and assistants

- **Call the environment's `python.exe` by its full path**, or `conda run -n northEuropeanModel
  python ...`: a script has no prompt to activate the environment in.
- **The tests**: `python -m pytest`, from the model folder; [tests/README.md](tests/README.md).
  The run's header says whether `gams.transfer` is the real API or a stub. On a machine without
  GAMS, a green run has skipped every GAMS test, and that line is the only sign.
- **GAMS, the solver and `gamsapi`** belong to the Backbone checkout: its `AGENTS.md` and its
  `backbone-quickstart` skill, whose `scripts/check_env.py` reports what the machine has.
- **Write down how your machine runs the model** in `local-setup-nebb.txt` at the model root:
  copy [local-setup-nebb.template.txt](local-setup-nebb.template.txt) and fill it in. It holds
  the Python environment and what a command of this page needs added on your machine, and
  nothing else. A script or an assistant reads it before running anything, so a log of builds
  and runs does not belong in it. The Backbone checkout keeps a `local-setup.txt` of its own
  for GAMS, the solver and the licence. Both are gitignored: nothing machine-specific belongs
  in a tracked file.
- **API keys**: a script or an assistant never opens, prints or copies a key file, and never
  puts a key into a command. [Accounts and keys](#accounts-and-keys) says where they are.


## Tools

`tools/` holds standalone scripts that answer a question about a build rather than take part in
one. Each documents itself in its module docstring.

- `input_data_summary.py`: what one built folder holds, as a report with figures.
  `build_input_summary.py` beside `build_input_data.py` is the same tool. The file is the
  call site; the code is the package `tools/summaries/`.
- `build_results_summary.py`: what a run made of its input, as a report with its checks, a
  map and figures; two to four runs side by side with `--name`. The same package.
- `compare_source_workbooks.py`: two versions of the source workbooks compared numerically,
  `--git-ref` taking one from git. The way to review a data edit, since an `.xlsx` has no
  readable diff.
- `compare_input_excels.py` and `compare_workbook_parts.py`: two `inputData.xlsx` files
  compared on values, and part by part.
- `check_hydro_sources.py`: whether a set of hydro source data holds together, before anything
  is built from it.
- `check_marginal_costs.py`: the unit types of a built folder that share a marginal cost.
- `check_unittype_columns.py`: a folder of workbooks checked against the unittype rule.
- `forecast_branch_energy.py`: the energy each forecast branch of a built folder carries,
  against the climate years.
- `profile_build.py`: a build under a profiler, reported by phase.
- `prepare_zone_geometry.py`: the maps the summary draws on, built once by hand from Natural
  Earth and ENTSO-E's bidding zones. Not part of a build.


## Authors

* Tomi J. Lindroos - Model development, time series, testing
* Jussi Ikäheimo - Model development, time series, testing
* Anu Purhonen - Time series
* Miika Rämä - District heating data
* Pauli Hiltunen - District heating data, testing
* Eric Harrison - Data sets, testing
* Justinas Jasiūnas - H2 heavy scenario, testing
* Touko Kumpulainen - District heating data, testing

Support: contact the authors.


## Licence

Copyright (c) 2026 VTT Technical Research Centre of Finland Ltd. Licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/);
see [LICENSE](LICENSE).

The licence covers this repository's own code and the data files shipped in it. It does not
cover the time series you download from ENTSO-E and Copernicus, which keep their providers'
terms, nor the Backbone files in `src_files/GAMS_files/`, which carry their own LGPL-3.0
headers. [ATTRIBUTION.md](ATTRIBUTION.md) records where each data source comes from and what
was changed.


## Citation

Lindroos, T.J., Ikäheimo, J., Purhonen, A., Rämä, M., Hiltunen, P., Harrison, E., Jasiūnas, J.,
and Kumpulainen, T. North European energy system model.
https://github.com/vttresearch/north_european_model

Cite the version you used. [CITATION.cff](CITATION.cff) carries the same details in
machine-readable form. v1 and v2 predate this repository's git history, which begins in March 2023.

- **v3**, in development: [CHANGELOG.md](CHANGELOG.md).
- **v2**, a major rewrite of v1. Documented in Lindroos, T. J., & Ikäheimo, J. (2024).
  Profitability of demand side management systems under growing shares of wind and solar in
  power systems. *Energy Sources, Part B: Economics, Planning, and Policy*, 19(1). https://doi.org/10.1080/15567249.2024.2331487.
  
  Used in:
  - Jasiūnas, J., & Lindroos, T. J. (2026). Powering future Europe through variable renewable
    energy droughts. *Energy Conversion and Management*, 358, 121493.
    https://doi.org/10.1016/j.enconman.2026.121493
  - Kiehle, J., Lindroos, T. J., Louis, J.-N., & Pongrácz, E. (2026). Lost flexibility:
    Hydropower capabilities in large-scale, Pan-European Energy system models. *Applied Energy*,
    423, 128324. https://doi.org/10.1016/j.apenergy.2026.128324
  - Harrison, E., Rasku, T., Kiviluoma, J., & Helistö, N. Energy system impacts of globally
    versus locally optimised residential heating and cooling demand response in Finland across
    multiple weather years -- A North European case study. SSRN.
    http://dx.doi.org/10.2139/ssrn.6471140
  - Rasku, T., & Louis, J.-N. (2026). Capacity expansion prospects of small modular light water
    reactors for electricity and district heat production in Europe. *2026 22nd International
    Conference on the European Energy Market (EEM)*, Trondheim, Norway, 1-6.
    https://doi.org/10.1109/EEM68581.2026.11589630
  - Hiltunen, P., Lindroos, T. J., & Rämä, M. (2025). The impact of electric boilers and heat
    storages in the Nordic power markets and district heating systems. *Cleaner Engineering and
    Technology*, 27, 101028. https://doi.org/10.1016/j.clet.2025.101028    
- **v1**, the first version. Used in:
  - Rasku, T., & Kiviluoma, J. (2019). A Comparison of Widespread Flexible Residential Electric
    Heating and Energy Efficiency in a Future Nordic Power System. *Energies*, 12(1), 5.
    https://doi.org/10.3390/en12010005
  - Lindroos, T. J., Mäki, E., Koponen, K., Hannula, I., Kiviluoma, J., & Raitila, J. (2021).
    Replacing fossil fuels with bioenergy in district heating -- Comparison of technology
    options. *Energy*, 231, 120799. https://doi.org/10.1016/j.energy.2021.120799
