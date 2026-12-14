# Changelog -- North European Energy System Model

Grouped by subject rather than by date. For what v1 and v2 were, see the version
history in [README.md](README.md).

An entry is one short line: what changed and where, with a link to the `docs/` page that
explains it. What every entry of a section shares is said once, in the section's lead. A
fault that came and went between two releases gets no entry.

## v3 (in development)

### Timeseries

Every processor now proves its input data before using it, names what it could
not build and why, and has a documentation page of its own.

- How the build turns an hourly source into Backbone input: [docs/timeseries.html](docs/timeseries.html).
- hydro: built only for the hydro nodes `nodedata` carries; reservoir sizes come
  from `nodedata` `upwardLimit` and `PECD-hydro-capacities.csv` is removed; inflow
  and the seasonal fill limits are continuous over the year change; several
  zero-inflow and zero-limit periods from partial source data fixed; AT00 has its
  seasonal limits back. [docs/hydro-pecd42.html](docs/hydro-pecd42.html)
- electricity demand: every scenario year reads the 2030 profiles, because the
  2040 ones contain hours of negative demand. [docs/elec-demand-timeseries.html](docs/elec-demand-timeseries.html)
- district heating: [docs/dh-demand-timeseries.html](docs/dh-demand-timeseries.html)
- district heating reads PECD 4.2's population-weighted temperature per bidding zone,
  `temperature_PECD42.csv`, and six Finnish cities' own from FMI's daily means. A node
  takes its own key (`FI00_HKI`) where the file has one, then its zone code's first four,
  three and two letters. `Temperature.csv` is no longer read.
- `climate_data` takes 1980 to 2025, PECD 4.2's history; it stopped at 2016.
- `elec_demand_TYNDP2026`: the mean year of the build's climate years carries the demand
  table's `twh/year`, as EV charging does; it wrote the weather scenario's own energy.
  `weather_scenario: 'history'` reads a block a climate year (`CY<year>`).
  [docs/tyndp2026-weather-timeseries.html](docs/tyndp2026-weather-timeseries.html#demand)
- wind and solar: [docs/vre-timeseries.html](docs/vre-timeseries.html)
- `climate_source`: a build is on PECD 4.2's history (`ERA5`, the default) or one climate
  model's projection (`CMR5-SSP245`, 2015-2100). Copernicus folders are named
  `PECD42-<kind>-<technology>-<climate source>`, and a spec writes `{climate_source}`;
  the PECD 4.2 folders were renamed so. A build asks before downloading a folder it
  lacks (`--download`, `download_timeseries.py`); `copernicusAPI/fetch-model-weather.py`
  is removed. [docs/climate-sources.html](docs/climate-sources.html)
- `weather_scenario` may be one a scenario year, `{2030: 'WS003', 2035: 'WS037'}`.
- `config_NT2026-ERA5-1980-2025.ini` starts each climate year on 1 July
  (`bb_timeseries_start = 07-01`), so the winter is one block; its 2025 is no longer built,
  since that window would run into 2026. `config_NT2026-CMR5-2025-2050.ini` and
  `config_NT2026-ECE3-2025-2050.ini` do the same, and no longer build 2050.
  `config_NT2026-replication.ini` keeps 1 January, as TYNDP's runs.
  [docs/timeseries.html](docs/timeseries.html#set-bb-timeseries-start)
- Four NT2026 configs, alike but for their weather: `config_NT2026-ERA5-1980-2025.ini`
  (PECD 4.2's history), `config_NT2026-CMR5-2025-2050.ini` and
  `config_NT2026-ECE3-2025-2050.ini` (two climate models under SSP2-4.5), all three with
  onshore wind half today's fleet and half one new turbine, offshore one turbine
  everywhere; and `config_NT2026-replication.ini`, all four years on TYNDP's own weather.
  `config_NT2026.ini` is now `config_NT2026-ERA5-1980-2025.ini`, and
  `config_NT2026-validation.ini` `config_NT2026-replication.ini`, writing
  `input-replication_*`: its runs replicate TYNDP's, they do not validate it. A config's comments
  name the docs pages its keys are described in.
  [docs/tyndp2026-scenario.html](docs/tyndp2026-scenario.html#building-and-running)
- `elec_demand_fromTemperature`: each climate year's demand from its temperature.
  [docs/tyndp2026-weather-timeseries.html](docs/tyndp2026-weather-timeseries.html#demand-from-temperature)
- `hydro_inflow_PECD42` reads a projection's folder on the calendar, and refuses a
  folder of two climate sources.
- `VRE_MAF2019` and `hydro_mingen_limits_MAF2019` removed. A config still naming
  either writes no timeseries for it; switch to `VRE_PECD`.
- Demand grids with no processor of their own get a constant `influx` instead of
  a flat timeseries; `ts_influx_other_demands.gdx` is no longer written.
- A processor contributes to the source data tables instead of returning a
  secondary result; the `secondary_output_name` spec field is retired.
  [docs/timeseries.html](docs/timeseries.html)
- A `node`, `grid` or `flow` a processor builds data for that the source data
  does not have is reported.
- wind and solar: capacity factors are built only for the nodes `unitdata`
  attaches a unit of that flow to. [docs/vre-timeseries.html](docs/vre-timeseries.html)
- The build reports what needs acting on rather than what happened: an absence
  the source workbooks already state is silent, and what the rules handled is a
  line of counts. [docs/timeseries.html](docs/timeseries.html)
- `is_input_data_dependent` is retired and a timeseries processor is never copied
  between scenario folders; a config still setting it is ignored, and a
  multi-scenario build costs about a minute more per scenario.
- A processor reruns when the input it is given changed or its own code changed,
  and the build names the value that changed. Editing a cost in `unitdata` no
  longer rebuilds the wind and solar timeseries.
  [docs/timeseries.html](docs/timeseries.html)
- `requires_source_data` names the columns of each table a processor reads, and
  a processor receives only those. The older tuple-of-table-names form still
  works and delivers the whole frame.
  [docs/timeseries.html](docs/timeseries.html)
- `reads_input_files` declares the files a processor opens, so a replaced PECD
  download is noticed. A processor declaring none is rerun every build, and a
  file read through the shared readers without being declared is warned about.
  [docs/timeseries.html](docs/timeseries.html)
- The annual summary CSVs are removed; the `annual_summary` spec field is
  retired and a config still setting it is ignored.
- A cold build is about a third faster.
- electricity demand: ES00 and PL00 no longer step at the year change; the
  workbook's copied last hour is interpolated. [docs/elec-demand-timeseries.html](docs/elec-demand-timeseries.html#the-last-hour-of-the-year)
- A climate window that is not a whole number of years, or is longer than five,
  warns. [docs/timeseries.html](docs/timeseries.html#climate-years-and-the-window)
- Forecast branches are quantiles across the climate windows, so a forecast and
  a realized `t` name the same hour and no New Year step sits inside a window.
  [docs/timeseries.html](docs/timeseries.html#forecast-branches)
- A timeseries spec can set its own `energy_quantiles`, and `forecast_branches`
  sets each branch's length and end: cut, bound to the central branch, or continued
  on its data.
  [docs/timeseries.html](docs/timeseries.html#how-long-a-branch-lasts-and-how-it-ends)
- `energy_quantiles` replaces `forecast_quantiles`: a branch's value is an energy,
  per series and over the branch's length. `0.5` is each series' mean (a per-hour
  median carried 70 % of onshore wind's), `0.1` a one-in-ten low. A config with
  the old key stops with the reason. [docs/timeseries.html](docs/timeseries.html#what-an-energy-quantile-means)
- `ts_node` files carry `t000000`, a copy of `t000001`, so Backbone no longer
  copies it and notes so in warnings.log.
- The timeseries GDX files go into a `timeseries/` subfolder of the built folder,
  which `import_timeseries.inc` loads them from.
- `zone_folding` spec key: a model zone made of several zones of the source file.
  Demand and inflow are summed, capacity factors take the capacity-weighted mean.
  [docs/timeseries.html](docs/timeseries.html#a-model-zone-made-of-several-source-zones)
- `VRE_PECD` reads solar thermal power, flow `CSP`.
- Weather folders are named `<PECD version>-<main technology>-<sub technology>`.
  Rename `PECD-PV`, `PECD-onshore` and `PECD-offshore` in `src_files/timeseries/` to
  `PECD41-PV-single`, `PECD41-onshore-current` and `PECD41-offshore-future21`.
- `fill_sub_folder` spec key: a second PECD folder for the nodes the first leaves
  empty. [docs/vre-timeseries.html](docs/vre-timeseries.html#a-second-folder-for-empty-zones)
- `VRE_PECD`: `input_sub_folder` may be a mix, `{folder: share}`; a node takes the
  share-weighted mean of the folders' capacity factors, e.g. old and new turbines.
  [docs/vre-timeseries.html](docs/vre-timeseries.html#a-mix-of-turbines)
- `unit_limits_monthly` processor: unit availability and minimum generation by month,
  from a unit type's defaults (`unit_limits_defaults.csv`) and a zone's exceptions
  (`unit_limits_exceptions.csv`), which replace `unit_limits.csv`; spec key `type_suffixes`.
  An exception's `year` is a scenario year or 1, every year, as in the source workbooks.
  [docs/unit-limits-timeseries.html](docs/unit-limits-timeseries.html)
- `VRE_TYNDP2026` and `elec_demand_TYNDP2026` processors: wind, solar and demand of
  TYNDP 2026's own weather scenarios.
  [docs/tyndp2026-weather-timeseries.html](docs/tyndp2026-weather-timeseries.html)
- `hydro_inflow_PECD42` and `hydro_storage_limits_shares` processors: inflow from
  PECD 4.2's weekly files, and level limits from a table of shares.
  [docs/hydro-pecd42.html](docs/hydro-pecd42.html)
- `EV_fleet_demand` and `EV_fleet_availability` processors: a zone's vehicles as a
  fixed share and one flexible fleet, or in the option `fixed` (build `ev-fixed`) every
  car on the fixed profile. It replaces the option `timeseries` and its processor
  `EV_charging_TYNDP2026`. [docs/ev-fleets.html](docs/ev-fleets.html#options)
- EV fixed charging: a zone's day profiles by day type and month,
  `fixed_charging_profiles.csv`, laid on each climate year's own calendar with its public
  holidays; replaces `fixed_charging.csv`. Fleets keep their week on the same calendar;
  spec key `first_weekday` removed. [docs/ev-fleets.html](docs/ev-fleets.html)
- `model_calendar`: a run's hours, day types and public holidays (package `holidays`),
  shared by processors. [docs/timeseries.html](docs/timeseries.html#the-calendar-of-a-run)
- `hydro_inflow_PECD42`: `zone_factors`, one factor per zone of the files. Norway's
  five zones take their observed water of 2015-2025 in `NationalTrends2026`.
  [docs/hydro-pecd42.html](docs/hydro-pecd42.html#zone-factors)
- `hydro_storage_limits_shares`: a hydro storage the workbook gives no `relative` starts
  at a share of its band on the run's first day: a reservoir's or open loop's zone's
  typical share from `hydro_start_shares.csv`, any other 0.5. A user constraint on its
  state written without a level is held at that start level.
  [docs/hydro-pecd42.html](docs/hydro-pecd42.html#start-levels)
- `processors/base_*.py`: a base class a family of processors shares, watched by the cache.
  [docs/timeseries.html](docs/timeseries.html#code-that-several-processors-share)
- `copernicusAPI/` and `entsoeAPI/`: scripts that fetch PECD 4.2 and ENTSO-E
  transparency data, each with a personal key that stays out of git.
- `src_files/accepted_warnings.csv`: a warning about data that is right, word for word
  with its reason; a build counts it and does not show it. NationalTrends2026's ERA5
  builds accept FR00's offshore stop in the storm of 16 October 1987.
  [docs/timeseries.html](docs/timeseries.html#what-a-build-says)
- `unit_limits_monthly` and `hydro_storage_limits_shares` write one GDX file that every
  climate year reads, not a file a year (`same_every_year`); a leap climate year reads the
  months a day early from 29 February on. No forecast file is written for them.
  [docs/timeseries.html](docs/timeseries.html#climate-years-and-the-window)
- The timeseries GDX files are written compressed (`COMPRESS_GDX` in `src/GDX_exchange.py`);
  GAMS reads them as before.
- `hydro_inflow_MAF2019` and `hydro_storage_limits_MAF2019` removed. A config still naming
  either writes no timeseries for it; switch to `hydro_inflow_PECD42` and
  `hydro_storage_limits_shares`. Their inflow files, `PECD-hydro-weekly-inflows.csv` and
  `PECD-hydro-daily-ror-generation.csv`, leave git with them, and
  `tools/check_hydro_sources.py` no longer takes `--inflow maf2019`; its `maf2019` level
  limits stay. [docs/hydro-pecd42.html](docs/hydro-pecd42.html)
- `elec_demand_TYNDP2024` is deprecated and no longer maintained, and a build that runs it
  warns; it stays until users have moved to `elec_demand_TYNDP2026` or
  `elec_demand_fromTemperature`. [docs/elec-demand-timeseries.html](docs/elec-demand-timeseries.html)

### Scenarios

- Observed Trends and TYNDP 2024 National Trends are no longer in the repository:
  `config_OT2030.ini`, `config_OT2030-continuous5y.ini`, `config_NT2030.ini`,
  `config_NT2040.ini`, `ObservedTrends.xlsx` and its electricity demand workbook,
  `TYNDP-2024_National_Trends.xlsx` with `process_tyndp2024_input.py`, and the four
  `run-*.cmd`. The NT2026 configs are the shared ones.
- `NationalTrends2026`: TYNDP 2026 National Trends+ for 2030, 2035, 2040 and 2050 in
  30 zones, with hydrogen and electric vehicles, on TYNDP's data and weather, a week a
  solve. Config `src_files/config_NT2026-ERA5-1980-2025.ini` (2030); its data is the generated
  `TYNDP-2026_National_Trends.xlsx`. Hydro storages start where their filling typically
  stands on the run's first day, or in the middle of their band where nothing is
  measured, and end there; the variant `hydro-start: half` starts them as TYNDP does.
  Hydrogen storages start and end half full. Other non-renewables store a year of their
  energy, pinned at the year's end; France's reservoir floor looks a week ahead in its
  level limits. Its level limits and start
  shares are in git, `TYNDP2026-hydro-levels/`, Finland's band from MAF 2019; Italy's
  reservoirs have none. Its EV profiles and unit limit tables are in git too. A zone's
  vehicles are a fixed share and one flexible fleet (variant `ev`: `1fleet`, the
  default); the build `ev-fixed` has every car on the fixed profile. Estonia's offshore
  wind reads its western PECD zone, `EEW1`, by `zone_folding`.
  [docs/tyndp2026-scenario.html](docs/tyndp2026-scenario.html)

### Source workbooks

- `unittypedata_compilation.xlsx`: hydro turbines convert at 1, because inflow is
  electricity, and pumps at 0.75 ([docs/hydro-pecd42.html](docs/hydro-pecd42.html#inflow-is-electricity));
  batteries and heat storages lose only on charging, 0.90 and 0.99, as hydrogen
  storage does, so a storage holds its hours times its discharge MW exactly: batteries
  6 % and heat storages 1 % less than before; electrolysers at 0.69, and
  `NationalTrends2026`'s at 0.70 / 0.71 / 0.74 in 2035 / 2040 / 2050, the efficiency
  of TYNDP 2026's run.
- `unittypedata_compilation.xlsx`: ramp costs, up and down alike, on fuel-fired units
  only. Hydro turbines and pumps have none (were 3 to 5.5); hydrogen turbines and coal
  heat-only boilers gain them.
- A row for one scenario or year below its sheet's `all` / `1` row is no longer
  reported as a key written twice in one sheet. [docs/source-data.html](docs/source-data.html#a-key-written-twice-in-one-sheet)
- Variants replace `scenario_alternatives` … `scenario_alternatives4`, which a
  config may no longer carry, even empty. A workbook declares variants in a
  `variantdata` sheet and tags rows `variant:option`; the config's `variants`
  names builds that each choose an option per country, one folder
  `<prefix>_<scenario>_<year>_<build>` each, and `--variant <build>` builds one.
  `add_scen_tags` is `scenario`, `year`, `variant`, `name`: the `alternative*`
  cells are gone, and its GDX set has four dimensions.
  [docs/variants.html](docs/variants.html)
- Finnish district heating is the variant `dh-level`: `national`, `capitals` (the
  default: the capital region and the rest) or `cities` (the eight nodes as before).
  The shipped configs build two Finnish heat nodes where they built eight.
- `hydroUpd-v1.xlsx` is `hydropower-compilation.xlsx`: a compilation of several
  sources rather than an update to one, and the model's complete and independent
  statement of hydro. External capacity vintages are cross-checks, not sources.
  It now carries Kiehle et al. (2026) as ratios against its own capacities —
  run-of-river storage from measured pondage volume, ramp limits, a practical
  maximum as `availability`, and revised minimum generation, dropped for the
  `AT00` and `SE04` reservoirs (7 and 5 MW). `FR00_ror` capacity falls
  20 500 -> 13 614 MW, the one fleet its inflow could not support.
  [docs/hydro-pecd42.html](docs/hydro-pecd42.html)
- `AT00` and `DE00` run-of-river ramp limits are 0.001 higher, 0.00331 and 0.00395,
  from runs of difficult hydro years.
- Hydro minimum generation is Backbone's `minGen` and `minGenPenalty` on the
  turbines in `hydropower-compilation.xlsx` `unitdata`, no longer user constraints;
  same values, and `userconstraintdata_files` is empty in the shipped configs. The
  300 EUR penalty is now per MWh; the user constraint charged it per MW per step,
  1.8 EUR/MWh in the 168 h steps.
- Ramp costs reach thermal, CHP and heat-only units, not only hydro: `unittypedata`
  supplies `rampUpCost` and `rampDownCost`, taking the units that carry one from 53
  to 280.
- `generator_ID` is removed. A `unitdata` row names its `unittype` directly, and
  `unittypedata` is keyed on `unittype` with a free-text `## Description` column
  in place of the old name.
  [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html)
- `transferdata` is unidirectional: one row per line per direction, with
  `transferCap` in place of `export_capacity` and `import_capacity`. Either old
  column is named by the build and contributes nothing.
  [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html)
- `##` in a cell skips the row, `##` in a column header skips the column.
  [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html)
- A build no longer holds every source workbook open for its whole run, which
  made them read-only in Excel while it ran.
- Excel error values now reach the report at all. pandas turns every error cell
  into an empty one before anything can look, so no `#REF!` or `#N/A` had ever
  been named.
- Malformed cells are reported once per workbook, naming the worst three columns,
  instead of once per column.
- Malformed numbers (`1,000.0`, `100 MW`, `#REF!`) are reported and treated as
  not set, in source excels and timeseries files alike.
- Warnings about a unittype or a node name the workbook and sheet it was written
  in, and say when another sheet spells the same name differently.
- A row with no unittype is identified by its country, scenario and year.
- A blank key column, or a year that is neither a real year nor the `1` meaning
  every year, is an error naming the spreadsheet row. Such a row used to be
  dropped in silence.
  [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html)
- Source workbooks renamed for what they hold: `dheat_balticData.xlsx`,
  `dheat_unitdata_PL_DE_AT.xlsx`, `dheat_unitdata_SE_DK.xlsx`. The unused
  `unitdata_TYNDP-2020.xlsx` and `unitdata_additional-*.xlsx` are removed, and
  some content moved between the remaining ones.
- Unit types and several fuel nodes renamed.
- Finnish city units and district heating transfer links no longer share
  identical costs, and VRE costs are slightly higher.
- Three AT00 units are deactivated with `method = remove` rather than a year that
  matched nothing; the sub-10 MW rule drops one further unit.
- Blank rows, unnamed columns and repeated headers inside a table are reported
  rather than silently dropped.
- A node that only one of `nodedata` and `demanddata` knows about is reported.
- `merge_row_by_row`: column titles compared case-insensitively, first spelling kept.
- Excluding a grid or node says how many units it removed.
- A column no stage reads is reported by file and sheet.
  [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html)
- What the source data phase does with a workbook:
  [docs/source-data.html](docs/source-data.html)
- A demand written as `0` is kept instead of being deleted as an empty row.
- `multiply` leaves a value unchanged when either side is missing, instead of
  writing `0`.
- An `add` or `multiply` row whose key matches nothing is reported; `multiply`
  no longer creates a record.
- A row with no `scenario` or `year` is reported before it is dropped.
- A sheet that overwrites its own earlier row with `replace` is reported.
- A sheet dropped for a missing `country`, `grid` or `unittype` says how
  many rows that cost.
- A user constraint sheet without a `country` column no longer stops the build.
- `emissiondata` is merged on `emission` and `group` together.
- `transferdata` is filtered once for both link ends rather than twice.
- Sheet hashes use the full category prefix, so `unittypedata` is no longer
  hashed as `unitdata` too.
- Config file lists name `Finland_dheat_and_industry.xlsx` with the case the
  folder uses.

### Input excel builder

- How the builder turns the source data tables into `inputData.xlsx`:
  [docs/input-excel.html](docs/input-excel.html).
- p_gn/p_gnn/p_gnu_io/p_unit/p_gnBoundaryPropertiesForStates: empty parameter
  columns are dropped, always keeping one.
- storage starts: a node with no determinable start level is reported. It was
  already left unbounded, but `boundStart=1` and a 0 reference made it look bound.
- Node state boundaries are read from one table, and it states whether each one
  is a constant or a timeseries instead of that following from where it came
  from. [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html)
- hydro storage starts: a share of the band, from `nodedata` `relative`, written
  as `boundStartRelative`; the `changes.inc` override is removed. Needs Backbone
  with `boundStartRelative`. [docs/hydro-pecd42.html](docs/hydro-pecd42.html#start-levels)
- `useTimeSeries` and `storageValueUseTimeSeries` spelled `useTimeseries` and
  `storageValueUseTimeseries`, following Backbone.
- `boundStart` is dropped when no node has a storage start level, rather than
  written as a column of zeros.
- Warnings name the first three offenders and then count the rest, instead of
  one line each. [docs/timeseries.html](docs/timeseries.html)
- `p_gn` `maxInvest`, `invCost`, `annuityFactor` and `p_gnu_io` `profitMargin` are read.
- `becomeAvailable` / `becomeUnavailable` are written as `utAvailabilityLimits`, not
  `p_unit`; a cell is a time step number, `1` = `t000001`. [docs/investment.html](docs/investment.html)
- A unit dropped for zero capacity is left out of `unit`, `unittype` and
  `unitUnittype` too, so Backbone no longer defaults and deactivates it.
- A unit with two inputs tied by `cb` gets its input capacities filled in: the fuel
  capacity of one input, split in the ratio. [docs/input-excel.html](docs/input-excel.html)

### Test suite

- A pytest suite, and 20+ latent minor bugs found and fixed with it. Current
  scenarios unimpacted.

### Tools

- `tools/input_data_summary.py` describes one built folder as a `report.md` with
  embedded figures: capacity, demand, storage, hydro, interconnection and prices by
  country and carrier, a net-load duration curve, and what the climate years do.
  Hydro is checked per storage node for minimum generation against inflow and for overflow
  at full release. Climate windows of a year or longer, each read as its first 365
  days. Replaces the untracked `analyze_ts.py` draft and its ~874 per-node figures.
- The report opens with the build's settings: config, variants, climate windows,
  forecast branches, and a note when investment or `utAvailabilityLimits` is set.
- `build_info.json` in every built folder: what built it and the settings its data
  follows, such as the day `t000001` opens, under their config names; written by every
  build through `src/build_info.py`, and read there by the summary report in place of the
  cache's files. [docs/index.html](docs/index.html#good-to-know)
- Checks for production with nowhere to go, and for dispatchable capacity at least
  twice what could take it, shown per carrier.
- Hydro table: minimum and maximum generation in, wettest and driest week out;
  "Closest to floor" is its own subsection.
- Carrier figures split into capacity-and-demand and capacity mix, with no empty
  figures; storage energy on a log axis; a flow unit with no profile is acted on.
- Report regrouped by carrier: electricity (generation, consumption, net load,
  interconnection, storage, demand management), hydro from the water's side, then
  district heat, steam and hydrogen. Storage and demand response leave generation and
  charging leaves consumption, so each megawatt is counted once; CHP is named on both
  sides, and net load lists what it leaves out.
- The report said battery and heat storage carry no energy capacity anywhere. They
  carry 1.06 TWh, as `upperLimitCapacityRatio` in `p_gnu_io` -- a duration per grid,
  now reported as one and shown in the storage figure's legend.
- `build_input_summary.py` at the repository root: a thin wrapper on
  `tools/input_data_summary.py`, so building a folder and reading it are one command
  each. Same arguments, same exit codes.
- The carrier map tinted only what was demanded, so hydrogen -- nodes in 22 bidding
  zones, demand in none -- tinted nothing and the TYNDP map came out identical to a
  scenario with no hydrogen in it. It now tints what is modelled, in four fills, and
  says beside the key which carrier has no sink. "Where the model is" is two counts,
  the map, and a list of what is missing; the 16-row presence table is gone.
- Hydro storage was read as the annual maximum of `upwardLimit` alone: 159.6 TWh in
  NT2030. Both bounds are seasonal series, and the usable volume is 80.3 TWh. Reported
  as usable, seasonal envelope and nameplate, from one forecast branch.
- Storage is two nested electricity groups -- battery and closed-loop pumped hydro,
  then plus inflow hydro -- derived from the grids, not listed. Heat storage is in
  neither, and is reported under district heat.
- `dheat` and `steam` were storage grids, because a `balancePenalty` row was read as a
  state. A state is now `energyStoredPerUnitOfState`, and an unknown storage grid is
  named rather than assumed to be pumped storage.
- The fuel table listed seven of the ten fuels and was sorted by a column the sentence
  did not name; it now carries all ten, sorted by the one it points at, and says that
  ordering fuels is not ordering plants.
- The correlation threshold is the level the number of climate years can resolve,
  0.33 at 35, rather than a round 0.3 that sits below it.
- Two maps: which carriers each area models and whether anything demands them, and the
  transfer corridors, which replace the capacity heatmap. `--no-neighbours` drops the
  grey ring of unmodelled countries, and a missing asset skips the maps and leaves the
  report otherwise whole.
- One map asset per level, both from `tools/prepare_zone_geometry.py`:
  `country_shapes.geojson` and `zone_shapes.geojson`. Every border is Natural Earth's
  (public domain); the ENTSO-E layer (Mopo, CC BY 4.0) now only says which zone a piece
  of land belongs to. Its Norway outline was 31% sea. A country's zones cover exactly
  its country outline, so the two maps agree. No geometry library.
- Both maps are always drawn per bidding zone, with country borders over them, whatever
  level the tables use. A country report was drawing the Nordic ring as four dots while
  the text above it counted 46 corridors.
- The carrier map tints an area only for carriers something actually demands, and the
  three-cell chips are gone; what they carried is a table under the map, which also
  reads at publication size. The map now separates what the country tables roll
  together -- DKE1 has district heat demand and DKW1 does not.
- Demand counts the constant `influx` in `p_gn`, not just the `ts_influx` families. The
  two are alternatives, never a sum: the model overrides the constant wherever a series
  exists, and a check names any node carrying both. Industrial steam was the whole of
  it -- 495 TWh/yr, more than district heat -- and it now has a section rather than one
  bullet. Its number survives a run that can read no GDX file at all.
- Timeseries are read per bidding zone and rolled up for a country report, so one read
  serves both levels.
- `--no-timeseries` is removed. Every report reads the climate years; a missing GAMS
  install or GDX file still degrades the same way, with the reason printed.
- The net-load table does the subtraction it promised -- firm, storage and demand
  response, imports, and what is left of the peak -- adds potential VRE energy as a
  share of demand, and a system row summed hour by hour rather than peak by peak.
- A new section decomposes residual demand by the storage duration that could remove
  it, and a new one counts what the build lets a unit do: no ramp limits, availability
  1 everywhere, no unit commitment.
- Carrier figures pair the absolute panel with a normalised one, because six of the
  sixteen countries were a hairline beside Germany. Raw grid identifiers used as table
  headers are defined, with their durations derived from the data.
- `GDX_exchange.read_gdx_parameter_over_files` reads a parameter across many files on
  one container, the way the write path already does. Reading a build's 245 per-year
  files takes seconds rather than minutes; `read_gdx_parameter` builds a container per
  call and should not be called in a loop.
- The map assets moved to `tools/maps/`, and `ATTRIBUTION.md` moved to the repository
  root, where it now covers the repository's other data sources too.
  `prepare_zone_geometry.py` no longer writes it.
- The map assets carry the NationalTrends2026 zones: five in Norway, three in Italy,
  Czechia, Ireland, and Northern Ireland inside `UK00`. The zone table moved from the
  TYNDP 2020 transfer workbook into `prepare_zone_geometry.py`, and a test holds it to
  `config_NT2026-ERA5-1980-2025.ini`.
- `input_data_summary.py` at 30 zones: the net-load figure's title clears its first row,
  and a name on the transfer map that would cover another zone's dot goes left of its own.
- `input_data_summary.py`: an energy budget no unit charges (`nonRES`, `DRdaily`) is not
  electricity storage; NationalTrends2026 reported 155,313 GWh of it instead of 1,318.
- `input_data_summary.py` also writes `report.html`, one file on the docs' look that opens
  anywhere: a graphical abstract, key numbers and findings per chapter, and interactive
  figures (hover, legend, views, export) with their numbers folded under them. It holds
  countries and bidding zones both; the reader switches and picks areas. The tool no
  longer needs matplotlib, which left `environment.yml`; plotly.js is kept in
  `tools/summaries/page/`.
- `input_data_summary.py`: an Electric vehicles chapter (energy, charging, fleet
  batteries, a check that the chargers can serve the cars); fixed EV charging is in
  electricity demand, the fleets' chargers stay consumers. Not summarized sets the
  build's unit capacity, corridors and demand against what the chapters show.
- `input_data_summary.py` is the call site of the package `tools/summaries/`, which
  holds its code in parts a summary of results can share. Same name, arguments and report.
- `tools/build_results_summary.py` reads a run as `report.html`, `report.md` and
  `digest.json` in `results/<tag>/summary/`: the run's checks, then a map and figures a
  chapter for the carriers, hydro, electric vehicles and fuel with its CO2, by bidding
  zone, by day and by hour. Two to four runs, or results from elsewhere written as a
  digest, make one page with `--name`. [docs/results-summary.html](docs/results-summary.html)
- `GDX_exchange.values_over_t`: a parameter's records as a row per t label of a given
  range, a missing hour 0. The summary and `forecast_branch_energy.py` read through it,
  filled to `scheduleInit.gms`'s `dataLength`; both run three to four times faster.
  The range is `timeseries_helpers.t_range`, which the build's own labels come from.
- `tools/forecast_branch_energy.py`: each forecast branch's energy over its own
  length against the climate years, and the per-hour quantile that gives a stated
  energy.
- `tools/check_marginal_costs.py`: the unit types of a built folder that share a
  marginal cost.
- `tools/input_data_summary.py` knows carbon capture fuel grids, hydrogen storage,
  import units and solar thermal power. A grid that holds energy no unit draws from,
  an EV fleet's battery, is demand, and what fills it a consumer.
- `check_marginal_costs.py` and `input_data_summary.py` read a unit burning two fuels
  in a fixed ratio (`cb` on an input): costed on the mix, listed under its main fuel.
- `tools/check_hydro_sources.py`: whether a hydro fleet, its inflow and its limits fit
  each other, read from source files before a build.
- `copernicusAPI/query-pecd.py` fetches PECD 4.2 hydro inflow, and a climate model's
  projection with `--model`.
- `copernicusAPI/query-pecd.py --version`, a file version other than `fv1`;
  `copernicusAPI/temperature-file.py` joins the temperature downloads into one file.

### Running the model

- `%init_file%` command line parameter, for switching between schedule and invest.
- changes_loop.inc removed: it only limited the minimum-generation user constraints,
  which are gone.
- scheduleInit.gms: the `interpolateStepChange` circulation rules are removed.
- `run_model.py` spells the runner's output switch as the Backbone checkout has it,
  `--output_dir` or the older `--output-dir`.
- environment.yml: added matplotlib.
- environment.yml: conda-forge instead of Anaconda's `defaults`, and OpenBLAS pinned
  (`libblas=*=*openblas`). With MKL, an interpreter started by path died in numpy or
  matplotlib with 0xC06D007F and no traceback.
- README: installs with Miniforge; an environment from Anaconda's channels is
  recreated rather than updated.
- environment.yml: pytest below 9.1. pytest 9.1.1 errors 16 tests in setup, every
  one a class-scoped fixture defined inside its test class.
- Toolbox wrapper import fixed by moving the CLI arg parser to `src/utils.py`.
- README: a "Tool assisted running" section for automating builds and runs. The
  environment and GAMS setup are not repeated from the parent Backbone checkout,
  and machine-specific commands belong in a gitignored `local-setup.txt`.
- `run_model.py`: one run, through the parent checkout's `scripts/run_backbone.py`.
  Each run gets its own `results/<tag>/`, and an advisory lock stops a second run
  against an input folder already in use.
- `run_model.py` takes the built input folder (`run_model.py <input folder>`)
  instead of a scenario name, and `--input-dir` is gone. `--list` lists built folders
  and which config wrote each; the default tag is `<folder>-<year>-<days>d`.
- `docs/running-the-model.html`: how a built folder becomes a solved model.
- `mod-simplify-NEBB/`: a mod that takes 15-20 % less time, with results close to a
  run without it.
  [docs/mod-simplifying-NEBB.html](docs/mod-simplifying-NEBB.html)
- `run_model.py --tracker` and `mod-storage-tracker/`: a year as a plan in one coarse
  solve and the rolling run held to its weekly storage levels.
  [docs/mod-storage-tracker.html](docs/mod-storage-tracker.html)
- `1_options.gms`: `threads = 1`, was -1, for schedule runs. CPLEX raced LP
  algorithms on seven threads and dual simplex, which uses one, won every solve;
  one thread does the same work faster and leaves the other cores to parallel
  runs. An investment run takes more with `--threads`.
- `docs/running-the-model.html`: schedule and investment runs side by side; the
  threads, parallel and pinning rules are for schedule runs.
- `run_model.py --cpus <list>` holds a run on those processors, through the
  parent's `run_backbone.py --cpus`; `--threads <n>` sets one run's solver threads,
  and a run on another `--init_file` without it gets a note.
  [docs/running-the-model.html](docs/running-the-model.html#performance-cores-an-optional-safeguard)
- One solver thread for investment runs too, as the parent checkout measured;
  `run_model.py` no longer points another `--init_file` at `--threads -1`.
- run-*.cmd: the comment claiming unique `scrdir` makes parallel runs safe was
  wrong. Runs sharing an input folder corrupt each other silently; run them one
  at a time.
- README: `--forecasts` takes 1 or 3, not 1/2/4, and defaults to 3. The old list
  counted the realized branch; `changes.inc` counts only the forecasts beside it.
  The Spine Toolbox Backbone item passed 4 and now passes 3.
- `bb_horizon_weeks` config key sets the schedule horizon, default 52 weeks (was a
  fixed 65); it also sizes the `t` set.
  [docs/running-the-model.html](docs/running-the-model.html#horizon-and-horizon-discount)
- `bb_t_jump` config key: hours a solve realizes, default 24. 168 solves a week at a
  time, steps laid out from it; a run models whole jumps (364 of 365 days).
  [docs/running-the-model.html](docs/running-the-model.html#a-day-or-a-week-a-solve)
- `bb_penalty` config key: the dummies' base penalty, Backbone's `--penalty`,
  written into `changes.inc`; unset keeps Backbone's 1e4.
  [docs/running-the-model.html](docs/running-the-model.html#the-penalty-of-a-dummy)
- scheduleInit.gms: horizon discount, weight 1 for four days then a linear fall to
  0.95 at the horizon end. A solver control: 5-8% fewer iterations. Needs a
  Backbone with the horizon discount (`horizonDiscount*` mSettings).
- scheduleInit.gms: 27 hourly steps, then 3-hourly to step 54 and 6-hourly to 168.
  Ending the 3-hourly block at 51 left 117 steps for the 6-hourly one, and Backbone
  aborted every run.
- A changed file in `src_files/GAMS_files` is copied into the built folder by the
  next build, without a full rerun. Before, only a full rerun copied them.
- scheduleInit.gms: hydro inflow and storage-limit forecast improvement is set in
  `p_node_timeseries`, so `warnings.log` no longer carries Backbone's
  `p_gn_improveForecastNew` deprecation note. Results unchanged.
- scheduleInit.gms: forecast improvement is 5 days, 7 for demand and 14 for hydro
  inflow (was 10, 4 for wind and solar, 28 for inflow). Branch lengths are written
  as `forecastLength`, which needs a Backbone with per-branch end methods and lengths.
- changes.inc: forecast branches read the realized hydro storage limits, except a
  10 % higher floor in f02 (15 % for the FR00 and ES00 reservoirs) and a 10 % lower ceiling in
  f03 (f02 was 10 % narrower and f03 10 % wider). `--forecasts` takes any count up
  to the branches built.

### Documentation

- The pages in `docs/` are HTML on one shared stylesheet and script, each checked against
  the code; open `docs/index.html`, or on GitHub [docs/README.md](docs/README.md), which
  opens them through htmlpreview. A page keeps its name with `.html`, and its section links.
- Start a run in July or August, not during or near the snowmelt: a window from summer to
  summer holds the winter whole. [docs/timeseries.html](docs/timeseries.html#set-bb-timeseries-start)
- `docs/hydro.md` is gone with the MAF2019 hydro: [docs/hydro-pecd42.html](docs/hydro-pecd42.html)
  holds what every hydro source shares. Wind and solar are documented on PECD 4.2 alone.
- Two more traps of changing a workbook: one saved by a script, and a formula that sums a
  sheet holding several options. [docs/source-workbook-conventions.html](docs/source-workbook-conventions.html#changing-a-workbook)
- A machine's own notes are `local-setup-nebb.txt`, from a template in git; `local-setup.txt`
  is the Backbone checkout's file alone. [README.md](README.md#scripts-and-assistants)
- Accounts and API keys in one place: which client needs one, where a key goes, and that a
  copy of the folder carries it. [README.md](README.md#accounts-and-keys)
