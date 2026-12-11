import sys
import re
import math
import shutil
import time
from pathlib import Path
from datetime import datetime, timedelta
from itertools import product

import src.infrastructure.config_reader as config_reader
from src import build_info
from src.infrastructure.cache_manager import CacheManager
from src.infrastructure.logger import ACCEPTED_WARNINGS_FILE, IterationLogger, read_accepted_warnings
from src.source_data.source_data_contributions import apply_contributions, combine_contributions
from src.source_data.source_data_inputs import SourceDataPipelineInputs
from src.source_data.source_data_pipeline import SourceDataPipeline
from src.timeseries.timeseries_helpers import timeseries_folder
from src.timeseries.timeseries_inputs import TimeseriesPipelineInputs
from src.timeseries.timeseries_pipeline import TimeseriesPipeline
from src.bb_excel.bb_excel_inputs import BBExcelInputs
from src.bb_excel.bb_excel_pipeline import BBExcelPipeline
from src.timeseries import climate_sources
from src.utils import ask_yes_no, parse_sys_args, force_utf8_output
import download_timeseries

#: Project root -- this file's own directory. Output folders are created here by
#: default rather than in the working directory, so the same command produces
#: the same output wherever it is run from.
_REPO_ROOT = Path(__file__).resolve().parent


def partial_banner(causes: list[str]) -> list[str]:
    """The lines that open summary.log for a build that survived a variant problem.

    Empty for a clean build. A build with a variant problem warns, falls back and
    carries on, so everything after the first fault may be a consequence of it --
    which is why the banner comes before anything else in the log.
    """
    if not causes:
        return []
    return [
        f"PARTIAL BUILD: {len(causes)} variant problem(s) were warned about, and the "
        f"build fell back and carried on:",
        *(f"  - {cause}" for cause in causes),
        "Later warnings in this log may follow from these, so fix these first.",
        "-" * 89,
    ]


def _copernicus_folders_ready(input_folder: Path, config_file: Path, config: dict,
                              download: bool) -> bool:
    """Whether every Copernicus folder of the registry that the build reads is complete here.

    A folder that lacks years is downloaded after a yes, or at once with --download.
    The question waits a minute, and no answer is a no; without a terminal to ask on,
    nothing is downloaded. A no stops the build: it is usually a typo to fix, and a
    build without its weather is not one to run. See docs/climate-sources.html.
    """
    needs = [need for need in climate_sources.folder_needs(input_folder, config) if need.missing]
    if not needs:
        return True
    command = f"python download_timeseries.py {input_folder} {config_file.name}"
    print(f"\nThe build reads {len(needs)} Copernicus folder(s) that this machine lacks in full:")
    for line in download_timeseries.describe(needs):
        print(f"  {line}")
    if not download:
        answer = ask_yes_no(f"Download them now, about ten minutes a folder?", timeout=60)
        if not answer:
            reason = ("There is no terminal to ask on, so nothing is downloaded"
                      if answer is None else "Not downloaded")
            print(f"{reason}, and the build stops here. Download them with\n    {command}\n"
                  f"or build with --download.")
            return False
    return download_timeseries.download(needs, input_folder) == 0


def main(input_folder: Path, config_file: Path, output_root: Path | None = None,
         variant: str | None = None, download: bool = False):
    """Build Backbone input data for every scenario the config declares.

    variant:
        One build of the config's `variants` to build, or None for every build.
        An unknown name raises, listing the builds there are.

    download:
        Download any Copernicus folder the build reads and this machine lacks
        without asking first. Without it the build asks, and stops at a no.

    output_root:
        Where the per-scenario output folders are created. Defaults to the
        project root, i.e. beside build_input_data.py. It used to be the working
        directory, which meant the same command run from two places maintained
        two independent caches and two half-built outputs -- and since the cache
        lives inside the output folder, neither knew about the other.
    """
    # --- 1. Prep ---
    output_root = Path(output_root) if output_root is not None else _REPO_ROOT

    # Make log output survive redirection before anything logs. On Windows a
    # redirected stream falls back to the locale encoding, and the status
    # prefixes are non-ASCII, so `> build.log` used to kill the run on its first
    # line. Called here rather than under __main__ so the Spine Toolbox wrapper
    # gets it too.
    force_utf8_output()

    # Timer to follow the progress
    start_time = time.time()

    # Check versions and other dependencies
    _check_dependencies()

    # Guarantee that input_folder is Path, check it exists
    input_folder = Path(input_folder)
    if not input_folder.exists() or not input_folder.is_dir():
        print(f"Could not find directory {input_folder.resolve()}, please check spelling")
        return 1  # or: sys.exit(1)

    # Guarantee that config_file is Path, check it exists
    config_file = Path(config_file)
    if not config_file.exists() or not config_file.is_file():
        raise ValueError(f"Could not find file {config_file.resolve()}, please check spelling")

    # Load config file
    config = config_reader.load_config(config_file)



    # Before the logger exists, so an unknown --variant raises, naming the builds.
    builds = config_reader.selected_builds(config, variant)

    # Warnings checked and found to be about correct data: counted, not shown.
    accepted_warnings = read_accepted_warnings(input_folder)

    # The Copernicus folders the build reads and this machine lacks: fetched with
    # the user's yes or --download, and otherwise the build stops before it starts.
    if not _copernicus_folders_ready(input_folder, config_file, config, download):
        return 1



    # --- 2. The (scenario, year, build) loop ---

    for scenario, year, build in product(config['scenarios'], config['scenario_years'], builds):


        # --- 2.1. Preparations ---
        # Create per-iteration logger: resets warning log and elapsed-time clock
        logger = IterationLogger(print_all_elapsed_times=config['print_all_elapsed_times'],
                                 accepted_warnings=accepted_warnings)
        iteration_start_time = time.time()

        # Printing the (scenario, year, build) combination; '' is the build with no suffix
        logger.log_status(", ".join(str(part) for part in (scenario, year, build) if part != ""),
                          section_start_length=70, add_empty_line_before=True)
        # The add_scen_tags row: scenario, year, build, and this build's own name
        scen_tags = config_reader.scenario_tags(scenario, year, build)

        # Print date and time
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.log_status(f"Run timestamp: {now_str}", level="none")

        # Build output folder_name, check existence
        folder_name = config_reader.output_folder_name(
            config['output_folder_prefix'], scenario, year, build
        )
        output_folder = output_root / folder_name
        output_folder.mkdir(parents=True, exist_ok=True)
        logger.log_status(f"Using output folder: {output_folder}", level="info")

        # Every iteration, not once per config: the log is written per output
        # folder, and each one has to say it.
        _warn_about_window_length(logger, config)
        _warn_about_long_window(logger, config)


        # --- 2.2. Cache manager ---
        # Initialize cache manager
        cache_manager = CacheManager(input_folder, output_folder, config, logger=logger,
                                     variant=build)

        # Run cache manager to check which parts of code need rerunning
        cache_manager.run()

        # On full rerun, delete root-level output files (inputData.xlsx, GAMS files, logs, etc.)
        # and the timeseries GDX files. Other subdirectories such as cache/ are preserved —
        # cache_manager.run() already cleaned those.
        if cache_manager.full_rerun:
            output_path = Path(output_folder)

            # glob("*") + is_file() matches only direct children, not files inside subdirectories
            files = list(output_path.glob("*"))
            files = [f for f in files if f.is_file()]
            files += [f for f in timeseries_folder(output_path).glob("*") if f.is_file()]

            if files:
                locked_file = None
                for f in files:
                    try:
                        f.unlink(missing_ok=True)
                    except PermissionError:
                        locked_file = f
                        break
                if locked_file:
                    logger.log_status(
                        f"Cannot delete '{locked_file.name}' — it is open in another program. "
                        f"Please close it and rerun the code.",
                        level="error"
                    )
                    continue
                logger.log_status(f"Cleared {len(files)} output files from {output_folder}.",
                           level="info", add_empty_line_before=True)

        # --- 2.3. Input data phase ---
        # Initialize source data pipeline
        source_data_pipeline = SourceDataPipeline(SourceDataPipelineInputs(
            config=config,
            input_folder=input_folder,
            scenario=scenario,
            scenario_year=year,
            variant=build,
            country_codes=config['country_codes'],
            logger=logger,
        ))

        # Run if needed
        error_count_before_source_excel = logger.error_count
        if cache_manager.reimport_source_excels:
            logger.log_status("Processing source Excel files.",
                       level="run", add_empty_line_before=True, section_start_length=55)
            source_data_pipeline.run()
            # Kept with the cache, so a later run that skips this phase still
            # opens its log with the banner: the build is as partial as it was.
            partial_causes = source_data_pipeline.partial_causes
            cache_manager.merge_dict_to_cache({"partial_causes": partial_causes},
                                              "general_flags.json")
        else:
            logger.log_status("Skipping source excel processing.", level="skip")
            partial_causes = cache_manager.load_dict_from_cache(
                "general_flags.json").get("partial_causes", [])
        source_excel_run_successfully = (logger.error_count == error_count_before_source_excel)


        # --- 2.4. Timeseries processing phase ---
        # Run timeseries or load cached results
        error_count_before_ts = logger.error_count
        if cache_manager.needs_timeseries_run:
            logger.log_status(
                "Starting timeseries processing phase",
                level="run",
                add_empty_line_before=True, section_start_length=55
            )

            ts_pipeline = TimeseriesPipeline(TimeseriesPipelineInputs(
                config=config,
                input_folder=input_folder,
                output_folder=output_folder,
                cache_manager=cache_manager,
                source_data_pipeline=source_data_pipeline,
                logger=logger,
                scenario_year=year,
            ))
            ts_contributions = ts_pipeline.run()
        else:
            logger.log_status(
                "Timeseries results are up-to-date. Loading from cache.",
                level="skip"
            )
            ts_contributions = combine_contributions(
                list(cache_manager.load_processor_frames().values()), logger
            )
        timeseries_run_successfully = (logger.error_count == error_count_before_ts)

        # What the timeseries phase had to say about the source data tables goes
        # into them here, once, before anything reads them. Not inside
        # SourceDataPipeline.run(): the frames it builds are what the processors
        # *read*, and folding their own output back in before they run would feed
        # them their own answers.
        #
        # Guarded on the one reader there is. rebuild_bb_excel implies both
        # reimport_source_excels and needs_timeseries_run (CacheManager.run), so
        # inside the guard both phases have actually run and there are real tables
        # to merge into. Unguarded, a fully warm run merges into an empty
        # df_nodedata -- merge_contribution takes the contribution whole when the
        # source is empty -- and leaves SourceDataPipeline holding a three-column
        # table that states something false about the model. Nothing reads it
        # today, which is exactly why it would go unnoticed.
        if cache_manager.rebuild_bb_excel:
            apply_contributions(source_data_pipeline, ts_contributions, logger)

        # --- 2.5. Backbone Input Excel building phase ---

        # Checking if this step is needed or not
        if cache_manager.rebuild_bb_excel:
            logger.log_status("Building Backbone input Excel", level="run", section_start_length=45, add_empty_line_before=True)

            excel_context = BBExcelInputs(
                input_folder=input_folder,
                output_folder=output_folder,
                scen_tags=scen_tags,
                config=config,
                cache_manager=cache_manager,
                logger=logger,
                source_data=source_data_pipeline,
            )

            builder = BBExcelPipeline(excel_context)
            builder.run()
            bb_excel_succesfully_built = builder.bb_excel_succesfully_built

        else:
            logger.log_status("Backbone input excel is up-to-date. Skipping build phase.", level="skip")
            # Flagging bb excel succesfully built to pass checks at the end
            bb_excel_succesfully_built = True

        # Update the general flag for succesfull BB excel building
        status_dict = {
            "bb_excel_succesfully_built": bb_excel_succesfully_built,
            "source_excel_run_successfully": source_excel_run_successfully,
            "timeseries_run_successfully": timeseries_run_successfully,
        }
        cache_manager.merge_dict_to_cache(status_dict, "general_flags.json")

        # --- 2.6. Finalizing ---

        logger.log_status("Finalizing", level="run", section_start_length=55, add_empty_line_before=True)

        # Copying GAMS files on a full rerun, or when a template in GAMS_files changed
        if cache_manager.recopy_gams_files:
            gams_src_folder = input_folder / "GAMS_files"
            if not gams_src_folder.exists():
                logger.log_status(f"GAMS source folder not found: {gams_src_folder}", level="warn")
            else:
                copied = 0
                for file in gams_src_folder.glob("*.*"):
                    content = file.read_text(encoding="utf-8")
                    content = _patch_gams_file_content(file.name, content, config)
                    (output_folder / file.name).write_text(content, encoding="utf-8")
                    copied += 1
                if not copied:
                    logger.log_status(f"No GAMS files found to copy in {gams_src_folder}", level="warn")
                else:
                    logger.log_status(f"Copied {copied} GAMS files to {output_folder}", level="info")
                    _log_gams_settings(logger, _derive_gams_settings(config))

        # Flagging the run successful and writing the flag status
        # workflow_run_successfully is False if any error-level message was logged.
        # Source/timeseries failures trigger a full rerun next time; BB excel failure
        # triggers only a BB excel rebuild (already reported above at line 201).
        if not source_excel_run_successfully:
            logger.log_status(
                "Source excel phase had errors — a full rerun will be triggered on next run.",
                level="error"
            )
        if not timeseries_run_successfully:
            logger.log_status(
                "Timeseries phase had errors — a full rerun will be triggered on next run.",
                level="error"
            )
        if not bb_excel_succesfully_built:
            logger.log_status("Backbone input excel building failed — rerun the code.",
                level="error"
            )

        status_dict = {"workflow_run_successfully": not logger.has_errors}
        cache_manager.merge_dict_to_cache(status_dict, "general_flags.json")

        # The folder's own record, for the scripts that read it: what built it, and
        # the settings its data follows, such as the day its first hour is.
        build_info.write(output_folder, config, config_file, scenario, year, build,
                         now_str, not logger.has_errors, partial_causes)

        if logger.accepted_count:
            logger.log_status(f"{logger.accepted_count} warning(s) accepted in "
                              f"{ACCEPTED_WARNINGS_FILE}, not shown.", level="info")

        # Printing elapsed time (per iteration)
        minutes, seconds = logger.elapsed_time(iteration_start_time)
        partial_note = (f" PARTIAL: {len(partial_causes)} variant problem(s), listed at the "
                        f"top of summary.log." if partial_causes else "")
        logger.log_status(f"Completed in {minutes} min {seconds} sec.{partial_note}",
                          level="done", add_empty_line_before=True)

        # Cumulative time (console only, not in log)
        cum_minutes, cum_seconds = logger.elapsed_time(start_time)
        print(f"  (Cumulative time: {cum_minutes} min {cum_seconds} sec)")

        # Repeat collected warnings and errors at the end for visibility
        warnings = logger.warnings
        if warnings:
            logger.log_status("Warnings and errors summary",
                       level="none",
                       add_empty_line_before=True,
                       section_start_length=55)
            # Repeated whole, however many lines. The summary exists so nobody has
            # to scroll back through a build to find what needs acting on, and a
            # warning that names its offenders is doing exactly that job -- cutting
            # it here would leave the digest saying only that a problem exists.
            for w in warnings:
                logger.messages.append(w)
                print(w)

        # Define log path
        log_path = output_folder / "summary.log"
        logger.log_status(f"Writing the log to {log_path}", level="none", add_empty_line_before=True)

        # If previous log exist, add its contents to a "Previous logs" section
        if log_path.exists():
            logger.log_status("Previous logs found and added to current log", level="info")
            # Straight into the message list rather than through log_status: this
            # is a separator inside the file, and printing it would announce on
            # screen that a file is about to be concatenated.
            logger.messages.append("\n---     Previous logs " + "-" * 68)
            with open(log_path, "r", encoding="utf-8") as f:
                previous_logs = f.read().splitlines()
            logger.messages.extend(previous_logs)

        # Write final merged log, a partial build's banner first
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write("\n".join(partial_banner(partial_causes) + logger.messages))





def _check_dependencies():
    """
    Verifies required dependencies.
        - Python >= 3.12
        - pandas >= 2.2
        - pyarrow
        - tqdm
        - gams.transfer importable
        - gams executable accessible in PATH

    Raises RuntimeError if any requirement is not met.
    """
    import importlib

    errors = []

    # Check Python version
    py_major, py_minor = sys.version_info[:2]
    if (py_major, py_minor) < (3, 12):
        errors.append(f"Python {py_major}.{py_minor} detected (requires ≥3.12), see readme.md how to install/update the environment.")

    # Check pandas version
    try:
        import pandas as pd
        pd_major, pd_minor = map(int, pd.__version__.split('.')[:2])
        if (pd_major, pd_minor) < (2, 2):
            errors.append(f"pandas {pd_major}.{pd_minor} detected (requires ≥2.2)")
    except ImportError:
        errors.append("pandas not installed, see readme.md how to install/update the environment.")  

    # Check pyarrow availability
    try:
        importlib.import_module("pyarrow")
    except ImportError:
        errors.append("pyarrow not installed, see readme.md how to install/update the environment.")

    # Check tqdm availability
    try:
        importlib.import_module("tqdm")
    except ImportError:
        errors.append("tqdm not installed, see readme.md how to install/update the environment.")

    # Check gams.transfer importability
    try:
        importlib.import_module("gams.transfer")
    except ImportError:
        errors.append("gams.transfer not importable (GAMS Python API missing), see readme.md how to install/update the environment.")

    # Check gams executable availability in PATH
    gams_exec = shutil.which("gams") or shutil.which("gams.exe")
    if gams_exec is None:
        errors.append("GAMS not found in PATH")

    # Final decision
    if errors:
        msg = "Dependency check failed:\n  - " + "\n  - ".join(errors)
        raise RuntimeError(msg)




#: How far a climate window may be from a whole number of calendar years before
#: the build warns. Leap days make a whole-year window 365*n plus 0..ceil(n/4)
#: days, so the tolerance is counted against the real calendar, not against 365.
_WINDOW_TOLERANCE_DAYS = 3


def _window_year_offsets(config: dict) -> tuple[int, dict[int, int]]:
    """The whole number of years nearest the window, and each climate year's miss.

    Returns ``(n, {climate_year: days - calendar days in n years})`` for every
    climate year that can start a complete window -- the same years the
    timeseries phase builds. Positive means the window runs past the anniversary
    of its start, negative that it stops short of it.

    Per climate year because the answer differs by one day between them:
    ``365*5`` from 01-01 is one day short of five years that contain one leap
    day, and two short of five that contain two.
    """
    days = config["bb_timeseries_length"]
    mm, dd = (int(part) for part in config["bb_timeseries_start"].split("-"))
    data_end = datetime(config["end_year"], 12, 31)
    n = max(1, round(days / 365.2425))

    offsets = {}
    for year in range(config["start_year"], config["end_year"] + 1):
        try:
            start = datetime(year, mm, dd)
        except ValueError:
            continue  # 02-29 in a common year starts no window, as in config_reader
        if start + timedelta(days=days - 1) > data_end:
            continue
        try:
            anniversary = datetime(year + n, mm, dd)
        except ValueError:
            anniversary = datetime(year + n, 3, 1)
        offsets[year] = days - (anniversary - start).days
    return n, offsets


def _warn_about_window_length(logger, config: dict) -> None:
    """Warn when the climate window is not a whole number of years.

    Backbone circulates the data: once the look-ahead passes dataLength it
    continues from t000001 of the same window. A whole number of years puts that
    join on the date the window started, so the season carries on across it.
    Anything else joins two different seasons -- an 800-day window from 01-01
    goes from 10 March straight back to 1 January -- and nothing in the model
    can notice.

    Whether a run meets the join depends on its length, which the build cannot
    see (%modelledDays% is set per run), so the warning says where the limit is
    instead: the window minus the horizon.
    """
    n, offsets = _window_year_offsets(config)
    if not offsets or all(abs(o) <= _WINDOW_TOLERANCE_DAYS for o in offsets.values()):
        return

    days = config["bb_timeseries_length"]
    first_year = min(offsets)
    mm, dd = (int(part) for part in config["bb_timeseries_start"].split("-"))
    start = datetime(first_year, mm, dd)
    last = start + timedelta(days=days - 1)

    whole = [days - o for o in offsets.values()]
    span = (f"{min(whole)}" if min(whole) == max(whole)
            else f"{min(whole)}-{max(whole)}")
    # The length most climate years call a whole number of years; any of them is
    # within the tolerance of the others, so one suggestion is enough.
    typical = max(sorted(set(whole)), key=whole.count)
    extra = typical - 365 * n
    suggestion = ("365" if n == 1 else f"365*{n}") + (f"+{extra}" if extra else "")

    horizon_days = config["bb_horizon_weeks"] * 7
    reach = days - horizon_days
    if reach > 0:
        consequence = (
            f"Runs of up to {reach} modelled days never reach it ({days} days minus "
            f"the {horizon_days}-day horizon); every longer run does. Use {suggestion}, "
            f"or keep every run inside that limit."
        )
    else:
        consequence = (
            f"The {horizon_days}-day horizon is longer than the window, so every solve "
            f"reaches it. Use {suggestion}."
        )

    logger.log_status(
        f"bb_timeseries_length = {days} days is not a whole number of years: "
        f"{n} year(s) from {config['bb_timeseries_start']} is {span} "
        f"days. Backbone circulates the data, so after the window's last day "
        f"({last:%d %b}) the look-ahead carries on from its first ({start:%d %b}) and "
        f"joins two different seasons. {consequence}",
        level="warn",
    )


#: The longest climate window the build takes without warning: five calendar
#: years, including both leap days five years can hold.
_LONGEST_QUIET_WINDOW_DAYS = 365 * 5 + 2


def _warn_about_long_window(logger, config: dict) -> None:
    """Warn when the climate window is longer than five years.

    A window that long exists to be run as one multi-year run, and Backbone does
    not manage that today: multi-year runs slow sharply between three and five
    years, and beyond five they do not finish. Nothing else in the build or in
    Backbone says so, and the first symptom would be a run that never ends.
    """
    # ---------------------------------------------------------------------
    # DEVELOPERS: this limit also keeps the forecast branches honest, and it
    # must not be raised or removed on solve time alone.
    #
    # calculate_climatological_forecasts builds its branches from the spread
    # across the climate windows themselves, and windows longer than a year overlap: in 1980-2025
    # a window of N years leaves 47 - N of them. Twenty years leaves 27, and
    # the whole 46 years leaves one -- every forecast branch is then the realized series
    # itself, perfect foresight labelled as a forecast, and nothing fails.
    #
    # Before lifting this warning, give long windows another source of
    # statistics there. See "Weak spot: long windows" in that docstring.
    # ---------------------------------------------------------------------
    days = config["bb_timeseries_length"]
    if days <= _LONGEST_QUIET_WINDOW_DAYS:
        return

    _, offsets = _window_year_offsets(config)
    logger.log_status(
        f"bb_timeseries_length = {days} days is longer than five years, which Backbone "
        f"cannot run today: multi-year runs slow sharply between three and five years, "
        f"and beyond five they do not finish. The forecast branches thin out as well -- "
        f"they are built from the spread across the climate windows, and this length "
        f"leaves {len(offsets)} of them. Use 365*5 or less.",
        level="warn",
    )


def _derive_gams_settings(config: dict) -> dict:
    """Return the config-derived values that go into the GAMS template files.

    Shared by _patch_gams_file_content, which writes them, and
    _log_gams_settings, which reports them. A summary that recomputed the
    arithmetic would be free to drift away from what was actually written,
    which is worse than no summary at all.

    energy_quantiles and forecast_weights may both be empty: that is a
    deterministic run using f00 alone.
    """
    days = config.get("bb_timeseries_length", 365)
    weeks = config["bb_horizon_weeks"]
    quantiles = config["energy_quantiles"]
    t_jump = config["bb_t_jump"]

    return {
        "days": days,
        "data_length": days * 24,
        "horizon_weeks": weeks,
        "t_horizon": weeks * 7 * 24,
        # What a solve realizes, and the steps scheduleInit.gms lays out from it.
        "t_jump": t_jump,
        "steps": config_reader.schedule_step_blocks(t_jump) + [(168, weeks * 7 * 24)],
        # The t set must reach the end of the last solve's horizon: the window
        # plus one horizon, rounded up to the next thousand.
        "t_max": math.ceil((days * 24 + weeks * 7 * 24) / 1000) * 1000,
        # Floor at f01 so the declared range is never the invalid GAMS "f00 * f00".
        # Backbone filters active f at runtime, so an unused f01 here is harmless.
        "last_f": f"f{max(len(quantiles), 1):02d}",
        # mSettings(mType, 'forecasts') counts the branches *beside* the realization
        # f00: 0 is a deterministic run using f00 alone, and the f set holds
        # forecasts + 1 elements. See mSettings in ../docs/dictionary.md.
        "forecast_number": len(quantiles),
        "weights": config["forecast_weights"],
        # One (symbol, label, value) per p_forecast line: every branch beside the
        # central one states its length, and its end and blend only where they
        # differ from the mSettings defaults scheduleInit.gms sets (cut, no blend).
        "branches": [
            row
            for label, branch in config.get("forecast_branches", {}).items()
            for row in _branch_rows(label, branch)
        ],
        # The dummies' base penalty, or None to leave Backbone's own.
        "penalty": config.get("bb_penalty"),
    }


def _branch_rows(label: str, branch: dict) -> list:
    """The p_forecast(label, symbol) = value lines one forecast branch needs."""
    rows = [("forecastLength", label, branch["length_days"] * 24)]
    end = config_reader.FORECAST_BRANCH_ENDS[branch["end"]]
    if end:
        rows.append(("boundForecastEnds", label, end))
    if branch["blend_days"]:
        rows.append(("centralBlendLength", label, branch["blend_days"] * 24))
    return rows


def _patch_gams_file_content(filename: str, content: str, config: dict) -> str:
    """Return content with config-derived substitutions for known GAMS template files."""
    settings = _derive_gams_settings(config)

    if filename == "scheduleInit.gms":
        content = re.sub(
            r"(mSettings\('schedule', 't_horizon'\) = 24\*7\*)\d+",
            rf"\g<1>{settings['horizon_weeks']}",
            content,
        )

        content = re.sub(
            r"(mSettings\('schedule', 't_jump'\) = )\d+;",
            rf"\g<1>{settings['t_jump']};",
            content,
        )

        content = content.replace(
            "mSettings('schedule', 'dataLength') =  8760;",
            f"mSettings('schedule', 'dataLength') =  {settings['data_length']};",
        )

        prob_lines = "".join(
            f"    p_mfProbability('schedule', '{label}') = {weight:g};\n"
            for label, weight in settings["weights"].items()
        )
        content = re.sub(
            r'(    // NOTE: do not edit the lines below[^\n]*\n'
            r'    // unless[^\n]*\n'
            r'    // No restrictions for local versions\.[^\n]*\n)'
            r'(?:    p_mfProbability\([^\n]*\n)+',
            rf'\1{prob_lines}',
            content,
        )

        branch_lines = "".join(
            f"    p_forecast('{label}', '{symbol}') = {value};\n"
            for symbol, label, value in settings["branches"]
        )
        content = re.sub(
            r'(    // NOTE: do not edit the lines below[^\n]*\n'
            r'    // unless[^\n]*\n'
            r'    // No restrictions for local versions\.[^\n]*\n)'
            r'(?:    p_forecast\([^\n]*\n)+',
            rf'\1{branch_lines}',
            content,
        )

    elif filename == "timeAndSamples.inc":
        content = content.replace(
            "t000000 * t020000",
            f"t000000 * t{settings['t_max']:06d}",
        )

        content = re.sub(
            r'(f00 \* )f\d+',
            rf'\g<1>{settings["last_f"]}',
            content,
        )

    elif filename == "changes.inc":
        content = re.sub(
            r'(\$if not set forecasts \$evalglobal forecastNumber )\d+',
            rf'\g<1>{settings["forecast_number"]}',
            content,
        )

        # Active with the config's value, or left a comment for Backbone's own.
        penalty = settings["penalty"]
        line = (f"$if not set penalty $setglobal penalty {penalty:g}" if penalty
                else "* $if not set penalty $setglobal penalty 1e4")
        content = re.sub(
            r'^(?:\* )?\$if not set penalty \$setglobal penalty \S+$',
            line.replace("\\", "\\\\"),
            content,
            flags=re.M,
        )

    return content


def _log_gams_settings(logger, settings: dict) -> None:
    """Report the config-derived values just written into the GAMS files.

    Each row names the GAMS symbol it wrote, so a value can be checked against
    the file it came from. Four labels next to a forecastNumber of three is not
    a typo -- see _derive_gams_settings.
    """
    if settings["weights"]:
        probabilities = ", ".join(
            f"{label} {weight:g}" for label, weight in settings["weights"].items()
        )
    else:
        probabilities = "none (deterministic)"

    by_label = {}
    for symbol, label, value in settings["branches"]:
        by_label.setdefault(label, []).append(f"{symbol} {value}")
    branches = "; ".join(
        f"{label} {', '.join(parts)}" for label, parts in by_label.items()
    ) or "none beside the central one"

    jump = settings["t_jump"]
    solves = {24: "a day a solve", 168: "a week a solve"}.get(jump, f"{jump // 24} days a solve")
    steps = ", ".join(f"{length} h to {last}" for length, last in settings["steps"])

    logger.log_status("GAMS settings written:", level="none")
    for symbol, value in (
        ("t_jump", f"{jump} h ({solves}); steps {steps}"),
        ("t_horizon", f"{settings['t_horizon']} h ({settings['horizon_weeks']} weeks)"),
        ("dataLength", f"{settings['data_length']} h ({settings['days']} days)"),
        ("t", f"t000000 * t{settings['t_max']:06d}"),
        ("f", f"f00 * {settings['last_f']} "
              f"(forecastNumber {settings['forecast_number']} = branches beside f00)"),
        ("p_mfProbability", probabilities),
        ("p_forecast", branches),
        ("penalty", f"{settings['penalty']:g} (bb_penalty)" if settings["penalty"]
                    else "Backbone's own, 1e4"),
    ):
        logger.log_status(f"   {symbol:<15} {value}", level="none")



if __name__ == "__main__":
    # Parse CLI arguments
    input_folder, config_file, variant, download = parse_sys_args(with_variant=True,
                                                                  with_download=True)
    print(f"\nLaunching pipelines defined in: {config_file}")
    main(input_folder, config_file, variant=variant, download=download)
