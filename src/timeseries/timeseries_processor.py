"""
Timeseries processor runner -- dynamic loading and execution of individual processors.

The glue between the orchestrating ``TimeseriesPipeline`` and the processor
classes in ``src/timeseries/processors/``. ``ProcessorRunner`` loads a processor
by name, injects a standard set of kwargs, calls ``run_processor()``, validates
the returned DataFrame, and writes GDX output files.

The processor contract
----------------------
``run_processor()`` returns a :class:`ProcessorOutput` whose ``main_result`` is
a **long-format** frame with exactly:

    bb_parameter_dimensions (excluding 't' and 'f')  +  ['time', 'value']

So ``['grid', 'node', 'f', 't']`` means the processor returns
``['grid', 'node', 'time', 'value']`` -- nothing more, nothing less, with
datetime in ``time``. The runner supplies ``t`` and ``f``:
``split_timeseries_to_climate_windows`` labels ``t`` and inserts ``f00`` as the
realized-weather branch, and ``calculate_climatological_forecasts`` computes
f01, f02, ... from those same climate windows: per series, a per-hour quantile
chosen to carry the energy the branch's energy quantile asks for.

Processors cover the full range from the start of ``start_year`` to
``{end_year}-12-31 23:00``, and must not filter to a particular window or
timeseries length -- climate-window slicing belongs entirely to the runner.
Those are the config's climate years, or the years of one window for a
processor that declares ``same_every_year``: its series is written once, for
every climate year to read, and gets no forecast branches.

Validation
----------
``main_result`` is rejected -- logged, and no GDX written for that processor --
when it is not a ``pd.DataFrame``, is empty, does not have exactly the required
columns, has a missing value in any *dimension* column, has a non-numeric
``value`` column, has a ``time`` column that cannot be read as datetime, or
fails the time-axis check.

A missing value in ``value`` is **not** a rejection: it means "no data" and
keeps that meaning to the GDX gate, where ``prepare_values_for_gdx`` is the
single place NaN becomes 0 and counts what it converted. The distinction matters
beyond tidiness -- ``calculate_climatological_forecasts`` takes quantiles that
skip NaN, so filling a gap early makes it count as a genuine zero and biases the
whole climatology downward.

Post-processing applied by ProcessorRunner
------------------------------------------
After the interface is validated: coerce ``time`` to datetime if the processor
did not, categorise the dimension columns for memory and groupby speed, round
``value`` to ``rounding_precision``, and apply ``cutoff_below`` -- small
magnitudes to 0, leaving NaN untouched. A parameter in
``INITIAL_STEP_PARAMETERS`` (``ts_node``) also gets its t000001 rows repeated
as t000000, realized and forecast alike: Backbone reads a storage's starting
state there.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
import importlib.util
import pandas as pd
import src.hash_utils as hash_utils
import src.GDX_exchange as GDX_exchange
import src.source_data.source_data_contributions as source_data_contributions
import src.source_workbook_shape as source_workbook_shape
import src.infrastructure.processor_input_record as processor_input_record
from src.infrastructure.cache_manager import CacheManager
from src.infrastructure.config_reader import (
    branch_energy_days, spec_energy_quantiles, weather_scenario_of,
)
from src.source_data.source_data_pipeline import SourceDataPipeline
from src.timeseries.processors.base_processor import declared_source_data
from src.timeseries.timeseries_helpers import (
    INITIAL_STEP_PARAMETERS,
    add_initial_step,
    climate_years_with_a_window,
    find_incomplete_climate_windows,
    find_time_axis_defects,
    order_timeseries_for_labelling,
    plan_window_years,
    select_declared_columns,
    timeseries_folder,
    update_import_timeseries_inc,
    split_timeseries_to_climate_windows,
    calculate_climatological_forecasts,
)
from src.timeseries.timeseries_results import ProcessorOutput, ProcessorRunResult
from src.utils import summarise
from src.infrastructure.logger import IterationLogger
from typing import Optional


@dataclass
class _Prepared:
    """A processor class, the kwargs it will get, the record of them, and the
    climate years its series is cut into windows for."""
    processor_class: type
    kwargs: dict
    record: dict
    climate_years: list


@dataclass
class ProcessorRunner:
    """
    Executes a single timeseries processor and writes its outputs.

    Loads the processor class from ``src/timeseries/processors/`` -- the module
    file and the class inside it must share the same name -- instantiates it with
    a standardised set of kwargs derived from the config and the enriched
    processor spec, and calls ``run_processor()``.

    Then, from the returned :class:`ProcessorOutput`:

    - Validates and cures ``main_result`` against the contract above.
    - Writes one GDX per climate window, or one for all of them where the
      processor declares ``same_every_year``, and updates ``import_timeseries.inc``.
    - Computes forecast branches when the spec dimensions include both ``f`` and
      ``t`` and at least one grouping dimension.
    - Validates the processor's ``frames`` -- its contributions to the source
      data tables -- and caches them under this spec's name.
    - Records a hash of the processor file, so the next run's cache manager can
      see that the code changed.
    """
    processor_spec: dict
    config: dict
    input_folder: Path
    output_folder: Path
    cache_manager: CacheManager
    source_data_pipeline: SourceDataPipeline
    logger: IterationLogger
    scenario_year: Optional[int] = None

    def _update_processor_hash(self, processor_file: Path, processor_name: str):
        """
        Mark this processor's code as seen at this version.

        Called after every exit from `run`, so that an unchanged processor is not
        rerun next time. The write lives here rather than in CacheManager, which
        only reads hashes: a processor is marked up to date once it has actually
        run, not once someone has asked whether it should.
        """
        hash_value = hash_utils.compute_file_hash(processor_file)
        self.cache_manager.save_processor_hash(processor_name, hash_value)


    def _narrow(self, frame: pd.DataFrame, columns) -> pd.DataFrame:
        """The declared columns of a source frame, as its own object.

        ``columns`` of None means the processor named a table but no columns --
        the older declaration form, and what a processor written elsewhere will
        use -- so it gets the whole frame. Narrowing is what lets the cache tell
        an edit this processor reads from one it does not.

        A copy either way. The pipeline's frames outlive the processor and are
        read again after it returns, by `_report_unknown_dimension_values` and by
        the Excel builder, so handing over a view would let an in-place edit
        reach them. Nothing does that today; nothing has ever stopped it.
        """
        if columns is None:
            return frame.copy()
        return frame[select_declared_columns(frame, columns)].copy()


    def _warn_on_declaration_breaches(
        self, processor_class, values: pd.Series, processor_name: str
    ) -> None:
        """
        Check a processor's own declarations against what it actually produced.

        ``value_range`` and ``value_sign`` are optional class attributes (see
        ``BaseProcessor``), read with ``getattr`` and never required:
        ``ProcessorRunner`` loads a processor by name and imposes no base class,
        so demanding them would break every processor that does not inherit one.

        Breaches are warnings and do not stop the GDX write. A value outside its
        declared range is content, and content can be legitimately surprising; a
        broken time axis is form, and cannot be.
        """
        present = values.dropna()
        if present.empty:
            return
        lowest, highest = float(present.min()), float(present.max())

        declared = getattr(processor_class, "value_range", (None, None))
        try:
            low, high = declared
        except (TypeError, ValueError):
            self.logger.log_status(
                f"Processor '{processor_name}' declares value_range={declared!r}, "
                f"which is not a (minimum, maximum) pair. Ignoring it.",
                level="warn",
            )
            low = high = None

        if low is not None and lowest < low:
            self.logger.log_status(
                f"Processor '{processor_name}' declares values of at least {low} "
                f"but produced {lowest}. Either the data is wrong or the "
                f"declaration is out of date.",
                level="warn",
            )
        if high is not None and highest > high:
            self.logger.log_status(
                f"Processor '{processor_name}' declares values of at most {high} "
                f"but produced {highest}. Either the data is wrong or the "
                f"declaration is out of date.",
                level="warn",
            )

        sign = getattr(processor_class, "value_sign", "any")
        if sign == "non_negative" and lowest < 0:
            self.logger.log_status(
                f"Processor '{processor_name}' declares non-negative values but "
                f"produced {lowest}. Either the data is wrong or the declaration is "
                f"out of date.",
                level="warn",
            )
        elif sign == "non_positive" and highest > 0:
            self.logger.log_status(
                f"Processor '{processor_name}' declares non-positive values but "
                f"produced {highest}. Either the data is wrong or the declaration is "
                f"out of date.",
                level="warn",
            )
        elif sign not in ("any", "non_negative", "non_positive"):
            self.logger.log_status(
                f"Processor '{processor_name}' declares value_sign={sign!r}, which "
                f"is not one of 'any', 'non_negative', 'non_positive'. Ignoring it.",
                level="warn",
            )


    @staticmethod
    def _describe_time_axis_defect(
        report, processor_name: str, ordered_result: pd.DataFrame, group_dims: list
    ) -> str:
        """
        Turn a TimeAxisReport into the message its author needs.

        Someone adding a processor reads this error, not the test suite, so it is
        the whole specification of the rule for most people who hit it: what is
        wrong, where, and -- the part that is not guessable -- why it corrupts
        results rather than merely being untidy.
        """
        prefix = f"Processor '{processor_name}'"
        tail = "No GDX output will be written."

        def group_at(index):
            if index is None or not group_dims:
                return None
            row = ordered_result.iloc[index]
            return tuple(row[d] for d in group_dims)

        if report.n_missing_timestamps:
            return (
                f"{prefix} returned {report.n_missing_timestamps} row(s) with a "
                f"missing timestamp. Every row has to sit at a known hour before "
                f"it can be given a t-label. {tail}"
            )

        if report.n_duplicate_or_finer_than_step:
            return (
                f"{prefix} returned {report.n_duplicate_or_finer_than_step} "
                f"duplicate rows: two or more rows fall on the same hour for the "
                f"same group, either repeated timestamps or data finer than "
                f"hourly. First at {report.first_defect_time} in group "
                f"{group_at(report.first_defect_index)}. This causes incorrect "
                f"t-label assignment. {tail}"
            )

        if report.n_gaps:
            return (
                f"{prefix} has {report.n_gaps} gap(s) in its hourly time axis, "
                f"first at {report.first_defect_time} in group "
                f"{group_at(report.first_defect_index)}. t-labels are assigned by "
                f"row position, so a gap does not leave a hole -- it pulls every "
                f"later hour of that group one label earlier, for the rest of the "
                f"window. {tail}"
            )

        first_lo, first_hi = report.group_first_range
        last_lo, last_hi = report.group_last_range
        return (
            f"{prefix} returned groups that do not cover the same hours: they "
            f"start between {first_lo} and {first_hi}, and end between {last_lo} "
            f"and {last_hi}. Each group may be complete on its own and they still "
            f"disagree about which real hour a given t-label names, for the whole "
            f"window. {tail}"
        )


    def _report_per_hour_quantiles(self, processor_name, energy_quantiles, forecasts) -> None:
        """One line on what the energy quantiles came to, and any target out of reach.

        The range of per-hour quantiles is the reader's check that the branches
        did what the config asked: it shows how far each series had to move from
        the energy quantile to carry its energy.
        """
        per_hour = forecasts.per_hour_quantiles
        parts = []
        for label, p in energy_quantiles.items():
            q = per_hour[label].dropna()
            if len(q):
                parts.append(f"{label} {p:g} -> {q.min():.2f}-{q.max():.2f}")
        if parts:
            self.logger.log_status(
                f"Per-hour quantiles that carry the energy quantiles, over "
                f"{len(per_hour)} series: {'; '.join(parts)}",
                level="info",
            )
        for label, names in forecasts.unreachable.items():
            if names:
                self.logger.log_status(
                    f"Processor '{processor_name}': {len(names)} series cannot carry the "
                    f"energy of {label} ({energy_quantiles[label]:g}) with any per-hour "
                    f"quantile and take the nearest one, 0 or 1: {summarise(names)}. Their "
                    f"{label} is as far from the mean as the climate years allow, but not "
                    f"as far as asked.",
                    level="warn",
                )

    def _report_unknown_dimension_values(
        self, main_result: pd.DataFrame, group_dims: list, frames: dict, processor_name: str
    ) -> None:
        """Name any dimension value the rest of the model has never heard of.

        A processor used to have its dimension values added to the workbook's
        `node`, `grid` and `flow` sheets automatically, which existed to stop
        GAMS aborting on a domain violation when a processor emitted every
        country regardless of the model's topology. Processors filter by
        `country_codes` now, so that safety net was quietly doing nothing -- and
        while it was there, a genuine typo in a node name became a new node in
        the workbook rather than a complaint.

        A warning rather than a refusal, and the GDX is still written: the model
        the user gets is the one their data describes, and a series for a node
        Backbone does not have is inert rather than wrong. What changes is that
        they are told which node, at build time, next to the processor that
        produced it.
        """
        tables = source_workbook_shape.tables_of(self.source_data_pipeline)

        for dimension in source_workbook_shape.DIMENSION_SOURCES:
            if dimension not in group_dims:
                continue

            # A processor that contributes a value is allowed to use it: the two
            # halves are one sentence.
            also_known = [
                value
                for frame in frames.values()
                if dimension in frame.columns
                for value in frame[dimension].dropna()
            ]
            unknown = source_workbook_shape.unknown_dimension_values(
                main_result[dimension], dimension, tables, also_known=also_known
            )
            if unknown:
                self.logger.log_status(
                    f"Processor '{processor_name}' built data for {len(unknown)} "
                    f"'{dimension}' value(s) the source data does not have: "
                    f"{summarise(unknown)}. Backbone will not read those series, "
                    f"because nothing else in the model refers to them. Either the "
                    f"name is misspelled, or the workbooks are missing rows the "
                    f"processor expects.",
                    level="warn",
                )

    def _warn_on_undeclared_reads(
        self, processor_name: str, processor_instance, files: dict | None, input_folder
    ) -> None:
        """Name the files a processor read that its `reads_input_files` does not cover.

        The declaration is a list written by hand beside the code that opens the
        files, and nothing else holds the two together. A file read and not
        declared is watched by nobody: replace it, and the cache serves the series
        built from the old one.

        Only what went through `read_input_csv` and `read_input_excel` is seen. A
        processor that opens files with code of its own, or that is not a
        BaseProcessor at all, is not checked, and one that reads no file is not
        warned about: the check answers for the files it saw, never for silence.
        """
        missing = processor_input_record.undeclared_files(
            files, getattr(processor_instance, "files_read", ())
        )
        if not missing:
            return

        def shown(path: str) -> str:
            # Inside the processor's own folder a name is enough; a file from
            # anywhere else, another drive included, is shown as it was given.
            try:
                relative = os.path.relpath(path, input_folder)
            except ValueError:
                return path
            return path if relative.startswith("..") else relative

        names = summarise(sorted(shown(path) for path in missing))
        if files is None:
            message = (
                f"Processor '{processor_name}' declares no reads_input_files, so it reruns "
                f"every build. It read {names}: name them in reads_input_files, and it "
                f"reruns only when one of them changes."
            )
        else:
            message = (
                f"Processor '{processor_name}' read {len(missing)} file(s) its "
                f"reads_input_files does not name: {names}. A replaced one would go "
                f"unnoticed, and the series built from it would stand. Add them to "
                f"reads_input_files."
            )
        self.logger.log_status(message, level="warn")

    def _abandon(
        self, message: str, *, level: str, processor_file: Path
    ) -> ProcessorRunResult:
        """Report why this processor produced nothing, and return that nothing.

        Every rejection path does the same three things, and getting one of them
        wrong is invisible: a path that forgot the hash update left the processor
        permanently "changed", so every later build re-ran it and failed again.
        One helper means there is one place for all three to be right.
        """
        self.logger.log_status(message, level=level)
        self._update_processor_hash(processor_file, self.processor_spec["name"])
        # Forget what this spec was given, so the next run cannot skip it on the
        # strength of the run before this one. The hash update above says "the
        # code has not changed"; without this, the input record would say "the
        # input has not changed" and together they would skip a processor that
        # is failing.
        self.cache_manager.forget_processor_input_record(self.processor_spec["human_name"])
        return ProcessorRunResult(
            processor_name=self.processor_spec["name"],
            human_name=self.processor_spec["human_name"],
        )

    def _prepare(self):
        """Load the processor class and assemble what it will be given.

        Returns ``(prepared, None)`` or ``(None, (message, level))``. It logs
        nothing: `run` turns a failure into the abandon path that reports it,
        while `input_record` treats one as "cannot tell" and lets the rerun it
        forces produce the message once, where it belongs.

        Shared by both so that what the cache compares is built by the same code
        that hands the processor its input, rather than by a second description
        of it.
        """
        spec = self.processor_spec["spec"]
        processor_name = self.processor_spec["name"]
        human_name = self.processor_spec["human_name"]
        processor_file = Path(self.processor_spec["file"])

        module_spec = importlib.util.spec_from_file_location(processor_name, processor_file)
        if module_spec is None or module_spec.loader is None:
            return None, (
                f"Could not load processor module '{processor_name}' from '{processor_file}'. "
                f"Check that the file exists and that timeseries_specs names it correctly. "
                f"No GDX output will be written.", "warn",
            )
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)

        if not hasattr(module, processor_name):
            return None, (
                f"Processor module '{processor_name}' is missing a class named "
                f"'{processor_name}'. No GDX output will be written.", "warn",
            )

        # Resolved here rather than just before instantiation, because the class
        # carries requires_source_data and that is read before the kwargs are
        # assembled.
        ProcessorClass = getattr(module, processor_name)
        declared_source = declared_source_data(ProcessorClass)

        # The climate years a window is cut for, and the years the processor is
        # asked to cover: the config's, or one window's for a series that is the
        # same every year.
        first_year, last_year = self.config["start_year"], self.config["end_year"]
        window = {"bb_ts_start": self.config["bb_timeseries_start"],
                  "bb_ts_length": self.config["bb_timeseries_length"]}
        climate_years = climate_years_with_a_window(first_year, last_year, **window)
        if getattr(ProcessorClass, "same_every_year", False) and climate_years:
            first_year, last_year = plan_window_years(climate_years, **window)
            climate_years = [first_year]

        # input_folder is pre-joined with the spec's input_sub_folder, so that a
        # processor receives one ready path and needs no knowledge of the base
        # timeseries directory. A mix of folders, {folder: share}, reaches it as
        # folder_mix, each folder joined the same way, and input_folder is its first.
        ts_base = os.path.join(self.input_folder, "timeseries")
        own = spec.get("input_sub_folder") or ""
        mix = ({os.path.join(ts_base, folder): float(share) for folder, share in own.items()}
               if isinstance(own, dict) else None)
        processor_kwargs = {
            "input_folder": next(iter(mix)) if mix else os.path.join(ts_base, own),
            "country_codes": self.config["country_codes"],
            "start_year": first_year,
            "end_year": last_year,
            "scenario_year": self.scenario_year,
            "exclude_nodes": self.config["exclude_nodes"],
            "logger": self.logger,
            **{k: v for k, v in spec.items() if not k.endswith("_sub_folder")},
        }
        # The window's first day, to a processor that turns it into a constant. Handed
        # over only on request, so the record of every other processor stays what it was.
        if getattr(ProcessorClass, "reads_window_start", False):
            processor_kwargs["window_start"] = self.config["bb_timeseries_start"]
        # A weather scenario a scenario year: the one of this build's year.
        if isinstance(spec.get("weather_scenario"), dict):
            processor_kwargs["weather_scenario"] = weather_scenario_of(
                spec, self.scenario_year)
        # Every other folder a spec names, `fill_sub_folder` as `fill_folder` and so
        # on, joined the same way. Handed over only when the spec names one, so the
        # record of every other spec stays what it was.
        more_folders = []
        if mix:
            processor_kwargs["folder_mix"] = mix
            more_folders.extend(list(mix)[1:])
        for key, value in spec.items():
            if key.endswith("_sub_folder") and key != "input_sub_folder" and value:
                folder = os.path.join(ts_base, value)
                processor_kwargs[key[:-len("_sub_folder")] + "_folder"] = folder
                more_folders.append(folder)

        demand_grid = spec.get("demand_grid")
        if demand_grid:
            df_annual_demands = self.source_data_pipeline.df_demanddata
            if "grid" not in df_annual_demands.columns:
                return None, (
                    f"Demand data has not been loaded (df_demanddata has no columns). "
                    f"Cannot run processor '{human_name}'. Re-run to trigger source "
                    f"excel import.", "warn",
                )
            df_filtered = df_annual_demands[
                df_annual_demands["grid"].str.lower() == demand_grid.lower()
            ]
            if df_filtered.empty:
                return None, (
                    f"No demand data found for grid '{demand_grid}'. Skipping processor "
                    f"'{human_name}'.", "warn",
                )
            # demanddata is delivered here rather than by the loop below, under
            # the name df_annual_demands and already filtered to this grid.
            # Popped so the loop does not hand over the unfiltered table as well.
            processor_kwargs["df_annual_demands"] = self._narrow(
                df_filtered, declared_source.pop("demanddata", None)
            )

        # The merged source-data frames the processor declared.
        #
        # SourceDataPipeline.run() is conditional in build_input_data.py, so the
        # object can arrive with every frame still at its empty default. An empty
        # frame means the source excels were skipped this run, not that the user
        # has no data -- so refuse rather than hand over a frame the processor
        # would silently build nothing from. CacheManager forces
        # reimport_source_excels for a declaring processor, making this the
        # backstop for when that wiring is wrong.
        for source_name, columns in declared_source.items():
            frame = getattr(self.source_data_pipeline, f"df_{source_name}", None)
            if frame is None or frame.empty:
                return None, (
                    f"Source data '{source_name}' has not been loaded, which processor "
                    f"'{human_name}' declares it needs. Cannot run it. Re-run to trigger "
                    f"source excel import.", "warn",
                )
            processor_kwargs[f"df_{source_name}"] = self._narrow(frame, columns)

        # What is recorded is what was handed over, not a description of it, so
        # the two cannot disagree -- see processor_input_record.
        record = processor_input_record.build_record(
            frames={name[len("df_"):]: frame
                    for name, frame in processor_kwargs.items()
                    if name.startswith("df_")},
            scalars={name: value for name, value in processor_kwargs.items()
                     if not name.startswith("df_") and name != "logger"},
            files=processor_input_record.file_manifest(
                processor_kwargs["input_folder"],
                getattr(ProcessorClass, "reads_input_files", ()),
                more_folders=tuple(more_folders),
            ),
        )
        return _Prepared(ProcessorClass, processor_kwargs, record, climate_years), None


    def input_record(self) -> dict | None:
        """What this spec would be given if it ran now, or None if that cannot
        be worked out.

        None means rerun: the run will then fail in its own way and say so once.
        Called by TimeseriesPipeline before deciding, which is why it must not
        log -- a message here would be printed for a processor that then runs
        perfectly well.
        """
        prepared, _failure = self._prepare()
        return prepared.record if prepared is not None else None


    def run(self) -> ProcessorRunResult:
        """
        Execute the processor and return all structured outputs.

        Never raises. Every failure -- a module that will not load, a processor
        that throws, output that breaks the contract -- is logged, leaves no GDX
        for this processor, and returns an empty result. The file hash is updated
        on every one of those paths, so a rerun waits for the code to change.

        Returns
        -------
        ProcessorRunResult
            The processor's names, and the contributions it made to the source
            data tables.
        """
        spec = self.processor_spec["spec"]
        processor_name = self.processor_spec["name"]
        human_name = self.processor_spec["human_name"]
        processor_file = Path(self.processor_spec["file"])

        self.logger.log_status(f"{human_name}", section_start_length=45)

        bb_ts_start  = self.config["bb_timeseries_start"]
        bb_ts_length = self.config["bb_timeseries_length"]
        rounding_precision = spec["rounding_precision"]
        cutoff_below = spec["cutoff_below"]
        bb_parameter = spec["bb_parameter"]
        gdx_name_suffix = spec["gdx_name_suffix"]

        prepared, failure = self._prepare()
        if failure is not None:
            return self._abandon(failure[0], level=failure[1], processor_file=processor_file)

        ProcessorClass = prepared.processor_class
        processor_kwargs = prepared.kwargs
        input_record = prepared.record
        # The climate years that can start a complete window inside the data, or
        # the one whose window stands for them all.
        valid_climate_years = prepared.climate_years
        same_every_year = bool(getattr(ProcessorClass, "same_every_year", False))

        # Recorded so the next run's CacheManager can rerun this processor when
        # one of those source files changes: it cannot import processor modules
        # itself, and reading the declaration back from cache is cheaper than
        # teaching it to.
        self.cache_manager.save_processor_requirements(
            processor_name, tuple(declared_source_data(ProcessorClass))
        )

        try:
            processor_instance = ProcessorClass(**processor_kwargs)
            processor_result = processor_instance.run_processor()
        except Exception as e:
            return self._abandon(
                f"Processor '{processor_name}' raised an exception during execution: {e}. "
                f"No GDX output will be written.",
                level="warn", processor_file=processor_file,
            )

        self._warn_on_undeclared_reads(
            processor_name, processor_instance, input_record["files"],
            processor_kwargs["input_folder"],
        )

        main_result = processor_result.main_result

        # --- Validate processor interface ---
        self.logger.log_status(
            f"Validating and curing processor output...",
            level="none",
        )
        if not isinstance(main_result, pd.DataFrame):
            return self._abandon(
                f"Processor '{processor_name}' returned main_result of type "
                f"'{type(main_result).__name__}', expected pd.DataFrame.  "
                f"Check that run_processor() returns a ProcessorOutput.  "
                f"No GDX output will be written.",
                level="error", processor_file=processor_file,
            )
        if main_result.empty:
            # Return rather than fall through, since the message promises no GDX
            # output.
            #
            # At info when the processor set nothing_to_build: it has already said
            # why it built nothing, and the runner cannot tell an emptiness that
            # was ordered -- no unit uses this flow -- from one that is a failure.
            # Warning on both taught a reader to skip the line, which is what the
            # rest of this build's logging exists to avoid.
            return self._abandon(
                f"Processor '{processor_name}' returned an empty DataFrame.  "
                f"No GDX output will be written.",
                level="info" if processor_result.nothing_to_build else "warn",
                processor_file=processor_file,
            )
        expected_dims = [d for d in spec.get("bb_parameter_dimensions") if d not in ('t', 'f')]
        expected_cols = set(expected_dims + ['time', 'value'])
        actual_cols = set(main_result.columns)
        if actual_cols != expected_cols:
            return self._abandon(
                f"Processor '{processor_name}' returned unexpected columns. "
                f"Expected {sorted(expected_cols)}, got {sorted(actual_cols)}. "
                f"No GDX output will be written.",
                level="error", processor_file=processor_file,
            )
        # The time axis is checked further down, once 'time' is datetime and the
        # ordering it needs has been computed. It subsumes the duplicate-row
        # check that belongs here by subject, at a fortieth of the cost.

        # Dimension values become GAMS set elements, so a missing one is not a
        # value problem but a broken key. Caught here, where the message can name
        # the processor, rather than at the GDX gate, which can only name a file.
        for dim in expected_dims:
            if main_result[dim].isna().any():
                n_missing = int(main_result[dim].isna().sum())
                return self._abandon(
                    f"Processor '{processor_name}' returned {n_missing} row(s) with a "
                    f"missing '{dim}' value. Dimension values become GAMS set elements "
                    f"and cannot be blank. No GDX output will be written.",
                    level="error", processor_file=processor_file,
                )

        if not pd.api.types.is_numeric_dtype(main_result["value"]):
            return self._abandon(
                f"Processor '{processor_name}' returned a non-numeric 'value' column "
                f"(dtype {main_result['value'].dtype}). No GDX output will be written.",
                level="error", processor_file=processor_file,
            )

        # --- cure and standardize main results ---
        #
        # Missing 'value' entries are deliberately NOT filled here -- see the
        # Validation section of the module docstring. This is the tempting place
        # to do it and the wrong one.

        # Processors are expected to return datetime already.
        if not pd.api.types.is_datetime64_any_dtype(main_result['time']):
            try:
                main_result['time'] = pd.to_datetime(main_result['time'])
            except (ValueError, TypeError) as e:
                return self._abandon(
                    f"Processor '{processor_name}' returned a 'time' column that is not "
                    f"datetime and could not be converted ({e}). "
                    f"No GDX output will be written.",
                    level="error", processor_file=processor_file,
                )
            self.logger.log_status(
                f"Processor '{processor_name}' returned 'time' as "
                f"{main_result['time'].dtype}; converted to datetime. Processors are "
                f"expected to return datetime directly.",
                level="warn",
            )

        # Categorical dtype for the grouping dimensions: less memory, and faster
        # groupby in everything downstream.
        group_dim_cols = [d for d in spec.get("bb_parameter_dimensions") if d not in ("t", "f")]
        for col in group_dim_cols:
            if col in main_result.columns:
                main_result[col] = main_result[col].astype("category")

        main_result = main_result.round(rounding_precision)

        # Near-zero values to 0, to avoid tiny LP coefficients. The isna() term
        # keeps missing data missing: without it `NaN >= cutoff` is False and
        # every gap would be rewritten as a real 0 here, before the GDX gate can
        # count and report it.
        if cutoff_below is not None:
            values = main_result['value']
            main_result['value'] = values.where(
                values.isna() | (values.abs() >= cutoff_below), 0
            )

        # --- Verify the time axis ---
        # Ordering by (group dimensions, time) is what t-label assignment means,
        # so it is computed once here and handed to the splitter rather than
        # thrown away and redone; checking it costs tens of milliseconds on top.
        #
        # Deliberately after the missing-dimension guard: ngroup() gives -1 to
        # rows whose key is missing and sort_values puts them last, so a frame
        # with blank dimensions would arrive here as one bogus trailing group,
        # and "blank is not a GAMS set element" is the more useful message.
        ordered_result, group_ids = order_timeseries_for_labelling(
            main_result, group_dims=group_dim_cols
        )
        time_axis = find_time_axis_defects(ordered_result, group_ids)
        if not time_axis.ok:
            return self._abandon(
                self._describe_time_axis_defect(
                    time_axis, processor_name, ordered_result, group_dim_cols
                ),
                level="error", processor_file=processor_file,
            )

        # Values are checked against the processor's own declarations after the
        # rounding and cutoff above, so what is judged is what gets written.
        self._warn_on_declaration_breaches(
            ProcessorClass, ordered_result["value"], processor_name
        )

        # --- Slice and write climate windows' data ---
        # main_result stays unsorted on purpose: the domain caches read it below,
        # and reordering it would change the element order of the domain JSON --
        # same content, different bytes.
        if same_every_year and valid_climate_years:
            self.logger.log_status(
                f"Preparing one GDX file for every climate year, on the calendar of "
                f"{valid_climate_years[0]}...")
        else:
            self.logger.log_status("Preparing annual GDX files...")
        annual_dfs = split_timeseries_to_climate_windows(
            ordered_result,
            bb_parameter_dimensions=spec.get("bb_parameter_dimensions"),
            bb_ts_start=bb_ts_start,
            bb_ts_length=bb_ts_length,
            valid_climate_years=valid_climate_years,
            group_ids=group_ids,
        )
        # A complete, even axis can still stop before the window does. Tolerated,
        # since valid_climate_years already drops years with no data at all, but
        # worth saying: nothing else the build prints makes it obvious.
        short_windows = find_incomplete_climate_windows(
            annual_dfs, expected_rows=bb_ts_length * 24 * time_axis.n_groups
        )
        if short_windows:
            examples = ", ".join(
                f"{year} ({rows} of {bb_ts_length * 24 * time_axis.n_groups} rows)"
                for year, rows in list(short_windows.items())[:3]
            )
            self.logger.log_status(
                f"Processor '{processor_name}': {len(short_windows)} climate "
                f"window(s) do not cover the full {bb_ts_length}-day window "
                f"because the source data ends first: {examples}. The labels in "
                f"them are correct; the windows are simply shorter.",
                level="warn",
            )
        # After the length check, which counts the hours of the data.
        if bb_parameter in INITIAL_STEP_PARAMETERS:
            annual_dfs = {yr: add_initial_step(frame) for yr, frame in annual_dfs.items()}
        # Into the build's timeseries folder; import_timeseries.inc stays at the root.
        gdx_folder = timeseries_folder(self.output_folder)
        gdx_folder.mkdir(parents=True, exist_ok=True)
        GDX_exchange.write_climate_window_GDX_files(
            annual_dfs, gdx_folder, self.logger,
            bb_parameter=bb_parameter,
            bb_parameter_dimensions=spec.get("bb_parameter_dimensions"),
            gdx_name_suffix=gdx_name_suffix,
        )
        update_import_timeseries_inc(
            self.output_folder,
            bb_parameter=bb_parameter,
            gdx_name_suffix=gdx_name_suffix,
        )

        # --- Climatological forecasts ---
        # Built whenever the spec has 'f', 't' and something to group by.
        dims = spec.get("bb_parameter_dimensions", [])
        calculate_forecasts = "f" in dims and "t" in dims and any(d not in ("f", "t") for d in dims)

        # Empty energy_quantiles is the deterministic mode: no branches at all.
        # A spec may give some branches an energy quantile of its own.
        energy_quantiles = spec_energy_quantiles(self.config, spec)
        if calculate_forecasts and not energy_quantiles:
            calculate_forecasts = False

        # A series that is the same every climate year has no spread to build
        # branches from: a branch of it would be the series again.
        if same_every_year:
            calculate_forecasts = False

        # The branches are built from the spread across the climate windows, so
        # they need more than one window -- which is a question about the window
        # length as much as about the climate range.
        if calculate_forecasts and len(annual_dfs) <= 1:
            self.logger.log_status(
                f"Processor '{processor_name}': the data holds {len(annual_dfs)} "
                f"climate window(s) of {bb_ts_length} days, and forecast branches are "
                f"built from the spread across windows, so they need two or more. No "
                f"forecast file is written.",
                level="warn",
            )
            calculate_forecasts = False

        if calculate_forecasts:
            self.logger.log_status("Calculating climatological forecasts...")
            forecasts = calculate_climatological_forecasts(
                ordered_result,
                bb_parameter_dimensions=spec.get("bb_parameter_dimensions"),
                energy_quantiles=energy_quantiles,
                bb_ts_start=bb_ts_start,
                bb_ts_length=bb_ts_length,
                valid_climate_years=valid_climate_years,
                branch_days=branch_energy_days(self.config),
                round_precision=rounding_precision,
                group_ids=group_ids,
            )
            forecast_df = forecasts.frame
            if bb_parameter in INITIAL_STEP_PARAMETERS:
                forecast_df = add_initial_step(forecast_df)
            self._report_per_hour_quantiles(processor_name, energy_quantiles, forecasts)

            forecast_gdx_path = os.path.join(
                gdx_folder,
                f"{bb_parameter}_{gdx_name_suffix}_forecasts.gdx"
            )
            GDX_exchange.write_df_to_gdx(
                forecast_df, forecast_gdx_path, self.logger,
                parameter_name=bb_parameter,
                parameter_dimensions=spec.get("bb_parameter_dimensions"),
            )
            # The file name, not the path: the output folder is stated once at the
            # top of the run, and seven absolute paths repeat it seven times.
            self.logger.log_status(
                f"Forecast data written to {os.path.basename(forecast_gdx_path)}",
                level="info",
            )

            update_import_timeseries_inc(
                self.output_folder,
                file_suffix="forecasts",
                bb_parameter=bb_parameter,
                gdx_name_suffix=gdx_name_suffix,
            )


        # --- Contributions to the source data tables ---
        #
        # Cached per spec rather than per processor: three specs share VRE_PECD,
        # and a file named after the processor would have them overwrite each
        # other's answers. Cached exactly as the processor returned it, never
        # merged -- the merge is recomputed from workbooks + cache on every
        # build, which is what keeps a partial rerun readable.
        frames = {}
        for name, frame in (processor_result.frames or {}).items():
            validated = source_data_contributions.validate_contribution(
                name, frame, processor=processor_name, logger=self.logger
            )
            if validated is not None:
                frames[name] = validated

        self.cache_manager.save_processor_frames(human_name, frames)

        self._report_unknown_dimension_values(main_result, group_dim_cols, frames, processor_name)

        self._update_processor_hash(processor_file, processor_name)
        self.cache_manager.save_processor_input_record(human_name, input_record)

        self.logger.log_status("Processing completed.", level="info")

        return ProcessorRunResult(
            processor_name=processor_name,
            human_name=human_name,
            frames=frames,
        )

