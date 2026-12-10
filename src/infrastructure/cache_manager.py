"""
Purpose
-------
Cache manager -- allows partial reruns and watches which pipelines 
needs to be rerun

Backwards compatibility
----------------
The cache manager does not need to be backward compatible with prev_config
and previous cache, because any change in the cache manager code will 
cause a full rerun and flush the previous cache.

"""

import json
import os
from pathlib import Path
import src.hash_utils as hash_utils
import src.infrastructure.processor_input_record as processor_input_record
import src.json_exchange as json_exchange
import src.utils as utils
import pickle
import shutil

#: Project root, derived from this file's location rather than the working
#: directory. The watched source paths below are relative to it, and resolving
#: them against the CWD made `python build_input_data.py ...` fail from anywhere
#: except the repo root -- with a bare FileNotFoundError naming a source file,
#: which reads like a broken installation rather than a wrong directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _shared_processor_bases() -> list:
    """Every ``base_*.py`` in the processors folder, as paths relative to the root.

    A module of that name holds a base class several processors inherit from:
    ``base_processor.py`` for all of them, ``base_TYNDP2026.py`` for one
    family. None is a processor, so none is hashed per processor.
    """
    folder = _REPO_ROOT / "src" / "timeseries" / "processors"
    return [Path("./src/timeseries/processors") / path.name
            for path in sorted(folder.glob("base_*.py"))]


#: A source table whose content depends on files outside its own category.
#:
#: df_unitdata is the merged result: merge_unittypedata_into_unitdata folds the
#: type-level defaults into it, so a processor asking for 'unitdata' receives
#: something a unittypedata sheet can change. Nothing else crosses categories.
#:
#: This was implicit while the hashing prefixes were truncated -- 'unit' matched
#: unittypedata sheets too, so the dependency was satisfied by accident. Exact
#: prefixes make it a statement instead.
_SOURCE_TABLE_EXTRA_FILES = {"unitdata": ("unittypedata_files",)}


class CacheManager:
    """
    CacheManager handles the saving and loading of critical run information to enable
    partial pipeline execution and smart caching. It manages configuration hashes,
    input data hashes, processor-specific hashes, and the contributions the
    timeseries phase made to the source data tables.

    Attributes:
        cache_folder (Path): Directory where all cache files are stored.
        config_hash_file (Path): Path to store the hash of the config file.
        input_data_hash_file (Path): Path to store hashes of input Excel files.
        processor_hash_file (Path): Path to store hashes of processor modules.
        processor_frames_file (Path): Pickle holding each spec's contributions to
            the source data tables, exactly as its processor returned them.
    """

    # Source code file groups monitored for changes.
    # Changes in these groups trigger the corresponding pipeline phase to re-run.
    # Paths are relative to the project root (where build_input_data.py lives),
    # and are resolved against _REPO_ROOT rather than the working directory --
    # see the module-level constant. compute_file_hash opens the path directly
    # and raises FileNotFoundError, so a CWD-relative lookup meant the whole
    # build died on `./build_input_data.py` when run from anywhere else.
    _OVERALL_CODE_FILES = [
        Path("./build_input_data.py"),
        Path("./src/infrastructure/config_reader.py"),
        # The climate sources and the folder names config_reader fills in from them.
        Path("./src/timeseries/climate_sources.py"),
        Path("./src/infrastructure/cache_manager.py"),
        Path("./src/utils.py"),
        Path("./src/hash_utils.py"),
        Path("./src/json_exchange.py"),
        # Every stage reads Backbone's parameter names and defaults from here,
        # so a change to one of them can move any output.
        Path("./src/backbone_params.py"),
        # And which table declares which dimension, which decides what the build
        # reports about a value nothing declares.
        Path("./src/source_workbook_shape.py"),
        # The shape of the input record. Changing how a cell is canonicalised
        # makes every stored record incomparable with a new one, so the honest
        # answer to "did the input change" becomes "cannot tell" for everything
        # at once -- a full rerun rather than a silent mismatch.
        Path("./src/infrastructure/processor_input_record.py"),
    ]
    _SOURCE_PIPELINE_FILES = [
        Path("./src/source_data/source_data_pipeline.py"),
        Path("./src/source_data/source_data_loader.py"),
        Path("./src/source_data/source_data_variants.py"),
        Path("./src/source_data/source_data_inputs.py"),
        Path("./src/source_data/source_data_contributions.py"),
    ]
    _TS_PIPELINE_FILES = [
        # Processors are hashed individually by ProcessorRunner, but only the
        # concrete file -- never the base they inherit from. So editing
        # base_processor.py changed every processor's behaviour while the cache
        # reported no change. It carries the declaration defaults now, which
        # makes that blind spot a live one. The same holds for a base that only
        # a family of processors shares, so every base_*.py is watched: the name
        # is what marks a module in that folder as shared code.
        *_shared_processor_bases(),
        Path("./src/timeseries/timeseries_pipeline.py"),
        Path("./src/timeseries/timeseries_processor.py"),
        Path("./src/timeseries/timeseries_helpers.py"),
        # The calendar processors lay day types and months by.
        Path("./src/timeseries/model_calendar.py"),
        Path("./src/timeseries/timeseries_inputs.py"),
        Path("./src/timeseries/timeseries_results.py"),
        Path("./src/GDX_exchange.py"),
    ]
    _BB_PIPELINE_FILES = [
        Path("./src/bb_excel/bb_excel_inputs.py"),
        Path("./src/bb_excel/bb_excel_pipeline.py"),
        Path("./src/bb_excel/bb_excel_tables.py"),
        Path("./src/bb_excel/bb_excel_writer.py"),
    ]

    @property
    def recopy_gams_files(self) -> bool:
        """Copy the GAMS templates into the output folder: on a full rerun, or when one changed."""
        return self.full_rerun or self.gams_files_changed

    @property
    def any_timeseries_changed(self) -> bool:
        """Check if any timeseries processor needs to be rerun."""
        return any(self.timeseries_changed.values())

    @property
    def needs_timeseries_run(self) -> bool:
        """
        Determine if timeseries pipeline needs to run.

        Returns True if:
        - Full rerun is requested
        - Any specific processor has changed
        - BB Excel needs to be rebuilt (it reads what the processors contributed)
        """
        return (
            self.full_rerun 
            or self.any_timeseries_changed
            or self.rebuild_bb_excel
        )

    def __init__(self, input_folder: Path, output_folder: Path, config: dict, logger,
                 variant: str = ""):
        """
        Initialize the CacheManager.

        Args:
            output_folder (Path): The root folder where cache directory will be created.
            logger: IterationLogger instance for status messages.
            variant (str): The build of config['variants'] this folder holds; its
                choice is part of what the folder was built from.
        """
        self.variant = variant
        self.cache_folder = output_folder / "cache"
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        self.config_hash_file = self.cache_folder / "config_hash.json"
        self.input_data_hash_file = self.cache_folder / "input_data_hashes.json"
        self.processor_hash_file = self.cache_folder / "processor_hashes.json"
        self.processor_requirements_file = self.cache_folder / "processor_requirements.json"
        self.processor_frames_file = self.cache_folder / "processor_frames.pkl"
        self.processor_inputs_folder = self.cache_folder / "processor_inputs"

        self.input_file_folder = Path(input_folder) / "data_files"
        self.gams_file_folder = Path(input_folder) / "GAMS_files"
        self.config = config
        self.logger = logger

        # source code related rerun switches
        self.overall_code_files_updated = False
        self.source_data_pipeline_code_updated = False
        self.timeseries_pipeline_code_updated = False
        self.bb_excel_pipeline_code_updated = False

        # GAMS template related switch: recopy the templates, rerun nothing
        self.gams_files_changed = False

        # config file related rerun switches
        self.demand_files_changed = False
        self.other_input_files_changed = False
        self.timeseries_changed = {}

        # Why each of those is True, keyed the same way, for _log_run_plan.
        # Recorded where the decision is made because that is far from where it
        # is reported: a workbook edit is noticed at the top of Phase 3 and what
        # it means for the timeseries phase is only settled at the end of it.
        self.timeseries_change_reasons = {}

        # The specs whose processor file changed, kept apart from the reasons
        # above because only the first reason is kept there. TimeseriesPipeline
        # spares a spec whose input record did not move, and that record holds
        # no code, so it must not spare these.
        self.processor_code_changed = set()

        # Storing general rerun switches
        self.full_rerun = False
        self.reimport_source_excels = False
        self.rebuild_bb_excel = False



    def _clean_cache_for_full_rerun(self):
        """
        Delete the cache subfolder (output_folder/cache/) and recreate its directory structure.

        This ensures a clean slate before a full rerun and avoids compatibility issues
        with stale hash files or cached results from a previous run.

        Note: only the cache/ subfolder is affected. Root-level output files
        (inputData.xlsx, GAMS files, logs, etc.) are cleaned separately in build_input_data.py.
        """
        if self.cache_folder.exists():
            shutil.rmtree(self.cache_folder, ignore_errors=True)

        self.cache_folder.mkdir(parents=True, exist_ok=True)




    def _check_source_code_changes(self, files: list[Path], cache_name: str) -> bool:
        """
        Check if any of the given source code files have changed since the last run.

        Computes the current hash of each file, compares it to the previously cached values,
        and saves updated hashes regardless. Returns True if any file has changed.

        Args:
            files (list[Path]): Source file paths to monitor for changes.
            cache_name (str): Filename within the cache folder to store the hash record.
        """
        current_hashes = {str(f): hash_utils.compute_file_hash(_REPO_ROOT / f) for f in files}

        hash_store_path = self.cache_folder / cache_name
        previous_hashes = json_exchange.load_json(hash_store_path)

        changed = any(previous_hashes.get(str(f)) != h for f, h in current_hashes.items())

        json_exchange.save_json(hash_store_path, current_hashes)

        return changed


    def _check_gams_file_changes(self) -> bool:
        """Whether the GAMS templates differ from the ones the last build copied.

        build_input_data copies every file in ``<input_folder>/GAMS_files`` into
        the output folder, patching a few lines from the config. Without this
        check a template edited on its own reached no build: the copy ran only
        on a full rerun, and nothing else here looked at the templates.

        The folder is compared whole, so a file added or removed counts as a
        change too. A missing record reads as an empty folder, which makes the
        first build after a cache clear copy once.
        """
        current = {}
        if self.gams_file_folder.is_dir():
            current = {f.name: hash_utils.compute_file_hash(f)
                       for f in sorted(self.gams_file_folder.glob("*.*")) if f.is_file()}

        hash_store_path = self.cache_folder / "gams_files_hashes.json"
        changed = json_exchange.load_json(hash_store_path) != current
        json_exchange.save_json(hash_store_path, current)
        return changed


    def _detect_processor_code_changes(self) -> dict:
        """
        Detect which timeseries processors have changed source code since the last run.

        Compares each processor's current file hash against the previously saved hash.
        Does not save updated hashes — processor hashes are saved by timeseries_processor.py
        only after a processor has actually run successfully.

        Returns:
            dict[str, str | None]: processor human_name → why it must rerun, or
            None. Reported by _log_run_plan rather than here, so that a processor
            edited in the same sitting as a workbook costs one line naming both
            causes instead of two lines naming one each.
        """
        timeseries_specs = self.config["timeseries_specs"]
        if not timeseries_specs:
            return {}

        processor_hashes = self.load_processor_hashes()
        processors_base = _REPO_ROOT / "src" / "timeseries" / "processors"
        result = {}

        for human_name, spec in timeseries_specs.items():
            processor_name = spec.get("processor_name")
            if not processor_name:
                continue

            processor_file = processors_base / f"{processor_name}.py"
            if not processor_file.exists():
                self.logger.log_status(
                    f"Warning: Processor file not found: {processor_file}",
                    level="warn"
                )
                continue

            current_hash = hash_utils.compute_file_hash(processor_file)
            previous_hash = processor_hashes.get(processor_name)

            result[human_name] = ("the processor code changed"
                                  if previous_hash != current_hash else None)

        return result


    def _detect_input_file_changes(self, config: dict, input_folder: Path) -> dict:
        """
        Detect which input Excel file categories have changed since the last run.

        Compares sheet-level hashes against the previous run for each category
        (e.g. 'demanddata_files', 'nodedata_files'). Only sheets matching the
        category's prefix are hashed, following the same logic as read_input_excels.
        Saves updated hashes for the next run regardless of whether changes were found.

        Args:
            config (dict): Parsed config containing file lists per category.
            input_folder (Path): Root folder for all input Excel files in the config.

        Returns:
            dict[str, bool]: category name → True if any sheet in that category changed.
        """
        # Load previous hashes with error handling
        try:
            prev_input_hashes = json_exchange.load_json(self.input_data_hash_file)
        except FileNotFoundError:
            self.logger.log_status("No previous hash file found, treating all files as new.",
                                   level="info")
            prev_input_hashes = {}
        except Exception as e:
            self.logger.log_status(f"Error loading hash file: {e}. Treating all files as changed.",
                                   level="warn")
            prev_input_hashes = {}

        # The sheet prefix each category reads, exactly as read_input_excels
        # matches them. They used to be truncated -- 'unit' for unitdata_files --
        # which also matched every unittypedata sheet, so a workbook carrying
        # both had its unittypedata hashed under both categories and the hash
        # file said something that was not true. TYNDP-2024_National_Trends.xlsx
        # is such a workbook and is listed under both keys in the NT configs.
        category_to_prefix = {
            "unittypedata_files": "unittypedata",
            "nodedata_files": "nodedata",
            "emissiondata_files": "emissiondata",
            "demanddata_files": "demanddata",
            "transferdata_files": "transferdata",
            "unitdata_files": "unitdata",
            "userconstraintdata_files": "userconstraintdata"
        }

        category_status = {}
        all_hashes_to_save = {}

        for category, sheet_prefix in category_to_prefix.items():
            current_files = config[category]
            current_hashes = {}  # {filename: {sheetname: hash}}

            # Compute sheet-level hashes for each file
            for f in current_files:
                if f == '':
                    self.logger.log_status(f"Empty file name in config category '{category}', check config file.",
                                           level="error")
                    continue

                file_path = input_folder / f

                if not file_path.exists():
                    self.logger.log_status(f"File does not exist: {file_path}", level="error")
                    continue

                try:
                    sheet_hashes = hash_utils.compute_excel_sheets_hash(file_path, sheet_prefix)

                    if not sheet_hashes:
                        self.logger.log_status(
                            f"Did not find '{sheet_prefix}' sheets from {file_path}",
                            level="warn"
                        )

                    current_hashes[f] = sheet_hashes

                except PermissionError:
                    self.logger.log_status(f"Permission denied reading file: {file_path}",
                                           level="error")
                    continue
                except Exception as e:
                    self.logger.log_status(f"Error computing hash for {file_path}: {e}",
                                           level="error")
                    continue

            prev_hashes = prev_input_hashes.get(category, {})
            reason = self._compare_sheet_hashes(current_hashes, prev_hashes)

            category_status[category] = reason is not None
            all_hashes_to_save[category] = current_hashes

            # One line where there used to be two. The sheet and the category
            # were reported separately, which said the same thing twice and still
            # left the reader to work out what would rerun -- an answer that does
            # not exist yet here, and is _log_run_plan's to give.
            if reason and not self.full_rerun:
                self.logger.log_status(f"'{category}' changed: {reason}.", level="info")

        # Save all current hashes
        try:
            json_exchange.save_json(self.input_data_hash_file, all_hashes_to_save)
        except Exception as e:
            self.logger.log_status(f"Warning: Could not save hash file: {e}", level="warn")

        return category_status


    @staticmethod
    def _compare_sheet_hashes(current: dict, previous: dict) -> str | None:
        """
        Why this category's sheets differ from the previous run, or None.

        The caller turns the reason into its log line, which is why nothing is
        logged here. Only the *first* difference is named: a reader who edited
        five sheets of one workbook does not need all five to know where to look,
        and the file-set case has no sheet to name at all -- that one used to
        return silently, so a config gaining a file changed the build with
        nothing in the log saying why.

        Args:
            current: {filename: {sheetname: hash}}
            previous: {filename: {sheetname: hash}}

        Returns:
            str | None: the first difference found, phrased for a log line.
        """
        if set(current.keys()) != set(previous.keys()):
            return "the config lists a different set of files than last run"

        for filename, curr_sheets in current.items():
            prev_sheets = previous.get(filename, {})

            if set(curr_sheets.keys()) != set(prev_sheets.keys()):
                return f"sheets added or removed in '{filename}'"

            for sheet_name, curr_hash in curr_sheets.items():
                if curr_hash != prev_sheets.get(sheet_name):
                    return f"sheet '{sheet_name}' in '{filename}'"

        return None


    def _detect_timeseries_spec_changes(self, config: dict, prev_config: dict,
                                        input_changes: dict | None = None) -> dict:
        """
        Detect which timeseries processors need to be rerun based on spec changes.

        Compares each processor's current spec against the previously cached spec,
        then adds the processors whose *source data* changed. Two ways a processor
        depends on source data:

        - ``demand_grid`` in its spec, which asks for df_demanddata;
        - ``requires_source_data`` on its class, recorded to the cache by
          ProcessorRunner on the previous run.

        The second is read from cache rather than from the class because this
        object would otherwise have to import every processor module to answer the
        question. A processor with no recorded requirement is treated
        conservatively -- changed if any input file changed -- which covers a first
        run, a cleared cache, and a processor that has never completed.

        Should only be called when prev_config exists and full_rerun is False — the caller
        is responsible for marking all processors True on a full rerun before calling this.

        Args:
            config: current config.
            prev_config: config structure cached on the previous run.
            input_changes: category name ('nodedata_files', ...) → whether it changed.

        Returns:
            dict[str, str | None]: processor human_name → why it needs to rerun,
            or None. First cause wins; _log_run_plan is what says it out loud.
        """
        curr_specs = config["timeseries_specs"]
        prev_specs = prev_config["timeseries_specs"]
        input_changes = input_changes or {}
        any_input_changed = any(input_changes.values())
        recorded_requirements = self.load_processor_requirements()
        result = {}

        for key, curr_spec in curr_specs.items():
            # Normalize curr_spec through a JSON round-trip so types match prev_specs,
            # which was loaded from JSON.
            curr_spec_normalized = json.loads(json.dumps(curr_spec))
            reason = None
            if (key not in prev_specs) or (prev_specs[key] != curr_spec_normalized):
                reason = "the timeseries_specs entry changed"

            if not reason and input_changes.get("demanddata_files") and curr_spec.get("demand_grid"):
                reason = "the demand data changed"

            processor_name = curr_spec.get("processor_name")
            if processor_name in recorded_requirements:
                reason = reason or self._declared_source_reason(
                    recorded_requirements[processor_name], input_changes
                )
            elif any_input_changed:
                # Nothing recorded for this processor, so its requirements are
                # unknown rather than empty. Rerunning is the cheap mistake.
                reason = reason or "the source data requirements are not recorded yet"

            result[key] = reason

        return result


    @staticmethod
    def _declared_source_reason(source_names, input_changes: dict) -> str | None:
        """Why a changed workbook reaches a processor that declared it, or None.

        Two phrasings, and the second is the reason this says anything at all:
        'unittypedata changed' beside a processor that asked for unitdata reads
        like a mistake until the sentence says the two are one table by the time
        it sees them -- merge_unittypedata_into_unitdata folds them together.
        """
        for source_name in source_names:
            if input_changes.get(f"{source_name}_files"):
                return f"{source_name} changed and they read it"
            for category in _SOURCE_TABLE_EXTRA_FILES.get(source_name, ()):
                if input_changes.get(category):
                    folded = category.removesuffix("_files")
                    return f"{folded} changed, which {source_name} folds in"
        return None


    def _save_dict_to_cache(self, data: dict, filename: str):
        """
        Save a dictionary into a cache folder at the given filename.

        Args:
            dict (dict): The data to cache.
            filename (str):  name of the JSON file.
        """
        file_path = Path(self.cache_folder) / filename

        # convert any top-level sets into lists
        clean_data = {
            k: (list(v) if isinstance(v, set) else v)
            for k, v in data.items()
        }

        json_exchange.save_json(file_path, clean_data)


    def load_dict_from_cache(self, filename: str):
        """
        Load a dictionary from the cache folder under the given filename.

        Args:
            filename (str): Name of the JSON file (e.g. "my_cache.json").

        Returns:
            dict: The parsed contents, or {} if the file is missing or unreadable.
        """
        file_path = Path(self.cache_folder) / filename
        try:
            return json_exchange.load_json(file_path)
        except Exception:
            return {}


    def _variant_choice(self) -> dict:
        """This build's entry of config['variants']: variant -> {country or 'all': option}."""
        return (self.config.get("variants") or {}).get(self.variant, {})

    def merge_dict_to_cache(self, data: dict, filename: str):
        """
        Merge new data into the existing cache entry (if any), then save the result.

        Key by key: a set-valued key unions, anything else takes the new value.
        The only caller left is ``general_flags.json``, whose values are flags
        and the build's list of partial causes.

        Args:
            data (dict): New data to merge.
            filename (str): Name of the JSON cache file.
        """
        try:
            merged = self.load_dict_from_cache(filename)
        except (FileNotFoundError, json.JSONDecodeError):
            merged = {}

        for key, new_val in data.items():
            old_val = merged.get(key)
            if isinstance(old_val, set) and isinstance(new_val, set):
                merged[key] = old_val.union(new_val)
            else:
                merged[key] = new_val

        self._save_dict_to_cache(merged, filename)


    def save_processor_hash(self, processor_name: str, hash_value: str):
        """
        Save the hash of a specific processor.

        Args:
            processor_name (str): Name of the processor.
            hash_value (str): Hash of the processor file.
        """
        hashes = json_exchange.load_json(self.processor_hash_file)
        hashes[processor_name] = hash_value
        json_exchange.save_json(self.processor_hash_file, hashes)


    def load_processor_hashes(self):
        """
        Load previously saved processor hashes.

        Returns:
            dict: Processor names mapped to their hashes.
        """
        return json_exchange.load_json(self.processor_hash_file)


    def save_processor_requirements(self, processor_name: str, source_names):
        """
        Save which source-data frames a processor declared it needs.

        Recorded by ProcessorRunner from the processor class's
        ``requires_source_data``, and read back by
        ``_detect_timeseries_spec_changes`` so a change to one of those source
        workbooks reruns the processor. CacheManager cannot read the declaration
        itself without importing processor modules, which it has no business
        doing.

        Args:
            processor_name (str): Name of the processor.
            source_names: Iterable of source-data names, without the 'df_' prefix.
        """
        requirements = json_exchange.load_json(self.processor_requirements_file)
        requirements[processor_name] = sorted(source_names)
        json_exchange.save_json(self.processor_requirements_file, requirements)


    @staticmethod
    def _input_record_name(human_name: str) -> str:
        """A spec's key as a filename. Keyed on the spec, not the processor:
        the three VRE specs share a class and must not share a record."""
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in human_name)
        return f"{safe}.json"


    def save_processor_input_record(self, human_name: str, record: dict) -> None:
        """Write down what this spec was given, for the next run to compare.

        Written only after a successful run, and removed by
        ``forget_processor_input_record`` on every failure path, so a record can
        never describe an input that produced no output.
        """
        self.processor_inputs_folder.mkdir(parents=True, exist_ok=True)
        json_exchange.save_json(
            self.processor_inputs_folder / self._input_record_name(human_name), record
        )


    def load_processor_input_record(self, human_name: str) -> dict | None:
        """What this spec was given last time, or None if nothing was recorded.

        None is "cannot tell" and the caller reruns. An unreadable record counts
        as the same answer rather than as an error: the cheap mistake here is
        rebuilding, and a corrupt cache file should never stop a build.
        """
        path = self.processor_inputs_folder / self._input_record_name(human_name)
        if not path.exists():
            return None
        try:
            return json_exchange.load_json(path) or None
        except Exception:
            return None


    def forget_processor_input_record(self, human_name: str) -> None:
        """Drop this spec's record, so the next run cannot skip it.

        Called from every path that ends without output. Leaving the previous
        record in place would let a processor that has started failing be
        skipped on the strength of the run before it.
        """
        path = self.processor_inputs_folder / self._input_record_name(human_name)
        path.unlink(missing_ok=True)


    def load_processor_requirements(self) -> dict:
        """
        Load the source-data requirements recorded on the previous run.

        Returns:
            dict: Processor names mapped to a list of source-data names.
        """
        return json_exchange.load_json(self.processor_requirements_file)


    def load_processor_frames(self) -> dict:
        """
        Every spec's contributions to the source data tables, as last produced.

        A spec that has left ``timeseries_specs`` is dropped on the way out, and
        `save_processor_frames` then writes the shorter dict back. Nothing else
        prunes this file: removing or renaming a spec is not one of the full-rerun
        causes in `run`, so without this its last contribution would keep reaching
        the input excel -- a deleted hydro_storage_limits going on writing
        useTimeseries for nodes no processor builds a series for any more.

        Returns:
            dict: ``{human_name: {table name: DataFrame}}``. Empty if nothing has
            been cached yet.
        """
        if not self.processor_frames_file.exists():
            return {}
        try:
            with open(self.processor_frames_file, "rb") as f:
                stored = pickle.load(f)
        except Exception as e:
            # A cache that cannot be read is a cache that is not there. It is read
            # again inside save_processor_frames, once per processor, so raising
            # here would take the whole build down from inside ProcessorRunner.run
            # -- which nothing catches -- rather than costing the run its warm
            # start. Reachable from an interrupted write or a pickle written by a
            # different pandas.
            self.logger.log_status(
                f"Could not read {self.processor_frames_file.name} ({e}). Treating it "
                f"as empty; every processor that does not run this time contributes "
                f"nothing to the input excel. Re-run to rebuild it.",
                level="warn",
            )
            return {}
        if not isinstance(stored, dict):
            return {}

        # `or stored` so that a config with no specs at all -- or one whose specs
        # could not be read -- keeps what is there rather than clearing it.
        current = self.config.get("timeseries_specs") or stored
        departed = [name for name in stored if name not in current]
        if departed:
            self.logger.log_status(
                f"Dropped the cached contributions of {len(departed)} timeseries spec(s) "
                f"no longer in the config: {utils.summarise(departed)}.",
                level="info",
            )
            stored = {name: f for name, f in stored.items() if name not in departed}
        return stored


    def save_processor_frames(self, human_name: str, frames: dict):
        """
        Record one spec's contributions, replacing whatever it said last time.

        Keyed by the spec's ``timeseries_specs`` name rather than by the
        processor's: three specs share ``VRE_PECD``, and a file named after the
        processor had them overwrite each other's answers.

        **What goes in is what the processor returned.** Never a merged or melted
        table: the merge into the source frames is recomputed from workbooks plus
        this file on every build, so a partial rerun -- where most specs did not
        run at all -- reads exactly the same as a full one. A cache holding
        half-merged tables could not offer that.

        Args:
            human_name (str): The spec's key in timeseries_specs.
            frames (dict): ``{table name: DataFrame}``, already validated.
        """
        stored = self.load_processor_frames()
        stored[human_name] = frames

        # Written beside the target and moved into place, because this is a
        # read-modify-write of one file holding every spec's answer: a torn write
        # would lose all of them, not just this one. os.replace is atomic on
        # Windows as well.
        temporary = self.processor_frames_file.with_suffix(".pkl.tmp")
        with open(temporary, "wb") as f:
            pickle.dump(stored, f)
        os.replace(temporary, self.processor_frames_file)



    def _save_all_source_code_hashes(self):
        """
        Compute and save hashes for all source code file groups that can trigger a full rerun.

        Called in two situations:
        - During Phase 1 detection: to record current hashes and detect changes vs. previous run.
        - After a cache clear in Phase 2: to write fresh hashes into the newly-cleared cache,
          so the next run starts from a correct baseline.

        The BB pipeline files are excluded here because they never trigger a full rerun —
        they are checked separately in Phase 3.
        """
        self.overall_code_files_updated = self._check_source_code_changes(
            self._OVERALL_CODE_FILES, "overall_code_files_hashes.json"
        )
        self.source_data_pipeline_code_updated = self._check_source_code_changes(
            self._SOURCE_PIPELINE_FILES, "source_data_pipeline_hashes.json"
        )
        self.timeseries_pipeline_code_updated = self._check_source_code_changes(
            self._TS_PIPELINE_FILES, "timeseries_pipeline_hashes.json"
        )


    def _detect_processor_input_file_changes(self) -> dict:
        """Which specs read input files that are no longer what they were.

        The only check that can see a replaced download. A new PECD folder
        touches no workbook and no config, so every other signal in this class
        says nothing changed and the build would serve the old GDX.

        Answered from the record alone: it carries the folder and the patterns
        as well as the file list, so this can re-glob without importing a
        processor module, which this class has no business doing. A spec that
        declared no input files has nothing to compare and reruns, which is the
        stated cost of not declaring them.

        Returns:
            dict[str, str | None]: spec key -> why it reruns, or None.
        """
        reasons = {}
        for human_name in self.config["timeseries_specs"]:
            record = self.load_processor_input_record(human_name)
            if record is None:
                # No record: the other detectors decide. Saying "changed" here
                # would rerun everything on the first build after this feature
                # lands, for a reason that would read as a file change.
                reasons[human_name] = None
                continue
            files = record.get("files")
            if files is None:
                reasons[human_name] = (
                    "it does not declare which input files it reads, so it always reruns"
                )
            elif not processor_input_record.files_still_match(files):
                reasons[human_name] = "its input files changed"
            else:
                reasons[human_name] = None
        return reasons


    def _record_timeseries_reruns(self, reasons: dict) -> None:
        """Fold one detector's answers into timeseries_changed and its reasons.

        Both detectors return a reason or None per spec, and one processor can
        have a reason from each -- an edited processor whose workbook also moved.
        The first recorded wins: the plan line explains the rerun, and a rerun
        does not happen twice for having been caused twice.
        """
        for human_name, reason in reasons.items():
            self.timeseries_changed[human_name] = (
                self.timeseries_changed.get(human_name, False) or bool(reason)
            )
            if reason:
                self.timeseries_change_reasons.setdefault(human_name, reason)


    def _log_run_plan(self) -> None:
        """What this run will do, said before the first phase starts.

        Here rather than beside the messages that report a change, because this
        is the first point at which every flag is final. _detect_input_file_changes
        runs before the timeseries and excel decisions are even attempted, so the
        line it used to print -- "rerunning necessary steps" -- promised an answer
        the code did not have yet.

        The second line is the one that earns its place. A processor declares
        requires_source_data, so editing a single unitdata sheet reruns all three
        VRE processors: correct, and indistinguishable from having edited the
        wrong file unless the build says which workbook woke them.
        """
        total = len(self.config["timeseries_specs"])
        rerunning = sorted(name for name, changed in self.timeseries_changed.items() if changed)

        clauses = []
        if self.reimport_source_excels:
            clauses.append("reread the source excel data")
        # `total` guards a config that declares no timeseries at all: the phase
        # still runs because rebuild_bb_excel implies it, and "reuse all 0
        # timeseries processor result(s)" is a line about nothing.
        if self.needs_timeseries_run and total:
            clauses.append(
                f"run {len(rerunning)} of {total} timeseries processor(s)" if rerunning
                else f"reuse all {total} timeseries processor result(s)"
            )
        if self.rebuild_bb_excel:
            clauses.append("rebuild the Backbone input excel")
        if self.recopy_gams_files:
            clauses.append("copy the GAMS files")

        if not clauses:
            self.logger.log_status(
                "Nothing changed since the last run; every phase is skipped.", level="skip"
            )
            return

        listed = clauses[0] if len(clauses) == 1 else f"{', '.join(clauses[:-1])} and {clauses[-1]}"
        self.logger.log_status(f"This run will {listed}.", level="none")

        # Nothing to add on a full rerun: its one reason is printed above and
        # every processor shares it.
        if self.full_rerun:
            return

        by_reason = {}
        for name in rerunning:
            reason = self.timeseries_change_reasons.get(name)
            if reason:
                by_reason.setdefault(reason, []).append(name)
        if not by_reason:
            return

        detail = "; ".join(f"{reason}: {utils.summarise(names)}"
                           for reason, names in by_reason.items())
        self.logger.log_status(f"Timeseries reruns -- {detail}.", level="none")


    def run(self) -> None:
        """
        Determine what needs to be rerun based on changes since last execution.

        Flow:
        1. Check for full rerun causes (using existing cache to detect changes)
        2. If full rerun: clean cache, then set full rerun flags
        3. Always run remaining checks and regenerate caches for next run
        """

        # ========================================================================
        # PHASE 1: CHECK FOR FULL RERUN CAUSES (in priority order)
        # ========================================================================
        # We check using existing cache before updating, so we can detect changes

        full_rerun_reason = None  # Track why we're doing a full rerun

        # 1) Check config-based full rerun causes
        prev_config = json_exchange.load_json(self.cache_folder / "config_structural.json")

        # If previous config was never saved
        if not prev_config:
            full_rerun_reason = ("This is the first run or the config file cache has been removed. "
                                 "Starting a new run.")

        # User-requested full rerun
        if self.config['force_full_rerun']:
            full_rerun_reason = "User has requested a full rerun."

        # Topology changes
        if not full_rerun_reason:
            keys = ["country_codes", "exclude_grids", "exclude_nodes"]
            if any(prev_config[k] != self.config[k] for k in keys):
                full_rerun_reason = ("Config file topology, e.g. included countries, have changed. "
                                     "Starting a full rerun.")

        # Climate years, timeseries window or horizon changed. The horizon sizes the
        # t set and is patched into scheduleInit.gms, which only a full rerun recopies.
        if not full_rerun_reason:
            climate_keys = ("climate_data", "bb_timeseries_start", "bb_timeseries_length",
                            "bb_horizon_weeks")
            changed = [k for k in climate_keys if prev_config.get(k) != self.config.get(k)]
            if changed:
                full_rerun_reason = f"Climate/timeseries/horizon config changed ({', '.join(changed)}), starting a full rerun."

        # Forecast structure changed (requires full rerun to recopy patched GAMS files and rerun timeseries).
        # A branch's length is part of its data, not only of scheduleInit.gms: its
        # energy quantile is measured over that length.
        if not full_rerun_reason:
            forecast_keys = ("energy_quantiles", "forecast_weights")
            changed = [k for k in forecast_keys if prev_config.get(k) != self.config.get(k)]

            def lengths(config):
                return {label: branch.get("length_days")
                        for label, branch in (config.get("forecast_branches") or {}).items()}

            if lengths(prev_config) != lengths(self.config):
                changed.append("forecast_branches length_days")
            if changed:
                full_rerun_reason = f"Forecast config changed ({', '.join(changed)}), starting a full rerun."

        # This build's variant choice changed. Each build has its own folder and
        # cache, so only its own choice counts; a cache from before variants has
        # none stored, which is the same as the empty choice of the build ''.
        if not full_rerun_reason:
            if prev_config.get("variant_choice", {}) != self._variant_choice():
                full_rerun_reason = (f"The variant choice of build '{self.variant}' changed, "
                                     f"starting a full rerun.")

        # 2) Check source code based full reruns.
        # _save_all_source_code_hashes() checks and updates hashes for all three groups.
        # The guard stops at the first change found, but Phase 2 always regenerates
        # all three after the cache clear so they are correct for the next run.
        if not full_rerun_reason:
            self._save_all_source_code_hashes()
            if self.overall_code_files_updated:
                full_rerun_reason = ("Certain code files that orchestrate the overall workflow have been updated, "
                                     "starting a full rerun.")
            elif self.source_data_pipeline_code_updated:
                full_rerun_reason = "Source excel data pipeline code updated, starting a full rerun."
            elif self.timeseries_pipeline_code_updated:
                full_rerun_reason = "Timeseries pipeline code updated, starting a full rerun."

        # 3) Check if source excel or timeseries phases had errors in the previous run.
        # BB excel failures are handled separately via rebuild_bb_excel (Phase 3),
        # so they do not trigger a full rerun here.
        if not full_rerun_reason:
            general_flags = self.load_dict_from_cache("general_flags.json")
            source_excel_run_successfully = general_flags.get("source_excel_run_successfully", False)
            timeseries_run_successfully = general_flags.get("timeseries_run_successfully", False)
            if not source_excel_run_successfully:
                full_rerun_reason = "Source excel phase did not complete successfully in previous run. Starting a full rerun."
            elif not timeseries_run_successfully:
                full_rerun_reason = "Timeseries phase did not complete successfully in previous run. Starting a full rerun."


        # ========================================================================
        # PHASE 2: HANDLE FULL RERUN
        # ========================================================================

        if full_rerun_reason:
            self.full_rerun = True
            self.logger.log_status(full_rerun_reason, level="run", add_empty_line_before=True)

            # Clean the cache subfolder to ensure a fresh start
            self._clean_cache_for_full_rerun()
            self.logger.log_status("Cleared cache subfolder (output_folder/cache/).", level="info")

            # Mark all timeseries for rerun
            for key in self.config["timeseries_specs"].keys():
                self.timeseries_changed[key] = True

            # Regenerate source code hashes into the freshly-cleared cache.
            # Phase 1 may have short-circuited before checking all groups, or may
            # have checked against hashes that no longer exist after the clear.
            self._save_all_source_code_hashes()


        # ========================================================================
        # PHASE 3: RUN REMAINING CHECKS
        # Run always, for both full rerun and granular
        # These are fast and ensure all caches are up to date for next run
        # ========================================================================

        self.logger.log_status("Checking what changed since the last run...", level="none")

        # Detect input file changes and update hashes for next run
        input_changes = self._detect_input_file_changes(self.config, self.input_file_folder)
        self.demand_files_changed = input_changes.get("demanddata_files", False)
        self.other_input_files_changed = any(
            v for k, v in input_changes.items() if k != "demanddata_files"
        )

        # Detect timeseries spec changes (granular only — full rerun already set all True in Phase 2)
        if prev_config and not self.full_rerun:
            self._record_timeseries_reruns(self._detect_timeseries_spec_changes(
                self.config, prev_config, input_changes
            ))

        # Detect processor code changes and merge into timeseries_changed
        code_changes = self._detect_processor_code_changes()
        self.processor_code_changed = {name for name, reason in code_changes.items() if reason}
        self._record_timeseries_reruns(code_changes)

        # And the input files each processor reads, which nothing else sees.
        self._record_timeseries_reruns(self._detect_processor_input_file_changes())

        # Load flags for granular checks
        general_flags = self.load_dict_from_cache("general_flags.json")
        bb_excel_succesfully_built = general_flags.get("bb_excel_succesfully_built", False)

        # Check BB excel pipeline code — does not trigger a full rerun, only a bb excel rebuild
        self.bb_excel_pipeline_code_updated = self._check_source_code_changes(
            self._BB_PIPELINE_FILES, "bb_excel_pipeline_hashes.json"
        )
        if self.bb_excel_pipeline_code_updated and not self.full_rerun:
            self.logger.log_status("BB input excel pipeline code updated, generating new input excel for Backbone.",
                                   level="none")

        # GAMS templates -- a change recopies them and reruns nothing else, since
        # no phase reads them. Checked after Phase 2 so a cleared cache records them.
        self.gams_files_changed = self._check_gams_file_changes()

        # A branch's end and blend reach scheduleInit.gms and nothing else, so a
        # change to them is a change to the GAMS files: recopy them, rerun nothing.
        # A changed length has already made this a full rerun.
        if prev_config and not self.full_rerun:
            branches = json.loads(json.dumps(self.config.get("forecast_branches", {})))
            if prev_config.get("forecast_branches", {}) != branches:
                self.gams_files_changed = True
            # So does t_jump: scheduleInit.gms lays its steps out from it. A cache from
            # before the key was built at the default, a day a solve.
            if prev_config.get("bb_t_jump", 24) != self.config.get("bb_t_jump", 24):
                self.gams_files_changed = True
            # And the penalty, which changes.inc carries. A cache from before the key
            # was built with Backbone's own.
            if prev_config.get("bb_penalty") != self.config.get("bb_penalty"):
                self.gams_files_changed = True

        # Determine if BB input excel needs to be rebuilt.
        #
        # any_timeseries_changed belongs here because processor output reaches the
        # workbook, not just the GDX: a processor's contribution to the source
        # data tables drives create_p_gn, create_p_gnBoundaryPropertiesForStates
        # and add_storage_starts. Individual
        # processor files are hashed by ProcessorRunner and deliberately kept out of
        # _TS_PIPELINE_FILES, so editing one used to rerun the timeseries phase and
        # leave inputData.xlsx describing the previous run's series -- stale against
        # its own GDX, with nothing saying so.
        self.rebuild_bb_excel = (
            self.full_rerun
            or self.demand_files_changed
            or self.other_input_files_changed
            or self.bb_excel_pipeline_code_updated
            or not bb_excel_succesfully_built
            or self.any_timeseries_changed
        )

        # Determine if source excels should be re-imported.
        #
        # rebuild_bb_excel comes first because BBExcelPipeline reads every source
        # frame there is -- nodedata, unitdata, demanddata, transferdata,
        # emissiondata, userconstraintdata. SourceDataPipeline holds those as empty
        # DataFrames until run() fills them, so a rebuild against a skipped import
        # does not degrade, it dies on the first column it looks for. The two flags
        # once shared every term but rebuild_bb_excel, so nothing forced the import
        # for a processor that reads neither demanddata nor a declared workbook:
        # editing VRE_PECD alone rebuilt the workbook from nothing.
        #
        # The second clause is what stops a *processor* running against a
        # SourceDataPipeline whose run() was skipped: one that declares
        # requires_source_data would otherwise receive empty frames and refuse,
        # producing no GDX for a reason the user cannot see. It answers a different
        # question than the first and keeps its own name, even though a changed
        # processor implies a rebuild today.
        recorded_requirements = self.load_processor_requirements()
        any_source_consuming_processor_changed = any(
            self.timeseries_changed.get(human_name, False)
            and (spec.get("demand_grid")
                 or recorded_requirements.get(spec.get("processor_name"), []))
            for human_name, spec in self.config["timeseries_specs"].items()
        )
        self.reimport_source_excels = (
            self.rebuild_bb_excel
            or any_source_consuming_processor_changed
        )

        self._log_run_plan()


        # ========================================================================
        # PHASE 4: FINALIZATION
        # ========================================================================

        # Save current config structure for next run
        relevant_keys = [
            "country_codes", "exclude_grids", "exclude_nodes",
            "climate_data", "bb_timeseries_start", "bb_timeseries_length",
            "bb_horizon_weeks", "bb_t_jump", "bb_penalty",
            "energy_quantiles", "forecast_weights", "forecast_branches",
            "timeseries_specs"
        ]
        data = {k: self.config[k] for k in relevant_keys if k in self.config}
        data["variant_choice"] = self._variant_choice()
        json_exchange.save_json(self.cache_folder / "config_structural.json", data)

        # Reset workflow_run_successfully flag
        # This will be set to True at the very end of the workflow if successful
        status_dict = {"workflow_run_successfully": False}
        self.merge_dict_to_cache(status_dict, "general_flags.json")