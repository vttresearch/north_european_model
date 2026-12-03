"""What the cache decides to re-run, and why.

Two decisions here used to be wrong in ways a build could not show you.

A processor's output does not stop at the GDX -- its contributions to the source
data tables feed ``create_p_gn``, ``create_p_gnBoundaryPropertiesForStates`` and
``add_storage_starts``. Processor files are hashed individually by
``ProcessorRunner`` and deliberately kept out of ``_TS_PIPELINE_FILES``, so
editing one used to re-run the timeseries phase while leaving
``inputData.xlsx`` describing the previous run. The workbook went stale against
its own GDX, silently.

And a processor that declares ``requires_source_data`` reads a source workbook,
so editing that workbook has to re-run it. The link used to exist only for
``demand_grid``; anything else served stale GDX.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import src.hash_utils as hash_utils
import src.json_exchange as json_exchange
import src.timeseries.timeseries_pipeline as timeseries_pipeline
from src.infrastructure.cache_manager import CacheManager
from src.timeseries.timeseries_inputs import TimeseriesPipelineInputs
from tests._common.fixtures import FakeLogger, make_config

SPEC = {
    "processor_name": "some_processor",
    "bb_parameter": "ts_influx",
    "bb_parameter_dimensions": ["grid", "node", "f", "t"],
    "demand_grid": "",
}

#: Two real processor files, because _detect_processor_code_changes hashes the
#: file on disk and skips a name it cannot find. VRE_PECD is the shape that
#: matters: no demand_grid, and requires_source_data is empty.
VRE_SPEC = dict(SPEC, processor_name="VRE_PECD", bb_parameter="ts_cf",
                bb_parameter_dimensions=["flow", "node", "f", "t"])
DH_SPEC = dict(SPEC, processor_name="DH_demand_fromTemperature", demand_grid="dheat")

#: The keys run() writes to config_structural.json in its finalization phase.
_STRUCTURAL_KEYS = [
    "country_codes", "exclude_grids", "exclude_nodes",
    "climate_data", "bb_timeseries_start", "bb_timeseries_length",
    "bb_horizon_weeks", "bb_t_jump", "bb_penalty",
    "energy_quantiles", "forecast_weights", "forecast_branches",
    "timeseries_specs",
]


def make_manager(tmp_path: Path, **config_overrides) -> CacheManager:
    output = tmp_path / "output"
    output.mkdir(parents=True, exist_ok=True)
    (tmp_path / "input" / "data_files").mkdir(parents=True, exist_ok=True)
    return CacheManager(
        input_folder=tmp_path / "input",
        output_folder=output,
        config=make_config(**config_overrides),
        logger=FakeLogger(),
    )


def settle_cache(manager: CacheManager, stale_processors: tuple[str, ...] = ()) -> None:
    """Leave the cache as a clean, complete run leaves it.

    Every full-rerun cause in Phase 1 is answered: hashes recorded for all four
    file groups, a config structure to compare against, and the three success
    flags build_input_data writes when nothing failed. Without this a new
    manager's run() reports a full rerun and decides nothing granular, which is
    the state most of this module's assertions would silently pass in.

    `stale_processors` names the processor files whose recorded hash is wrong,
    i.e. the ones the next run will see as edited.
    """
    manager._save_all_source_code_hashes()
    manager._check_source_code_changes(
        CacheManager._BB_PIPELINE_FILES, "bb_excel_pipeline_hashes.json"
    )
    manager._detect_input_file_changes(manager.config, manager.input_file_folder)
    manager._check_gams_file_changes()
    json_exchange.save_json(
        manager.cache_folder / "config_structural.json",
        {k: manager.config[k] for k in _STRUCTURAL_KEYS if k in manager.config},
    )
    manager.merge_dict_to_cache(
        {
            "source_excel_run_successfully": True,
            "timeseries_run_successfully": True,
            "bb_excel_succesfully_built": True,
        },
        "general_flags.json",
    )

    processors_base = Path(__file__).resolve().parents[3] / "src" / "timeseries" / "processors"
    for spec in manager.config["timeseries_specs"].values():
        name = spec["processor_name"]
        manager.save_processor_hash(
            name,
            "stale" if name in stale_processors
            else hash_utils.compute_file_hash(processors_base / f"{name}.py"),
        )
        manager.save_processor_requirements(name, [])


class TestRebuildBBExcelFollowsTheTimeseries:
    """A changed processor must rebuild the workbook, not only the GDX."""

    def test_a_changed_processor_rebuilds_the_workbook(self, tmp_path):
        manager = make_manager(tmp_path)
        manager.timeseries_changed = {"hydro storage limits": True}
        assert manager.any_timeseries_changed

        # The expression under test, evaluated the way run() evaluates it.
        rebuild = (
            manager.full_rerun
            or manager.demand_files_changed
            or manager.other_input_files_changed
            or manager.bb_excel_pipeline_code_updated
            or manager.any_timeseries_changed
        )
        assert rebuild, (
            "a processor's contribution to the source data tables feeds p_gn and "
            "p_gnBoundaryPropertiesForStates; leaving the workbook alone makes it "
            "stale against the GDX written in the same run"
        )

    def test_nothing_changed_does_not_rebuild(self, tmp_path):
        """The positive control -- otherwise the assertion above proves nothing."""
        manager = make_manager(tmp_path)
        manager.timeseries_changed = {"hydro storage limits": False}
        assert not manager.any_timeseries_changed

    def test_processors_are_not_in_the_pipeline_file_groups(self):
        """Why the flag is needed at all.

        If processor modules were watched as a group, a processor edit would set
        timeseries_pipeline_code_updated and trigger a full rerun. They are not,
        by design -- they are hashed one at a time.
        """
        watched = {
            Path(p).as_posix().lstrip("./")
            for group in (CacheManager._TS_PIPELINE_FILES, CacheManager._OVERALL_CODE_FILES)
            for p in group
        }
        assert "src/timeseries/processors/hydro_inflow_MAF2019.py" not in watched
        assert "src/timeseries/processors/base_processor.py" in watched, (
            "the base class carries the declaration defaults, so it is watched"
        )


class TestSourceDataRequirementsDriveReruns:
    """`requires_source_data` has to reach the cache, or edits go unnoticed."""

    def _prev_config(self, spec=None):
        return {"timeseries_specs": {"hydro": json.loads(json.dumps(spec or SPEC))}}

    def test_a_declared_category_changing_reruns_the_processor(self, tmp_path):
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", ["nodedata"])

        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"nodedata_files": True}
        )
        assert changed["hydro"], (
            "editing hydropower-compilation.xlsx must re-run a processor that reads nodedata"
        )

    def test_unittypedata_reaches_a_processor_that_asked_for_unitdata(self, tmp_path):
        """df_unitdata is the merged result, so unittypedata is part of it.

        merge_unittypedata_into_unitdata folds the type-level defaults in, so a
        processor handed df_unitdata receives something a unittypedata sheet can
        change. The link used to hold by accident: the hashing prefix for
        unitdata_files was the truncated 'unit', which also matched every
        unittypedata sheet. Exact prefixes removed the accident, so the
        dependency is declared.
        """
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", ["unitdata"])

        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"unittypedata_files": True}
        )
        assert changed["hydro"]

    def test_the_dependency_does_not_run_the_other_way(self, tmp_path):
        """Nothing folds unitdata into df_unittypedata."""
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", ["unittypedata"])

        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"unitdata_files": True}
        )
        assert not changed["hydro"]

    def test_an_undeclared_category_changing_does_not(self, tmp_path):
        """Only the frames a processor asked for should wake it."""
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", ["nodedata"])

        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"transferdata_files": True}
        )
        assert not changed["hydro"]

    def test_a_processor_with_no_recorded_requirement_is_rerun_conservatively(self, tmp_path):
        """First run, cleared cache, or a processor that never finished.

        Nothing is recorded, so its requirements are unknown rather than empty.
        Re-running is the cheap mistake; serving stale GDX is not.
        """
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"nodedata_files": True}
        )
        assert changed["hydro"]

    def test_no_input_change_leaves_an_unrecorded_processor_alone(self, tmp_path):
        """Conservative, not paranoid: with nothing changed there is nothing to do."""
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"nodedata_files": False}
        )
        assert not changed["hydro"]

    def test_demand_grid_still_works(self, tmp_path):
        """The original special case has to survive being generalised."""
        spec = dict(SPEC, demand_grid="elec")
        manager = make_manager(tmp_path, timeseries_specs={"hydro": spec})
        manager.save_processor_requirements("some_processor", [])

        changed = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(spec), {"demanddata_files": True}
        )
        assert changed["hydro"]

    def test_requirements_survive_a_round_trip(self, tmp_path):
        manager = make_manager(tmp_path)
        manager.save_processor_requirements("a", ["nodedata"])
        manager.save_processor_requirements("b", [])
        assert manager.load_processor_requirements() == {"a": ["nodedata"], "b": []}


class TestARebuildAlwaysGetsItsSourceData:
    """BBExcelPipeline reads every source frame, so the two flags cannot diverge.

    ``SourceDataPipeline`` holds its frames as empty DataFrames until ``run()``
    fills them, and ``run()`` is called only when ``reimport_source_excels`` is
    set. A rebuild against a skipped import does not produce a thin workbook: it
    dies on the first column it looks for -- ``KeyError: 'unit'``, from
    ``p_gnu_io_flat`` built out of an empty ``df_unitdata``.

    These go through ``run()`` rather than re-evaluating the expression. The gap
    they cover was open for three commits underneath assertions that re-stated
    the code they were checking, and a copy of the logic agrees with itself
    however wrong it is.
    """

    def test_editing_a_processor_that_reads_no_source_data_still_imports_it(self, tmp_path):
        """The reported crash: edit VRE_PECD, rebuild the workbook from nothing.

        VRE_PECD has no demand_grid and declares no requires_source_data, so it
        is the one processor whose edit reaches the workbook without asking for
        a single source frame on the way.
        """
        specs = {"PV": dict(VRE_SPEC), "District heating demand": dict(DH_SPEC)}
        settle_cache(make_manager(tmp_path, timeseries_specs=specs),
                     stale_processors=("VRE_PECD",))

        manager = make_manager(tmp_path, timeseries_specs=specs)
        manager.run()

        assert not manager.full_rerun, "a stale processor hash is a granular rerun"
        assert manager.rebuild_bb_excel, "a changed processor reaches the workbook"
        assert manager.reimport_source_excels, (
            "the workbook is built from df_unitdata, df_nodedata and four more "
            "frames that stay empty until SourceDataPipeline.run() is called"
        )

    def test_a_settled_cache_rebuilds_nothing(self, tmp_path):
        """The control: without it the assertions above pass on a full rerun."""
        specs = {"PV": dict(VRE_SPEC), "District heating demand": dict(DH_SPEC)}
        settle_cache(make_manager(tmp_path, timeseries_specs=specs))

        manager = make_manager(tmp_path, timeseries_specs=specs)
        manager.run()

        assert not manager.full_rerun
        assert not manager.any_timeseries_changed
        assert not manager.rebuild_bb_excel
        assert not manager.reimport_source_excels


class TestAHorizonChangeRecopiesTheGamsFiles:
    """bb_horizon_weeks is patched into scheduleInit.gms and sizes the t set.

    The horizon reaches the GAMS files through the patch, not through a template
    edit, so the template check cannot see it. A horizon change that did not
    force a full rerun would leave the old horizon in the built folder, and
    nothing in the build would say so.
    """

    def test_a_changed_horizon_forces_a_full_rerun(self, tmp_path):
        settle_cache(make_manager(tmp_path, bb_horizon_weeks=65))

        manager = make_manager(tmp_path, bb_horizon_weeks=70)
        manager.run()

        assert manager.full_rerun
        manager.logger.assert_logged("bb_horizon_weeks")

    def test_an_unchanged_horizon_does_not(self, tmp_path):
        """The control -- otherwise the assertion above passes on any full rerun."""
        settle_cache(make_manager(tmp_path, bb_horizon_weeks=65))

        manager = make_manager(tmp_path, bb_horizon_weeks=65)
        manager.run()

        assert not manager.full_rerun


class TestAChangedBranchShapeRecopiesTheGamsFiles:
    """A branch's end and blend are patched into scheduleInit.gms and read by nothing else.

    So a change to them recopies the GAMS files and reruns no phase. Left out of
    the cache they would stay out of the built folder, as the horizon once did;
    treated like the quantiles they would cost a full rerun for one changed line.
    A branch's length is different: its energy quantile is measured over it, so
    the length is part of the branch's data.
    """

    LONG = {"f02": {"length_days": 252, "end": "continue", "blend_days": 28},
            "f03": {"length_days": 149, "end": "cut", "blend_days": 0}}
    LONG_CUT = {"f02": {"length_days": 252, "end": "cut", "blend_days": 0},
                "f03": {"length_days": 149, "end": "cut", "blend_days": 0}}

    def test_a_changed_end_recopies_and_reruns_nothing(self, tmp_path):
        settle_cache(make_manager(tmp_path, forecast_branches=self.LONG_CUT))

        manager = make_manager(tmp_path, forecast_branches=self.LONG)
        manager.run()

        assert not manager.full_rerun
        assert manager.recopy_gams_files
        assert not manager.any_timeseries_changed
        assert not manager.rebuild_bb_excel

    def test_a_changed_length_reruns_the_series(self, tmp_path):
        settle_cache(make_manager(tmp_path))

        manager = make_manager(tmp_path, forecast_branches=self.LONG)
        manager.run()

        assert manager.full_rerun

    def test_an_unchanged_branch_does_not(self, tmp_path):
        """The control, and the JSON round trip: the cached copy must compare equal."""
        settle_cache(make_manager(tmp_path, forecast_branches=self.LONG))

        manager = make_manager(tmp_path, forecast_branches=self.LONG)
        manager.run()

        assert not manager.full_rerun
        assert not manager.recopy_gams_files


class TestAChangedJumpRecopiesTheGamsFiles:
    """bb_t_jump is patched into scheduleInit.gms, which lays its steps out from it.

    Nothing else reads it, so a change recopies the GAMS files and reruns no
    phase, as a branch's end does. Missed, the built folder would keep solving a
    day at a time under a config that says a week.
    """

    def test_a_changed_jump_recopies_and_reruns_nothing(self, tmp_path):
        settle_cache(make_manager(tmp_path, bb_t_jump=24))

        manager = make_manager(tmp_path, bb_t_jump=168)
        manager.run()

        assert manager.recopy_gams_files
        assert not manager.full_rerun
        assert not manager.any_timeseries_changed and not manager.rebuild_bb_excel

    def test_an_unchanged_jump_does_not(self, tmp_path):
        """The control -- otherwise the assertion above passes on every build."""
        settle_cache(make_manager(tmp_path, bb_t_jump=168))

        manager = make_manager(tmp_path, bb_t_jump=168)
        manager.run()

        assert not manager.recopy_gams_files

    def test_a_cache_from_before_the_key_reads_as_a_day(self, tmp_path):
        """A folder built before bb_t_jump existed solved a day at a time."""
        settle_cache(make_manager(tmp_path))
        path = make_manager(tmp_path).cache_folder / "config_structural.json"
        structural = json_exchange.load_json(path)
        del structural["bb_t_jump"]
        json_exchange.save_json(path, structural)

        manager = make_manager(tmp_path, bb_t_jump=24)
        manager.run()

        assert not manager.recopy_gams_files


class TestAChangedPenaltyRecopiesTheGamsFiles:
    """bb_penalty reaches changes.inc and nothing else, as bb_t_jump reaches scheduleInit.gms."""

    def test_a_changed_penalty_recopies_and_reruns_nothing(self, tmp_path):
        settle_cache(make_manager(tmp_path))

        manager = make_manager(tmp_path, bb_penalty=3010.0)
        manager.run()

        assert manager.recopy_gams_files
        assert not manager.full_rerun
        assert not manager.any_timeseries_changed and not manager.rebuild_bb_excel

    def test_an_unchanged_penalty_does_not(self, tmp_path):
        """The control -- otherwise the assertion above passes on every build."""
        settle_cache(make_manager(tmp_path, bb_penalty=3010.0))

        manager = make_manager(tmp_path, bb_penalty=3010.0)
        manager.run()

        assert not manager.recopy_gams_files

    def test_a_cache_from_before_the_key_reads_as_unset(self, tmp_path):
        """A folder built before bb_penalty existed ran on Backbone's own penalty."""
        settle_cache(make_manager(tmp_path))
        path = make_manager(tmp_path).cache_folder / "config_structural.json"
        structural = json_exchange.load_json(path)
        del structural["bb_penalty"]
        json_exchange.save_json(path, structural)

        manager = make_manager(tmp_path)
        manager.run()

        assert not manager.recopy_gams_files


class TestAnEditedGamsTemplateIsCopiedAgain:
    """A template edit on its own used to reach no build.

    The copy ran only on a full rerun and nothing hashed ``GAMS_files``, so an
    edited scheduleInit.gms stayed out of the built folder while the build said
    nothing had changed. No phase reads the templates, so an edit recopies them
    and reruns nothing else.
    """

    def _templates(self, tmp_path, files):
        folder = tmp_path / "input" / "GAMS_files"
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8")
        return folder

    def test_an_edited_template_is_copied_and_nothing_reruns(self, tmp_path):
        folder = self._templates(tmp_path, {"scheduleInit.gms": "c001 = 2*24+3;"})
        settle_cache(make_manager(tmp_path))
        (folder / "scheduleInit.gms").write_text("c001 = 2*24+6;", encoding="utf-8")

        manager = make_manager(tmp_path)
        manager.run()

        assert manager.recopy_gams_files and not manager.full_rerun
        assert not manager.rebuild_bb_excel and not manager.any_timeseries_changed
        manager.logger.assert_logged("copy the GAMS files")
        manager.logger.assert_not_logged("Nothing changed")

    def test_a_removed_template_counts_as_a_change(self, tmp_path):
        folder = self._templates(tmp_path, {"scheduleInit.gms": "x", "changes.inc": "y"})
        settle_cache(make_manager(tmp_path))
        (folder / "changes.inc").unlink()

        manager = make_manager(tmp_path)
        manager.run()

        assert manager.recopy_gams_files

    def test_untouched_templates_are_not_copied(self, tmp_path):
        """The control -- otherwise the assertions above pass on every build."""
        self._templates(tmp_path, {"scheduleInit.gms": "c001 = 2*24+6;"})
        settle_cache(make_manager(tmp_path))

        manager = make_manager(tmp_path)
        manager.run()

        assert not manager.recopy_gams_files
        manager.logger.assert_logged("Nothing changed since the last run")


class TestTheBuildSaysWhatItWillRerun:
    """The run plan, and the reasons under it.

    Editing one unitdata sheet reruns all three VRE processors, because they
    declare ``requires_source_data = ('unitdata',)``. That is correct and it is
    also indistinguishable from having edited the wrong file -- the build used to
    say only "rerunning necessary steps", from a point in ``run()`` where which
    steps those are has not been decided yet. These pin what a reader is told,
    by substring: the wording is free, the facts in it are not.
    """

    def _prev_config(self, spec=None):
        return {"timeseries_specs": {"hydro": json.loads(json.dumps(spec or SPEC))}}

    def test_the_reason_names_the_source_the_processor_declared(self, tmp_path):
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", ["nodedata"])

        reasons = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"nodedata_files": True}
        )
        assert "nodedata" in reasons["hydro"], (
            "the name of the workbook that woke the processor is the whole answer"
        )

    def test_the_unittypedata_alias_names_unittypedata(self, tmp_path):
        """Naming only unitdata here would read as a mistake.

        The processor asked for unitdata and a unittypedata sheet is what moved.
        They are one table by the time a processor sees them -- see
        merge_unittypedata_into_unitdata -- and the reason has to say so.
        """
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", ["unitdata"])

        reasons = manager._detect_timeseries_spec_changes(
            manager.config, self._prev_config(), {"unittypedata_files": True}
        )
        assert "unittypedata" in reasons["hydro"]
        assert "unitdata" in reasons["hydro"]

    def test_a_changed_processor_file_says_so(self, tmp_path):
        specs = {"PV": dict(VRE_SPEC)}
        settle_cache(make_manager(tmp_path, timeseries_specs=specs),
                     stale_processors=("VRE_PECD",))

        manager = make_manager(tmp_path, timeseries_specs=specs)
        manager.run()

        assert "processor code" in manager.timeseries_change_reasons["PV"]

    def test_a_changed_workbook_is_reported_once_naming_the_sheet(self, tmp_path):
        """One line, not the two that said the same thing.

        _compare_sheet_hashes names the first difference and the caller wraps it;
        the category and the sheet belong in the same sentence.
        """
        reason = CacheManager._compare_sheet_hashes(
            {"Finland_dheat_and_industry.xlsx": {"unitdata_Finland": "new"}},
            {"Finland_dheat_and_industry.xlsx": {"unitdata_Finland": "old"}},
        )
        assert reason == "sheet 'unitdata_Finland' in 'Finland_dheat_and_industry.xlsx'"

    def test_a_different_file_list_is_no_longer_silent(self, tmp_path):
        """The case that used to change a build with nothing in the log."""
        reason = CacheManager._compare_sheet_hashes({"new.xlsx": {}}, {"old.xlsx": {}})
        assert reason and "files" in reason

    def test_identical_hashes_give_no_reason(self, tmp_path):
        """The control -- otherwise every assertion above passes on anything."""
        sheets = {"a.xlsx": {"unitdata_a": "same"}}
        assert CacheManager._compare_sheet_hashes(sheets, dict(sheets)) is None

    def test_the_plan_names_the_phases_and_the_count(self, tmp_path):
        """A workbook edit, read end to end the way a build reads it."""
        specs = {"PV": dict(VRE_SPEC), "District heating demand": dict(DH_SPEC)}
        settle_cache(make_manager(tmp_path, timeseries_specs=specs))

        manager = make_manager(tmp_path, timeseries_specs=specs)
        manager.save_processor_requirements("VRE_PECD", ["unitdata"])
        manager.timeseries_changed = {"PV": True}
        manager.timeseries_change_reasons = {"PV": "unitdata changed and they read it"}
        manager.reimport_source_excels = True
        manager.rebuild_bb_excel = True
        manager._log_run_plan()

        manager.logger.assert_logged("This run will")
        manager.logger.assert_logged("run 1 of 2 timeseries processor(s)")
        manager.logger.assert_logged("rebuild the Backbone input excel")
        manager.logger.assert_logged("Timeseries reruns -- unitdata changed and they read it: PV")
        manager.logger.assert_clean()

    def test_a_settled_cache_says_it_will_do_nothing(self, tmp_path):
        specs = {"PV": dict(VRE_SPEC), "District heating demand": dict(DH_SPEC)}
        settle_cache(make_manager(tmp_path, timeseries_specs=specs))

        manager = make_manager(tmp_path, timeseries_specs=specs)
        manager.run()

        manager.logger.assert_logged("Nothing changed since the last run")
        manager.logger.assert_not_logged("This run will")

    def test_a_full_rerun_does_not_repeat_itself(self, tmp_path):
        """Its one reason is printed above the plan, and every processor shares it."""
        specs = {"PV": dict(VRE_SPEC), "District heating demand": dict(DH_SPEC)}
        manager = make_manager(tmp_path, timeseries_specs=specs, force_full_rerun=True)
        manager.run()

        assert manager.full_rerun
        manager.logger.assert_logged("This run will")
        manager.logger.assert_not_logged("Timeseries reruns --")


class TestSourceExcelsAreLoadedForDeclaringProcessors:
    """A declaring processor must never meet an unloaded SourceDataPipeline.

    ``SourceDataPipeline.run()`` is conditional, and its frames start empty. If
    the cache lets a declaring processor run without forcing the import, the
    processor refuses and writes no GDX -- for a reason the user cannot see.
    """

    @pytest.mark.parametrize("requirement,expected", [(["nodedata"], True), ([], False)])
    def test_a_changed_declaring_processor_forces_the_import(
        self, tmp_path, requirement, expected
    ):
        manager = make_manager(tmp_path, timeseries_specs={"hydro": dict(SPEC)})
        manager.save_processor_requirements("some_processor", requirement)
        manager.timeseries_changed = {"hydro": True}

        recorded = manager.load_processor_requirements()
        forces_import = any(
            manager.timeseries_changed.get(name, False)
            and (spec.get("demand_grid") or recorded.get(spec.get("processor_name"), []))
            for name, spec in manager.config["timeseries_specs"].items()
        )
        assert bool(forces_import) is expected


class TestAChangedVariantChoiceRebuilds:
    """A build's resolved choice of variants is part of what its folder was built from.

    Expectations: tests/expectations/variants.md, G10 and G11. Each build
    has its own output folder and cache, so only its own choice counts: changing
    another build's must leave this one alone.

    ``CacheManager(..., variant=<build name>)`` names the build, and run() stores
    the build's choice in config_structural.json under ``variant_choice`` (the
    mirror of _STRUCTURAL_KEYS above, for a value that is not a config key).
    """

    SENS1 = {"bio-price": {"FI": "high"}}

    def manager(self, tmp_path, variants, build="sens1"):
        output = tmp_path / "output"
        output.mkdir(parents=True, exist_ok=True)
        (tmp_path / "input" / "data_files").mkdir(parents=True, exist_ok=True)
        return CacheManager(
            input_folder=tmp_path / "input",
            output_folder=output,
            config=make_config(variants=variants),
            logger=FakeLogger(),
            variant=build,
        )

    def settle(self, manager):
        settle_cache(manager)
        path = manager.cache_folder / "config_structural.json"
        structural = json_exchange.load_json(path)
        structural["variant_choice"] = manager.config["variants"][manager.variant]
        json_exchange.save_json(path, structural)

    def test_a_changed_choice_rebuilds_the_build(self, tmp_path):
        # G10
        self.settle(self.manager(tmp_path, {"": {}, "sens1": self.SENS1}))
        manager = self.manager(tmp_path, {"": {}, "sens1": {"bio-price": {"FI": "low"}}})
        manager.run()
        assert manager.full_rerun
        manager.logger.assert_logged("variant")

    def test_an_unchanged_choice_does_not(self, tmp_path):
        # The control.
        self.settle(self.manager(tmp_path, {"": {}, "sens1": self.SENS1}))
        manager = self.manager(tmp_path, {"": {}, "sens1": self.SENS1})
        manager.run()
        assert not manager.full_rerun

    def test_another_builds_choice_leaves_this_one_alone(self, tmp_path):
        # G11
        self.settle(self.manager(tmp_path, {"": {}, "sens1": self.SENS1}))
        manager = self.manager(
            tmp_path, {"": {}, "sens1": self.SENS1, "sens2": {"bio-price": "high"}}
        )
        manager.run()
        assert not manager.full_rerun


class TestAnEditedProcessorIsNeverSpared:
    """The pipeline spares a spec whose input record did not move: a cost cell in
    unitdata that a processor is not given must not rebuild its output. The record
    holds no code, though, so an edited processor fed the same input has to run:
    the same input gives another output. It used to be spared, and its old GDX
    kept, with the build saying both that its code changed and that it kept its
    previous output."""

    class Ran(Exception):
        pass

    def pipeline(self, tmp_path, manager, monkeypatch):
        ran = self.Ran

        class Runner:
            def __init__(self, processor_spec, **_):
                self.name = processor_spec["human_name"]

            def run(self):
                raise ran(self.name)

        monkeypatch.setattr(timeseries_pipeline, "ProcessorRunner", Runner)
        # The input record is the same as last time's.
        monkeypatch.setattr(timeseries_pipeline.TimeseriesPipeline, "_input_difference",
                            lambda self, proc: None)
        return timeseries_pipeline.TimeseriesPipeline(TimeseriesPipelineInputs(
            config=manager.config,
            input_folder=tmp_path / "input",
            output_folder=tmp_path / "output",
            cache_manager=manager,
            source_data_pipeline=SimpleNamespace(df_demanddata=pd.DataFrame()),
            logger=FakeLogger(),
        ))

    def test_the_manager_names_the_specs_whose_processor_changed(self, tmp_path):
        specs = {"PV": dict(VRE_SPEC), "DH": dict(DH_SPEC)}
        settle_cache(make_manager(tmp_path, timeseries_specs=specs),
                     stale_processors=("VRE_PECD",))
        manager = make_manager(tmp_path, timeseries_specs=specs)
        manager.run()
        assert manager.processor_code_changed == {"PV"}

    def test_an_edited_processor_runs_although_its_input_is_the_same(self, tmp_path, monkeypatch):
        manager = make_manager(tmp_path, timeseries_specs={"PV": dict(VRE_SPEC)})
        manager.timeseries_changed = {"PV": True}
        manager.processor_code_changed = {"PV"}
        with pytest.raises(self.Ran, match="PV"):
            self.pipeline(tmp_path, manager, monkeypatch).run()

    def test_a_workbook_edit_it_is_not_given_spares_it(self, tmp_path, monkeypatch):
        # The control: the same spec, flagged by a workbook, not by its code.
        manager = make_manager(tmp_path, timeseries_specs={"PV": dict(VRE_SPEC)})
        manager.timeseries_changed = {"PV": True}
        pipeline = self.pipeline(tmp_path, manager, monkeypatch)
        pipeline.run()
        pipeline.logger.assert_logged("keep their previous output")
