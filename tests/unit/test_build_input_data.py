"""Tests for the top-level entry module ``build_input_data.py``.

``_patch_gams_file_content`` is a pure string transform with a fixed contract,
so exact values are pinned here -- one of the five cases where pinning is
correct (see tests/README.md).  The arithmetic it performs *is* the contract:
``t_horizon = 24*7*bb_horizon_weeks``, ``dataLength = bb_timeseries_length * 24``,
``t_max`` = window plus horizon rounded up to the next thousand,
``forecastNumber = len(quantiles)``.

The three GAMS templates carry in-file warnings reading "do not edit ... unless
updating also _patch_gams_file_content() in build_input_data.py".  The
``TestRealTemplatesStillMatch`` class is the automated half of that warning: it
fails when a template drifts away from the anchors the patcher searches for,
which would otherwise turn every patch into a silent no-op.
"""

import math
import re

import pytest

import build_input_data
from build_input_data import _patch_gams_file_content
from tests._common.fixtures import FakeLogger, make_config

#: The fixture's default horizon in hours, 24*7*bb_horizon_weeks.
DEF_T_HORIZON = make_config()["bb_horizon_weeks"] * 7 * 24


class TestScheduleInit:
    ANCHOR = "    mSettings('schedule', 'dataLength') =  8760;\n"
    HORIZON = ("    mSettings('schedule', 't_horizon') = 24*7*70;"
               "    // How many active time steps\n")

    @pytest.mark.parametrize("weeks", [3, 52, 65, 104])
    def test_t_horizon_is_the_configured_weeks(self, weeks):
        out = _patch_gams_file_content(
            "scheduleInit.gms", self.HORIZON, make_config(bb_horizon_weeks=weeks)
        )
        assert f"'t_horizon') = 24*7*{weeks};" in out
        assert "24*7*70" not in out
        # Only the week count is replaced; the line's own comment stays.
        assert "// How many active time steps" in out

    def test_t_horizon_patch_is_idempotent(self):
        config = make_config(bb_horizon_weeks=52)
        once = _patch_gams_file_content("scheduleInit.gms", self.HORIZON, config)
        assert _patch_gams_file_content("scheduleInit.gms", once, config) == once

    @pytest.mark.parametrize(
        "length, expected",
        [(1, 24), (2, 48), (365, 8760), (1825, 43800)],
        ids=["1d", "2d", "1y", "5y"],
    )
    def test_data_length_is_days_times_24(self, length, expected):
        out = _patch_gams_file_content(
            "scheduleInit.gms", self.ANCHOR, make_config(bb_timeseries_length=length)
        )
        assert f"'dataLength') =  {expected};" in out
        # The template value must be gone, not merely accompanied.
        assert "=  8760;" not in out or expected == 8760

    def test_forecast_weights_replace_the_probability_block(self):
        content = (
            "    // NOTE: do not edit the lines below in the git version\n"
            "    // unless updating also _patch_gams_file_content() in build_input_data.py\n"
            "    // No restrictions for local versions.\n"
            "    p_mfProbability('schedule', 'f01') = 0.6;\n"
            "    p_mfProbability('schedule', 'f02') = 0.2;\n"
            "    p_mfProbability('schedule', 'f03') = 0.2;\n"
        )
        config = make_config(
            energy_quantiles={"f01": 0.5, "f02": 0.9},
            forecast_weights={"f01": 0.75, "f02": 0.25},
        )

        out = _patch_gams_file_content("scheduleInit.gms", content, config)

        assert "p_mfProbability('schedule', 'f01') = 0.75;" in out
        assert "p_mfProbability('schedule', 'f02') = 0.25;" in out
        # The old three-branch block must be replaced wholesale, not appended to;
        # a leftover f03 would be weighted into the model as a real branch.
        assert "f03" not in out

    def test_the_explanatory_comment_block_survives(self):
        # It is the anchor for the next run's regex. Consuming it would make the
        # patch work exactly once.
        content = (
            "    // NOTE: do not edit the lines below in the git version\n"
            "    // unless updating also _patch_gams_file_content() in build_input_data.py\n"
            "    // No restrictions for local versions.\n"
            "    p_mfProbability('schedule', 'f01') = 0.6;\n"
        )
        out = _patch_gams_file_content("scheduleInit.gms", content, make_config())
        assert "// NOTE: do not edit the lines below" in out

        twice = _patch_gams_file_content("scheduleInit.gms", out, make_config())
        assert twice == out  # idempotent


class TestScheduleInitBranches:
    """The p_forecast block: how long each branch is its own, and how it ends."""

    NOTE = (
        "    // NOTE: do not edit the lines below in the git version\n"
        "    // unless updating also _patch_gams_file_content() in build_input_data.py\n"
        "    // No restrictions for local versions.\n"
    )
    BLOCK = NOTE + (
        "    p_forecast('f02', 'forecastLength') = 3576;\n"
        "    p_forecast('f03', 'forecastLength') = 3576;\n"
    )

    @staticmethod
    def _config(branches):
        return make_config(
            energy_quantiles={"f01": 0.5, **{label: 0.1 for label in branches}},
            forecast_weights={"f01": 1.0, **{label: 0.0 for label in branches}},
            forecast_branches=branches,
        )

    def test_every_branch_states_its_length_in_hours(self):
        out = _patch_gams_file_content("scheduleInit.gms", self.BLOCK, self._config({
            "f02": {"length_days": 252, "end": "continue", "blend_days": 28},
            "f04": {"length_days": 5, "end": "cut", "blend_days": 0},
        }))
        assert "p_forecast('f02', 'forecastLength') = 6048;" in out
        assert "p_forecast('f04', 'forecastLength') = 120;" in out
        # Replaced wholesale: a leftover f03 line would not compile against an f
        # set that stops at f02, and would shape a branch the config never named.
        assert "f03" not in out

    def test_a_continuing_branch_states_its_end_and_its_blend(self):
        out = _patch_gams_file_content("scheduleInit.gms", self.BLOCK, self._config({
            "f02": {"length_days": 252, "end": "continue", "blend_days": 28},
        }))
        assert "p_forecast('f02', 'boundForecastEnds') = 2;" in out
        assert "p_forecast('f02', 'centralBlendLength') = 672;" in out

    def test_a_bound_branch_states_its_end(self):
        out = _patch_gams_file_content("scheduleInit.gms", self.BLOCK, self._config({
            "f02": {"length_days": 7, "end": "bound", "blend_days": 0},
        }))
        assert "p_forecast('f02', 'boundForecastEnds') = 1;" in out

    def test_a_cut_branch_writes_no_end(self):
        # Backbone reads a literal 0 in p_forecast as "not given" and takes the
        # mSettings value, which scheduleInit.gms sets to 0. Writing the 0 would
        # look like a statement and be none.
        out = _patch_gams_file_content("scheduleInit.gms", self.BLOCK, self._config({
            "f02": {"length_days": 5, "end": "cut", "blend_days": 0},
        }))
        assert "boundForecastEnds" not in out
        assert "centralBlendLength" not in out

    def test_no_branch_beside_the_central_one_leaves_no_line(self):
        out = _patch_gams_file_content("scheduleInit.gms", self.BLOCK, self._config({}))
        assert "p_forecast(" not in out
        assert "// NOTE: do not edit the lines below" in out

    def test_the_probability_block_is_not_mistaken_for_it(self):
        # Both blocks sit under the same three comment lines.
        probabilities = self.NOTE + (
            "    p_mfProbability('schedule', 'f01') = 0.6;\n"
            "    p_mfProbability('schedule', 'f02') = 0.4;\n"
        )
        out = _patch_gams_file_content(
            "scheduleInit.gms", probabilities + self.BLOCK,
            self._config({"f02": {"length_days": 5, "end": "cut", "blend_days": 0}}),
        )
        assert out.count("p_mfProbability(") == 2
        assert out.count("p_forecast(") == 1


class TestTimeAndSamples:
    ANCHOR = "    t \"Model time steps\" / t000000 * t020000 /\n"

    @pytest.mark.parametrize(
        "length", [1, 2, 30, 365, 1825], ids=lambda v: f"{v}d"
    )
    def test_t_max_is_rounded_up_to_the_next_thousand(self, length):
        expected = math.ceil((length * 24 + DEF_T_HORIZON) / 1000) * 1000

        out = _patch_gams_file_content(
            "timeAndSamples.inc", self.ANCHOR, make_config(bb_timeseries_length=length)
        )

        assert f"t000000 * t{expected:06d}" in out
        # Six digits, zero padded: GAMS set elements are compared as text, so
        # t11000 and t011000 are different symbols.
        assert len(f"{expected:06d}") == 6

    @pytest.mark.parametrize(
        "weeks, expected", [(52, 18000), (70, 21000), (104, 27000)],
        ids=["52wk", "70wk", "104wk"],
    )
    def test_t_max_follows_the_configured_horizon(self, weeks, expected):
        # One-year window: 8760 h plus 24*7*weeks, rounded up to the next thousand.
        out = _patch_gams_file_content(
            "timeAndSamples.inc", self.ANCHOR,
            make_config(bb_timeseries_length=365, bb_horizon_weeks=weeks),
        )
        assert f"t000000 * t{expected:06d}" in out

    def test_t_max_leaves_room_for_the_horizon_beyond_the_data(self):
        # Property rather than a pinned number: the t index must extend past the
        # modelled data by at least one horizon, or the last solve runs off the end.
        length = 365
        out = _patch_gams_file_content(
            "timeAndSamples.inc", self.ANCHOR, make_config(bb_timeseries_length=length)
        )
        t_max = int(out.split("t000000 * t")[1][:6])
        assert t_max >= length * 24 + DEF_T_HORIZON

    @pytest.mark.parametrize(
        "quantiles, expected",
        [
            ({"f01": 0.5, "f02": 0.1, "f03": 0.9}, "f00 * f03"),
            ({"f01": 0.5}, "f00 * f01"),
            ({}, "f00 * f01"),
        ],
        ids=["three", "one", "none"],
    )
    def test_forecast_range_is_floored_at_f01(self, quantiles, expected):
        # "f00 * f00" is not a valid GAMS range, so an empty quantile set must
        # still declare f01. Backbone filters active forecasts at runtime.
        content = '    f "Forecasts for the short term" / f00 * f03 /\n'
        out = _patch_gams_file_content(
            "timeAndSamples.inc", content, make_config(energy_quantiles=quantiles)
        )
        assert expected in out


class TestChangesInc:
    @pytest.mark.parametrize(
        "quantiles, expected",
        [({"f01": 0.5, "f02": 0.1, "f03": 0.9}, 3), ({"f01": 0.5}, 1), ({}, 0)],
        ids=["three", "one", "none"],
    )
    def test_forecast_number_counts_branches_beside_f00(self, quantiles, expected):
        # mSettings(mType, 'forecasts') counts the branches beside the realization
        # f00, so it equals the quantile count -- not one more. 0 is a deterministic
        # run using f00 alone. See mSettings in ../docs/dictionary.md.
        # 9 is not any of the expected values, so a patch that silently failed to
        # match cannot leave the anchor's own number behind and still pass.
        content = "$if not set forecasts $evalglobal forecastNumber 9\n"
        out = _patch_gams_file_content(
            "changes.inc", content, make_config(energy_quantiles=quantiles)
        )
        assert f"forecastNumber {expected}" in out

    def test_the_user_override_line_is_left_alone(self):
        content = (
            "$if not set forecasts $evalglobal forecastNumber 4\n"
            "$if set forecasts $evalglobal forecastNumber %forecasts%\n"
        )
        out = _patch_gams_file_content("changes.inc", content, make_config())
        assert "$if set forecasts $evalglobal forecastNumber %forecasts%" in out


class TestUnknownFiles:
    @pytest.mark.parametrize(
        "filename",
        ["1_options.gms", "modelsInit.gms", "remove_constraints.inc"],
    )
    def test_other_gams_files_are_copied_verbatim(self, filename):
        content = "mSettings('schedule', 'dataLength') =  8760;\nt000000 * t020000\n"
        assert _patch_gams_file_content(filename, content, make_config()) == content


class TestRealTemplatesStillMatch:
    """The automated half of the "do not edit" warnings in the templates.

    If a template is edited so that an anchor no longer matches, the patch
    becomes a silent no-op: the build still succeeds and the model runs with
    8760 hours of data regardless of what the config asked for. These tests turn
    that into a test failure.
    """

    @pytest.fixture
    def templates(self, src_files_dir):
        return src_files_dir / "GAMS_files"

    def test_schedule_init_data_length_anchor_is_present(self, templates):
        content = (templates / "scheduleInit.gms").read_text(encoding="utf-8")
        out = _patch_gams_file_content(
            "scheduleInit.gms", content, make_config(bb_timeseries_length=2)
        )
        assert out != content, "dataLength anchor no longer matches scheduleInit.gms"
        assert "'dataLength') =  48;" in out

    def test_schedule_init_horizon_anchor_is_present(self, templates):
        # 65 weeks, so a patch that no longer matches cannot pass by leaving the
        # template's own 52 in place.
        content = (templates / "scheduleInit.gms").read_text(encoding="utf-8")
        out = _patch_gams_file_content(
            "scheduleInit.gms", content, make_config(bb_horizon_weeks=65)
        )
        assert "'t_horizon') = 24*7*65;" in out, "t_horizon anchor no longer matches scheduleInit.gms"

    def test_schedule_init_probability_block_anchor_is_present(self, templates):
        content = (templates / "scheduleInit.gms").read_text(encoding="utf-8")
        config = make_config(
            energy_quantiles={"f01": 0.5},
            forecast_weights={"f01": 1.0},
        )
        out = _patch_gams_file_content("scheduleInit.gms", content, config)
        assert "p_mfProbability('schedule', 'f01') = 1;" in out
        assert "p_mfProbability('schedule', 'f02')" not in out

    def test_schedule_init_branch_block_anchor_is_present(self, templates):
        content = (templates / "scheduleInit.gms").read_text(encoding="utf-8")
        config = make_config(
            energy_quantiles={"f01": 0.5, "f02": 0.1},
            forecast_weights={"f01": 0.5, "f02": 0.5},
            forecast_branches={"f02": {"length_days": 7, "end": "bound", "blend_days": 0}},
        )
        out = _patch_gams_file_content("scheduleInit.gms", content, config)
        assert "p_forecast('f02', 'forecastLength') = 168;" in out
        assert "p_forecast('f02', 'boundForecastEnds') = 1;" in out
        assert "p_forecast('f03'" not in out, "p_forecast anchor no longer matches scheduleInit.gms"

    def test_schedule_init_names_no_branch_outside_the_patched_blocks(self, templates):
        # A branch label anywhere else would not compile for a config with fewer
        # branches, since timeAndSamples.inc ends the f set at the last one built.
        content = (templates / "scheduleInit.gms").read_text(encoding="utf-8")
        config = make_config(
            energy_quantiles={"f01": 0.5}, forecast_weights={"f01": 1.0}, forecast_branches={},
        )
        out = _patch_gams_file_content("scheduleInit.gms", content, config)
        code = "\n".join(line.split("//")[0] for line in out.splitlines())
        assert set(re.findall(r"'(f\d\d)'", code)) <= {"f00", "f01"}

    def test_time_and_samples_anchors_are_present(self, templates):
        content = (templates / "timeAndSamples.inc").read_text(encoding="utf-8")
        out = _patch_gams_file_content(
            "timeAndSamples.inc", content, make_config(bb_timeseries_length=2)
        )
        expected = math.ceil((2 * 24 + DEF_T_HORIZON) / 1000) * 1000
        assert f"t000000 * t{expected:06d}" in out
        assert "f00 * f03" in out  # three default quantiles

    def test_changes_inc_anchor_is_present(self, templates):
        # One quantile, so the expected number differs from the template's own
        # default: a patch that no longer matches cannot pass by leaving the
        # template untouched.
        content = (templates / "changes.inc").read_text(encoding="utf-8")
        out = _patch_gams_file_content(
            "changes.inc", content, make_config(energy_quantiles={"f01": 0.5})
        )
        assert out != content, "forecastNumber anchor no longer matches changes.inc"
        assert "$if not set forecasts $evalglobal forecastNumber 1" in out


class TestGamsSettingsSummary:
    """The Finalizing block reports what the patcher wrote into the GAMS files.

    The whole value of that block is that it agrees with the files.  A summary
    free to drift away from them is worse than no summary, so these tests read
    the reported text and the patched templates side by side.
    """

    @pytest.fixture
    def templates(self, src_files_dir):
        return src_files_dir / "GAMS_files"

    @staticmethod
    def _report(config):
        logger = FakeLogger()
        settings = build_input_data._derive_gams_settings(config)
        build_input_data._log_gams_settings(logger, settings)
        return settings, logger

    def test_reported_values_are_the_ones_written_to_the_templates(self, templates):
        # Every value deliberately differs from the template's own default, so a
        # substitution that stopped happening cannot pass by accident.
        config = make_config(
            bb_timeseries_length=40,
            bb_horizon_weeks=52,
            bb_t_jump=168,
            energy_quantiles={"f01": 0.5, "f02": 0.9},
            forecast_weights={"f01": 0.7, "f02": 0.3},
            forecast_branches={"f02": {"length_days": 30, "end": "continue", "blend_days": 7}},
            bb_penalty=3010.0,
        )
        settings, logger = self._report(config)
        reported = "\n".join(logger.messages)

        def patched(name):
            return _patch_gams_file_content(
                name, (templates / name).read_text(encoding="utf-8"), config
            )

        schedule = patched("scheduleInit.gms")
        times = patched("timeAndSamples.inc")
        changes = patched("changes.inc")

        assert f"'t_horizon') = 24*7*{settings['horizon_weeks']};" in schedule
        assert f"{settings['t_horizon']} h ({settings['horizon_weeks']} weeks)" in reported

        assert f"'t_jump') = {settings['t_jump']};" in schedule
        assert "168 h (a week a solve); steps 1 h to 171, 3 h to 198, 6 h to 336, " \
               "24 h to 504, 168 h to 8736" in reported

        assert f"'dataLength') =  {settings['data_length']};" in schedule
        assert str(settings["data_length"]) in reported

        t_range = f"t000000 * t{settings['t_max']:06d}"
        assert t_range in times
        assert t_range in reported

        f_range = f"f00 * {settings['last_f']}"
        assert f_range in times
        assert f_range in reported

        forecasts = f"forecastNumber {settings['forecast_number']}"
        assert forecasts in changes
        assert forecasts in reported

        assert f"$if not set penalty $setglobal penalty {settings['penalty']:g}" in changes
        assert f"{settings['penalty']:g} (bb_penalty)" in reported

        for label, weight in settings["weights"].items():
            assert f"p_mfProbability('schedule', '{label}') = {weight:g};" in schedule
            assert f"{label} {weight:g}" in reported

        assert settings["branches"], "the config above shapes a branch"
        for symbol, label, value in settings["branches"]:
            assert f"p_forecast('{label}', '{symbol}') = {value};" in schedule
            assert f"{symbol} {value}" in reported

    def test_a_deterministic_run_reports_no_probabilities(self):
        _, logger = self._report(make_config(
            energy_quantiles={}, forecast_weights={}, forecast_branches={},
        ))
        reported = "\n".join(logger.messages)
        assert "forecastNumber 0" in reported
        assert "deterministic" in reported

    def test_the_block_stays_short_and_carries_no_warnings(self):
        # A lead-in and one row per patched symbol: t_jump, t_horizon, dataLength, t,
        # f, p_mfProbability, p_forecast and penalty.  The block is a reassurance on a
        # normal build, so growing it is a decision, not an accident.
        _, logger = self._report(make_config())
        assert len(logger.records) == 9
        assert all(level == "none" for level, _ in logger.records)


class TestWindowLengthWarning:
    """A window that is not a whole number of years circulates into another season.

    Backbone carries on from t000001 once the look-ahead passes dataLength, so the
    window's length decides which date follows its last day. Counted against the
    real calendar rather than multiples of 365: the documented whole-range
    window, ``365*35+9``, is exact.
    """

    @staticmethod
    def _warnings(**overrides):
        logger = FakeLogger()
        config = make_config(start_year=1982, end_year=2016, **overrides)
        build_input_data._warn_about_window_length(logger, config)
        return logger.warnings

    @pytest.mark.parametrize(
        "length", [365, 365 * 5, 365 * 10, 365 * 35 + 9], ids=["1y", "5y", "10y", "35y"]
    )
    def test_whole_years_are_silent(self, length):
        assert self._warnings(bb_timeseries_length=length) == []

    def test_a_summer_start_is_a_whole_year_too(self):
        assert self._warnings(bb_timeseries_start="07-01", bb_timeseries_length=365) == []

    def test_three_days_past_a_year_is_tolerated_and_four_is_not(self):
        # 368 is 3 days past a common year and 2 past a leap one; 369 is 4 past a
        # common one. Above the year rather than below, where a leap year would
        # add a day to the miss and blur the edge.
        assert self._warnings(bb_timeseries_length=368) == []
        assert len(self._warnings(bb_timeseries_length=369)) == 1

    def test_800_days_says_where_the_join_lands_and_which_runs_meet_it(self):
        (message,) = self._warnings(bb_timeseries_length=800)
        assert "800" in message
        assert "10 Mar" in message and "01 Jan" in message
        assert "436" in message            # 800 days minus the 364-day (52-week) horizon
        assert "365*2" in message

    def test_a_window_shorter_than_the_horizon_is_met_by_every_solve(self):
        (message,) = self._warnings(bb_timeseries_length=200)
        assert "every solve" in message
        # No run is short enough to avoid the join, so offering that is wrong.
        assert "keep every run" not in message

    def test_the_suggestion_counts_leap_days(self):
        # Any 20 years from 01-01 inside 1982-2016 hold exactly five Feb 29ths.
        (message,) = self._warnings(bb_timeseries_length=365 * 20)
        assert "365*20+5" in message


class TestLongWindowWarning:
    """Beyond five years a multi-year run does not finish, and nothing else says so.

    It is also what keeps the forecast branches honest: they are quantiles across
    the climate windows, and long windows leave few of them.
    """

    @staticmethod
    def _warnings(length):
        logger = FakeLogger()
        config = make_config(start_year=1982, end_year=2016, bb_timeseries_length=length)
        build_input_data._warn_about_long_window(logger, config)
        return logger.warnings

    @pytest.mark.parametrize(
        "length", [365, 365 * 5, 365 * 5 + 2], ids=["1y", "5y", "5y-with-leap-days"]
    )
    def test_five_years_or_less_is_silent(self, length):
        assert self._warnings(length) == []

    @pytest.mark.parametrize("length", [365 * 5 + 3, 365 * 6, 365 * 35 + 9])
    def test_anything_longer_warns(self, length):
        assert len(self._warnings(length)) == 1

    def test_it_says_how_many_windows_the_forecasts_are_built_from(self):
        # Twenty years inside 1982-2016 leaves 36 - 20 = 16 windows.
        (message,) = self._warnings(365 * 20 + 5)
        assert "leaves 16 of them" in message


class TestCheckDependencies:
    def test_reports_a_missing_gams_executable(self, monkeypatch):
        monkeypatch.setattr(build_input_data.shutil, "which", lambda name: None)
        with pytest.raises(RuntimeError) as excinfo:
            build_input_data._check_dependencies()
        # Substring, not the whole message: the wording is free to change.
        assert "gams" in str(excinfo.value).lower()


class TestTheJump:
    """bb_t_jump reaches scheduleInit.gms as t_jump; the template lays its steps out from it."""

    JUMP = ("    mSettings('schedule', 't_jump') = 24;"
            "          // How many time steps the model rolls forward\n")

    @pytest.mark.parametrize("jump", [24, 168])
    def test_t_jump_is_the_configured_hours(self, jump):
        out = _patch_gams_file_content("scheduleInit.gms", self.JUMP, make_config(bb_t_jump=jump))
        assert f"'t_jump') = {jump};" in out
        assert "// How many time steps the model rolls forward" in out

    def test_t_jump_patch_is_idempotent(self):
        config = make_config(bb_t_jump=168)
        once = _patch_gams_file_content("scheduleInit.gms", self.JUMP, config)
        assert _patch_gams_file_content("scheduleInit.gms", once, config) == once

    def test_the_real_template_takes_the_jump(self, src_files_dir):
        content = (src_files_dir / "GAMS_files" / "scheduleInit.gms").read_text(encoding="utf-8")
        out = _patch_gams_file_content("scheduleInit.gms", content, make_config(bb_t_jump=168))
        assert "'t_jump') = 168;" in out, "t_jump anchor no longer matches scheduleInit.gms"
        # The steps, t_end and the forecast jump follow t_jump in the template itself.
        assert "'c000') = mSettings('schedule', 't_jump') + 3;" in out
        assert "'t_forecastJump') = mSettings('schedule', 't_jump');" in out


class TestThePenalty:
    """bb_penalty reaches changes.inc as a global Backbone reads before it sets its
    penalties; unset, the line stays a comment and Backbone keeps its own."""

    ACTIVE = "$if not set penalty $setglobal penalty 3010"
    COMMENT = "* $if not set penalty $setglobal penalty 1e4"

    def _changes(self, src_files_dir, **config):
        content = (src_files_dir / "GAMS_files" / "changes.inc").read_text(encoding="utf-8")
        return _patch_gams_file_content("changes.inc", content, make_config(**config))

    def test_the_real_template_takes_the_penalty(self, src_files_dir):
        out = self._changes(src_files_dir, bb_penalty=3010.0)
        lines = out.splitlines()
        assert self.ACTIVE in lines, "penalty anchor no longer matches changes.inc"
        assert self.COMMENT not in lines

    def test_unset_leaves_the_comment(self, src_files_dir):
        lines = self._changes(src_files_dir).splitlines()
        assert self.COMMENT in lines
        assert not any(line.startswith("$if not set penalty") for line in lines)

    def test_the_patch_is_idempotent_and_reversible(self, src_files_dir):
        once = self._changes(src_files_dir, bb_penalty=3010.0)
        config = make_config(bb_penalty=3010.0)
        assert _patch_gams_file_content("changes.inc", once, config) == once
        undone = _patch_gams_file_content("changes.inc", once, make_config()).splitlines()
        assert self.COMMENT in undone and self.ACTIVE not in undone
