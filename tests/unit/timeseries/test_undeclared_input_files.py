"""A processor that reads a file its ``reads_input_files`` does not name.

A processor reads whatever its code opens. ``reads_input_files`` is a separate
list, written by hand, that tells the cache which files to watch, and nothing
else holds the two together. A file read and not listed is watched by nobody:
replace it, and the build serves the series made from the old one.

The check cannot be complete. A processor may open a file with code of its own,
and a processor written elsewhere need not be a ``BaseProcessor`` at all. What it
guards is the code in this repository: the shared readers note every file they
are asked for, and the runner holds that list against the declaration.
"""

from pathlib import Path

from tests._common.processor_contract import hourly_frame, run_fake_processor

DECLARES_NONE = "declares no reads_input_files"
NOT_NAMED = "reads_input_files does not name"

READER = '''
import os

import pandas as pd

from src.timeseries.processors.base_processor import BaseProcessor


class Reader(BaseProcessor):
    reads_input_files = {declared!r}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.input_folder = kwargs["input_folder"]

    def process(self):
        for name in {read!r}:
            self.read_input_csv(os.path.join(self.input_folder, name))
        return {frame}
'''


def run_reader(tmp_path: Path, *, declared: tuple, read: tuple, on_disk: tuple = ()):
    """Run a processor that declares `declared` and reads `read` from its folder."""
    folder = tmp_path / "input" / "timeseries"
    folder.mkdir(parents=True, exist_ok=True)
    for name in set(read) | set(on_disk):
        path = folder / name if not Path(name).is_absolute() else Path(name)
        path.write_text("node,value\nFI,1\n", encoding="utf-8")
    source = READER.format(declared=declared, read=read, frame=hourly_frame())
    return run_fake_processor(tmp_path, "", name="Reader", raw_source=source)


class TestADeclarationThatCoversWhatIsRead:
    def test_says_nothing(self, tmp_path):
        run = run_reader(tmp_path, declared=("*.csv",), read=("a.csv", "b.csv"))
        run.logger.assert_not_logged(NOT_NAMED)
        run.logger.assert_not_logged(DECLARES_NONE)

    def test_the_series_is_written(self, tmp_path):
        run = run_reader(tmp_path, declared=("*.csv",), read=("a.csv",))
        assert run.gdx_files


class TestAFileReadAndNotDeclared:
    def test_is_named_in_a_warning(self, tmp_path):
        run = run_reader(tmp_path, declared=("a.csv",), read=("a.csv", "table.csv"))
        run.logger.assert_logged(NOT_NAMED, level="warn")
        (message,) = run.logger.matching(NOT_NAMED)
        assert "1 file(s)" in message and "table.csv" in message
        assert "a.csv" not in message.replace("table.csv", "")

    def test_the_series_is_still_written(self, tmp_path):
        """A warning, not a refusal: the data read is as good as it was."""
        run = run_reader(tmp_path, declared=("a.csv",), read=("a.csv", "table.csv"))
        assert run.gdx_files

    def test_many_are_counted_after_the_first_three(self, tmp_path):
        extra = ("b.csv", "c.csv", "d.csv", "e.csv")
        run = run_reader(tmp_path, declared=("a.csv",), read=("a.csv",) + extra)
        (message,) = run.logger.matching(NOT_NAMED)
        assert "4 file(s)" in message and "and 1 more" in message

    def test_a_file_outside_the_folder_is_shown_with_its_path(self, tmp_path):
        elsewhere = tmp_path / "elsewhere" / "table.csv"
        elsewhere.parent.mkdir()
        run = run_reader(tmp_path, declared=("a.csv",), read=("a.csv", str(elsewhere)))
        (message,) = run.logger.matching(NOT_NAMED)
        assert str(elsewhere) in message


class TestAProcessorThatDeclaresNothing:
    def test_is_told_which_files_to_name(self, tmp_path):
        run = run_reader(tmp_path, declared=(), read=("a.csv",))
        run.logger.assert_logged(DECLARES_NONE, level="warn")
        (message,) = run.logger.matching(DECLARES_NONE)
        assert "a.csv" in message and "reruns every build" in message

    def test_and_reads_nothing_is_not_warned(self, tmp_path):
        """It may truly read no file. The check answers for the files it saw,
        never for silence, or it would fire on correct code every build."""
        run = run_reader(tmp_path, declared=(), read=())
        run.logger.assert_not_logged(DECLARES_NONE)
        run.logger.assert_not_logged(NOT_NAMED)


class TestAProcessorThatIsNoBaseProcessor:
    def test_is_left_alone(self, tmp_path):
        """Whatever it opens, it opens with code of its own: nothing is seen."""
        run = run_fake_processor(tmp_path, hourly_frame())
        run.logger.assert_not_logged(DECLARES_NONE)
        run.logger.assert_not_logged(NOT_NAMED)
