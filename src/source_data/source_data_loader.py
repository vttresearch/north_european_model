import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, List, Dict, Mapping, Optional, Tuple, Iterable, Sequence, Set
import src.utils as utils
from pandas._libs.parsers import STR_NA_VALUES as _PANDAS_NA_STRINGS
import src.source_workbook_shape as source_workbook_shape
from src.infrastructure.logger import IterationLogger

FilterValue = list[str] | list[int]


#: The NA strings pandas is allowed to blank on its own, which is its default set
#: minus the Excel error values.
#:
#: ``#N/A`` is in *both* pandas' defaults and ``utils.EXCEL_ERROR_VALUES``, so
#: without this the reader silently turned every ``#N/A`` into an empty cell and
#: find_excel_error_values could never fire for the one error value Excel produces
#: most. A broken VLOOKUP then reached the model as "not set", and the only sign
#: was a later message about a row with nothing in it.
_NA_STRINGS: tuple = tuple(sorted(
    set(_PANDAS_NA_STRINGS) - {value.upper() for value in utils.EXCEL_ERROR_VALUES}
    - {"#N/A N/A", "#NA"}
))


#: pandas' rename for a repeated header: the second 'capacity' becomes
#: 'capacity.1', the third 'capacity.2'. A column genuinely called 'eff.1' in the
#: spreadsheet matches this too, which is why the base name has to be present in
#: the same sheet before anything is concluded.
_RENAMED_DUPLICATE = re.compile(r"^(?P<base>.+)\.(?P<n>\d+)$")

#: Marks the rows of a variant option, which merge after the base. A sheet's base
#: row and its option row for one key are an option overriding the base, not the
#: sheet repeating itself, so merge_row_by_row tells the two passes apart by it.
VARIANT_PASS_COLUMN = "_variant_pass"

#: What merge_row_by_row treats as instruction rather than data: dropped from
#: the result, never merged, never reachable by a row's arithmetic. A module
#: constant rather than a default argument, which was a mutable set shared by
#: every call.
MERGE_META_COLUMNS: frozenset = frozenset(
    {"_source_file", "_source_sheet", "method", VARIANT_PASS_COLUMN}
)


def _has_no_header(col) -> bool:
    """Whether a column's header cell was left empty in the spreadsheet.

    pandas names such a column ``Unnamed: 7`` after its position, so the two
    spellings -- a genuinely blank label and pandas' stand-in for one -- mean the
    same thing and are tested together. Shared by the reporting and the dropping
    below so they cannot disagree about which columns they are talking about.
    """
    return (
        col is None
        or (isinstance(col, str) and (col.strip() == "" or col.lower().startswith("unnamed:")))
    )


def _frame_source(df: pd.DataFrame, fallback: str = "") -> str:
    """The ``file:sheet`` a frame came from, for a message, or `fallback`.

    read_input_excels stamps every frame with ``_source_file`` and
    ``_source_sheet``; merge_row_by_row drops them again. Anything reporting
    between those two points can name where the problem is, and a count with no
    sheet attached is not something anyone can act on.
    """
    parts = []
    for column in ("_source_file", "_source_sheet"):
        if column in df.columns:
            values = df[column].dropna().astype(str).unique()
            if len(values):
                parts.append(values[0])
    return ":".join(parts) if parts else fallback


def _unittype_key(values: pd.Series) -> pd.Series:
    """`values` reduced to what decides whether two unittypes are the same one.

    Case-insensitive, because GAMS is: a build carrying both ``CHPbio`` and
    ``chpbio`` would write two records into a GDX that has one set element for
    them. The spelling itself is not folded anywhere -- unit names are built from
    it -- so every comparison of a unittype goes through here instead.

    ``astype("string")`` first, and not incidentally. ``unittype`` is not in
    normalize_dataframe's ``lowercase_col_values``, so nothing forces the column to
    text: a sheet whose unittypes all happen to be numbers arrives as ``Float64``,
    where ``.str`` raises and a merge against an object key raises.
    """
    return values.astype("string").str.lower()


def collect_origins(dfs, columns, into=None) -> dict:
    """``{value (lower-cased): {(spelling, "file:sheet"), ...}}`` for `columns`.

    Where a value in the model was written down. A build's late checks speak
    about a merged table, by which point ``merge_row_by_row`` has dropped the
    provenance columns -- so a message can say a node is unusable but not which
    of 44 sheets to open. Collected here, while the per-sheet frames still carry
    ``_source_file``, and handed to whoever reports.

    Keyed case-insensitively but the spelling is kept, because the two together
    are what diagnoses a rename: a sheet holding the same name in a different
    case is not an unrelated sheet, it is the one that was missed.

    `columns` are base names: ``node`` also collects ``node_input1`` and the rest
    of the connection suffixes, because a unit declares its nodes that way.

    Accumulates into `into` when given, so several data types can contribute to
    one index.
    """
    origins = {} if into is None else into
    for df in dfs:
        if df is None or getattr(df, "empty", True):
            continue
        where = _frame_source(df)
        if not where:
            continue
        for column in df.columns:
            if source_workbook_shape.base_column_name(column) not in columns:
                continue
            for value in df[column].dropna().astype(str):
                value = value.strip()
                if value:
                    origins.setdefault(value.lower(), set()).add((value, where))
    return origins


def describe_origins(value, origins, limit: int = 2) -> str:
    """`` (file:sheet)`` for `value`, or empty when nothing recorded it.

    When every sheet holding this value spells it differently, the spelling is
    named too: that is the whole diagnosis of a half-finished rename, and
    'check the node data' is not one.

    Empty rather than "unknown": a message that admits it cannot say where
    something came from has spent a line saying nothing.
    """
    text = str(value).strip()
    entries = origins.get(text.lower())
    if not entries:
        return ""

    exact = sorted(where for spelling, where in entries if spelling == text)
    if exact:
        shown, total = exact, len(exact)
    else:
        # Same name, different case, so nothing matched it. Name the spelling
        # that is there instead -- one of the two sheets has not been renamed.
        others = sorted({f"spelled '{spelling}' in {where}"
                         for spelling, where in entries})
        shown, total = others, len(others)

    rendered = ", ".join(shown[:limit])
    if total > limit:
        rendered += f" and {total - limit} more"
    return f" ({rendered})"


def restore_excel_error_values(df: pd.DataFrame, worksheet) -> pd.DataFrame:
    """Put the Excel error values pandas dropped back into a freshly read frame.

    openpyxl gives an error cell the data type ``e``, and pandas' Excel reader
    turns every such cell into ``NaN`` before ``na_values`` is consulted. So
    ``#REF!``, ``#N/A`` and the rest never reached ``utils.gate_xlsx_frame`` and
    were blanked in silence -- a broken VLOOKUP entered the model as "not set"
    and the only trace was a later complaint about an empty row.

    Restoring the strings here, rather than reporting from the worksheet
    directly, keeps one implementation of what counts as input: the frame then
    goes through the same ``##`` drops, blank-row truncation and gate as
    everything else, and a broken formula in a helper column stays as quiet as
    the author asked.

    Positional, and only valid immediately after ``read_excel(header=0)`` with
    nothing dropped yet: frame row *i* is sheet row *i + 2*, frame column *j* is
    sheet column *j + 1*.
    """
    found: Dict[int, List[Tuple[int, str]]] = {}
    for row in worksheet.iter_rows(min_row=2):
        for cell in row:
            if getattr(cell, "data_type", None) != "e" or cell.value is None:
                continue
            frame_row, frame_col = cell.row - 2, cell.column - 1
            if 0 <= frame_row < len(df.index) and 0 <= frame_col < len(df.columns):
                found.setdefault(frame_col, []).append((frame_row, str(cell.value)))

    # Column at a time, retyped once: a column pandas read as all-NaN is float64,
    # and writing a string into it cell by cell warns on every assignment and is
    # slated to become an error.
    for frame_col, cells in found.items():
        column = df.columns[frame_col]
        df[column] = df[column].astype(object)
        for frame_row, value in cells:
            df.iat[frame_row, frame_col] = value
    return df


def read_input_excels(
    input_folder: Union[Path, str],
    files: Sequence[str],
    sheet_name_prefix: str,
    logger,
    *,
    drop_note_columns: bool = True,
    add_source_cols: bool = True,
    ) -> List[pd.DataFrame]:
    """
    Read Excel sheets whose names start with `sheet_name_prefix` (case-insensitive) from
    each file in `files` and return one DataFrame per matched sheet.

    Cleaning steps
    --------------
    - Drop columns whose header starts with ``##``: the author's own working columns.
      Applied first, so a helper table beside the real one is never validated as input.
    - Drop columns whose header is empty/whitespace or auto-generated as 'Unnamed: x'.
      One sitting *inside* the table rather than past its end is warned about first; one
      past the end is the scratch area and is silent. A sheet where no column has a
      header at all is an error, not an empty result.
    - Report a header used twice. pandas renames the repeat to 'capacity.1', which
      nothing reads, so the column is never used. Reported, never merged: the sheet
      gives no basis for choosing which value wins.
    - Optionally drop any column named exactly 'note' (any casing). Superseded by the
      ``##`` marker above, which is not limited to one name or one column per sheet;
      kept because shipped workbooks still rely on it, and because a note containing an
      underscore would otherwise reach ``drop_underscore_values`` and delete its row.
    - Truncate the DataFrame at the first fully empty row (drop that row and all below).
      An "empty" cell is NA or a string consisting only of whitespace. Warned about only
      when non-empty rows without ``##`` are discarded; trailing blank rows are how every
      sheet ends, and a ``##`` block below them is working material.
    - Drop rows carrying ``##`` in any cell, evaluated after the column drops so that
      scratch text in a helper column cannot delete a row of the real table.
    - Report and blank cells that should hold a number but do not, and cells holding an
      Excel error value, via ``utils.gate_xlsx_frame``.

    Parameters
    ----------
    input_folder : Union[Path, str]
        Directory containing the Excel files.
    files : Sequence[str]
        Filenames (relative to `input_folder`) to scan.
    sheet_name_prefix : str
        Case-insensitive prefix used to select sheets within each workbook.
    logger : IterationLogger
        Logger instance for status messages.
    drop_note_columns : bool, default True
        If True, drop any column named 'note' (any casing).
    add_source_cols : bool, default True
        If True, append '_source_file' and '_source_sheet'.

    Returns
    -------
    List[pd.DataFrame]
        One DataFrame per matched sheet. Returns [] if nothing was loaded.
    """
    dataframes: List[pd.DataFrame] = []
    input_folder = str(input_folder)

    logger.log_status(
        f"Reading Excel files for '{sheet_name_prefix}': {len(files)} file(s) ...",
        level="none"
    )

    for file_name in files:
        file_path = os.path.join(input_folder, file_name)
        try:
            xls = pd.ExcelFile(file_path)
        except Exception as e:
            logger.log_status(f"Unable to open {file_path}: {e}", level="warn")
            continue

        # Match sheets by prefix (case-insensitive)
        matched = [s for s in xls.sheet_names if s.lower().startswith(sheet_name_prefix.lower())]
        if not matched:
            # Warning about missing data sheet already logged in cache manager.
            xls.close()
            continue

        # Gate findings are gathered across the workbook's sheets and said once,
        # below. Per column per sheet is one line when a cell is wrong and a page
        # when an export changed format, and the page is what buries the rest of
        # the build.
        gate_findings = []

        for sheet in matched:
            try:
                # keep_default_na=False so the Excel error values survive to
                # the gate below; _NA_STRINGS restores everything else pandas
                # would have blanked, the empty cell included.
                df = pd.read_excel(xls, sheet_name=sheet, header=0,
                                   keep_default_na=False, na_values=_NA_STRINGS)
                df = restore_excel_error_values(df, xls.book[sheet])
            except Exception as e:
                logger.log_status(
                    f"Failed reading sheet '{sheet}' in '{file_name}': {e}",
                    level="warn"
                )
                continue

            # --- Drop columns the author marked as not the model's ---
            # '##' in a header is the column counterpart of '##' in a data row:
            # one marker, one meaning, and it has to be typed deliberately.
            #
            # It runs before everything below it on purpose. A helper table
            # parked to the right of the real one is scratch work -- half-built
            # formulas, intermediate sums, the occasional #DIV/0! -- and the
            # numeric gate a few lines down would otherwise report all of it as
            # broken input. Dropping first also means a blank spacer column
            # between the two tables has nothing named to its right any more, so
            # it reads as the end of the sheet rather than a hole in it.
            ignored_cols = [
                c for c in df.columns
                if str(c).strip().startswith(utils.IGNORE_MARKER)
            ]
            if ignored_cols:
                df = df.drop(columns=ignored_cols, errors="ignore")

            # --- A sheet with no headers at all cannot be read ---
            # Almost always a blank row above the table: the reader takes row 1
            # as the header, so every column comes back unnamed, all of them are
            # dropped below, and a frame with no columns has every row read as
            # empty -- which truncates the sheet to nothing. Silently, and
            # looking exactly like a sheet that was legitimately empty.
            if df.columns.size and not any(not _has_no_header(c) for c in df.columns):
                logger.log_status(
                    f"[{file_name}:{sheet}] No column has a header, so nothing on the sheet "
                    f"can be identified. The usual cause is a blank row above the header row. "
                    f"The sheet is skipped.",
                    level="error"
                )
                continue

            # --- Drop columns with empty titles (incl. 'Unnamed: x') ---
            # A header left blank means "not part of the table", and past the
            # last named column that is exactly what it is: the scratch area to
            # the right. One with a named column still to its right is a
            # different thing -- a hole in the table, usually a header someone
            # deleted -- and the values under it are being discarded. The header
            # cannot be recovered, so the column goes either way; the difference
            # is whether anyone is told.
            #
            # Ordering note: '##' columns were dropped above, so a spacer between
            # the real table and a declared helper block has nothing named to its
            # right by now and stays silent, as intended.
            cols = list(df.columns)
            last_named = max(
                (i for i, c in enumerate(cols) if not _has_no_header(c)),
                default=-1,
            )
            holes = [
                (i, int(df[c].notna().sum()))
                for i, c in enumerate(cols)
                if _has_no_header(c) and i < last_named
            ]
            if holes:
                carrying = [f"column {i + 1} ({n} values)" for i, n in holes if n]
                empty = [f"column {i + 1}" for i, n in holes if not n]
                detail = "; ".join(filter(None, [
                    ", ".join(carrying),
                    ", ".join(empty),
                ]))
                logger.log_status(
                    f"[{file_name}:{sheet}] {len(holes)} column(s) without a header sit inside "
                    f"the table rather than past its end: {detail}. Their headers cannot be "
                    f"recovered, so they are dropped. Give each a header, or mark it "
                    f"'{utils.IGNORE_MARKER}' if it is working material.",
                    level="warn"
                )

            empty_title_cols = [c for c in cols if _has_no_header(c)]
            if empty_title_cols:
                df = df.drop(columns=empty_title_cols, errors="ignore")

            # Optionally drop 'note' columns (any casing)
            if drop_note_columns:
                note_cols = [c for c in df.columns if isinstance(c, str) and c.lower() == "note"]
                if note_cols:
                    df = df.drop(columns=note_cols, errors="ignore")

            # --- Report a header used twice ---
            # Excel allows two columns to carry the same header; pandas does not,
            # and renames the second 'capacity' to 'capacity.1'. Nothing reads
            # that name, so the column is simply never used, silently.
            #
            # Reported rather than merged. Merging would have to decide which of
            # the two values wins, or how to combine them, and the sheet gives no
            # basis for either -- a wrong answer chosen automatically is worse
            # than a right question asked out loud. The file and sheet are still
            # known here, which is what makes the question answerable.
            #
            # After the '##' drop above, or every helper block would report
            # itself: those columns are all headed '##', so pandas numbers them
            # '##.1', '##.2' and they look exactly like repeated headers.
            present = {str(c) for c in df.columns}
            repeated: Dict[str, List[str]] = {}
            for col in df.columns:
                match = _RENAMED_DUPLICATE.match(str(col))
                if match and match.group("base") in present:
                    repeated.setdefault(match.group("base"), []).append(col)
            if repeated:
                detail = "; ".join(
                    f"'{base}' repeated {len(dups)} time(s), ignoring "
                    + ", ".join(f"{c} ({int(df[c].notna().sum())} values)" for c in dups)
                    for base, dups in repeated.items()
                )
                logger.log_status(
                    f"[{file_name}:{sheet}] Duplicate column header(s): {detail}. Only the "
                    f"first column of each name is read. Give the others their own name, "
                    f"or mark them '{utils.IGNORE_MARKER}' if they are working material.",
                    level="warn"
                )

            # --- Truncate at the first fully empty row ---
            # Treat empty strings/whitespace as NA, then find first all-NA row.
            _tmp = df.replace(r"^\s*$", pd.NA, regex=True)
            row_is_empty = _tmp.isna().all(axis=1)

            if row_is_empty.any():
                first_empty_pos = row_is_empty.values.argmax()  # position (0-based) of first True

                # Same rule as for columns, on the other axis. Trailing blank
                # rows are simply where the table stops and are silent -- every
                # sheet has them. A blank row with real rows still below it is a
                # spacer someone used mid-table, and everything under it is being
                # thrown away. Rows marked '##' are not counted: the row drop
                # below removes them either way, and '##' is what this message
                # tells the author to use.
                below = df.iloc[first_empty_pos:]
                lost = ~(row_is_empty.iloc[first_empty_pos:] | utils.ignored_row_mask(below))
                discarded = int(lost.sum())
                if discarded:
                    logger.log_status(
                        f"[{file_name}:{sheet}] An empty row at row {first_empty_pos + 2} ends "
                        f"the table, so {discarded} row(s) below it are not read. An empty row "
                        f"is where a sheet stops, not a separator inside it. Remove it, or mark "
                        f"the rows below '{utils.IGNORE_MARKER}' if they are working material.",
                        level="warn"
                    )

                df = df.iloc[:first_empty_pos]  # drop the empty row and everything below

            # --- Drop rows the author marked as not the model's ---
            # After the column drops above, deliberately: a '##' typed as free
            # text in a helper column must not delete a real row of the table.
            # Before the gate, for the same reason the column drop is -- a marked
            # row is working material and its half-finished numbers are not
            # something to report.
            ignored_rows = utils.ignored_row_mask(df)
            if ignored_rows.any():
                df = df[~ignored_rows]

            # --- Gate: report cells that should be numbers and are not ---
            # Before the gate: an Excel error value is then reported as itself
            # rather than a second time as the blank the gate leaves behind.
            report_unusable_keys(df, sheet_name_prefix, f"{file_name}:{sheet}", logger)

            # Placed here because this is the only route source workbooks take,
            # so no future reader can forget it. It runs before the comment-row
            # rule in normalize_dataframe, which means an Excel error value is
            # reported rather than being deleted along with its row.
            df = utils.gate_xlsx_frame(df, f"{file_name}:{sheet}", logger,
                                       collector=gate_findings)

            # --- Report columns nothing reads ---
            # Last of the per-sheet checks, and after the '##' and 'note' drops
            # so that the author's own working columns are never named. Headers
            # are still spelled as they were typed here -- normalize_dataframe
            # lower-cases them next -- and the message quotes that spelling,
            # because it is what someone will search a workbook for.
            report_unused_columns(df, sheet_name_prefix, f"{file_name}:{sheet}", logger)

            # Optionally add provenance columns
            if add_source_cols:
                df = df.copy()
                df["_source_file"] = file_name
                df["_source_sheet"] = sheet

            dataframes.append(df)

        if gate_findings:
            logger.log_status(utils.render_gate_findings(file_name, gate_findings),
                              level="error")

        # Closed as soon as the workbook is read, not left to garbage collection.
        # Windows keeps the file locked while the handle is open, so a build that
        # held all 16 of them until it exited made every source workbook
        # read-only in Excel for the length of the run -- which is exactly when
        # someone is most likely to be editing one.
        xls.close()

    if not dataframes:
        # The cache manager warns about a listed file with no matching sheet, and
        # it now looks for the same prefixes this does -- its were truncated, so
        # 'unitdata' and 'unittypedata' were one category to it and the deferral
        # was not quite true.
        return []

    return dataframes


def report_unusable_keys(df: pd.DataFrame, table: str, source: str, logger) -> None:
    """Report rows whose key columns cannot identify anything.

    Two ways a key fails, and neither raises anything downstream:

    A **blank** in a column that says which thing the row is about. The row is
    then about nothing -- it merges under a key of ``None``, or builds a node
    named ``FI00_None`` -- and the only later sign is a table quietly one row
    short.

    A **year that is not a year**. ``1`` means every year and a real year matches
    its own run; anything else, ``0`` most often, matches nothing and the row is
    filtered out with all the rows that legitimately belong to other years. That
    filtering is normal, which is exactly why this has to be said here.

    At error level, like the malformed-cell gate and for the same reason: the
    build still writes its output, but it is marked failed rather than passing
    with data missing.

    Runs before the gate so an Excel error value is reported once, as the error
    value it is, rather than again as the blank the gate turns it into.
    """
    if df.empty:
        return

    # Headers are still spelled as the author typed them here -- this runs before
    # normalize_dataframe lower-cases them -- so every lookup goes through the
    # folded name, and messages quote the spelling in the workbook.
    actual = {str(c).strip().lower(): c for c in df.columns}
    required = [actual[c] for c in source_workbook_shape.REQUIRED_COLUMNS.get(table, ())
                if c in actual]
    describing = [actual[c] for c in ("country", "unittype", "grid", "unit_name_prefix",
                                      "scenario", "year", "emission", "group")
                  if c in actual]

    def _describe(index, row) -> str:
        # The spreadsheet row, so the reader can go straight to the cell. The
        # frame's index still counts data rows in sheet order at this point --
        # the '##' drop and the blank-row truncation both keep it -- and the
        # header occupies row 1.
        shown = []
        for col in describing:
            value = row[col]
            if pd.isna(value):
                continue
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            shown.append(f"{col}={value}")
        # Parenthesised, because the fields are comma-separated and so is the
        # list of offenders around them.
        return f"row {index + 2}" + (f" ({', '.join(shown)})" if shown else "")

    for column in required:
        blank = df[column].isna()
        if not blank.any():
            continue
        offenders = [_describe(i, row) for i, row in df.loc[blank].iterrows()]
        logger.log_status(
            f"[{source}] {int(blank.sum())} row(s) have no '{column}', so nothing "
            f"identifies what they describe: {utils.summarise(offenders)}. "
            "Fill the cell, or delete the row.",
            level="error",
        )

    if "year" in actual:
        years = pd.to_numeric(df[actual["year"]], errors="coerce")
        # NA is apply_whitelist's to report; this is about values that are there
        # and cannot be a year.
        impossible = years.notna() & (years != 1) & ~years.isin(
            list(source_workbook_shape.PLAUSIBLE_YEARS)
        )
        if impossible.any():
            offenders = [_describe(i, row) for i, row in df.loc[impossible].iterrows()]
            logger.log_status(
                f"[{source}] {int(impossible.sum())} row(s) give a year that is "
                f"neither a year nor the '1' that means every year: "
                f"{utils.summarise(offenders)}. Such a row matches no run and is "
                "dropped in silence.",
                level="error",
            )


def report_unused_columns(
    df: pd.DataFrame,
    table: str,
    source: str,
    logger,
    ) -> None:
    """Report columns of `df` that no stage reads, naming `source`.

    A source workbook may hold any column at all; the ones nothing recognises
    are carried through this stage and then dropped, so a mistyped header
    reaches the model as silence rather than as an error. Underscore is a
    node-name separator and a header is free text, which means nothing about a
    wrong name looks wrong -- ``capacty`` sits in a sheet looking exactly like
    ``capacity``, and the unit built from that row simply has no capacity.

    Three remedies, because there are three reasons a column can be here: it is
    misspelled, it is the author's own working material and should say so with
    ``##``, or it names a real Backbone parameter this build does not write yet.
    The check cannot tell them apart -- separating the third would need
    Backbone's dictionary in machine-readable form in this repo, which is
    deliberately not a dependency ("Backbone parameters this build does not write"
    in docs/identified-gaps.html) -- so the message offers all three rather than
    guessing.

    Columns pandas renamed for a repeated header are skipped: the duplicate
    header check has already spoken about them, and one mistake earning two
    warnings trains people to skim.
    """
    if df is None or df.empty:
        return

    present = {str(c) for c in df.columns}
    candidates = [
        c for c in df.columns
        if not str(c).startswith("_")
        and not (
            (match := _RENAMED_DUPLICATE.match(str(c))) and match.group("base") in present
        )
    ]

    unused = source_workbook_shape.unrecognised_columns(candidates, table)
    if not unused:
        return

    # Most values first: a column holding data is likelier to be a real mistake
    # than an empty one, and summarise keeps whatever comes first.
    unused.sort(key=lambda c: int(df[c].notna().sum()), reverse=True)
    named = utils.summarise(
        f"'{c}' ({int(df[c].notna().sum())} values)" for c in unused
    )
    logger.log_status(
        f"[{source}] {len(unused)} column(s) are read by nothing and their values are "
        f"discarded: {named}. Check the spelling against "
        f"docs/source-workbook-conventions.html; start the header with "
        f"'{utils.IGNORE_MARKER}' to mark the column as your own working material; or "
        f"see docs/identified-gaps.html if it is a Backbone parameter this build does "
        f"not write yet.",
        level="warn"
    )


def normalize_dataframe(
    df: pd.DataFrame,
    df_identifier: str,
    logger,
    *,
    allowed_methods: Sequence[str] = ("replace", "replace-partial", "add", "add-non-negative", "multiply", "remove"),
    lowercase_col_values: Sequence[str] = ("scenario", "method"),
    ) -> pd.DataFrame:
    """
    Normalize a DataFrame with consistent column naming, 'method' handling,
    and automatic dtype normalization.

    What it does
    ------------
    1) Lower-cases all column names.
    2) Lower-case column values (lowercase_col_values): lower-cases selected identifier-like columns (e.g. 'scenario').
    3) Remove leading and trailing whitespace from string columns.
    3b) Drop ignored rows: rows where any non-underscore-prefixed column contains a string
       starting with ``##`` are silently removed. Use this to annotate or section off rows
       in the source Excel (e.g. put ``## section header`` in the scenario column). A
       single ``#`` is ordinary data -- it is how every Excel error value starts, and a
       broken formula used to delete its own row.
    4) 'method' column: ensures existence; trims/lower-cases values; unknown methods
       are warned and coerced to 'replace' against `allowed_methods`.
    5) Missing/empties: treat empty strings as NA.
    6) DType conversions via ``utils.standardize_df_dtypes``:
       - Convert empty/NaN columns to Object dtype
       - Convert numeric string columns to Float64
       - NA is preserved, never filled. This is the source side, where pd.NA and
         0 are different things; only the Excel builder collapses them.
    7) Column rename: for **numeric** columns named `*_output1`, drop the suffix to become the base
       name; skip and warn if renaming would collide with an existing column.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame to be normalized. `None` or empty are skipped.
    df_identifier : str
        Fallback identifier for logging. If a DataFrame contains any of
        `['_source_file','_source_sheet','file','sheet','source_file','source_sheet']`,
        a per-DataFrame identifier is derived from their uniform values.
    logger : IterationLogger
        Logger instance for status messages.
    allowed_methods : list[str]
        Allowed values for the 'method' column (case-insensitive). Unknown values default to 'replace'.
    lowercase_col_values : Sequence[str], default ("scenario","method")
        Columns whose **values** should be lower-cased. (The 'method' column is canonicalized separately.)
        'unittype' is deliberately absent -- see step 2 in the body.
    """

    allowed_set = {str(m).strip().lower() for m in allowed_methods}

    # Skip None / empty DataFrames
    if df is None or df.empty:
        return pd.DataFrame()

    df_out = df.copy()

    # 1) Standardize column name case
    df_out.columns = df_out.columns.str.lower()

    # Infer identifier from common source columns if available
    parts = []
    for col in ("_source_file", "_source_sheet", "file", "sheet", "source_file", "source_sheet"):
        if col in df_out.columns:
            vals = df_out[col].dropna().astype(str).unique()
            if len(vals) > 0:
                parts.append(vals[0])
    ident = ":".join(parts) if parts else df_identifier

    # 2) Lower-case selected columns' values
    # 'method' is excluded here and canonicalized on its own in step 4 below,
    # which also has to create it when a sheet does not carry one.
    # 'unittype' must never be added: a unit is named {country}_{unittype}, so
    # folding the column would rename every unit in the model. Two sheets
    # disagreeing about a unittype's spelling are reconciled instead by
    # canonicalize_unittype_and_build_unit, which respells them from unittypedata,
    # and by merge_row_by_row, whose key tuple is folded already.
    for col in lowercase_col_values:
        if col in df_out.columns and col != "method":
            df_out[col] = df_out[col].astype("string").str.lower()

    # 3) Strip leading/trailing whitespace from all string columns
    for col in df_out.columns:
        if pd.api.types.is_string_dtype(df_out[col]) or pd.api.types.is_object_dtype(df_out[col]):
            df_out[col] = df_out[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    # 3b) Drop rows the author marked with '##' in any cell.
    # read_input_excels has normally done this already, before the numeric gate;
    # repeating it is idempotent and is what makes the rule hold for callers that
    # build a frame themselves rather than reading a workbook.
    comment_mask = utils.ignored_row_mask(df_out)
    if comment_mask.any():
        df_out = df_out[~comment_mask].reset_index(drop=True)

    # 4) Ensure and normalize 'method'
    if "method" not in df_out.columns:
        df_out["method"] = "replace"
    method = df_out["method"].astype("string").replace(r"^\s*$", pd.NA, regex=True).str.strip().str.lower()
    method = method.fillna("replace")
    unknown_vals = sorted(set(method.unique()) - allowed_set - {"replace"})
    if unknown_vals:
        logger.log_status(
            f"[{ident}] Unknown method(s) {unknown_vals} encountered; defaulting to 'replace'.",
            level="warn"
        )
        method = method.where(~method.isin(unknown_vals), "replace")
    df_out["method"] = method

    # 5) Treat empty strings as NA.
    # where(~eq) rather than replace(): replace() also tries to downcast the
    # result, which pandas has deprecated and which emits a FutureWarning as soon
    # as an object column is left holding only numbers -- exactly what happens
    # when a comment row is dropped from a two-row sheet. The downcast was never
    # wanted here in any case, since standardize_df_dtypes decides every dtype on
    # the next line.
    df_out = df_out.where(~df_out.eq(""), pd.NA)

    # 6) dtype conversions (empty→object, numeric strings→Float64)
    df_out = utils.standardize_df_dtypes(df_out)
    numeric_cols = list(df_out.select_dtypes(include=["Float64"]).columns)

    # 7) Drop '_output1' suffix from **numeric** column names (avoid collisions)
    to_rename: Dict[str, str] = {}
    collisions: Dict[str, str] = {}
    for c in numeric_cols:
        if isinstance(c, str) and c.endswith("_output1"):
            new = c[:-8]
            if new in df_out.columns:  # would collide -> skip + warn
                collisions[c] = new
            else:
                to_rename[c] = new

    if collisions:
        pairs = ", ".join(f"{old} -> {new}" for old, new in collisions.items())
        logger.log_status(
            f"[{ident}] Skipped renaming due to existing column name(s): {pairs}.",
            level="warn"
        )

    if to_rename:
        df_out = df_out.rename(columns=to_rename)

    return df_out


def drop_underscore_values(
    df: pd.DataFrame,
    df_identifier: str,
    logger,
    ) -> pd.DataFrame:
    """
    Detect and drop rows containing underscores in string column values.

    Scans all string/object columns whose name does not start with "_".
    Rows where any checked column contains an underscore are dropped.
    Warnings are logged with examples of the offending values.

    Parameters
    ----------
    df : pandas.DataFrame
        Normalized DataFrame to check.
    df_identifier : str
        Identifier used in log messages.
    logger : IterationLogger
        Logger instance for status messages.

    Returns
    -------
    pandas.DataFrame
        DataFrame with offending rows removed.
    """
    if df is None or df.empty:
        return df

    # Check string/object columns, excluding internal columns (starting with "_")
    str_cols = [c for c in df.columns
                if (pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c]))
                and not str(c).startswith("_")]

    bad_mask = pd.Series(False, index=df.index)
    examples_per_col: Dict[str, List[str]] = {}

    for c in str_cols:
        m = df[c].astype("string").str.contains("_", na=False)
        if m.any():
            bad_mask |= m
            examples_per_col[c] = list(df.loc[m, c].dropna().astype(str).unique()[:5])

    if bad_mask.any():
        total_bad = int(bad_mask.sum())
        example_str = "; ".join(f"{col}: {vals}" for col, vals in list(examples_per_col.items())[:4])
        logger.log_status(
            f"[{df_identifier}] Underscores detected in {total_bad} row(s) across columns "
            f"[{', '.join(examples_per_col.keys())}]. Examples -> {example_str}",
            level="warn"
        )
        df = df.loc[~bad_mask].copy()
        logger.log_status(
            f"[{df_identifier}] Dropped {total_bad} row(s) containing underscores.",
            level="warn"
        )

    return df


def build_node_column(
    df: pd.DataFrame,
    logger=None,
    ) -> pd.DataFrame:
    """
    Add a 'node' column to the DataFrame by concatenating country and grid identifiers.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing at minimum 'country' and 'grid' columns.
        Optional 'node_suffix' column can be included for more specific node naming.
    logger : IterationLogger, optional
        Logger instance for status messages.

    Notes:
    ------
    The node format is: "{country}_{grid}" or "{country}_{grid}_{node_suffix}"
    when node_suffix is present and not empty.
    """
    if df.empty: return df

    # Check that required columns exist in the DataFrame
    required_columns = ["country", "grid"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        if logger is not None:
            logger.log_status(
                f"[{_frame_source(df, 'nodedata')}] No node names can be built without "
                f"{', '.join(missing_columns)}, so all {len(df)} row(s) of this sheet are "
                f"dropped. Add the column, or mark the sheet '{utils.IGNORE_MARKER}' if it "
                f"is not input.",
                level="warn"
            )
        return pd.DataFrame()

    # Create node column with optional suffix if available
    if "node_suffix" in df.columns:
        # Apply function to each row: combine country and grid, add suffix if it exists and is not empty
        df['node'] = df.apply(
            lambda row: f"{row['country']}_{row['grid']}" +
                        (f"_{row['node_suffix']}" if pd.notnull(row['node_suffix']) else ""),
            axis=1
        )
    else:
        # Simple case: just combine country and grid
        df['node'] = df.apply(lambda row: f"{row['country']}_{row['grid']}", axis=1)

    return df


def build_unit_grid_and_node_columns(
    df_unitdata: pd.DataFrame,
    df_unittypedata: pd.DataFrame,
    logger=None,
    *,
    country_col: str = "country",
    unittype_col: str = "unittype",
    ) -> pd.DataFrame:
    """
    Add node_<put> columns (e.g., node_output1, node_input1) without merging full tech tables.

    Assumes both DataFrames have been normalized (blank markers already converted to NA).

    Rules:
      - grid_<put> is fetched by unittype from df_unittypedata (first row per unittype,
        matched case-insensitively).
      - node = f"{country}_{grid}" and ONLY if 'node_suffix_<put>' exists & is non-blank, append "_<suffix>".
      - No generic suffix fallback.
      - Does not drop or modify existing columns.

    Parameters
    ----------
    df_unitdata : pd.DataFrame
        Must include [country_col, unittype_col].
        May include per-connection 'node_suffix_<put>'.
    df_unittypedata : pd.DataFrame
        Must include [unittype_col] and any subset of 'grid_<put>' columns.
        If multiple rows per unittype exist, the first is used.
    logger : IterationLogger, optional
        Logger instance for status messages.
    country_col : str
        Column name in df_unitdata used for country.
    unittype_col : str
        Column name in df_unitdata used for join key.

    Returns
    -------
    pd.DataFrame
        Copy of df_unitdata with added node_<put> columns.
    """
    out = df_unitdata.copy()

    if df_unitdata.empty or df_unittypedata.empty:
        return out

    # Determine which grid_input1...5, grid_output1...5 are used in the unittype data
    candidate_puts = [f"input{i}" for i in range(1, 6)] + [f"output{i}" for i in range(1, 6)]
    puts = [p for p in candidate_puts if f"grid_{p}" in df_unittypedata.columns]
    if not puts:
        if logger is not None:
            logger.log_status(
                (f"[{_frame_source(df_unitdata, 'unitdata')}] The unittypedata table has no "
                 "grid_input1...5 or grid_output1...5 column, so no unit gets a grid or a node. "
                 "Check the sheet names and the unittypedata_files list in the config file."),
                level="warn",
            )
        return out

    # Build a compact lookup: first tech row per unittype. Folded rather than
    # taken as written, because canonicalize_unittype_and_build_unit is not the
    # only caller -- the sweeps and the topology tests call this on their own.
    if unittype_col not in df_unittypedata.columns or unittype_col not in out.columns:
        return out
    techs = (
        df_unittypedata
        .assign(_key=_unittype_key(df_unittypedata[unittype_col]))
        .sort_values(by=["_key"])
        .drop_duplicates(subset=["_key"], keep="first")
        .set_index("_key")
    )

    # Note: a unittype absent from unittypedata is not warned about here --
    # merge_unittypedata_into_unitdata reports it once, after the whitelist.

    # Construct node_<put> per connection using map
    unittype_series = _unittype_key(out[unittype_col])
    country_series = out[country_col].astype(object)

    for p in puts:
        grid_col = f"grid_{p}"
        # map -> may yield NaN if this put is not defined for the unittype
        grids = unittype_series.map(techs[grid_col]) if grid_col in techs.columns else pd.Series(np.nan, index=out.index)

        # mask: valid grid (not NaN — blank markers are already NA after normalization)
        valid = grids.notna()

        # pd.NA, not np.nan: these are object columns, and object columns use
        # pd.NA for missing. A bare float NaN here reaches every downstream
        # consumer that expects the normalized convention.
        grid = pd.Series(pd.NA, index=out.index, dtype=object)
        grid.loc[valid] = grids[valid].astype(str)
        out[f"grid_{p}"] = grid

        node = pd.Series(pd.NA, index=out.index, dtype=object)

        # Build base where valid
        base = country_series[valid].astype(str) + "_" + grids[valid].astype(str)

        # Append per-connection suffix only if present & non-blank
        suffix_col = f"node_suffix_{p}"
        if suffix_col in out.columns:
            suffix = out.loc[valid, suffix_col].astype(object)
            use_suffix = suffix.notna()
            node.loc[valid & ~use_suffix] = base
            node.loc[valid & use_suffix] = base[use_suffix] + "_" + suffix[use_suffix].astype(str)
        else:
            node.loc[valid] = base

        out[f"node_{p}"] = node

    return out


def build_from_to_columns(
    df: pd.DataFrame,
    logger=None,
    ) -> pd.DataFrame:
    """
    Constructs 'from_node' and 'to_node' columns using 'from_country', 'to_country', 'grid', and optional suffixes.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing 'from_country', 'to_country', 'grid', and optionally 'from_suffix', 'to_suffix'.
    logger : IterationLogger, optional
        Logger instance for status messages.

    Returns:
    --------
    pandas.DataFrame
        DataFrame with new 'from_node', 'to_node' columns added.
        Returns empty DataFrame if required columns are missing.
    """
    if df.empty: return df

    required_columns = ['from_country', 'to_country', 'grid']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        if logger is not None:
            logger.log_status(
                f"[{_frame_source(df, 'transferdata')}] No link ends can be built without "
                f"{', '.join(missing_columns)}, so all {len(df)} row(s) of this sheet are "
                f"dropped. Add the column, or mark the sheet '{utils.IGNORE_MARKER}' if it "
                f"is not input.",
                level="warn"
            )
        return pd.DataFrame()


    df = df.copy()

    # Fill suffix columns with empty strings if missing or NaN
    for suffix_col in ['from_suffix', 'to_suffix']:
        if suffix_col not in df.columns:
            df[suffix_col] = ''
        else:
            df[suffix_col] = df[suffix_col].fillna('').astype(str)

    # Build from_node and to_node with optional suffixes.
    # astype(str) mirrors build_node_column, which stringifies via an f-string:
    # without it, a country or grid cell holding anything but a string (a date
    # Excel auto-converted, a number, a bool) raises TypeError on the '+' instead
    # of producing a node name. The two functions do the same job and must
    # tolerate the same input.
    df['from_node'] = (df['from_country'].astype(str) + '_' + df['grid'].astype(str)
                       + df['from_suffix'].apply(lambda x: f'_{x}' if x else ''))
    df['to_node']   = (df['to_country'].astype(str)   + '_' + df['grid'].astype(str)
                       + df['to_suffix'].apply(lambda x: f'_{x}' if x else ''))

    return df


def canonicalize_unittype_and_build_unit(
    df: pd.DataFrame,
    df_unittypedata: pd.DataFrame,
    logger=None
    ) -> pd.DataFrame:
    """
    Respell 'unittype' the way unittypedata spells it, and build the 'unit' column.

    A unitdata sheet names its technology with a 'unittype'. This rewrites that
    value to the spelling df_unittypedata uses, so that two sheets writing
    'CHPbio' and 'chpbio' describe one unit rather than two -- GAMS has one set
    element for both, and a GDX carrying two records for it is rejected.

    The respelling has to happen before merge_row_by_row keys on 'unittype', which
    is why it lives here rather than anywhere later.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing at minimum 'country' and 'unittype' columns.
        Optional 'unit_name_prefix' column can be included for more specific unit naming.
    df_unittypedata : pandas.DataFrame
        Reference DataFrame whose 'unittype' column decides the spelling.
    logger : IterationLogger, optional
        Logger instance for status messages.

    Returns:
    --------
    pandas.DataFrame
        Input DataFrame with 'unittype' respelled and a 'unit' column added.
        Returns empty DataFrame if required columns are missing.

    Notes:
    ------
    - Matching is case-insensitive; nothing else about the value is interpreted.
    - The 'unit' format is: "{country}_{unittype}" or "{country}_{unit_name_prefix}_{unittype}"
      when unit_name_prefix is present and not empty
    - A unittype df_unittypedata does not declare keeps the sheet's own spelling.
      It gets no grids, no nodes and no type-level defaults, so nothing of it
      reaches the model; merge_unittypedata_into_unitdata reports it once, after
      the whitelist has decided the row is wanted.
    """
    # Return input data if empty unittypedata
    if df.empty or df_unittypedata.empty:
        return df

    # Check that required columns exist in the DataFrame
    required_columns = ["country", "unittype"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        if logger is not None:
            logger.log_status(
                f"[{_frame_source(df, 'unitdata')}] No unit names can be built without "
                f"{', '.join(missing_columns)}, so all {len(df)} row(s) of this sheet are "
                f"dropped. Add the column, or mark the sheet '{utils.IGNORE_MARKER}' if it "
                f"is not input.",
                level="warn"
            )
        return pd.DataFrame()

    if "unittype" in df_unittypedata.columns:
        # First row per unittype wins, matching build_unit_grid_and_node_columns
        # and merge_unittypedata_into_unitdata, which say the same about their own
        # lookups.
        spellings = (
            df_unittypedata
            .assign(_key=_unittype_key(df_unittypedata["unittype"]))
            .drop_duplicates(subset=["_key"], keep="first")
            .set_index("_key")["unittype"]
        )
        canonical = _unittype_key(df["unittype"]).map(spellings)
        # fillna rather than a where(): it yields pd.NA in an object column when
        # both sides are missing, which is the convention the source stage keeps.
        df["unittype"] = canonical.fillna(df["unittype"])

    # A row with no unittype cannot be named. Reported here rather than later
    # because it is a property of the row and _source_file is still attached;
    # counted rather than listed because the rows have nothing to list.
    blank = df["unittype"].isna()
    if blank.any() and logger is not None:
        # Say which rows. The cell is empty by the time anyone looks -- often
        # because it held an Excel error the gate blanked -- so the only way back
        # to it is the rest of the row: the country, and whatever else the sheet
        # uses to tell one unit from another.
        describing = [c for c in ("country", "unit_name_prefix", "scenario", "year")
                      if c in df.columns]

        def _shown(value):
            # A year read as 2030.0 is the same year, and a reader searching the
            # workbook for it will not find that spelling.
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)

        offenders = [
            ", ".join(f"{col}={_shown(row[col])}" for col in describing
                      if pd.notna(row[col])) or "no other identifying column"
            for _, row in df.loc[blank].iterrows()
        ]
        logger.log_status(
            f"[{_frame_source(df, 'unitdata')}] {int(blank.sum())} row(s) have no "
            "unittype, so no unit can be named from them: "
            f"{utils.summarise(offenders)}. If the cell looks filled in the "
            "workbook, check whether it holds an Excel error value -- those are "
            "reported separately and read as not set.",
            level="warn"
        )

    # Create unit column with optional prefix if available
    if "unit_name_prefix" in df.columns:
        # Apply function to each row: combine country and unittype, add prefix if it exists and is not empty
        df['unit'] = df.apply(
            lambda row: f"{row['country']}" +
                        (f"_{row['unit_name_prefix']}" if pd.notnull(row['unit_name_prefix']) else "") +
                        f"_{row['unittype']}",
            axis=1
        )
    else:
        # Simple case: just combine country and unittype
        df['unit'] = df.apply(
            lambda row: f"{row['country']}_{row['unittype']}",
            axis=1
        )

    return df



def merge_unittypedata_into_unitdata(
    df_unitdata: pd.DataFrame,
    df_unittypedata: pd.DataFrame,
    logger,
    origins: dict | None = None,
    ) -> pd.DataFrame:
    """
    Merge type-level technical parameters from df_unittypedata into df_unitdata.

    df_unitdata values take priority: type-level values only fill cells that are
    NA in df_unitdata.  Columns already handled by earlier enrichment steps and
    meta/identity columns are excluded from the transfer.

    A unittype that matches nothing in df_unittypedata is a misconfiguration, and
    a total one: the unit gets no grids and no nodes either, so create_p_gnu_io
    writes it no connection and drop_redundant_units removes it. Reported here
    rather than earlier because it is a cross-reference, not a property of the row,
    and should speak only about rows this run actually uses.

    Excluded from transfer
    ----------------------
    - 'unittype'      — join key (already in df_unitdata)
    - 'grid_*'        — already added by build_unit_grid_and_node_columns
    - 'node_*'        — already added by build_unit_grid_and_node_columns
    - meta columns    — scenario, year, country, unit_name_prefix, method,
                        _source_file, _source_sheet

    Parameters
    ----------
    df_unitdata : pd.DataFrame
        Unit-level data, already enriched with unittype, grid_*, and node_* columns.
    df_unittypedata : pd.DataFrame
        Type-level data keyed by unittype.
    logger : IterationLogger
        Logger instance for status messages.
    origins : dict, optional
        ``{unittype: {"file:sheet"}}`` from collect_origins. Names the sheet an
        unmatched unittype was written in -- by this point merge_row_by_row has
        dropped the provenance columns, and 'check spelling' is not an
        instruction anyone can follow across 44 sheets.

    Returns
    -------
    pd.DataFrame
        df_unitdata enriched with type-level parameter defaults wherever
        df_unitdata had NA.
    """
    if df_unitdata.empty or df_unittypedata.empty:
        return df_unitdata
    # Not a KeyError: after the logger exists this stage warns and carries on.
    # A frame without the column is an unmigrated sheet, which report_unused_columns
    # has already named by file and sheet.
    if 'unittype' not in df_unitdata.columns or 'unittype' not in df_unittypedata.columns:
        return df_unitdata

    _EXCLUDE = {
        'unittype',
        'scenario', 'year', 'country', 'unit_name_prefix',
        'method', '_source_file', '_source_sheet',
    }

    type_cols = [
        col for col in df_unittypedata.columns
        if col not in _EXCLUDE
        and not col.startswith('grid_')
        and not col.startswith('node_')
    ]

    # Reported before the early return below: a unittypedata sheet carrying only
    # 'unittype' and its grid columns yields no type_cols at all, and a unit
    # matching nothing in it is exactly as broken there as anywhere else.
    unit_keys = _unittype_key(df_unitdata['unittype'])
    known = set(_unittype_key(df_unittypedata['unittype']).dropna())
    unmatched_mask = unit_keys.notna() & ~unit_keys.isin(known)
    if unmatched_mask.any():
        # Most units first: which unittype is misspelled is a question about how
        # much of the model it costs.
        # Listed in full, one per line, rather than through utils.summarise:
        # every one of these has to be fixed before the model is whole, and
        # summarise is for the case where the count is the point. A rename
        # touching a dozen sheets is exactly when three names and a number leave
        # the reader no better off. Ordered by how many units each costs.
        #
        # Grouped by the folded key so two spellings of one name are one line,
        # but named by the spelling the sheet carries. The folded key is not
        # something anyone typed: Excel's Find would not reach it, and
        # describe_origins would fail its exact match against it and call every
        # mixed-case unittype a half-finished rename.
        origins = origins or {}
        spelling_of = (
            pd.DataFrame({'_key': unit_keys[unmatched_mask],
                          '_name': df_unitdata.loc[unmatched_mask, 'unittype'].astype(str)})
            .drop_duplicates(subset=['_key'], keep='first')
            .set_index('_key')['_name']
        )
        lines = [
            f"    '{spelling_of[key]}' ({count} unit(s))"
            f"{describe_origins(spelling_of[key], origins) or ' (source unknown)'}"
            for key, count in unit_keys[unmatched_mask].value_counts().items()
        ]
        logger.log_status(
            f"[merge_unittypedata_into_unitdata] {len(lines)} unittype(s) that no "
            "unittypedata declares. Those units get no type-level defaults and no "
            "connections, so nothing of them reaches the model:\n"
            + "\n".join(lines)
            + "\n  Check the spelling against the unittypedata sheets, and that "
              "every unittypedata file is listed in the config.",
            level="warn"
        )

    if not type_cols:
        return df_unitdata

    # One row per unittype (first wins). The type side's own 'unittype' column is
    # dropped, so the canonical spelling df_unitdata already carries is the one
    # that survives the join.
    type_lookup = (
        df_unittypedata[['unittype'] + type_cols]
        .assign(_key=_unittype_key(df_unittypedata['unittype']))
        .drop_duplicates(subset=['_key'], keep='first')
        .drop(columns=['unittype'])
    )

    # Left join; overlapping columns get a '_type' suffix on the type side
    merged = (
        df_unitdata
        .assign(_key=unit_keys)
        .merge(type_lookup, on='_key', how='left', suffixes=('', '_type'))
        .drop(columns=['_key'])
    )

    # For each overlapping column: fill NA in the original with the type value
    for type_col in [c for c in merged.columns if c.endswith('_type')]:
        orig_col = type_col[:-5]  # strip '_type' (5 chars)
        if orig_col in merged.columns:
            na_mask = merged[orig_col].isna()
            merged.loc[na_mask, orig_col] = merged.loc[na_mask, type_col]
        merged.drop(columns=[type_col], inplace=True)

    # A column the join filled nothing into keeps the Float64 dtype it had on the
    # unittype side, which breaks the all-NA-is-object rule: an empty numeric and
    # an empty text column must stay indistinguishable so no consumer can assume
    # a dtype. Retyped narrowly rather than by re-running standardize_df_dtypes,
    # which would copy the whole frame on a hot path for a handful of columns.
    for col in type_cols:
        if col in merged.columns and merged[col].isna().all():
            merged[col] = merged[col].astype('object')

    return merged


def expand_all_country(
    df: pd.DataFrame,
    country_codes: list,
    ) -> pd.DataFrame:
    """
    Expand rows with country='all' into one row per entry in country_codes.

    Rows whose 'country' column (case-insensitive) equals 'all' are replaced by
    one copy per entry in country_codes, with 'country' set to that code.
    All other rows are unchanged. If the DataFrame has no 'country' column, it
    is returned as-is.

    Call this before apply_blacklist so that the expanded rows are subject to
    the same grid/node exclusion rules as explicitly country-coded rows.
    """
    if df.empty or 'country' not in df.columns:
        return df

    mask_all = df['country'].astype(str).str.lower() == 'all'
    if not mask_all.any():
        return df

    rows_other = df[~mask_all]
    all_rows = df[mask_all]
    expanded_parts = [all_rows.assign(country=code) for code in country_codes]
    expanded_df = pd.concat(expanded_parts, ignore_index=True)
    result = pd.concat([rows_other, expanded_df], ignore_index=True)
    # Restore original dtypes: concat misassigns types when one partition has all-NA values
    return result.astype(df.dtypes.to_dict())


def apply_whitelist(
    df: pd.DataFrame,
    filters: Mapping[str, FilterValue] | None,
    logger: IterationLogger,
    df_identifier: str,
    ) -> pd.DataFrame:
    """
    Apply AND-combined whitelist filters to a DataFrame, tolerantly.
    Missing filter columns never raise; they are logged and skipped.

    Matching semantics
    ------------------
    - Applies each (column -> allowed values) filter sequentially (logical AND).
    - Case-insensitive matching for string-typed columns.
    - Special always-include values (if the corresponding filter key is present):
        * scenario: include 'all' (case-insensitive) in addition to provided values
        * year    : include 1 in addition to provided values

    A blank ``scenario`` or ``year`` cell matches nothing and the row is dropped.
    That is deliberate -- a row has to say which run it belongs to, and reading a
    blank as 'all' would silently promote an unfinished row into every scenario
    -- but it used to happen without a word, which made an empty cell look
    exactly like a row this run does not cover. It is reported now.
    """
    # Fast exits for None/empty/no-filters
    if df is None:
        return pd.DataFrame()
    if df.empty or not filters:
        return df

    df_out = df.copy()

    source = _frame_source(df, df_identifier)

    # Counted against the incoming frame, before any filter narrows it. A blank
    # here is not "every run", it is a row that never says which run it belongs
    # to; astype(str) below renders pd.NA as the literal '<NA>', so it drops out
    # either way and counting is what makes the drop visible. Counted inside the
    # loop it was counted against what the previous filter had left -- so a blank
    # year went unsaid whenever the scenario filter had already dropped that row,
    # and unsaid entirely once the frame was empty and the loop broke.
    blank: Dict[str, int] = {
        col: int(df[col].isna().sum())
        for col in ("scenario", "year")
        if col in filters and col in df.columns and df[col].isna().any()
    }

    # Apply each filter with AND semantics
    for col, val in filters.items():
        if col not in df_out.columns:
            logger.log_status(f"[{df_identifier}] Whitelist skipped: missing column '{col}'.", level="warn")
            continue

        vals = val

        if col == "scenario":
            # Include 'all' (universal)
            allowed = {str(v).lower() for v in (vals + ["all"])}
            s = df_out[col].astype(str).str.lower()
            df_out = df_out[s.isin(allowed)]

        elif col == "year":
            # Include 1 (universal)
            allowed_set = set(vals + [1])
            df_out = df_out[df_out[col].isin(allowed_set)]

        else:
            # Case-insensitive for strings; exact for non-strings
            if pd.api.types.is_string_dtype(df_out[col]):
                allowed = {str(v).lower() for v in vals}
                s = df_out[col].astype(str).str.lower()
                df_out = df_out[s.isin(allowed)]
            else:
                df_out = df_out[df_out[col].isin(vals)]

        if df_out.empty:
            break  # Short-circuit: nothing left

    if blank:
        detail = ", ".join(f"{count} with no {col}" for col, count in blank.items())
        logger.log_status(
            f"[{source}] {detail}, so those row(s) are not read. A row states which "
            f"scenario and year it belongs to; write 'all' and 1 for one that belongs "
            f"to every run.",
            level="warn"
        )

    return df_out


def apply_blacklist(
    df_input: pd.DataFrame,
    filters: Mapping[str, FilterValue],
    ) -> pd.DataFrame:
    """
    Filter DataFrame by excluding rows containing blacklisted values.

    Parameters:
    -----------
    df_input : pandas.DataFrame
        The DataFrame to be filtered
    filters : dict
        Dictionary of {column_name: blacklisted_values} pairs

    Notes:
    ------
    - String comparisons are case-insensitive
    - A column the frame does not have is skipped without a word, which is why
      this takes no logger: on unitdata the absent column is the normal case.
    """
    # Skip processing if df_input is empty
    if df_input.empty:
        return df_input

    # Create a copy to avoid modifying the original DataFrame
    df_filtered = df_input.copy()

    # Apply each blacklist filter condition
    for col, val in filters.items():
        if col not in df_filtered.columns:
            # Silent, and it has to be: a unitdata frame legitimately lacks
            # grid_output3, so warning here would speak on every correct build.
            # Where the column really is required, build_node_column,
            # build_from_to_columns and canonicalize_unittype_and_build_unit
            # already report it with the file, the sheet and the row count.
            continue

        # Handle string columns with case-insensitive comparison
        if pd.api.types.is_string_dtype(df_filtered[col]):
            # Convert filter values to lowercase if they're strings
            lowered_vals = [v.lower() if isinstance(v, str) else v for v in val]
            # Note the '~' operator to invert the filter (exclude matches)
            df_filtered = df_filtered[~df_filtered[col].str.lower().isin(lowered_vals)]
        else:
            # Direct comparison for non-string columns
            df_filtered = df_filtered[~df_filtered[col].isin(val)]

    return df_filtered


def apply_unit_grids_blacklist(
    df: pd.DataFrame,
    exclude_grids: List[str],
    ) -> pd.DataFrame:
    filters = {**{f"grid_input{i}":  exclude_grids for i in range(1, 6)},
               **{f"grid_output{i}": exclude_grids for i in range(1, 6)}}
    return apply_blacklist(df, filters)


def apply_unit_nodes_blacklist(
    df: pd.DataFrame,
    exclude_nodes: List[str],
    ) -> pd.DataFrame:
    filters = {**{f"node_input{i}":  exclude_nodes for i in range(1, 6)},
               **{f"node_output{i}": exclude_nodes for i in range(1, 6)}}
    return apply_blacklist(df, filters)


class _SilentLogger:
    """Swallows messages, for a pass whose only purpose is to count.

    Reusing apply_whitelist to find out what a run would have kept is the only
    way to be sure the answer matches what it actually keeps. Running it twice
    would report every missing-column warning twice, and a message repeated is a
    message skipped.
    """

    def log_status(self, *args, **kwargs):
        pass


def count_units_without_exclusions(dfs, whitelist, key_columns, select=None) -> int:
    """How many units this run would have had if nothing were excluded.

    `select`, when given, takes the whitelisted frames and returns the ones to
    merge in order -- the build's variant selection -- so that rows of an option
    the build did not choose are not counted as excluded.

    The caller subtracts the units it actually has, and the difference is what
    the exclusions cost. Doing it this way rather than counting the rows the
    blacklists dropped is the only way to get a number that matches the model,
    and two things make the row count wrong:

    a unit belonging to another scenario or year was never going to be in this
    build, so the whitelist has to run first; and several sheets can describe one
    unit while a ``remove`` row can delete one outright, so only the merge knows
    how many there are. On config_OT2030.ini without Spain the row count says 30,
    counting keys says 19, and the answer is 18.

    The exclusions themselves still run before the whitelist -- an expanded
    country row has to be subject to them -- so this repeats the two steps on the
    unexcluded frames rather than reordering the pipeline for a log line.
    """
    silent = _SilentLogger()
    kept = [apply_whitelist(df, whitelist, silent, "unitdata") for df in dfs]
    if select is not None:
        kept = select(kept)
    return len(merge_row_by_row(kept, silent, key_columns=key_columns))


def merge_row_by_row(
    dfs: Iterable[pd.DataFrame],
    logger,
    *,
    key_columns: Sequence[str],
    measure_cols: Sequence[str] = (),
    not_measure_cols: Sequence[str] = ("year",),
    meta_cols: Set[str] = MERGE_META_COLUMNS,
    ) -> pd.DataFrame:
    """
    Merge DataFrames row-by-row in order, applying a per-row 'method'.

    **PRECONDITION**: All input DataFrames must be normalized via normalize_dataframe() first.
    This function assumes:
    - Column names are lowercase
    - 'method' column exists with valid, lowercase values
    - Empty strings converted to NA
    - Numeric columns properly typed

    Methods
    -------
    - 'replace'          : Overwrite the entire row (last row wins), empties/zeros included.

    - 'replace-partial'  : Overwrite only columns provided in the second DataFrame
                           where the provided value is not empty.
                           Zero replaces numeric values.

    - 'add'              : Sum into measures with special missing rules:
                           * (missing + missing) → NaN
                           * single missing value is treated as 0.0
                             e.g. (missing + 0.0) or (0.0 + missing) → 0.0
                           Only affects measure columns present in the second DataFrame
                           (absent → treated as missing → apply the above rules).
                           On first occurrence, use incoming values directly (initialize).

    - 'add-non-negative' : Same as 'add', but clamp results to ≥ 0. On first occurrence,
                           initialize measures with max(0, incoming).

    - 'multiply'         : Multiply measures. A missing value on either side means
                           there is nothing to scale, so nothing happens:
                           * (missing x anything) → unchanged, still missing
                           * (anything x missing) → unchanged
                           A row whose key matches nothing establishes no record --
                           there is no value for it to scale -- and is reported.

    - 'remove'   : Delete any previously merged row for the same key.

    Column typing & safety
    ----------------------
    - If `measure_cols` is blank, we **infer measures conservatively**:
        * Exclude booleans and `not_measure_cols`
        * A column qualifies if it's numeric-typed with at least one non-NA value
    - The merged frame goes through ``utils.standardize_df_dtypes`` at the end,
      like every other frame in this stage: numeric to Float64, all-NA to object,
      everything else to object. Measure inference decides what arithmetic may
      touch, not what anything is typed as.
    """

    # --- Input filtering & column union ---------------------------------------
    frames = [df for df in dfs if df is not None and not getattr(df, "empty", True)]
    if not frames:
        return pd.DataFrame()

    # Build a union of columns preserving first-seen order across frames.
    cols_union: List[str] = []
    for df in frames:
        for c in df.columns:
            if c not in cols_union:
                cols_union.append(c)

    # --- Measure column inference -----------------------------------------
    def _infer_measure_columns(frames: List[pd.DataFrame]) -> List[str]:
        """
        Infer measure columns from normalized frames.
        Since frames are already normalized:
        - Column names are lowercase
        - Numeric columns are Float64 (all-NA columns are object)
        - So any Float64 column has at least one non-NA value
        """
        not_meas = set(not_measure_cols)
        candidates = []

        for c in cols_union:
            if c in not_meas:
                continue

            # Skip booleans
            if any(c in df.columns and pd.api.types.is_bool_dtype(df[c]) for df in frames):
                continue

            # After normalize_dataframe, numeric columns are Float64 and
            # all-NA columns are object — so is_numeric_dtype suffices.
            if any(c in df.columns and pd.api.types.is_numeric_dtype(df[c]) for df in frames):
                candidates.append(c)

        return candidates

    # Decide actual measure set: user-provided or inferred
    if not measure_cols:
        present_measures = _infer_measure_columns(frames)
    else:
        # Keep only measures that exist in the data
        present_measures = [c for c in measure_cols if c in cols_union]
        missing = [c for c in measure_cols if c not in cols_union]
        if missing:
            logger.log_status(f"[merge_row_by_row] Some measure_cols not found: {missing}", level="warn")

    # A key identifies the record and a meta column is an instruction, so neither
    # is something a row's arithmetic may reach. _handle_replace already skips
    # both when partial; without this, 'add' and 'multiply' disagreed with it and
    # would sum a numerically-valued key -- unit_name_prefix, from_suffix -- while
    # the record kept the key it was found by.
    reserved = set(key_columns) | set(meta_cols)
    present_measures = [c for c in present_measures if c not in reserved]

    # --- Key validation -------------------------------------------------------
    key_columns = list(key_columns)
    missing = [k for k in key_columns if k not in cols_union]
    if missing:
        logger.log_status(f"[merge_row_by_row] Some key_columns not found and will be created as <NA>: {missing}",
                          level="warn")

    # Ensure all frames have all key columns (filled with <NA>)
    new_frames = []
    for df in frames:
        missing_keys = [k for k in key_columns if k not in df.columns]
        if missing_keys:
            df = df.copy()
            for k in missing_keys:
                df[k] = pd.NA
        new_frames.append(df)
    frames = new_frames

    # ...and in the output. cols_union was built above from the frames as they
    # arrived, so without this the columns just created are dropped again when
    # the result is assembled from cols_union, and the warning above promises
    # something the caller never receives. create_p_userconstraint believed it
    # and died on a KeyError.
    cols_union.extend(k for k in key_columns if k not in cols_union)

    # --- Method handlers ------------------------------------------------------
    def _handle_replace(existing: Dict[str, object], row_dict: Dict[str, object], method: str, partial: bool = False) -> Dict[str, object]:
        """Full or partial row replacement."""
        if existing is None:
            # Initialize new record
            new_rec = {c: row_dict.get(c) for c in cols_union}
            new_rec["method"] = method
            return new_rec

        if partial:
            # Overwrite only provided non-missing values
            for c in cols_union:
                if c in key_columns or c in meta_cols:
                    continue
                if c not in row_dict:
                    continue
                val = row_dict.get(c)
                if val is not None and not pd.isna(val):
                    existing[c] = val
            existing["method"] = method
            return existing
        else:
            # Full replacement, except the key: the record is identified
            # case-insensitively, so the spelling that created it is the one that
            # stays. Without this an overlay written 'DH' against a base written
            # 'dh' would rename the node it meant to edit, and the name of a live
            # node would depend on overlay order.
            new_rec = {c: row_dict.get(c) for c in cols_union}
            for kc in key_columns:
                new_rec[kc] = existing[kc]
            new_rec["method"] = method
            return new_rec

    def _handle_add(existing: Dict[str, object], row_dict: Dict[str, object], method: str, clamp_non_negative: bool = False) -> Dict[str, object]:
        """Elementwise addition with special missing rules."""
        if existing is None:
            # Initialize new record
            new_rec = {c: row_dict.get(c) for c in cols_union}
            # Clamp negative values if needed
            if clamp_non_negative and present_measures:
                for mc in present_measures:
                    val = new_rec.get(mc)
                    if val is not None and not pd.isna(val) and val < 0:
                        new_rec[mc] = 0.0
            new_rec["method"] = method
            return new_rec

        # Subsequent occurrence: add to existing.
        # present_measures spans every measure in the *sheet*, not the ones this
        # row filled in, so a row is skipped wherever it supplied nothing. The
        # documented missing-value rules are unchanged by that -- (missing+missing)
        # leaves the NA already in place and (prev+missing) leaves prev -- but it
        # stops 'add-non-negative' clamping a column the row never mentioned.
        # Without it a row naming only capacity floored a negative cost an earlier
        # row had established, and the outcome depended on row order.
        for mc in present_measures:
            cur_val = row_dict.get(mc)
            if cur_val is None or pd.isna(cur_val):
                continue

            prev_val = existing.get(mc)
            prev_missing = prev_val is None or pd.isna(prev_val)

            # Treat a missing previous value as 0.0
            result = (0.0 if prev_missing else prev_val) + cur_val
            existing[mc] = max(0.0, result) if clamp_non_negative else result
        existing["method"] = method
        return existing

    def _handle_multiply(existing: Dict[str, object], row_dict: Dict[str, object], method: str) -> Dict[str, object]:
        """Elementwise multiplication with special missing rules."""
        if existing is None:
            # Initialize new record - no normalization needed
            new_rec = {c: row_dict.get(c) for c in cols_union}
            new_rec["method"] = method
            return new_rec

        # Subsequent occurrence: multiply with existing.
        # Same rule as _handle_add: a column this row left blank is not this row's
        # to touch. The documented "current missing → 1.0" case is exactly a no-op,
        # so skipping it produces the same values while keeping the two handlers
        # consistent about what a row is allowed to reach.
        for mc in present_measures:
            cur_val = row_dict.get(mc)
            if cur_val is None or pd.isna(cur_val):
                continue

            prev_val = existing.get(mc)
            if prev_val is None or pd.isna(prev_val):
                # Nothing to scale. This used to read the missing value as 0.0
                # and write a 0, which made 'empty x 5' produce 0 while
                # '5 x empty' produced 5 -- two answers to the same question, and
                # the 0 one silently replaced "not set" with a real number that
                # nothing had stated. A missing operand contributes nothing to
                # the operation: for 'add' that is the 0.0 below, for 'multiply'
                # it is leaving the other side alone.
                continue

            existing[mc] = prev_val * cur_val
        existing["method"] = method
        return existing

    # --- Core merge loop -------------------------------------------------------
    # Process frames in order. For each row, apply its 'method' against an accumulator.
    acc: Dict[Tuple, Dict[str, object]] = {}

    # Which sheet each live record came from, so that a sheet overwriting its own
    # earlier row can be told from the ordinary case of a later file overriding
    # an earlier one. Only the second is what the method column is for.
    origin: Dict[Tuple, Tuple] = {}
    # Which of scenario and year the row behind each live record left as the
    # catch-all, `all` or `1`. A row naming one of them is narrower than its own
    # sheet's catch-all row, and replacing that row is what it is written for: the
    # conventions let both sit in one sheet, the narrower one below.
    origin_catch_all: Dict[Tuple, Optional[frozenset]] = {}
    self_replaced: List[str] = []
    unmatched: List[str] = []

    def _catch_all(row: Dict[str, object]) -> Optional[frozenset]:
        """The dimensions this row leaves as `all` / `1`; None where it cannot say."""
        if "scenario" not in row or "year" not in row:
            return None
        scenario, year = row["scenario"], row["year"]
        if scenario is None or pd.isna(scenario) or year is None or pd.isna(year):
            return None
        wide = set()
        if str(scenario).strip().lower() == "all":
            wide.add("scenario")
        if year == 1:
            wide.add("year")
        return frozenset(wide)

    for df in frames:
        for row_dict in df.to_dict(orient="records"):
            # Method is already validated and lowercased by normalize_dataframe
            method = row_dict["method"]
            # Build key tuple inline. Strings are compared case-insensitively,
            # which is the rule compile_domain_df already applies when it builds
            # the domain sheets: GAMS treats 'dh' and 'DH' as one label, so two
            # keys here meant the node sheet listed one node while p_gn carried
            # two rows, and the GDX write failed on a duplicate record naming
            # nothing useful. The record keeps the first spelling seen -- see
            # _handle_replace -- because production suffixes are uppercase city
            # codes (HKI, TKU, TRE) that must not be folded.
            k = tuple(None if val is None or pd.isna(val)
                      else (val.lower() if isinstance(val, str) else val)
                      for val in (row_dict.get(kc) for kc in key_columns))
            existing = acc.get(k)

            source = (row_dict.get("_source_file"), row_dict.get("_source_sheet"))
            # The pass is part of where a record came from: a variant option
            # replacing its own sheet's base row is what the option is for.
            stamp = (source, row_dict.get(VARIANT_PASS_COLUMN))

            # --- 'remove': delete any existing record for this key --------------
            if method == "remove":
                if existing is not None:
                    del acc[k]
                    origin.pop(k, None)
                    origin_catch_all.pop(k, None)
                continue

            # A replacing row landing on a record its own sheet established. Two
            # rows for one key in one sheet make the earlier one dead text: it is
            # read, applied, and then overwritten without anything being said.
            # Scoped to the replacing methods on purpose -- 'add' and 'multiply'
            # rows stacking in one sheet are deliberate, and shipped data does
            # exactly that. A row for one scenario or year replacing the sheet's
            # `all` / `1` row is not dead text either: the catch-all row is still
            # what every other build reads. The other way round it is, since the
            # narrower row then never reaches any build.
            catch_all = _catch_all(row_dict)
            earlier_catch_all = origin_catch_all.get(k)
            narrower = (catch_all is not None and earlier_catch_all is not None
                        and catch_all < earlier_catch_all)
            if (method in ("replace", "replace-partial")
                    and existing is not None
                    and origin.get(k) == stamp
                    and not narrower
                    and any(part is not None for part in source)):
                where = ":".join(str(part) for part in source if part is not None)
                shown = "/".join("" if part is None else str(part) for part in k)
                self_replaced.append(f"'{shown}' in {where}")

            # An arithmetic row is an instruction to change a value that already
            # exists. Landing on a key nothing established almost always means
            # the key is misspelled -- and the two methods then behave very
            # differently, which is why both are reported rather than only the
            # one that does nothing.
            if method in ("add", "add-non-negative", "multiply") and existing is None:
                where = ":".join(str(part) for part in source if part is not None)
                shown = "/".join("" if part is None else str(part) for part in k)
                unmatched.append(f"'{shown}' ({method})" + (f" in {where}" if where else ""))

            origin[k] = stamp
            origin_catch_all[k] = catch_all

            # --- Apply appropriate handler based on method ----------------------
            # Every method routes to its own handler, including when there are no
            # measure columns to act on. This used to short-circuit to a full
            # replace whenever `present_measures` was empty, which meant a sheet
            # with no numeric column anywhere turned 'add', 'multiply' and even
            # 'replace-partial' into blunt overwrites -- so an empty 'add' row
            # wiped the record it was meant to leave alone, and the same row
            # behaved differently depending on whether some unrelated column
            # happened to be numeric. With no measures the accumulating handlers
            # simply have nothing to iterate and correctly do nothing.
            if method == "replace":
                acc[k] = _handle_replace(existing, row_dict, method, partial=False)
            elif method == "replace-partial":
                acc[k] = _handle_replace(existing, row_dict, method, partial=True)
            elif method == "add":
                acc[k] = _handle_add(existing, row_dict, method, clamp_non_negative=False)
            elif method == "add-non-negative":
                acc[k] = _handle_add(existing, row_dict, method, clamp_non_negative=True)
            elif method == "multiply":
                # Nothing to scale, so nothing to write. 'add' initialises here
                # instead, and correctly: a missing value counts as 0.0 for it,
                # so 0 + cur is cur. The multiplicative equivalent of that is
                # leaving the value unset, not writing the multiplier as if it
                # were a quantity.
                if existing is not None:
                    acc[k] = _handle_multiply(existing, row_dict, method)

    if unmatched:
        logger.log_status(
            f"{len(unmatched)} row(s) add to or multiply a key that no earlier row "
            f"established: {utils.summarise(unmatched)}. An arithmetic row changes a "
            f"value that already exists, so a key matching nothing usually means it is "
            f"misspelled. An 'add' row creates the record from zero; a 'multiply' row "
            f"has nothing to scale and does nothing at all.",
            level="warn"
        )

    if self_replaced:
        logger.log_status(
            f"{len(self_replaced)} key(s) are written twice in the same sheet, where the "
            f"later row replaces the earlier one: {utils.summarise(self_replaced)}. "
            f"Overriding a value belongs in a later file, which is what the file order "
            f"is for; two rows for one key in one sheet make the first one dead text. "
            f"Use 'add' or 'multiply' if the rows are meant to stack.",
            level="warn"
        )

    # --- Assemble output frame -------------------------------------------------
    merged = pd.DataFrame.from_records(list(acc.values()), columns=cols_union)

    # Drop meta/helper columns that shouldn't survive
    merged = merged.drop(columns=list(meta_cols), errors="ignore")

    # --- Standardize dtypes: Float64 for numerics, object for rest ------------
    merged = utils.standardize_df_dtypes(merged)

    return merged


#: A grid is only cross-checked once this share of its demand nodes already have
#: a nodedata row. Below it the grid is taken to be one nodedata does not
#: describe at all -- electricity and hydrogen nodes carry no nodedata row today,
#: and the day someone adds a single one of them, every other node of that grid
#: must not suddenly be reported as missing.
NODE_COVERAGE_THRESHOLD = 0.5


def report_node_disagreements(
    df_nodedata: pd.DataFrame,
    df_demanddata: pd.DataFrame,
    logger: IterationLogger | None = None,
    ) -> None:
    """
    Report a node that one of nodedata and demanddata knows about and the other does not.

    This is the check for a node name that came out of a mistyped cell. A node is
    built as ``country_grid[_node_suffix]``, so a wrong ``country`` produces a
    plausible-looking node that exists nowhere else -- ``NOS0_dheat_HKI`` from a
    row meaning ``FI00``. Nothing downstream can see it: the workbook builder
    unions the node names from every source, so the invented node simply becomes
    a Backbone node with a balance penalty and no supply, and the real one loses
    its demand.

    Neither a hardcoded list of node names nor a duplicate check can find that.
    A suffix is legitimately reused across grids (``HKI`` for electricity and for
    heat) and across countries (industrial steam is added to all of them). What
    is *not* legitimate is a node that only one of the two tables has heard of,
    within a grid the other one describes.

    That last clause is the whole trick, and ``NODE_COVERAGE_THRESHOLD`` is where
    it lives: a grid nodedata does not describe produces no findings, so plain
    balance nodes stay silent while ``dheat``, ``steam`` and the hydro grids are
    checked.

    Reports only, and never asserts which cause it is. A mistyped cell in either
    table is one cause; a node genuinely present in one and not the other is the
    next; and either leaves a node the model carries with nothing to serve.
    Telling them apart needs the workbook, so no row is dropped and the message
    names both tables.

    A demand row written as ``0`` used to be a third cause, and the worst of
    them: it was deleted before reaching here, so a deliberate zero arrived
    looking exactly like a row nobody wrote. That deletion is gone -- a demand of
    zero is data -- and with it the only case where this warning fired on a
    workbook that was correct.
    """
    if logger is None or df_nodedata.empty or df_demanddata.empty:
        return
    for df in (df_nodedata, df_demanddata):
        if 'grid' not in df.columns or 'node' not in df.columns:
            return

    def nodes_by_grid(df):
        pairs = df[['grid', 'node']].dropna()
        grouped = {}
        for grid, node in zip(pairs['grid'].astype(str), pairs['node'].astype(str)):
            grouped.setdefault(grid.strip().lower(), set()).add(node.strip())
        return grouped

    described = nodes_by_grid(df_nodedata)
    demanded = nodes_by_grid(df_demanddata)

    for grid in sorted(set(described) & set(demanded)):
        in_nodedata, in_demanddata = described[grid], demanded[grid]
        covered = len(in_demanddata & in_nodedata) / len(in_demanddata)
        if covered < NODE_COVERAGE_THRESHOLD:
            continue

        for missing_from, present_in, names in (
            ("nodedata", "demanddata", sorted(in_demanddata - in_nodedata)),
            ("demanddata", "nodedata", sorted(in_nodedata - in_demanddata)),
        ):
            if not names:
                continue
            logger.log_status(
                f"{len(names)} '{grid}' node(s) appear in {present_in} but not in "
                f"{missing_from}: {', '.join(names)}. Every other '{grid}' node is in "
                f"both. Check node and demand data.",
                level="warn",
            )
