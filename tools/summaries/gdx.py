"""Reading a GDX file where a GAMS install allows it, and saying why where it does not."""

from pathlib import Path
from typing import Optional

import pandas as pd


def open_gdx_backend():
    """(module, container) when GDX can be read here, else (None, reason).

    src/GDX_exchange.py imports gams.transfer at module scope, so a machine
    without gamsapi fails on the import rather than on a read -- which is why
    this import is here and not at the top of the file.
    """
    try:
        from src import GDX_exchange as gx
    except Exception as exc:
        return None, f"gamsapi is not importable ({type(exc).__name__})"
    try:
        container = gx.new_container()
    except Exception as exc:
        return None, f"no usable GAMS install ({type(exc).__name__}: {exc})"
    return (gx, container), None


def _records(container, path: Optional[Path], parameter: str) -> Optional[pd.DataFrame]:
    """One file's records, or None.

    Existence is checked rather than caught: gams.transfer raises a bare
    Exception for a missing file, which cannot be told apart from a real read
    failure by catching a narrower type. A deterministic or single-climate-year
    build writes no forecast file at all, so a missing file is an ordinary
    state, not an error.
    """
    if path is None or not Path(path).is_file():
        return None
    try:
        container.read(str(path), [parameter])
    except Exception:
        return None
    records = None
    if parameter in container.data:
        found = container[parameter].records
        if found is not None and len(found):
            records = found.reset_index(drop=True)
        container.removeSymbols([parameter])
    return records
