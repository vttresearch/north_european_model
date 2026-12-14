"""What a summary's page is made of: the files copied into it, and data a script can hold."""

import json
from pathlib import Path

from . import _REPO_ROOT


#: Plotly, as the one file of it the page carries: bars, lines, markers, boxes
#: and heatmaps, and no map engine -- the maps are drawn as filled outlines.
PLOTLY_BUNDLE = "plotly-cartesian.min.js"

#: The page's own styles and script, beside docs/assets/docs.css whose looks it
#: shares. All three are copied into every report.html, so the file needs nothing
#: beside it.
PAGE_ASSETS = Path(__file__).resolve().parent / "page"
DOCS_CSS = _REPO_ROOT / "docs" / "assets" / "docs.css"


def _script_json(value) -> str:
    """JSON that can sit inside a script element: no ``</`` to end it early."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
