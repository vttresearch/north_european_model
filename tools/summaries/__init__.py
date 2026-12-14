"""The summaries: what a built folder holds, and what a run made of it, each as a report.

The call sites are in tools/, one file a summary. input_report.py is the input data
summary; the other modules are what the summaries share.
"""

import sys
from pathlib import Path

#: tools/ is on sys.path when a call site runs, the repository root is not, and the
#: summaries import src/. Set here, so that every module of the package can.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
