"""
input_data_summary.py -- what is in one built input-data folder, as a report.

Writes report.html and report.md into a subfolder of the built folder. report.html is
one file that opens in any browser with nothing installed, so it can be sent on.

Usage:
    python tools/input_data_summary.py <built_folder> [--zones]
        [--no-neighbours] [--out-subdir NAME]

Examples:
    python tools/input_data_summary.py input-ERA5_NationalTrends2026_2030
    python tools/input_data_summary.py input-ERA5_NationalTrends2026_2030 --zones

This file is the call site. The tool is tools/summaries/input_report.py, whose module
docstring says what the report shows, what it cannot see and what the exit codes mean.
"""
import sys

from summaries.input_report import main

if __name__ == "__main__":
    sys.exit(main())
