"""
build_results_summary.py -- what a Backbone run made of its input, as a summary, alone or
beside up to three other runs.

Writes report.html, report.md and digest.json into a subfolder of the run folder: the
checks of the run, and its energy, prices, storage levels, fuel, cost and emissions by
bidding zone. report.html is one file that opens anywhere, with a map and figures a
chapter: the carriers, hydro, electric vehicles, and fuel with its CO2.

Two to four runs make one page of them all, in results_summary/<name>/.

Usage:
    python tools/build_results_summary.py <run> [--input FOLDER] [--label TEXT]
        [--hourly [ZONE ...]] [--out-subdir NAME]
    python tools/build_results_summary.py <run> <run> [<run> [<run>]] --name NAME
        [--label TEXT ...] [--hourly [ZONE ...]]

Examples:
    python tools/build_results_summary.py results/input-ERA5_NationalTrends2026_2030-1998-7d
    python tools/build_results_summary.py results/a-run --hourly FI00 SE03
    python tools/build_results_summary.py results/a-run/summary/digest.json
    python tools/build_results_summary.py results/base results/more-wind --name more-wind

This file is the call site. The tool is tools/summaries/results_report.py, whose module
docstring says what the summary shows, which input folder it needs, how runs are set
side by side, what it cannot see and what the exit codes mean.
"""
import sys

from summaries.results_report import main

if __name__ == "__main__":
    sys.exit(main())
