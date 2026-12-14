"""
results_report.py -- what a Backbone run made of its input, as a summary, alone or
beside up to three other runs.

The results summary, run as tools/build_results_summary.py. It shares the input
summary's reading of a built folder and its labels of the units: built_folder.py,
classify.py and the modules beside them. results_digest.py reads the run, and
results_checks.py judges what it read. How its report is read: docs/results-summary.html.

Reads <run>/results.gdx and <run>/debug.gdx, which run_model.py writes into
results/<tag>/, and the input folder the run read: its inputData.xlsx and what the
build recorded about itself. Writes into a subfolder of the run folder: report.html,
the summary as a page; report.md, its checks and numbers as text and tables; and
digest.json, everything the two show of the run in one file. Each run of the tool
rewrites the three.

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

What it shows
-------------
First the run: the build it read, the hours it covers, the Backbone that solved it.
Then the checks, each with a state: did every solve end normally, does the run cover
the hours it was asked for, did Backbone warn, does every zone's balance close as
this tool reads it, do the fuel and its CO2 add up to Backbone's own sums, did a dummy
let a limit give way, was demand left unserved, did a dummy add water to a hydro
storage or shed energy from the vehicles, do the storages of a year's run end near
where they start, has every unit that ran a technology label.

Then the chapters, each by bidding zone. One a carrier -- electricity, district heat,
industrial steam, hydrogen: demand, what the units drew and made by technology, what
crossed each border, what was left unserved or curtailed, the price, and what the
carrier's storages held. Hydro, after electricity: the water as energy, by inflow,
pumping, what each kind of plant turbined and what was spilled, with the water value
and the level of each kind of storage. Electric vehicles: driving, the electricity
the chargers took, what was given back, and the energy in the batteries. Fuel and
CO2: what the units burnt of each fuel and what they sold into a priced node, the CO2
of it, and what the two cost. Last the run's cost by its parts, and its emissions.

A storage level is a share of what the storage can hold, so that a small storage
shows beside a large one; its volume is in the chapter's table. The volume is the
highest its upper limit goes. Where the input states none, the highest level of the
run stands for it, and the table marks it.

report.html is one file with nothing beside it: it opens in a browser from wherever
it is sent. A chapter starts with a map of the zones, coloured by a measure to choose,
with an arrow a border for the net flow. A click on a zone shows that zone in the
chapter's figures: what met its demand, its price, what it exchanged with each
neighbour, and what its storages held. The figures are by day; the bar switches them
to weeks, or to the hours of the days chosen. The hours of a year make the page some
megabytes larger: --hourly names the zones whose hours it carries, and "--hourly none"
leaves them all out.

A zone's balance is read the way Backbone writes it. What a unit makes or draws is
its generation on the carrier's nodes. Demand is the node's influx, a time series
where it has one and its constant otherwise. A transfer leaves a zone whole and
arrives less its loss, which is listed with the zone that receives it. A node that
holds energy itself adds what it stored. The check on the balances is this reading
against the run: more than 1 MW left over in an hour means a part is missing.

The fuel chapter is no balance of the run's: it is what the units drew from and fed
into the nodes that have a price, times that price, and the emissions of the same by
each node's factor. Its check sets the sums beside Backbone's own emissions and its
cost of fuel and emissions. Carbon capture is a fuel with a lower factor here, so
captured CO2 is no quantity of the model, and biogenic CO2 is counted beside the
priced CO2, never set against it.

The matching input folder
-------------------------
The labels of the units are the input summary's, told from the workbook, so the
folder has to be the build the run read. The run records the folder's name; it is
looked for where the run found it, then beside this model's code. Two things stop
the tool: a folder built after the run started, and a workbook whose units are not
the run's. --input names the folder outright, for a folder that was moved, or built
again from the same sources; the units are tested all the same.

Runs side by side
-----------------
Two to four runs, or digests, make one page of them all, written with report.md and a
copy of each digest into results_summary/<name>/ beside this model's code: --name says
which. The runs are called A to D in the order they are named. One of them is the run
shown and another the run it is set against, both chosen in the page; it opens on the
second run set against the first, so name the base first. Lines, bars and tables
show every run; the map and the figure of the balance show the run shown, or its
difference from the other. Two checks are added: that the runs cover the same hours,
without which no sum compares, and that they have the same zones.

--input cannot say which run it is for, so it goes with one run only: summarise that
run alone first, and name its digest.json in the comparison.

A digest instead of a run
-------------------------
An argument may be a digest.json the tool wrote earlier. The checks and the report
are then made from it, and neither the run nor its input folder is needed.

A reference beside the runs
---------------------------
A digest need not be of a run. One of kind "reference" holds results from elsewhere,
written in a digest's form by the study that owns them: results_digest.py says what
it holds. It is named like any other digest, first when the runs are to be set
against it. It is read and not checked: where a run has its checks, the page gives
the reference's own notes on how it was made to stand beside a run.

A reference holds what it has. Where it gives sums over the run and no days, a figure
over time says so, and the change between a run and the reference is drawn over the
whole run, a bar a part.

What it cannot see
------------------
An investment run, or any run that realizes several samples: the tool stops and says
so. The look-ahead of a rolling run: only realized hours are in the results. Reserves,
which this model does not use. Anything below a bidding zone, except through the
checks, which name a node where one is the matter.

Exit code is 0 when the summary was written, whatever its checks say; 1 when the
files are there and cannot be read, as without a GAMS install; and 2 when a run,
one of its two files or its input folder is missing or does not match, or the
arguments do not go together.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import _REPO_ROOT
from .gdx import open_gdx_backend
from .page import PAGE_ASSETS, PLOTLY_BUNDLE
from .results_checks import (
    CHECK_MEANING, CHECK_OK, Check, between_checks, run_checks, verdict,
)
from .results_digest import (
    ALL_ZONES, DIGEST_NAME, KIND_CARRIER, KIND_FUEL, KIND_RUN, PLAIN_SERIES, DigestError,
    chapters_of, read_digest, read_run, write_digest,
)
from .results_page import (
    LETTERS, PAGE_NAME, chapter_table, emission_name, html_page, storage_table,
)
from .text import _num, md_table, plural, summarise


# ============================================================================
# The report as text
# ============================================================================

def _run_lines(digest: Dict) -> List[str]:
    """What the run is, in the few sentences a reader needs before any number."""
    build, time, run = digest.get("build") or {}, digest.get("time") or {}, digest.get("run") or {}
    what = " ".join(str(part) for part in (build.get("scenario"), build.get("year"))
                    if part)
    if build.get("build"):
        what += f", build {build['build']}"
    if digest.get("kind") != KIND_RUN:
        what = str(digest.get("what") or "")
    lines = []
    if time:
        span = f"{time['days']} days"
        if time.get("first_day"):
            span += f" from {time['first_day']}"
        elif run.get("climate_year"):
            span += f" of climate year {run['climate_year']}"
        steps = time.get("step_hours") or [1.0]
        if steps != [1.0]:
            span += ", in steps of " + summarise([f"{h:g}" for h in steps]) + " hours"
        lines.append(f"{what}: {span}." if what else f"{span[0].upper()}{span[1:]}.")
    if digest.get("kind") == KIND_RUN:
        solved = f"Run {run.get('started') or 'at a time the results do not give'}"
        solved += f" with Backbone {run.get('backbone_version')}"
        if run.get("backbone_commit"):
            solved += f" ({run['backbone_commit']})"
        solved += f", {run.get('solver')} under GAMS {run.get('gams_version')}"
        if run.get("mods"):
            solved += f", with {summarise(run['mods'])}"
        lines.append(solved + ".")
        lines.append(f"Input folder: `{build.get('folder')}`"
                     + (f", built {build['built_at']}" if build.get("built_at") else "") + ".")
        by: Dict[str, List[str]] = {}
        for row in run.get("removed_equations") or []:
            by.setdefault(row["by"], []).append(f"`{row['equation']}`")
        for who, equations in by.items():
            lines.append(f"Left out of the problem by {who}: {summarise(equations)}.")
    elif digest.get("source"):
        lines.append(f"Not a run of this model. {digest['source']}")
    return lines


def _checks_block(checks: Sequence[Check]) -> List[str]:
    _, sentence = verdict(checks)
    out = [f"**{sentence}**", "",
           md_table(["check", "result", "state"],
                    [[c.name, c.result, c.state] for c in checks]), ""]
    seen = [s for s in CHECK_MEANING if s != CHECK_OK and any(c.state == s for c in checks)]
    if seen:
        out.append(" ".join(f"\"{s}\": {CHECK_MEANING[s]}." for s in seen))
        out.append("")
    return out


def _label(name: str) -> str:
    """'made:gas' -> 'gas'."""
    return name.partition(":")[2] or name


def _group_total(energy: Dict[str, float], group: str) -> float:
    return sum(v for k, v in energy.items() if k.partition(":")[0] == group)


def _storage_block(chapter: Dict, first_day: Optional[str]) -> List[str]:
    """What a chapter's storages held, a row a zone and kind of storage."""
    headers, rows, unstated = storage_table(chapter, first_day)
    if not rows:
        return []
    out = [f"### {chapter['title']}: what the storages held", "",
           "What each kind of storage can hold, and as shares of that what it held at the "
           "start, at the end and on average, and the least it held above its floor with the "
           "day that was. A floor is zero where the input states none.", "",
           md_table(headers, rows), ""]
    if unstated:
        out += ["\\* The input states no volume for this storage: the highest level of the "
                "run stands for it.", ""]
    return out


def _chapter_block(chapter: Dict, first_day: Optional[str]) -> List[str]:
    """A chapter that is no carrier's: the water's, the vehicles' or the fuel's."""
    out = [f"## {chapter['title']}", ""]
    lead, headers, rows, total = chapter_table(chapter)
    if chapter.get("kind") == KIND_FUEL:
        prices = chapter.get("emission_price") or {}
        if prices:
            lead += " " + " ".join(f"A tonne of {emission_name(e)} costs {price:g} EUR."
                                   for e, price in prices.items())
        lead += (" Captured CO2 is no quantity here: a unit with carbon capture burns a fuel "
                 "of its own with a lower emission factor.")
    rows = rows + [[f"**{cell}**" if cell else "" for cell in total]]
    return out + [lead, "", md_table(headers, rows), ""] + _storage_block(chapter, first_day)


def _carrier_block(carrier: Dict, first_day: Optional[str] = None) -> List[str]:
    zones = carrier["zones"]
    title = carrier["title"]
    out = [f"## {title}", ""]
    if not zones:
        return out + ["No zone has a node on this carrier.", ""]
    if carrier.get("kind", KIND_CARRIER) != KIND_CARRIER:
        return _chapter_block(carrier, first_day)

    # --- the balance, a row a zone
    plain = [name for name in PLAIN_SERIES
             if name not in ("demand", "import", "export")
             and any(name in z["energy"] for z in zones.values())]
    headers = (["zone", "demand", "drawn by units", "made", "import", "export"] + plain
               + ["price, mean", "price, by demand", "hours at the penalty"])
    rows, total = [], {}
    for zone, z in zones.items():
        energy = z["energy"]
        cells = {"demand": energy.get("demand", 0.0), "drawn": _group_total(energy, "drawn"),
                 "made": _group_total(energy, "made"), "import": energy.get("import", 0.0),
                 "export": energy.get("export", 0.0), **{n: energy.get(n, 0.0) for n in plain}}
        for key, value in cells.items():
            total[key] = total.get(key, 0.0) + value
        price = z.get("price") or {}
        rows.append([zone] + [_num(v, 2) for v in cells.values()]
                    + [_num(price.get("mean"), 1), _num(price.get("weighted"), 1),
                       _num(price.get("hours_at_penalty"), 0)])
    rows.append(["**all**"] + [f"**{_num(v, 2)}**" for v in total.values()] + ["", "", ""])
    out += [f"### {title}: the balance by zone", "",
            "TWh over the run; prices in EUR/MWh. \"Drawn by units\" is what units took "
            "from the carrier to make something else or to store it, beside the demand.", "",
            md_table(headers, rows), ""]

    # --- made and drawn, by technology
    for group, heading, lead in (
            ("made", "made by technology", "TWh over the run, and what a storage gave back."),
            ("drawn", "drawn by use", "TWh over the run, beside the demand.")):
        names = [n for n in carrier["series"] if n.partition(":")[0] == group]
        if not names:
            continue
        rows = [[zone] + [_num(z["energy"].get(n), 2) for n in names] for zone, z in zones.items()]
        rows.append(["**all**"] + [
            f"**{_num(sum(z['energy'].get(n, 0.0) for z in zones.values()), 2)}**" for n in names])
        out += [f"### {title}: {heading}", "", lead, "",
                md_table(["zone"] + [_label(n) for n in names], rows), ""]

    # --- borders, a row a pair
    pairs: Dict[tuple, Dict] = {}
    for border in carrier.get("borders") or []:
        key = tuple(sorted((border["from"], border["to"])))
        pairs.setdefault(key, {})[border["from"]] = border
    if pairs:
        rows = []
        for (a, b), ways in sorted(pairs.items()):
            there, back = ways.get(a) or {}, ways.get(b) or {}
            rows.append([f"{a} - {b}",
                         _num(there.get("energy", 0.0), 2), _num(back.get("energy", 0.0), 2),
                         _num(there.get("energy", 0.0) - back.get("energy", 0.0), 2),
                         _num(there.get("capacity"), 0), _num(back.get("capacity"), 0),
                         _num(there.get("hours_full"), 0), _num(back.get("hours_full"), 0)])
        out += [f"### {title}: borders", "",
                "TWh over the run, each way and net, the capacity each way in MW, and the "
                "hours each way was full. \"There\" is from the first zone to the second.", "",
                md_table(["border", "there", "back", "net", "capacity there", "capacity back",
                          "hours full there", "hours full back"], rows), ""]
    return out + _storage_block(carrier, first_day)


def _system_block(digest: Dict) -> List[str]:
    out = []
    costs = digest.get("costs")
    if costs:
        rows = [[title, _num(value, 0)] for title, value in costs.get("parts", {}).items()]
        rows.append(["penalties", _num(costs.get("penalty"), 0)])
        rows.append(["**realized cost**", f"**{_num(costs.get('realized'), 0)}**"])
        out += ["## Cost", "",
                "Million EUR over the run, as Backbone sums it. The penalties are those of the "
                "dummies; the realized cost holds them.", "",
                md_table(["part", "million EUR"], rows), ""]
    emissions = digest.get("emissions")
    if emissions:
        out += ["## Emissions", ""]
        for emission, part in emissions.items():
            labels = sorted({label for z in part["zones"].values() for label in z})
            rows = [[zone] + [_num(z.get(label), 2) for label in labels]
                    + [_num(sum(z.values()), 2)] for zone, z in sorted(part["zones"].items())]
            rows.append(["**all**"] + [
                f"**{_num(sum(z.get(label, 0.0) for z in part['zones'].values()), 2)}**"
                for label in labels] + [f"**{_num(part['total'], 2)}**"])
            out += [f"### {emission}", "", "Million tonnes over the run, by the zone of the "
                    "unit and its technology.", "",
                    md_table(["zone"] + labels + ["all"], rows), ""]
    return out


def report_text(digest: Dict, checks: Sequence[Check]) -> str:
    """The summary of one digest as markdown."""
    out = [f"# Results summary: {digest.get('label') or digest.get('name')}", ""]
    out += _run_lines(digest) + ["", "## Checks", ""]
    if digest.get("kind") == KIND_RUN:
        out += _checks_block(checks)
    else:
        out += ["Not a run of this model, so nothing here is checked.", ""]
        notes = digest.get("notes") or []
        if notes:
            out += ["How it is made to stand beside a run:", ""] + [f"- {n}" for n in notes] + [""]
    for chapter in chapters_of(digest).values():
        out += _carrier_block(chapter, (digest.get("time") or {}).get("first_day"))
    out += _system_block(digest)
    return "\n".join(out).rstrip("\n") + "\n"


def comparison_text(name: str, digests: Sequence[Dict], checks: Sequence[Sequence[Check]],
                    between: Sequence[Check]) -> str:
    """Runs side by side as markdown: what holds between them, then each run's own summary."""
    out = [f"# Results summary: {name}", "",
           f"{len(digests)} sets of results side by side: "
           + summarise([f"{LETTERS[i]}, {d.get('label') or d.get('name')}"
                        for i, d in enumerate(digests)], limit=len(digests), sep="; ") + ".", "",
           "## Between the runs", "",
           md_table(["check", "result", "state"], [[c.name, c.result, c.state] for c in between]),
           ""]
    for digest, own in zip(digests, checks):
        out += ["", "---", "", report_text(digest, own)]
    return "\n".join(out).rstrip("\n") + "\n"


# ============================================================================
# Running it
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    headline = " ".join(line.strip() for line in __doc__.strip().splitlines()[:2])
    parser = argparse.ArgumentParser(description=headline.split(" -- ", 1)[-1])
    parser.add_argument(
        "run", type=Path, nargs="+",
        help="a run's folder, as run_model.py writes it under results/, or a digest.json "
             "this tool wrote; two to four of them are set side by side",
    )
    parser.add_argument(
        "--name", default=None, metavar="NAME",
        help="what a comparison is called: it is written into results_summary/NAME/",
    )
    parser.add_argument(
        "--input", type=Path, default=None, metavar="FOLDER",
        help="the built input folder the run read, when it is not where the run found it "
             "or was built again since; with one run only",
    )
    parser.add_argument(
        "--label", default=None, nargs="+", metavar="TEXT",
        help="what the summary calls each run, in the order of the runs (default: the run "
             "folder's name)",
    )
    parser.add_argument(
        "--hourly", nargs="*", default=None, metavar="ZONE",
        help="the zones whose hours the page carries: \"none\" for a page of days only "
             "(default: every zone)",
    )
    parser.add_argument(
        "--out-subdir", default="summary", metavar="NAME",
        help="subfolder of the run folder for one run's summary (default: summary)",
    )
    return parser


def _say(text: str) -> None:
    print(text, flush=True)


class _Stop(Exception):
    """The summary cannot be made: the exit code, and what to say."""

    def __init__(self, code: int, text: str):
        super().__init__(text)
        self.code = code


def _keep_hours(digest: Dict, hourly: Optional[Sequence[str]]) -> None:
    """Drop from a digest read from disk the hours of the zones --hourly does not name."""
    if hourly is None:
        return
    wanted = set(hourly)
    for carrier in chapters_of(digest).values():
        zones = (carrier.get("hours") or {}).get("zones") or {}
        kept = {zone: rows for zone, rows in zones.items()
                if zone in wanted or (wanted and zone == ALL_ZONES)}
        if "hours" in carrier:
            carrier["hours"]["zones"] = kept


def _load(source: Path, label: Optional[str], input_folder: Optional[Path],
          hourly: Optional[Sequence[str]], backend_box: List) -> Dict:
    """One argument as a digest: a digest.json read, or a run folder digested."""
    if source.is_file():
        try:
            digest = read_digest(source)
        except DigestError as exc:
            raise _Stop(2, str(exc))
        except (OSError, ValueError) as exc:
            raise _Stop(1, f"Could not read {source}: {type(exc).__name__}: {exc}")
        if label:
            digest["label"] = label
        _keep_hours(digest, hourly)
        return digest
    if not source.is_dir():
        raise _Stop(2, f"No such run folder or digest: {source}")
    if not backend_box:
        backend, reason = open_gdx_backend()
        if backend is None:
            raise _Stop(1, f"The run's GDX files cannot be read here: {reason}.")
        backend_box.append(backend)
    try:
        return read_run(source, backend_box[0], _REPO_ROOT, input_folder, label, _say, hourly)
    except DigestError as exc:
        raise _Stop(2, str(exc))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sources: List[Path] = args.run
    labels: List[Optional[str]] = list(args.label or [])
    hourly = None
    if args.hourly:
        hourly = [zone for zone in args.hourly if zone.lower() != "none"]
    many = len(sources) > 1

    if len(sources) > len(LETTERS):
        _say(f"{len(sources)} runs are named; a page sets {len(LETTERS)} at most side by side.")
        return 2
    if many and not args.name:
        _say("Runs side by side need --name: the comparison is written into "
             "results_summary/NAME/.")
        return 2
    if many and args.input:
        _say("--input goes with one run. Summarise that run alone with --input, then name "
             f"its {DIGEST_NAME} here.")
        return 2
    if len(labels) > len(sources):
        _say(f"{plural(len(labels), 'label')} for {plural(len(sources), 'run')}.")
        return 2
    labels += [None] * (len(sources) - len(labels))

    digests, backend_box = [], []
    try:
        for source, label in zip(sources, labels):
            if many:
                _say(f"{source}:")
            digests.append(_load(source, label, args.input, hourly, backend_box))
    except _Stop as stop:
        _say(str(stop))
        return stop.code
    names = [str(d.get("label") or d.get("name")) for d in digests]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        _say(f"More than one run is called {summarise(twice)}: tell them apart with --label.")
        return 2

    zones = {zone for d in digests for chapter in chapters_of(d).values()
             for zone in chapter["zones"]}
    strangers = [zone for zone in hourly or [] if zone not in zones]
    if strangers:
        _say(f"{plural(len(strangers), 'name')} after --hourly "
             f"{'is' if len(strangers) == 1 else 'are'} no zone of "
             f"{'a run' if many else 'the run'}: {summarise(strangers)}.")

    checks = [run_checks(digest) for digest in digests]
    between = between_checks(digests) if many else []
    for digest, name, own in zip(digests, names, checks):
        _say("")
        if many:
            _say(f"{name}:")
        if digest.get("kind") != KIND_RUN:
            _say("  a reference, not a run of this model: nothing is checked")
            continue
        for check in own:
            _say(f"  [{check.state}] {check.name}: {check.result}")
        _say("  " + verdict(own)[1] if many else "\n" + verdict(own)[1])
    if between:
        _say("\nBetween the runs:")
        for check in between:
            _say(f"  [{check.state}] {check.name}: {check.result}")

    if args.name:
        out_dir = _REPO_ROOT / "results_summary" / args.name
    elif sources[0].is_file():
        out_dir = sources[0].parent
    else:
        out_dir = sources[0] / args.out_subdir
    title = args.name or names[0]
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        if many:
            (out_dir / "digests").mkdir(exist_ok=True)
            for letter, digest in zip(LETTERS, digests):
                write_digest(digest, out_dir / "digests" / f"{letter}-{digest['name']}.json")
            text = comparison_text(title, digests, checks, between)
        else:
            if sources[0].is_dir() or args.name:
                write_digest(digests[0], out_dir / DIGEST_NAME)
            text = report_text(digests[0], checks[0])
        (out_dir / "report.md").write_text(text, encoding="utf-8", newline="\n")
        (out_dir / PAGE_NAME).write_text(html_page(digests, checks, between, title),
                                         encoding="utf-8", newline="\n")
    except OSError as exc:
        _say(f"Could not write the summary into {out_dir}: {exc}")
        return 1
    if not (PAGE_ASSETS / PLOTLY_BUNDLE).is_file():
        _say(f"The page has its tables and no figures: no {PLOTLY_BUNDLE} in {PAGE_ASSETS}")
    _say(f"\nSummary written: {out_dir / PAGE_NAME}, with report.md and "
         + ("the digests" if many else DIGEST_NAME) + " beside it")
    return 0
