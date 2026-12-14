"""The results summary as a page: report.html, one file that opens anywhere.

The page shows one digest, or two to four side by side, of which any may be a reference:
results from elsewhere in a digest's form. It shares the input summary's looks: docs/assets/docs.css, page/report.css and the Plotly bundle. Its own styles and
script are page/results.css and page/results.js. What is written here is what reads
without a script: the runs, the checks, a table a chapter, cost and emissions. The map
of each chapter and its figures are drawn in the browser by results.js, from the
digests' days and their packed hours.

A chapter is a carrier's balance, or one of the balances beside them: the water of the
hydro storages, the vehicles' batteries, the fuel with its CO2. Its ``kind`` says
which, and the tables here and the figures of results.js take their columns and words
from it.
"""

import html
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from .page import DOCS_CSS, PAGE_ASSETS, PLOTLY_BUNDLE, _script_json
from .palette import DIVERGING, SEQUENTIAL, SERIES, SLOTS, STACK_ORDER
from .results_checks import (
    CHECK_ACT, CHECK_MEANING, CHECK_OK, CHECK_WATCH, Check, verdict,
)
from .results_digest import (
    KIND_CARRIER, KIND_FUEL, KIND_RUN, KIND_VEHICLES, KIND_WATER, PLAIN_SERIES, chapters_of,
)
from .text import _num, plural, summarise
from .zone_map import read_map


#: Colours of what a results figure draws beside the technologies of palette.py:
#: ``(light theme, dark theme, pattern)``. The vehicles take the one free hue. What
#: crossed a border is a plain grey either way, apart from the palette's hatched
#: "import", which is units bringing energy in from outside the model. Unserved
#: energy is the page's own red, which no technology has. The kinds of hydro plant
#: keep the colours the input summary's hydro chapter gives them.
RESULT_SERIES = {
    "electric vehicles": ("#ec4647", "#eb6263", "/"),
    "charging":          ("#ec4647", "#eb6263", ""),
    "fleet batteries":   ("#ec4647", "#eb6263", ""),
    "to the grid":       ("#6a4ce2", "#9887ef", "/"),
    "run of river":        SERIES["ror"],
    "pumped, with inflow": SERIES["psOpen"],
    "pumped, closed loop": SERIES["psClosed"],
    "pumping":           ("#6a4ce2", "#9887ef", ""),
    "net import":        ("#8f8a80", "#a39f96", ""),
    "net export":        ("#8f8a80", "#a39f96", ""),
    "unserved":          ("#c0392b", "#ef7d6c", "x"),
    "inflow":            ("#6aabf1", "#6aabf1", ""),
    "stored":            ("#c9b68f", "#7d6f52", ""),
    "from store":        ("#c9b68f", "#7d6f52", ""),
    "spill":             ("#9dc8f7", "#2370cd", "/"),
    "surplus":           ("#d2cdc5", "#4a4842", "x"),
    "loss":              ("#d2cdc5", "#4a4842", "/"),
}

#: The slots a label takes that has no colour of its own, as "to eLiquids" has none:
#: a label is made from a grid's name, so the set of them is open. Taken in the order
#: of the labels' names, dotted, and never cycled: a label past the last is "other".
SPARE_SLOTS = (0, 2, 3, 6, 5)

#: Where the kinds of hydro plant stand in a stack, after the technologies.
HYDRO_ORDER = ("run of river", "reservoir", "pumped, with inflow", "pumped, closed loop")

#: The names emissions are shown under, where the model's own says too little.
EMISSION_NAMES = {"bioco2": "biogenic CO2"}

#: The class of a check's badge. "not run" is a plain badge.
_BADGE = {CHECK_OK: "ok", CHECK_WATCH: "warn", CHECK_ACT: "bad"}

PAGE_NAME = "report.html"

#: What the runs of a comparison are called for short, in the order they were named.
LETTERS = "ABCD"


def _text(value) -> str:
    return html.escape(str(value))


def _inline(text: str) -> str:
    """Escaped text with its `code` spans as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text))


class _Html(str):
    """A table's head that is HTML already, as one with a run's chip is."""


def _table(headers: Sequence[str], rows: Sequence[Sequence], total: Optional[Sequence] = None,
           numeric_from: int = 1, tall: bool = False, row_key: str = "") -> str:
    """A sortable table of numbers: the first ``numeric_from`` columns are words.

    A head is text unless it is ``_Html``; a cell is HTML. ``row_key`` names a data
    attribute that takes each row's first cell, for a row the page's script can act on.
    """
    def cells(row: Sequence, tag: str = "td") -> str:
        return "".join(
            f'<{tag}{" class=n" if i >= numeric_from else ""}>{cell}</{tag}>'
            for i, cell in enumerate(row))

    head = cells([h if isinstance(h, _Html) else _text(h) for h in headers], "th")
    body = "\n".join(
        f'<tr{f" data-{row_key}={chr(34)}{_text(row[0])}{chr(34)}" if row_key else ""}>'
        f"{cells(row)}</tr>" for row in rows)
    if total is not None:
        body += f'\n<tr class="total">{cells(total)}</tr>'
    return (f'<div class="tw{" tall" if tall else ""}"><table class="data sortable">'
            f"<thead><tr>{head}</tr></thead>\n<tbody>\n{body}\n</tbody></table></div>")


# ============================================================================
# The runs and their checks
# ============================================================================

def _name(digest: Dict) -> str:
    return str(digest.get("label") or digest.get("name") or "")


def _letter(index: int, many: bool) -> str:
    """The chip a run of a comparison is marked with, and nothing for a run alone."""
    return f'<span class="letter l{index}">{LETTERS[index]}</span> ' if many else ""


def _run_heads(digests: Sequence[Dict], alone: str) -> List[str]:
    """A head a run for a table with a column a run: ``alone`` where there is one run."""
    if len(digests) == 1:
        return [alone]
    return [_Html(_letter(i, True) + _text(_name(d))) for i, d in enumerate(digests)]


def _is_run(digest: Dict) -> bool:
    return digest.get("kind") == KIND_RUN


def _build(digest: Dict) -> str:
    """'NationalTrends2026 2030, build ev-fixed', or what a reference says it is."""
    if not _is_run(digest):
        return str(digest.get("what") or "")
    build = digest.get("build") or {}
    what = " ".join(str(part) for part in (build.get("scenario"), build.get("year")) if part)
    if build.get("build"):
        what += f", build {build['build']}"
    return what


def _span(digest: Dict) -> str:
    """'364 days from 2009-01-01, in steps of 8 hours'."""
    time, run = digest.get("time") or {}, digest.get("run") or {}
    if not time:
        return ""
    span = f"{time['days']} days"
    if time.get("first_day"):
        span += f" from {time['first_day']}"
    elif run.get("climate_year"):
        span += f" of climate year {run['climate_year']}"
    steps = time.get("step_hours") or [1.0]
    if steps != [1.0]:
        span += ", in steps of " + summarise([f"{h:g}" for h in steps]) + " hours"
    return span


def _backbone(run: Dict) -> str:
    backbone = str(run.get("backbone_version") or "")
    if run.get("backbone_commit"):
        backbone += f" ({run['backbone_commit']})"
    return backbone


def _facts(digest: Dict) -> List[tuple]:
    """What a run was made with, a name and a value each."""
    build, run = digest.get("build") or {}, digest.get("run") or {}
    if not _is_run(digest):
        return [("Source", _inline(str(digest["source"])))] if digest.get("source") else []
    facts = [
        ("Run", _text(run.get("started") or "at a time the results do not give")),
        ("Backbone", _text(_backbone(run))),
        ("Solver", _text(f"{run.get('solver')} under GAMS {run.get('gams_version')}")),
        ("Input folder", f"<code>{_text(build.get('folder'))}</code>"
         + (f", built {_text(build['built_at'])}" if build.get("built_at") else "")),
    ]
    if run.get("climate_year"):
        facts.append(("Climate year", _text(run["climate_year"])))
    if run.get("mods"):
        facts.append(("Mods", _text(summarise(run["mods"]))))
    by: Dict[str, List[str]] = {}
    for row in run.get("removed_equations") or []:
        by.setdefault(row["by"], []).append(f"<code>{_text(row['equation'])}</code>")
    for who, equations in by.items():
        facts.append((f"Left out by {who}", ", ".join(equations)))
    return facts


_HOW = ("Every chapter starts with a map. A click on a zone, or on its row in the chapter's "
        "table, shows that zone in the figures; a second click shows all zones together again. "
        "The bar switches the figures between days, weeks and hours, and a click on a day in a "
        "figure opens its hours.")
_HOW_MANY = (" The letters in the bar choose the run whose balance the figures show, and the "
             "run it is set against; a tick beside them colours every map by the first less "
             "the second. Lines and bars show every run.")


def _head(digests: Sequence[Dict], name: str) -> str:
    if len(digests) == 1:
        digest = digests[0]
        lede = ": ".join(part for part in (_build(digest), _span(digest)) if part)
        strip = "".join(f"<div><dt>{_text(k)}</dt><dd>{v}</dd></div>" for k, v in _facts(digest))
        return (f'<header class="page-head"><h1>{_text(name)}</h1>\n'
                f'<p class="lede">{_text(lede)}.</p></header>\n'
                + (f'<dl class="strip">{strip}</dl>\n' if strip else "")
                + f'<p class="how">{_HOW}</p>')
    rows = []
    for i, digest in enumerate(digests):
        facts = dict(_facts(digest))
        made = (f"<td>{facts.get('Run', '')}</td><td>{facts.get('Backbone', '')}</td>"
                f"<td>{facts.get('Input folder', '')}</td>" if _is_run(digest)
                else f'<td colspan="3">Not a run of this model. {facts.get("Source", "")}</td>')
        rows.append(f"<tr><td>{_letter(i, True)}{_text(_name(digest))}</td>"
                    f"<td>{_text(_build(digest))}</td><td>{_text(_span(digest))}</td>{made}</tr>")
    others = sum(1 for d in digests if not _is_run(d))
    told = plural(len(digests) - others, "run") + (f" and {plural(others, 'reference')}"
                                                    if others else "")
    return (f'<header class="page-head"><h1>{_text(name)}</h1>\n'
            f'<p class="lede">{told} side by side.</p></header>\n'
            '<div class="tw"><table class="data runs"><thead><tr><th>run</th><th>build</th>'
            "<th>covers</th><th>run at</th><th>Backbone</th><th>input folder</th></tr></thead>\n"
            "<tbody>\n" + "\n".join(rows) + "\n</tbody></table></div>\n"
            f'<p class="how">{_HOW}{_HOW_MANY}</p>')


def _checks_table(checks: Sequence[Check]) -> str:
    rows = "\n".join(
        f"<tr><td>{_text(c.name)}</td><td>{_inline(c.result)}</td>"
        f'<td><span class="badge {_BADGE.get(c.state, "")}">{_text(c.state)}</span></td></tr>'
        for c in checks)
    return ('<div class="tw"><table class="data checks"><thead><tr><th>check</th><th>result</th>'
            f"<th>state</th></tr></thead>\n<tbody>\n{rows}\n</tbody></table></div>")


def _reference_notes(digest: Dict, folded: bool) -> List[str]:
    """What stands where a run has its checks: a reference is read, not checked."""
    out = ['<p class="verdict">Not a run of this model, so nothing here is checked.</p>']
    notes = digest.get("notes") or []
    if notes:
        said = "How it is made to stand beside a run"
        items = ('<ul class="notes">' + "".join(f"<li>{_inline(str(n))}</li>" for n in notes)
                 + "</ul>")
        out += ([f'<details class="fold"><summary>{said}</summary>', items, "</details>"]
                if folded else [f"<p>{said}:</p>", items])
    return out


def _folded_checks(own: Sequence[Check]) -> List[str]:
    """A run's checks beside other runs': those that ask for something, the rest folded."""
    asking = [c for c in own if c.state in (CHECK_WATCH, CHECK_ACT)]
    rest = [c for c in own if c not in asking]
    out = [_checks_table(asking)] if asking else []
    if rest:
        states = list(dict.fromkeys(c.state for c in rest))
        found = (("all " if len(rest) > 1 else "") + states[0] if len(states) == 1 else
                 ", ".join(f"{sum(c.state == s for c in rest)} {s}" for s in states))
        said = f"{plural(len(rest), 'other check' if asking else 'check')}: {found}"
        out += [f'<details class="fold"><summary>{_text(said)}</summary>',
                _checks_table(rest), "</details>"]
    return out


def _checks(digests: Sequence[Dict], checks: Sequence[Sequence[Check]],
            between: Sequence[Check]) -> str:
    """The checks: all of a run alone; of runs side by side, what asks for something.

    Beside other runs a run's checks that pass, and a reference's notes, are folded.
    """
    many = len(digests) > 1
    out = ['<section id="checks"><h2>Checks</h2>']
    if between:
        out += ["<h3>Between the runs</h3>", _checks_table(between)]
    for i, (digest, own) in enumerate(zip(digests, checks)):
        if many:
            out.append(f"<h3>{_letter(i, True)}{_text(_name(digest))}</h3>")
        if not _is_run(digest):
            out += _reference_notes(digest, folded=many)
            continue
        state, sentence = verdict(own)
        out.append(f'<p class="verdict {_BADGE.get(state, "")}">{_text(sentence)}</p>')
        out += _folded_checks(own) if many else [_checks_table(own)]
    every = list(between) + [c for own in checks for c in own]
    seen = [s for s in CHECK_MEANING if s != CHECK_OK and any(c.state == s for c in every)]
    if seen:
        out.append('<p class="meaning">' + " ".join(
            f'<span class="badge {_BADGE.get(s, "")}">{_text(s)}</span> '
            f"{_text(CHECK_MEANING[s])}." for s in seen) + "</p>")
    return "\n".join(out + ["</section>"])


# ============================================================================
# A chapter a carrier
# ============================================================================

def _group_total(energy: Dict[str, float], group: str) -> float:
    return sum(v for k, v in energy.items() if k.partition(":")[0] == group)


class Column(NamedTuple):
    """A column of a chapter's table by zone: its heading, a zone's number, the decimals
    it is shown with, and whether the row of all zones sums it."""
    head: str
    value: Callable[[Dict], Optional[float]]
    digits: int = 2
    summed: bool = True


def lower_first(title: str) -> str:
    """'Fuel and CO2' -> 'fuel and CO2': a title inside a sentence."""
    return title[:1].lower() + title[1:]


def emission_name(emission: str) -> str:
    return EMISSION_NAMES.get(emission, emission)


def emissions_of(chapter: Dict) -> List[str]:
    """The emissions a fuel chapter counts, CO2 first."""
    names = {e for z in chapter["zones"].values() for e in z.get("emissions") or {}}
    return sorted(names, key=lambda e: (e != "CO2", e))


def chapter_columns(chapter: Dict) -> Tuple[str, List[Column]]:
    """(what the numbers are, the columns) of the table by zone of a chapter that is no
    carrier's: the water's, the vehicles' or the fuel's."""
    zones, series = chapter["zones"], chapter.get("series") or []

    def energy(name: str) -> Callable[[Dict], float]:
        return lambda z: z["energy"].get(name, 0.0)

    def group(name: str) -> Callable[[Dict], float]:
        return lambda z: _group_total(z["energy"], name)

    def has(name: str) -> bool:
        return any(z["energy"].get(name) for z in zones.values())

    def of(part: str, name: str) -> Callable[[Dict], float]:
        return lambda z: sum(((z.get(part) or {}).get(name) or {}).values())

    def named(prefix: str) -> List[str]:
        return [n for n in series if n.startswith(prefix)]
    price = Column("", lambda z: (z.get("price") or {}).get("mean"), 1, False)
    dummies = [Column(head, energy(name)) for name, head in (
        ("unserved", "added by a dummy"), ("surplus", "taken by a dummy")) if has(name)]

    kind = chapter.get("kind")
    if kind == KIND_WATER:
        lead = ("TWh of the water's energy over the run. The water value is in EUR/MWh, the "
                "mean of the zone's storages by their volume. \"Left in storage\" is what the "
                "storages held at the end less what they held at the start.")
        columns = [Column("inflow", energy("inflow"))]
        columns += [Column("pumped in", group("made"))] if named("made:") else []
        columns += [Column(f"turbined: {n.partition(':')[2]}", energy(n)) for n in named("drawn:")]
        columns += [Column("spilled", energy("spill"))] if has("spill") else []
        columns += [Column("left in storage", energy("stored"))]
        return lead, columns + dummies + [price._replace(head="water value, mean")]
    if kind == KIND_VEHICLES:
        lead = ("TWh over the run. \"Taken from the grid\" is the electricity the chargers "
                "drew and \"charged\" what reached the batteries. The price is that of energy "
                "in the vehicles, in EUR/MWh.")
        columns = [Column("driving", energy("demand")),
                   Column("taken from the grid", lambda z: z.get("intake", 0.0)),
                   Column("charged", group("made"))]
        columns += [Column("given back", group("drawn"))] if named("drawn:") else []
        columns += [Column("left in the batteries", energy("stored"))] if has("stored") else []
        columns += [Column(head, energy(name)) for name, head in (
            ("unserved", "driving not met"), ("surplus", "shed by a dummy")) if has(name)]
        return lead, columns + [price._replace(head="price, mean")]
    lead = ("TWh of fuel over the run: what units burnt and, where they sell into a priced "
            "node as a maker of synthetic fuel does, what they sold. Emissions in million "
            "tonnes. Cost in million EUR, the fuel's net of what was sold.")
    columns = [Column(n.partition(":")[2], energy(n)) for n in named("drawn:")]
    columns += [Column(f"{n.partition(':')[2]}, sold", energy(n)) for n in named("made:")]
    columns += [Column(emission_name(e), of("emissions", e)) for e in emissions_of(chapter)]
    return lead, columns + [Column("cost of the fuel", of("cost", "fuel"), 0),
                            Column("cost of the CO2", of("cost", "CO2"), 0)]


def chapter_table(chapter: Dict) -> Tuple[str, List[str], List[List[str]], List[str]]:
    """(what the numbers are, headings, a row a zone, the row of all zones), every cell
    as it is shown, for a chapter that is no carrier's."""
    lead, columns = chapter_columns(chapter)
    rows, total = [], [0.0] * len(columns)
    for zone, z in chapter["zones"].items():
        # A value that rounds to nothing is shown as 0.00, not as -0.00.
        values = [None if v is None else round(v, c.digits) + 0.0
                  for v, c in zip((column.value(z) for column in columns), columns)]
        total = [t + (v or 0.0) for t, v in zip(total, values)]
        rows.append([zone] + [_num(v, c.digits) for v, c in zip(values, columns)])
    last = ["all"] + [_num(t, c.digits) if c.summed else "" for t, c in zip(total, columns)]
    return lead, ["zone"] + [c.head for c in columns], rows, last


def storage_table(chapter: Dict, first_day: Optional[str] = None
                  ) -> Tuple[List[str], List[List[str]], bool]:
    """(headings, a row a zone and kind of storage, whether a volume is unstated): what a
    chapter's storages held, as shares of what each can hold.

    A storage whose volume the input does not state is marked with a star: the highest
    level of the run stands for it.
    """
    first = date.fromisoformat(first_day) if first_day else None
    rows, unstated = [], False
    for zone, kinds in sorted(((chapter.get("storage") or {}).get("zones") or {}).items()):
        for label, entry in kinds.items():
            volume, daily = entry["volume"], entry.get("daily") or []
            low = entry.get("low") or {}

            def share(mwh: Optional[float]) -> str:
                return _num(None if mwh is None else 100 * mwh / volume, 1)
            unstated = unstated or bool(entry.get("unstated"))
            day = low.get("day")
            rows.append([
                zone, label + (" *" if entry.get("unstated") else ""),
                _num(volume * 1e-3, 0 if volume >= 1e5 else 1),
                share(entry.get("start")), share(entry.get("end")),
                share(sum(daily) / len(daily) if daily else None),
                share(low.get("above_floor")),
                "-" if day is None else (f"{first + timedelta(days=day):%Y-%m-%d}" if first
                                         else str(day + 1))])
    return (["zone", "storage", "volume, GWh", "start, %", "end, %", "mean, %",
             "lowest above its floor, %", "on" if first else "on day"], rows, unstated)


def _zones_table(carrier: Dict) -> str:
    if carrier.get("kind", KIND_CARRIER) != KIND_CARRIER:
        _, headers, rows, total = chapter_table(carrier)
        return _table(headers, [[_text(row[0])] + row[1:] for row in rows], total,
                      tall=True, row_key="zone")
    zones = carrier["zones"]
    plain = [name for name in PLAIN_SERIES
             if name not in ("demand", "import", "export")
             and any(name in z["energy"] for z in zones.values())]
    headers = (["zone", "demand", "drawn by units", "made", "net import"] + plain
               + ["price, mean", "price, by demand", "hours at the penalty"])
    rows, total = [], {}
    for zone, z in zones.items():
        energy = z["energy"]
        cells = {"demand": energy.get("demand", 0.0), "drawn": _group_total(energy, "drawn"),
                 "made": _group_total(energy, "made"),
                 "net": energy.get("import", 0.0) - energy.get("export", 0.0),
                 **{n: energy.get(n, 0.0) for n in plain}}
        for key, value in cells.items():
            total[key] = total.get(key, 0.0) + value
        price = z.get("price") or {}
        rows.append([_text(zone)] + [_num(v, 2) for v in cells.values()]
                    + [_num(price.get("mean"), 1), _num(price.get("weighted"), 1),
                       _num(price.get("hours_at_penalty"), 0)])
    return _table(headers, rows, ["all"] + [_num(v, 2) for v in total.values()] + ["", "", ""],
                  tall=True, row_key="zone")


def _borders_table(carrier: Dict) -> str:
    pairs: Dict[tuple, Dict] = {}
    for border in carrier.get("borders") or []:
        key = tuple(sorted((border["from"], border["to"])))
        pairs.setdefault(key, {})[border["from"]] = border
    rows = []
    for (a, b), ways in sorted(pairs.items()):
        there, back = ways.get(a) or {}, ways.get(b) or {}
        rows.append([f"{_text(a)} - {_text(b)}",
                     _num(there.get("energy", 0.0), 2), _num(back.get("energy", 0.0), 2),
                     _num(there.get("energy", 0.0) - back.get("energy", 0.0), 2),
                     _num(there.get("capacity"), 0), _num(back.get("capacity"), 0),
                     _num(there.get("hours_full"), 0), _num(back.get("hours_full"), 0)])
    if not rows:
        return ""
    return _table(["border", "there", "back", "net", "capacity there", "capacity back",
                   "hours full there", "hours full back"], rows, tall=True)


def _each(digests: Sequence[Dict], make) -> str:
    """One block a run, each under the run's name where there are several.

    The page's script shows the block of the run chosen; without it they all read.
    """
    many = len(digests) > 1
    out = []
    for i, digest in enumerate(digests):
        block = make(digest)
        if not block:
            continue
        title = f'<h4 class="of">{_letter(i, True)}{_text(_name(digest))}</h4>\n' if many else ""
        out.append(f'<div class="of-run" data-run="{i}">{title}{block}</div>')
    return "\n".join(out)


#: What a chapter that is no carrier's is, said once under its heading.
_KIND_LEDE = {
    KIND_WATER: "The water of the hydro storages, counted as the energy it can make. Inflow "
                "and pumping bring it in; the turbines, spill and what stayed in storage are "
                "where it went.",
    KIND_VEHICLES: "The vehicles' batteries. Charging fills them and driving empties them; a "
                   "fleet that may choose its hours of charging holds energy in between.",
    KIND_FUEL: "The fuel the units burnt, the CO2 of it, and what both cost.",
}
_CARRIER_LEAD = ("TWh over the run; prices in EUR/MWh. \"Drawn by units\" is what units took "
                 "from the carrier to make something else or to store it, beside the demand.")


def _fuel_lede(parts: Sequence[Dict]) -> str:
    """What the emissions cost in the runs shown, and what is counted without a price."""
    prices: Dict[str, List[float]] = {}
    for part in parts:
        for emission, price in (part.get("emission_price") or {}).items():
            if price not in prices.setdefault(emission, []):
                prices[emission].append(price)
    free = sorted({e for part in parts if part.get("zones") for e in emissions_of(part)}
                  - set(prices))
    out = [f"{emission_name(e)[:1].upper()}{emission_name(e)[1:]} costs "
           + summarise([f"{p:g}" for p in sorted(found)], limit=4) + " EUR a tonne."
           for e, found in sorted(prices.items(), key=lambda item: (item[0] != "CO2", item[0]))]
    if free:
        names = summarise([emission_name(e) for e in free], limit=4)
        out.append(f"Counted and not priced: {names}.")
    out.append("Captured CO2 is no quantity here: a unit with carbon capture burns a fuel of "
               "its own with a lower emission factor, so only what it still emits is counted.")
    return " ".join(out)


def _storage_fold(digests: Sequence[Dict], part) -> List[str]:
    def block(digest: Dict) -> str:
        headers, rows, unstated = storage_table(part(digest),
                                                (digest.get("time") or {}).get("first_day"))
        if not rows:
            return ""
        note = ("<p>* The input states no volume for this storage: the highest level of the "
                "run stands for it.</p>" if unstated else "")
        return _table(headers, [[_text(r[0]), _text(r[1])] + r[2:] for r in rows],
                      numeric_from=2, tall=True, row_key="zone") + note
    tables = _each(digests, block)
    if not tables:
        return []
    return ['<details class="fold"><summary>What the storages held, by zone</summary>',
            "<p>A row a kind of storage: what it can hold, and as shares of that what it held "
            "at the start, at the end and on average, and the least it held above its floor "
            "with the day that was. A floor is zero where the input states none.</p>",
            tables, "</details>"]


def _chapter(key: str, title: str, digests: Sequence[Dict]) -> str:
    def part(digest: Dict) -> Dict:
        return chapters_of(digest).get(key) or {"zones": {}}

    parts = [part(d) for d in digests]
    kind = next((p["kind"] for p in parts if p.get("kind")), KIND_CARRIER)
    out = [f'<section id="carrier-{_text(key)}" class="chapter" data-carrier="{_text(key)}">',
           f"<h2>{_text(title)}</h2>"]
    if not any(p["zones"] for p in parts):
        return "\n".join(out + ["<p>No zone has a node on this carrier.</p>", "</section>"])
    lede = _KIND_LEDE.get(kind, "")
    if kind == KIND_FUEL:
        lede += " " + _fuel_lede(parts)
    if lede:
        out.append(f'<p class="how">{_text(lede)}</p>')
    lead = next((chapter_columns(p)[0] for p in parts if p["zones"]), "") \
        if kind != KIND_CARRIER else _CARRIER_LEAD
    out += [
        '<div class="chapter-body"></div>',
        '<details class="fold"><summary>The numbers by zone, in a table to sort</summary>',
        f"<p>{_text(lead)} A click on a row shows that zone in the figures.</p>",
        _each(digests, lambda d: _zones_table(part(d)) if part(d)["zones"] else ""),
        "</details>",
    ]
    out += _storage_fold(digests, part)
    borders = _each(digests, lambda d: _borders_table(part(d)))
    if borders:
        out += ['<details class="fold"><summary>Every border</summary>',
                "<p>TWh over the run, each way and net, the capacity each way in MW, and the "
                "hours each way was full. &quot;There&quot; is from the first zone to the "
                "second.</p>", borders, "</details>"]
    return "\n".join(out + ["</section>"])


def _system(digests: Sequence[Dict]) -> str:
    heads = _run_heads(digests, "million EUR")
    out = []
    costs = [d.get("costs") or {} for d in digests]
    if any(costs):
        parts = list(dict.fromkeys(title for c in costs for title in c.get("parts") or {}))
        rows = [[_text(title)] + [_num((c.get("parts") or {}).get(title), 0) for c in costs]
                for title in parts]
        rows.append(["penalties"] + [_num(c.get("penalty"), 0) for c in costs])
        out += ['<section id="cost"><h2>Cost</h2>',
                "<p>Million EUR over the run, as Backbone sums it. The penalties are those of the "
                "dummies; the realized cost holds them.</p>",
                _table(["part"] + heads, rows,
                       ["realized cost"] + [_num(c.get("realized"), 0) for c in costs]),
                "</section>"]
    emissions = list(dict.fromkeys(e for d in digests for e in d.get("emissions") or {}))
    if emissions:
        out += ['<section id="emissions"><h2>Emissions</h2>']
        for emission in emissions:
            parts = [(d.get("emissions") or {}).get(emission) or {"total": None, "zones": {}}
                     for d in digests]
            labels = sorted({label for p in parts for z in p["zones"].values() for label in z})
            rows = [[_text(label)] + [_num(sum(z.get(label, 0.0) for z in p["zones"].values()), 2)
                                      if p["zones"] else "-" for p in parts] for label in labels]
            heads = _run_heads(digests, "million tonnes")

            def by_zone(digest: Dict, emission=emission) -> str:
                part = (digest.get("emissions") or {}).get(emission)
                if not part:
                    return ""
                own = sorted({label for z in part["zones"].values() for label in z})
                zone_rows = [[_text(zone)] + [_num(z.get(label), 2) for label in own]
                             + [_num(sum(z.values()), 2)]
                             for zone, z in sorted(part["zones"].items())]
                total = (["all"] + [_num(sum(z.get(label, 0.0) for z in part["zones"].values()), 2)
                                    for label in own] + [_num(part["total"], 2)])
                return _table(["zone"] + own + ["all"], zone_rows, total, tall=True)

            out += [f"<h3>{_text(emission)}</h3>",
                    "<p>Million tonnes over the run, by the technology of the unit.</p>",
                    _table(["technology"] + heads, rows,
                           ["all"] + [_num(p["total"], 2) for p in parts]),
                    '<details class="fold"><summary>By zone</summary>',
                    _each(digests, by_zone), "</details>"]
        out.append("</section>")
    return "\n".join(out)


# ============================================================================
# The page
# ============================================================================

def _page_data(digests: Sequence[Dict]) -> Dict:
    """What results.js draws from: the digests' days, the map and the colours.

    A run's ``carriers`` are all its chapters, each with its ``kind``.
    """
    runs, pairs, named = [], set(), set()
    for i, digest in enumerate(digests):
        carriers = {}
        for key, carrier in chapters_of(digest).items():
            if not carrier["zones"]:
                continue
            carriers[key] = {
                "title": carrier["title"],
                "kind": carrier.get("kind", KIND_CARRIER),
                "series": carrier["series"],
                "zones": {zone: {k: z[k] for k in (
                    "energy", "capacity", "peak", "price", "unserved_hours", "daily", "intake",
                    "emissions", "cost") if k in z} for zone, z in carrier["zones"].items()},
                "borders": carrier.get("borders") or [],
                "hourly": sorted((carrier.get("hours") or {}).get("zones") or {}),
            }
            for extra in ("storage", "emission_price"):
                if carrier.get(extra):
                    carriers[key][extra] = carrier[extra]
            pairs |= {tuple(sorted((b["from"], b["to"]))) for b in carrier.get("borders") or []}
            named |= {name.partition(":")[2] for name in carrier["series"] if ":" in name}
            named |= set((carrier.get("storage") or {}).get("labels") or [])
        runs.append({"label": _name(digest), "letter": LETTERS[i],
                     "time": digest.get("time") or {}, "carriers": carriers})
    series = {**{k: list(v) for k, v in SERIES.items()},
              **{k: list(v) for k, v in RESULT_SERIES.items()}}
    for slot, label in zip(SPARE_SLOTS, sorted(named - set(series))):
        series[label] = [*SLOTS[slot], "."]
    return {
        "runs": runs,
        "map": read_map(sorted(pairs)),
        "palette": {"series": series, "slots": [list(s) for s in SLOTS],
                    "seq": SEQUENTIAL, "div": DIVERGING,
                    "order": list(STACK_ORDER) + list(HYDRO_ORDER)},
        "emissions": EMISSION_NAMES,
    }


def html_page(digests: Sequence[Dict], checks: Sequence[Sequence[Check]],
              between: Sequence[Check] = (), name: Optional[str] = None) -> str:
    """The whole report.html: nothing linked, nothing beside it.

    ``digests``: one run, or the two to four of a comparison called ``name``.
    ``checks``: each digest's own; ``between``: those of the runs against each other.
    """
    def asset(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    digests = list(digests)[:len(LETTERS)]
    many = len(digests) > 1
    title = name or _name(digests[0])
    css = "\n".join(asset(p) for p in (DOCS_CSS, PAGE_ASSETS / "report.css",
                                       PAGE_ASSETS / "results.css"))
    # Every chapter of any digest, in the order of the digest that has the most of them.
    longest = max(digests, key=lambda d: len(chapters_of(d)))
    titles = {key: chapter["title"] for digest in [longest] + digests
              for key, chapter in chapters_of(digest).items()}
    chapters = "\n".join(_chapter(key, chapter_title, digests)
                         for key, chapter_title in titles.items())
    hours = "\n".join(
        f'<script type="application/json" id="hours-{i}-{_text(key)}">'
        f'{_script_json(carrier["hours"])}</script>'
        for i, digest in enumerate(digests)
        for key, carrier in chapters_of(digest).items()
        if (carrier.get("hours") or {}).get("zones"))
    choose = ('<span class="seg" id="run" role="group" aria-label="The run shown"></span>\n'
              '<select id="against" aria-label="Set against"></select>\n'
              '<label class="check" id="less" title="Colour every map by the run shown less '
              'the run it is set against"><input type="checkbox"><span></span></label>\n'
              ) if many else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Results summary: {_text(title)}</title>
<!-- Written by tools/build_results_summary.py. One file: its styles, scripts, figures and
     their data are inside it, so it opens anywhere without anything beside it. -->
<script>document.documentElement.classList.add('js');try{{var t=localStorage.getItem('nem-docs-theme');if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<style>
{css}
</style>
</head>
<body data-toc-depth="2">
<header class="bar"><span class="brand">Results summary <small>{_text(title)}</small></span>
{choose}<span class="seg" id="resolution" role="group" aria-label="Figures by"></span>
<button class="menu" id="menu" type="button" aria-expanded="false" aria-controls="side">Menu</button>
<button class="theme" id="theme" type="button">Theme</button></header>
<div class="layout">
<aside class="side" id="side"><nav class="nav" aria-label="Contents"><ul class="toc" id="toc"></ul></nav></aside>
<main id="main">
{_head(digests, title)}
{_checks(digests, checks, between)}
{chapters}
{_system(digests)}
</main></div>
<div id="window" hidden></div>
<div id="tip" hidden></div>
<script type="application/json" id="report-data">{_script_json(_page_data(digests))}</script>
{hours}
<script>
{asset(PAGE_ASSETS / PLOTLY_BUNDLE)}
</script>
<script>
{asset(PAGE_ASSETS / "results.js")}
</script>
</body></html>
"""
