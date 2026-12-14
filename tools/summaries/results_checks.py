"""The checks of a run's results: what a digest's numbers say about using it.

Every check reads a digest and nothing else, so it can be made again from a digest on
disk, and says "not run" of a digest that does not hold what it reads.

A check asks its reader for something. What a run simply did -- energy curtailed, hours
at a high price, a reservoir drawn down in a winter week -- is a number in its chapter,
not a check.
"""

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from .results_digest import (
    COST_PARTS, FUEL, KIND_CARRIER, KIND_RUN, KIND_VEHICLES, KIND_WATER, chapters_of,
)
from .text import plural, summarise


# ============================================================================
# Constants
# ============================================================================

#: A check's state, in the input summary's words. Only "act" asks for work before the
#: numbers are used.
CHECK_OK = "ok"
CHECK_WATCH = "watch"
CHECK_ACT = "act"
CHECK_NOT_RUN = "not run"

CHECK_MEANING = {
    CHECK_OK: "nothing found",
    CHECK_WATCH: "the run is sound, and this is worth knowing when its numbers are read",
    CHECK_ACT: "follow this up before the numbers are used",
    CHECK_NOT_RUN: "the digest does not hold what this check reads",
}

#: Worst first.
_RANK = {CHECK_ACT: 3, CHECK_WATCH: 2, CHECK_NOT_RUN: 1, CHECK_OK: 0}

#: GAMS' words for how a solve ended.
MODEL_STAT = {1: "optimal", 2: "locally optimal", 3: "unbounded", 4: "infeasible",
              5: "locally infeasible", 6: "intermediate infeasible", 7: "feasible, not optimal",
              8: "integer solution", 9: "intermediate non-integer", 10: "integer infeasible",
              11: "licensing problem", 12: "error unknown", 13: "error, no solution",
              14: "no solution returned", 15: "solved unique", 16: "solved",
              17: "solved singular", 18: "unbounded, no solution", 19: "infeasible, no solution"}
SOLVE_STAT = {1: "normal completion", 2: "iteration limit", 3: "time limit",
              4: "terminated by solver", 5: "evaluation interrupt", 6: "capability problem",
              7: "licensing problem", 8: "user interrupt", 9: "setup failure",
              10: "solver failure", 11: "internal solver failure", 12: "solve skipped",
              13: "system failure"}

#: A zone that leaves this share of a carrier's demand unserved is short by its data:
#: no weather explains a hundredth of all demand. Below it, unserved energy is
#: scarcity, which the run prices and the reader should know of.
UNSERVED_SHORT = 0.01

#: A dummy below this, in its own unit, is the solver's tolerance and not a use.
DUMMY_TOLERANCE = 1e-3

#: A run of a year should end with its storages near where they started. One that
#: ends this share of the electricity it made away from that used energy it did not
#: pay for, or the reverse. A shorter run moves its storages with the season, and
#: its change is a number, not a finding.
STORAGE_SHARE = 0.005
YEAR_DAYS = 360

#: The fuel chapter's CO2 and money stand this close to Backbone's own sums when it
#: reads all of them: what is left is the rounding of prices and of days.
FUEL_TOLERANCE = 1e-3


class Check(NamedTuple):
    name: str
    result: str
    state: str


def _energy(twh: float) -> str:
    """'2.13 TWh', '13 GWh', '40 MWh': a quantity of energy at the size it has."""
    size = abs(twh)
    if size >= 1:
        return f"{twh:,.2f} TWh"
    if size >= 1e-3:
        return f"{twh * 1e3:,.0f} GWh"
    return f"{twh * 1e6:,.0f} MWh"


def _share(value: float) -> str:
    """'12 %', '0.4 %', '0.01 %'."""
    percent = 100 * value
    if abs(percent) >= 10:
        return f"{percent:.0f} %"
    if abs(percent) >= 1:
        return f"{percent:.1f} %"
    return f"{percent:.2g} %"


# ============================================================================
# The checks of one run
# ============================================================================

def check_solves(digest: Dict) -> Check:
    name = "Solves"
    solves = digest.get("solves")
    if not solves:
        return Check(name, "no record of the solves", CHECK_NOT_RUN)
    count = solves.get("count", 0)
    if not count:
        return Check(name, "The results hold no solve status: the run did not reach its "
                           "results.", CHECK_ACT)

    def how(row: Dict) -> str:
        return (f"{row['t']}: {MODEL_STAT.get(row['modelStat'], row['modelStat'])}, "
                f"{SOLVE_STAT.get(row['solveStat'], row['solveStat'])}")
    if solves["failed"]:
        return Check(name, f"{len(solves['failed'])} of {plural(count, 'solve')} failed, the "
                           f"first at {how(solves['failed'][0])}. The run's Backbone.lst says "
                           f"why.", CHECK_ACT)
    if solves["limited"]:
        return Check(name, f"{len(solves['limited'])} of {plural(count, 'solve')} stopped at a "
                           f"limit, the first at {how(solves['limited'][0])}: the answer there "
                           f"may not be the best one.", CHECK_WATCH)
    text = f"all {count} ended normally" if count > 1 else "the solve ended normally"
    text += f", in {solves['seconds'] / 60:,.1f} minutes of solving"
    if solves.get("within_gap") and solves.get("largest_gap", 0) > 1e-6:
        text += (f"; {solves['within_gap']} within the allowed MIP gap, the largest "
                 f"{_share(solves['largest_gap'])}")
    return Check(name, text, CHECK_OK)


def check_hours(digest: Dict) -> Check:
    name = "Hours covered"
    time = digest.get("time")
    if not time or "hours_expected" not in time:
        return Check(name, "no record of the hours asked for", CHECK_NOT_RUN)
    got, asked = time["hours"], time["hours_expected"]
    if abs(got - asked) > 1e-6:
        return Check(name, f"The results cover {got:,.0f} of the {asked:,.0f} hours the run "
                           f"was asked for: it stopped early.", CHECK_ACT)
    return Check(name, f"the {asked:,.0f} hours the run was asked for, {time['days']} days",
                 CHECK_OK)


def check_backbone_warnings(digest: Dict) -> Check:
    name = "Backbone's warnings"
    warnings = digest.get("warnings")
    if warnings is None:
        return Check(name, "no warnings.log beside the results", CHECK_NOT_RUN)
    if not warnings:
        return Check(name, "none", CHECK_OK)
    return Check(name, f"{plural(len(warnings), 'warning')} in the run's warnings.log, the "
                       f"first: {warnings[0]}", CHECK_WATCH)


def check_balances(digest: Dict) -> Check:
    """Each zone's balance, as this tool reads it, leaves nothing over in any hour."""
    name = "Balances close"
    read = [c for c in chapters_of(digest).values()
            if any("residual" in z for z in c["zones"].values())]
    if not read:
        return Check(name, "no balance by the hour", CHECK_NOT_RUN)
    open_ = []
    for carrier in read:
        for zone, z in carrier["zones"].items():
            residual = z.get("residual")
            if residual and residual["hours"] > 0:
                open_.append((residual["largest"],
                              f"{carrier['title'].lower()} in {zone} (up to "
                              f"{residual['largest']:,.0f} MW, {residual['hours']:,.0f} hours)"))
    if open_:
        places = [text for _, text in sorted(open_, reverse=True)]
        return Check(name, f"{plural(len(places), 'balance')} leave more than 1 MW over: "
                           f"{summarise(places)}. Something moves energy there that this "
                           f"summary does not read, so its numbers for these zones are short "
                           f"of it.", CHECK_ACT)
    return Check(name, "every zone's, in every hour: "
                       + ", ".join(c["title"].lower() for c in read), CHECK_OK)


def check_fuel(digest: Dict) -> Check:
    """The fuel chapter beside Backbone's own sums: the CO2 of the fuel burnt beside the
    emissions recorded, and the fuel with its CO2 beside what Backbone says they cost."""
    name = "Fuel and CO2 add up"
    if "chapters" not in digest:
        return Check(name, "no balance of the fuel", CHECK_NOT_RUN)
    fuel = digest["chapters"].get(FUEL)
    if not fuel:
        return Check(name, "no fuel is bought in the model", CHECK_OK)
    apart = []
    burnt, recorded = fuel.get("co2_from_fuel", 0.0), fuel.get("co2_recorded", 0.0)
    if abs(burnt - recorded) > max(FUEL_TOLERANCE * max(burnt, recorded), 1e-3):
        apart.append(f"the fuel burnt makes {burnt:,.2f} Mt of CO2 by its nodes' factors, and "
                     f"Backbone records {recorded:,.2f} Mt on those nodes")
    cost = ((digest.get("costs") or {}).get("parts") or {}).get(
        COST_PARTS["r_cost_unitFuelEmissionCost_u"])
    paid = [value for z in fuel["zones"].values() for part in (z.get("cost") or {}).values()
            for value in part.values()]
    if cost is not None and paid:
        mine = sum(paid)
        if abs(mine - cost) > max(FUEL_TOLERANCE * sum(abs(v) for v in paid), 0.5):
            series = fuel.get("priced_at_a_series") or []
            apart.append(
                f"the fuel bought and sold with its CO2 comes to {mine:,.0f} million EUR, and "
                f"Backbone's cost of fuel and emissions is {cost:,.0f}"
                + (f"; the price of {plural(len(series), 'node')} changes over the run, "
                   f"which this summary does not read ({summarise(series)})" if series else ""))
    if apart:
        text = "; ".join(apart)
        return Check(name, f"{text[:1].upper()}{text[1:]}. Something burns fuel or emits that "
                           f"the fuel chapter does not read, so its numbers are off by the "
                           f"difference.", CHECK_WATCH)
    told = f"{recorded:,.2f} Mt of CO2"
    if cost is not None:
        told += f" and {cost:,.0f} million EUR of fuel and emissions"
    return Check(name, f"{told}, as Backbone sums them", CHECK_OK)


def _unserved(digest: Dict) -> List[Tuple[float, float, str, str]]:
    """(share of demand, TWh, chapter title, zone) for every zone with unserved energy:
    a carrier's demand, or the vehicles' driving."""
    rows = []
    for carrier in chapters_of(digest).values():
        if carrier.get("kind", KIND_CARRIER) not in (KIND_CARRIER, KIND_VEHICLES):
            continue
        for zone, z in carrier["zones"].items():
            unserved = z["energy"].get("unserved", 0.0)
            if unserved > 0:
                demand = z["energy"].get("demand", 0.0)
                rows.append((unserved / demand if demand > 0 else 1.0, unserved,
                             carrier["title"].lower(), zone))
    return sorted(rows, reverse=True)


def check_unserved(digest: Dict) -> Check:
    """Demand the run could not meet. Its penalty is in the cost and in the prices."""
    name = "Unserved energy"
    if not digest.get("carriers"):
        return Check(name, "no balance by zone", CHECK_NOT_RUN)
    rows = _unserved(digest)
    if not rows:
        return Check(name, "none", CHECK_OK)
    costs = digest.get("costs") or {}
    penalty = ""
    if costs.get("penalty") and costs.get("realized"):
        penalty = (f" The penalties are {costs['penalty']:,.0f} million EUR in the run's "
                   f"cost of {costs['realized']:,.0f}.")
    places = [f"{title} in {zone}, {_energy(twh)} or {_share(share)} of its demand"
              for share, twh, title, zone in rows]
    short = [row for row in rows if row[0] >= UNSERVED_SHORT]
    if short:
        return Check(name, f"{summarise(places, sep='; ')}. {100 * UNSERVED_SHORT:g} % of a "
                           f"zone's demand or more is a shortage in the data, not a scarce "
                           f"hour: {summarise([f'{title} in {zone}' for _, _, title, zone in short])}."
                           + penalty, CHECK_ACT)
    return Check(name, f"{summarise(places, sep='; ')}. Those hours are priced at the "
                       f"penalty, so they are in the mean prices and in the cost." + penalty,
                 CHECK_WATCH)


def check_storage_dummies(digest: Dict) -> Check:
    """A balance dummy on the water of a hydro storage, or one that shed energy from the
    vehicles' batteries: the storage's limits and what flows into it do not fit."""
    name = "Hydro and vehicle balances"
    if "chapters" not in digest:
        return Check(name, "no balance of the water or of the vehicles", CHECK_NOT_RUN)
    read = [c for c in digest["chapters"].values() if c.get("kind") in (KIND_WATER, KIND_VEHICLES)]
    if not read:
        return Check(name, "no hydro storage and no vehicle in the model", CHECK_OK)
    rows = []
    for chapter in read:
        # Driving that was not met is unserved energy, and that check's.
        series = [("surplus", "taken away")]
        if chapter["kind"] == KIND_WATER:
            series.append(("unserved", "added"))
        for zone, z in chapter["zones"].items():
            for key, what in series:
                twh = z["energy"].get(key, 0.0)
                if twh > 0:
                    rows.append((twh, f"{chapter['title'].lower()} in {zone}, {_energy(twh)} "
                                      f"{what}"))
    if rows:
        places = [text for _, text in sorted(rows, reverse=True)]
        return Check(name, f"A dummy stood in on {plural(len(places), 'balance')}: "
                           f"{summarise(places, sep='; ')}. Energy was added to a storage or "
                           f"taken from it at the penalty: its limits and what flows into it "
                           f"do not fit each other.", CHECK_ACT)
    return Check(name, "no dummy on " + " or ".join(
        "the water" if c["kind"] == KIND_WATER else "the vehicles' batteries" for c in read),
        CHECK_OK)


def check_dummies(digest: Dict) -> Check:
    """A dummy other than the energy balance's lets a limit of the model give way."""
    name = "Other dummies"
    if "dummies" not in digest:
        return Check(name, "no record of the dummies", CHECK_NOT_RUN)
    used = [d for d in digest["dummies"] if d["largest"] > DUMMY_TOLERANCE]
    if not used:
        return Check(name, "none in use", CHECK_OK)
    parts = [f"{d['what']}, {d['total']:,.4g} in {plural(d['count'], 'place')} "
             f"({summarise(d['places'])}; {d['symbol']})" for d in used]
    return Check(name, f"A limit of the model gave way: {'; '.join(parts)}. The results are "
                       f"of a problem without it.", CHECK_ACT)


def check_storage(digest: Dict) -> Check:
    """Energy the run took from storage and did not put back, or the other way round."""
    name = "Storage ends"
    storage = digest.get("storage")
    if storage is None:
        return Check(name, "no record of the storages", CHECK_NOT_RUN)
    if not storage:
        return Check(name, "no storage in the model", CHECK_OK)
    made = sum(twh for z in (digest.get("carriers") or {}).get("elec", {}).get(
        "zones", {}).values() for key, twh in z["energy"].items() if key.startswith("made:"))
    by_grid: Dict[str, float] = {}
    for node in storage:
        by_grid[node["grid"]] = by_grid.get(node["grid"], 0.0) + (node["end"] - node["start"]) * 1e-6
    change = sum(by_grid.values())
    largest = max(by_grid, key=lambda g: abs(by_grid[g]))
    text = (f"{plural(len(storage), 'storage')} end {_energy(abs(change))} "
            f"{'lower' if change < 0 else 'higher'} than they start, most of it in "
            f"{largest} ({_energy(by_grid[largest])})")
    days = (digest.get("time") or {}).get("days", 0)
    if days < YEAR_DAYS:
        return Check(name, f"{text}; in a run of {plural(days, 'day')} that is the season",
                     CHECK_OK)
    if made > 0 and abs(change) >= STORAGE_SHARE * made:
        tail = ("energy the run used and did not pay for" if change < 0
                else "energy the run paid for and did not use")
        return Check(name, f"{text}: {_share(abs(change) / made)} of the electricity made, "
                           f"{tail}.", CHECK_WATCH)
    return Check(name, text, CHECK_OK)


def check_labels(digest: Dict) -> Check:
    """Energy made by units no technology label fits is in 'other' in every figure."""
    name = "Unit labels"
    carriers = digest.get("carriers") or {}
    if not carriers:
        return Check(name, "no balance by zone", CHECK_NOT_RUN)
    rows = [(twh, unit, carrier["title"].lower()) for carrier in carriers.values()
            for unit, twh in (carrier.get("made_by_other") or {}).items()]
    if not rows:
        return Check(name, "every unit that ran has one", CHECK_OK)
    rows.sort(reverse=True)
    total = sum(twh for twh, _, _ in rows)
    return Check(name, f"{plural(len(rows), 'unit')} made {_energy(total)} under no "
                       f"technology label: {summarise([unit for _, unit, _ in rows])}. It is "
                       f"in \"other\" in every figure.", CHECK_WATCH)


def run_checks(digest: Dict) -> List[Check]:
    """The checks of one run. A reference is not checked: it is not this model's, and a
    check asks for a change to the model or its data."""
    if digest.get("kind") != KIND_RUN:
        return []
    return [check_solves(digest), check_hours(digest), check_backbone_warnings(digest),
            check_balances(digest), check_fuel(digest), check_dummies(digest),
            check_unserved(digest), check_storage_dummies(digest), check_storage(digest),
            check_labels(digest)]


def between_checks(digests: Sequence[Dict]) -> List[Check]:
    """What has to hold between runs set side by side, before their sums are compared."""
    def label(digest: Dict) -> str:
        return str(digest.get("label") or digest.get("name"))

    spans: Dict[tuple, List[str]] = {}
    for digest in digests:
        time = digest.get("time") or {}
        key = (time.get("hours"), time.get("first"), tuple(time.get("step_hours") or ()))
        spans.setdefault(key, []).append(label(digest))
    if len(spans) == 1:
        (hours, first, _), = spans
        hours_check = Check("Same hours", f"every run covers the same {hours:,.0f} hours "
                                          f"from {first}", CHECK_OK)
    else:
        told = "; ".join(
            f"{summarise(names)}: {hours or 0:,.0f} hours from {first}"
            + (f" in steps of {summarise([f'{h:g}' for h in steps])}" if steps != (1.0,) else "")
            for (hours, first, steps), names in spans.items())
        hours_check = Check("Same hours", f"The runs cover different hours, so their sums and "
                                          f"means are of different periods. {told}.", CHECK_ACT)

    # A digest without a chapter has no sum of it to compare: the chapter says so.
    apart = []
    titles = {key: chapter["title"] for d in digests for key, chapter in chapters_of(d).items()}
    for key, title in titles.items():
        zones = [set(chapters_of(d).get(key, {}).get("zones") or {}) for d in digests]
        everywhere = set.union(*zones)
        for digest, have in zip(digests, zones):
            missing = sorted(everywhere - have)
            if have and missing:
                apart.append(f"{label(digest)} has no {title[:1].lower()}{title[1:]} in "
                             f"{summarise(missing)}")
    if apart:
        zones_check = Check("Same zones", "; ".join(apart) + ". A sum over all zones is then "
                                          "of different zones.", CHECK_WATCH)
    else:
        zones_check = Check("Same zones", "every run has the same zones in each chapter",
                            CHECK_OK)
    return [hours_check, zones_check]


def verdict(checks: Sequence[Check]) -> Tuple[str, str]:
    """(state, sentence): the worst state among the checks, and what it means for a reader."""
    act = sum(1 for c in checks if c.state == CHECK_ACT)
    watch = sum(1 for c in checks if c.state == CHECK_WATCH)
    if act:
        return CHECK_ACT, (f"Not to be used yet: {plural(act, 'check')} "
                           f"{'asks' if act == 1 else 'ask'} for a follow-up"
                           + (f", and {watch} more {'is' if watch == 1 else 'are'} worth knowing"
                              if watch else "") + ".")
    if watch:
        return CHECK_WATCH, (f"The run is sound, with {plural(watch, 'thing')} to know when "
                             f"reading it.")
    return CHECK_OK, "Every check passed."


def worst(checks: Sequence[Check]) -> Optional[Check]:
    """The check that weighs most, or None with no checks."""
    return max(checks, key=lambda c: _RANK[c.state]) if checks else None
