"""tools/build_results_summary.py -- what its reader could never check.

Tools are not normally in this suite (see tests/README.md). The results summary is
read by eye, and a figure that is plainly wrong is seen. These are the conventions of
it that are not seen, each a way to print a believable number that is not the run's:

- the hours of a year are carried packed: whole numbers at a scale, each row as its
  steps from one value to the next. A scale left off a row, or a running sum taken
  across two rows, still draws a smooth line.
- a check asks its reader to change the model or its data. A reference is somebody
  else's result: checked, it would ask for changes nobody here can make, and its
  unserved energy would read as a fault of the run beside it.
- unserved energy is two things. A scarce hour is worth knowing; a hundredth of a
  zone's demand is a shortage in the data. One threshold for both either cries at
  every winter or stays quiet about a zone with no supply.
- a year's run should end with its storages where they started. Judged the same way,
  a week in July fails the check every time, by the season.
- runs side by side are compared sum to sum. Over different hours every difference
  is of two periods, and nothing on a figure says so.
- a reference without a carrier lacks no zones: there is no sum of it to compare.
- report.html is sent on as one file. What it links instead of carrying shows on
  the machine that wrote it and goes missing on every other.
- a reference holds what it has. The page and the text are made from one that gives
  sums over the run and no days, beside a run that gives both.
- hydro, the vehicles and the fuel are chapters beside the carriers. A check or a page
  that goes over the carriers alone passes them unread, and says nothing of it.
- a storage is drawn as a share of what it can hold. A floor or a ceiling is carried
  only where it is not simply zero and the volume, and a storage with no volume is
  no line at zero.
- a dummy on a storage's balance is not demand left unserved: the storage's limits and
  what flows into it do not fit. Driving that was not met is unserved, and counted once.
- the fuel chapter is this tool's own sum. Fuel sold counts against fuel bought, and
  the sum with its CO2 stands beside Backbone's cost of fuel and emissions.
- a table's row of all zones sums what can be summed. A mean price cannot.

Reading a run needs its GDX files and the folder it read, so the reading itself is
checked by running the tool on a run: its "Balances close" check is that test.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from summaries import results_checks as checks  # noqa: E402
from summaries import results_digest as digests  # noqa: E402
from summaries import results_page, results_report  # noqa: E402


def zone(demand=100.0, unserved=0.0, days=2, **energy) -> dict:
    """A zone of a run: its energy over the run in TWh, and two days of it."""
    made = {"made:wind onshore": demand, **energy}
    if unserved:
        made["unserved"] = unserved
    return {
        "energy": {"demand": demand, **made},
        "capacity": {"made:wind onshore": 20000.0},
        "peak": {"demand": 15000.0, "unserved": 0.0},
        "price": {"mean": 40.0, "weighted": 42.0, "lowest": 0.0, "highest": 90.0,
                  "hours_at_penalty": 0.0, "hours_at_zero": 3.0},
        "unserved_hours": 0.0,
        "residual": {"largest": 0.0, "hours": 0.0, "energy": 0.0},
        "daily": {"demand": [11000.0] * days, "made:wind onshore": [11000.0] * days,
                  "price": [40.0] * days},
    }


def run(name="a-run", zones=None, hours=48.0, days=2, storage=(), **over) -> dict:
    """A digest of a run with one carrier, enough for the checks and the page."""
    zones = zones if zones is not None else {"FI00": zone(days=days), "SE03": zone(days=days)}
    digest = {
        "format": digests.FORMAT, "kind": digests.KIND_RUN, "name": name, "label": name,
        "run": {"started": "2026-12-10 12:00", "backbone_version": "v3", "solver": "cplex",
                "gams_version": "47", "mods": [], "removed_equations": []},
        "build": {"folder": "input-test", "scenario": "test", "year": "2030", "build": ""},
        "time": {"steps": int(hours), "hours": hours, "hours_expected": hours,
                 "first": "t000001", "last": f"t{int(hours):06d}", "step_hours": [1.0],
                 "days": days, "first_day": None},
        "solves": {"count": 1, "failed": [], "limited": [], "seconds": 60.0},
        "warnings": [],
        "carriers": {"elec": {
            "title": "Electricity", "series": ["made:wind onshore", "demand", "unserved"],
            "zones": zones,
            "borders": [{"from": "FI00", "to": "SE03", "energy": 1.0, "capacity": 1200.0,
                         "hours_full": 0.0, "daily": [500.0] * days}],
            "hours": {"packing": digests.PACKING, "zones": {}}, "made_by_other": {},
        }},
        "storage": list(storage), "dummies": [],
        "costs": {"realized": 100.0, "penalty": 0.0, "parts": {}},
        "emissions": {},
    }
    digest.update(over)
    return digest


def reference(hours=48.0, days=2) -> dict:
    """Results from elsewhere: sums over the run and a price by day, nothing more."""
    def of_zone(demand):
        return {"energy": {"demand": demand, "made:wind onshore": demand - 5.0, "import": 5.0},
                "price": {"mean": 45.0}, "daily": {"price": [45.0] * days}}
    return {
        "format": digests.FORMAT, "kind": digests.KIND_REFERENCE, "name": "elsewhere",
        "label": "Elsewhere", "what": "A study's results", "source": "Read from its tables.",
        "notes": ["Sums of a year scaled to the run's hours."],
        "time": {"steps": int(hours), "hours": hours, "first": "t000001",
                 "step_hours": [1.0], "days": days, "first_day": None},
        "carriers": {"elec": {
            "title": "Electricity", "series": ["made:wind onshore", "demand", "import"],
            "zones": {"FI00": of_zone(100.0), "SE03": of_zone(90.0)},
            "borders": [{"from": "SE03", "to": "FI00", "energy": 5.0}],
        }},
    }


def chapter(kind: str, title: str, energy: dict, **over) -> dict:
    """A chapter that is no carrier's, with FI00 in it."""
    of_zone = {
        "energy": energy, "capacity": {}, "peak": {"demand": 0.0, "unserved": 0.0},
        "price": {"mean": 30.0}, "unserved_hours": 0.0,
        "residual": {"largest": 0.0, "hours": 0.0, "energy": 0.0},
        "daily": {name: [0.0, 0.0] for name in energy},
    }
    return {"title": title, "kind": kind, "series": list(energy), "zones": {"FI00": of_zone},
            "borders": [], "hours": {"packing": digests.PACKING, "zones": {}}, **over}


def water(**energy) -> dict:
    """The water of a zone's reservoirs, as energy in TWh."""
    return chapter(digests.KIND_WATER, "Hydro",
                   {"drawn:reservoir": 9.0, "inflow": 10.0, "stored": 1.0, **energy})


def vehicles(**energy) -> dict:
    """The energy in a zone's vehicles: 5 TWh of driving, charged."""
    out = chapter(digests.KIND_VEHICLES, "Electric vehicles",
                  {"made:charging": 5.0, "demand": 5.0, **energy})
    out["zones"]["FI00"]["intake"] = 5.5
    return out


def fuel(recorded=1.0) -> dict:
    """Gas burnt and synthetic gas sold: 120 million EUR bought, 20 sold, 50 of CO2."""
    out = chapter(digests.KIND_FUEL, "Fuel and CO2", {"made:SNG": 0.5, "drawn:gas": 4.0},
                  emission_price={"CO2": 50.0}, priced_at_a_series=[],
                  co2_from_fuel=1.0, co2_recorded=recorded)
    out["zones"]["FI00"] = {
        "energy": out["zones"]["FI00"]["energy"], "daily": out["zones"]["FI00"]["daily"],
        "emissions": {"CO2": {"gas": 1.0}},
        "cost": {"fuel": {"gas": 120.0, "SNG": -20.0}, "CO2": {"gas": 50.0}},
    }
    return out


def state_of(name: str, found) -> str:
    return next(c.state for c in found if c.name == name)


class TestHoursUnpackToWhatWasPacked:
    """A row at its own scale, and each row summed on its own."""

    def test_every_row_comes_back_to_its_scale(self):
        rng = np.random.default_rng(1)
        power = rng.uniform(-5000, 60000, 500)
        price = rng.uniform(0, 3000, 500)
        scales = [digests.MW_SCALE, digests.PRICE_SCALE]
        back = digests.unpack_steps(digests.pack_steps(np.stack([power, price]), scales), scales)
        assert np.abs(back[0] - power).max() <= 0.5 / digests.MW_SCALE + 1e-9
        assert np.abs(back[1] - price).max() <= 0.5 / digests.PRICE_SCALE + 1e-9

    def test_a_row_does_not_start_where_the_one_before_ended(self):
        rows = np.array([[1000.0, 1000.0, 1000.0], [5.0, 5.0, 5.0]])
        back = digests.unpack_steps(digests.pack_steps(rows, [1, 100]), [1, 100])
        assert back[1].tolist() == [5.0, 5.0, 5.0]


class TestAReferenceIsNotChecked:
    def test_a_run_has_its_checks(self):
        assert len(checks.run_checks(run())) >= 6

    def test_a_reference_has_none(self):
        assert checks.run_checks(reference()) == []

    def test_its_unserved_energy_is_no_finding(self):
        elsewhere = reference()
        elsewhere["carriers"]["elec"]["zones"]["FI00"]["energy"]["unserved"] = 50.0
        assert checks.run_checks(elsewhere) == []


class TestUnservedEnergyIsScarcityOrAShortage:
    def test_none_passes(self):
        assert checks.check_unserved(run()).state == checks.CHECK_OK

    def test_a_scarce_hour_is_worth_knowing(self):
        short = run(zones={"FI00": zone(unserved=0.5)})
        assert checks.check_unserved(short).state == checks.CHECK_WATCH

    def test_a_hundredth_of_a_zones_demand_asks_for_a_follow_up(self):
        short = run(zones={"FI00": zone(unserved=1.0), "SE03": zone()})
        found = checks.check_unserved(short)
        assert found.state == checks.CHECK_ACT
        assert "FI00" in found.result

    def test_the_share_is_of_the_zone_and_not_of_all_zones(self):
        """1 TWh is a hundredth of FI00 and a thousandth of everything."""
        short = run(zones={"FI00": zone(unserved=1.0), "DE00": zone(demand=900.0)})
        assert checks.check_unserved(short).state == checks.CHECK_ACT


class TestStorageEndsAreJudgedOverAYear:
    #: Emptied by 2 TWh, a hundredth of the 200 TWh the two zones made.
    drawn_down = [{"grid": "reservoir", "node": "FI00_reservoir", "zone": "FI00",
                   "start": 5e6, "end": 3e6, "peak": 5e6}]

    def test_a_year_that_ends_lower_is_worth_knowing(self):
        year = run(hours=8736.0, days=364, storage=self.drawn_down)
        assert checks.check_storage(year).state == checks.CHECK_WATCH

    def test_a_week_that_ends_lower_is_the_season(self):
        week = run(hours=168.0, days=7, storage=self.drawn_down)
        assert checks.check_storage(week).state == checks.CHECK_OK


class TestRunsSideBySideCoverTheSameHours:
    def test_the_same_hours_pass(self):
        found = checks.between_checks([run("a"), run("b")])
        assert state_of("Same hours", found) == checks.CHECK_OK

    def test_a_shorter_run_asks_for_a_follow_up(self):
        found = checks.between_checks([run("a"), run("b", hours=24.0, days=1)])
        assert state_of("Same hours", found) == checks.CHECK_ACT

    def test_the_same_number_of_hours_from_another_start_does_too(self):
        later = run("b")
        later["time"]["first"] = "t000025"
        found = checks.between_checks([run("a"), later])
        assert state_of("Same hours", found) == checks.CHECK_ACT

    def test_a_reference_cut_to_the_runs_hours_passes(self):
        found = checks.between_checks([reference(), run()])
        assert state_of("Same hours", found) == checks.CHECK_OK


class TestSameZonesIsAboutSumsThatAreCompared:
    def test_a_zone_one_run_lacks_is_named(self):
        smaller = run("b", zones={"FI00": zone()})
        found = checks.between_checks([run("a"), smaller])
        assert state_of("Same zones", found) == checks.CHECK_WATCH
        assert "SE03" in next(c.result for c in found if c.name == "Same zones")

    def test_a_carrier_a_reference_does_not_have_is_no_missing_zone(self):
        with_hydrogen = run()
        with_hydrogen["carriers"]["h2"] = {**with_hydrogen["carriers"]["elec"],
                                           "title": "Hydrogen"}
        found = checks.between_checks([reference(), with_hydrogen])
        assert state_of("Same zones", found) == checks.CHECK_OK


class TestThePageIsOneFile:
    @pytest.fixture(scope="class")
    def page(self):
        pair = [reference(), run()]
        own = [checks.run_checks(d) for d in pair]
        return results_page.html_page(pair, own, checks.between_checks(pair), "a comparison")

    def test_nothing_is_linked(self, page):
        assert re.findall(r'\ssrc="(?!data:)', page) == []
        assert "<link" not in page

    def test_its_script_and_figures_are_inside_it(self, page):
        assert 'id="report-data"' in page
        assert "Plotly" in page

    def test_a_reference_is_told_apart_from_a_run(self, page):
        assert "1 run and 1 reference side by side" in page
        assert "Not a run of this model" in page
        assert "Sums of a year scaled to the run&#x27;s hours." in page

    def test_a_table_names_a_run_by_its_chip(self, page):
        assert '<th class=n><span class="letter l1">B</span> a-run</th>' in page
        assert "&lt;span" not in page


class TestBesideOtherRunsWhatPassesIsFolded:
    """A check that asks for something stays in sight; the rest waits folded."""

    @staticmethod
    def checks_of(page: str) -> str:
        return page[page.index('<section id="checks">'):page.index("</section>")]

    def test_what_asks_stands_before_the_fold(self):
        short = run("short", zones={"FI00": zone(unserved=1.0), "SE03": zone()})
        pair = [run("base"), short]
        own = [checks.run_checks(d) for d in pair]
        found = self.checks_of(results_page.html_page(pair, own, [], "two"))
        ours = found[found.index("</span> short</h3>"):]
        assert ours.index("Unserved energy") < ours.index("<details") < ours.index("Solves")
        assert "other checks:" in ours

    def test_a_references_notes_are_folded_too(self):
        pair = [reference(), run()]
        own = [checks.run_checks(d) for d in pair]
        found = self.checks_of(results_page.html_page(pair, own, [], "two"))
        assert found.index("Not a run of this model") < found.index("<details") \
            < found.index("Sums of a year")

    def test_a_run_alone_shows_every_check(self):
        alone = run()
        found = self.checks_of(results_page.html_page([alone], [checks.run_checks(alone)]))
        assert "<details" not in found


class TestAReferenceHoldsWhatItHas:
    def test_the_text_is_made_from_sums_alone(self):
        text = results_report.report_text(reference(), [])
        assert "Not a run of this model, so nothing here is checked." in text
        assert "| FI00 |" in text

    def test_the_page_is_made_from_a_reference_alone(self):
        page = results_page.html_page([reference()], [[]])
        assert 'data-carrier="elec"' in page

    def test_the_page_is_given_no_days_it_does_not_have(self):
        data = results_page._page_data([reference(), run()])
        theirs, ours = (r["carriers"]["elec"]["zones"]["FI00"] for r in data["runs"])
        assert set(theirs["daily"]) == {"price"}
        assert "made:wind onshore" in ours["daily"]


class TestChaptersBesideTheCarriers:
    def test_they_are_read_in_the_order_of_the_page(self):
        whole = run(chapters={digests.FUEL: fuel(), digests.EV_GRID: vehicles(),
                              digests.HYDRO: water()})
        whole["carriers"]["h2"] = {**whole["carriers"]["elec"], "title": "Hydrogen"}
        assert list(digests.chapters_of(whole)) == ["elec", "hydro", "EV", "h2", "fuel"]

    def test_a_digest_without_them_has_its_carriers(self):
        assert list(digests.chapters_of(reference())) == ["elec"]

    def test_a_balance_left_open_in_one_is_found(self):
        leaking = run(chapters={digests.HYDRO: water()})
        leaking["chapters"]["hydro"]["zones"]["FI00"]["residual"] = {
            "largest": 40.0, "hours": 12.0, "energy": 0.0}
        found = checks.check_balances(leaking)
        assert found.state == checks.CHECK_ACT
        assert "hydro in FI00" in found.result

    def test_the_page_is_given_each_with_its_kind(self):
        whole = run(chapters={digests.HYDRO: water(), digests.FUEL: fuel()})
        whole["chapters"]["hydro"]["storage"] = {"labels": ["reservoir"], "zones": {}}
        drawn = results_page._page_data([whole])["runs"][0]["carriers"]
        assert {key: c["kind"] for key, c in drawn.items()} == {
            "elec": "carrier", "hydro": "water", "fuel": "fuel"}
        assert drawn["hydro"]["storage"]["labels"] == ["reservoir"]
        assert drawn["fuel"]["emission_price"] == {"CO2": 50.0}
        assert drawn["fuel"]["zones"]["FI00"]["cost"]["fuel"]["SNG"] == -20.0

    def test_the_page_and_the_text_have_a_part_for_each(self):
        whole = run(chapters={digests.HYDRO: water(), digests.EV_GRID: vehicles(),
                              digests.FUEL: fuel()})
        found = checks.run_checks(whole)
        page = results_page.html_page([whole], [found])
        text = results_report.report_text(whole, found)
        for key, title in (("hydro", "Hydro"), ("EV", "Electric vehicles"),
                           ("fuel", "Fuel and CO2")):
            assert f'data-carrier="{key}"' in page
            assert f"## {title}" in text


class TestAStorageIsAShareOfWhatItCanHold:
    """Two days of two steps in FI00: a reservoir with a floor, a pumped storage whose
    ceiling comes down and whose volume the input does not state, and a kind that can
    hold nothing."""

    @pytest.fixture(scope="class")
    def held(self):
        axis = digests.TimeAxis(["t000001", "t000013", "t000025", "t000037"], np.full(4, 12.0))

        def steps(*columns):
            return np.array(columns, dtype=float).T.reshape(4, 1, 3)
        levels = digests.Levels(
            zones=["FI00"], labels=["reservoir", "pumped", "battery"],
            level=steps([60, 40, 20, 30], [10, 30, 50, 50], [0, 0, 0, 0]),
            start=np.array([[55.0, 0.0, 0.0]]),
            volume=np.array([[100.0, 80.0, 0.0]]),
            floor=steps([10, 10, 10, 10], [0, 0, 0, 0], [0, 0, 0, 0]),
            ceiling=steps([100, 100, 100, 100], [80, 80, 60, 60], [0, 0, 0, 0]),
            unstated=np.array([[0.0, 80.0, 0.0]]),
            node_volume={})
        return digests._levels_digest(levels, axis)

    def test_a_day_is_the_mean_of_its_steps(self, held):
        assert held["zones"]["FI00"]["reservoir"]["daily"] == [50.0, 25.0]

    def test_the_ends_are_the_runs_first_and_last(self, held):
        reservoir = held["zones"]["FI00"]["reservoir"]
        assert (reservoir["start"], reservoir["end"]) == (55.0, 30.0)

    def test_the_lowest_is_against_the_floor_and_has_its_day(self, held):
        assert held["zones"]["FI00"]["reservoir"]["low"] == {"above_floor": 10.0, "day": 1}

    def test_a_floor_is_carried_where_there_is_one(self, held):
        kinds = held["zones"]["FI00"]
        assert kinds["reservoir"]["floor"] == [10.0, 10.0]
        assert "floor" not in kinds["pumped"]

    def test_a_ceiling_is_carried_where_it_is_not_the_volume(self, held):
        kinds = held["zones"]["FI00"]
        assert kinds["pumped"]["ceiling"] == [80.0, 60.0]
        assert "ceiling" not in kinds["reservoir"]

    def test_a_kind_that_holds_nothing_is_no_line(self, held):
        assert set(held["zones"]["FI00"]) == {"reservoir", "pumped"}

    def test_the_table_is_in_shares_of_the_volume(self, held):
        _, rows, _ = results_page.storage_table({"storage": held}, "2030-07-01")
        reservoir = next(row for row in rows if row[1] == "reservoir")
        # volume in GWh, then start, end, mean and lowest above its floor in %, and its day
        assert reservoir == ["FI00", "reservoir", "0.1", "55.0", "30.0", "37.5", "10.0",
                             "2030-07-02"]

    def test_a_volume_the_input_does_not_state_is_marked(self, held):
        _, rows, unstated = results_page.storage_table({"storage": held})
        assert unstated
        assert [row[1] for row in rows] == ["reservoir", "pumped *"]


class TestADummyOnAStorageIsNotUnservedDemand:
    def test_water_added_by_a_dummy_asks_for_a_follow_up(self):
        dry = run(chapters={digests.HYDRO: water(unserved=0.2)})
        found = checks.check_storage_dummies(dry)
        assert found.state == checks.CHECK_ACT
        assert "hydro in FI00" in found.result
        assert checks.check_unserved(dry).state == checks.CHECK_OK

    def test_energy_shed_from_the_batteries_does_too(self):
        full = run(chapters={digests.EV_GRID: vehicles(surplus=0.1)})
        assert checks.check_storage_dummies(full).state == checks.CHECK_ACT

    def test_driving_not_met_is_unserved_energy_and_counted_once(self):
        stranded = run(chapters={digests.EV_GRID: vehicles(unserved=0.01)})
        assert checks.check_storage_dummies(stranded).state == checks.CHECK_OK
        found = checks.check_unserved(stranded)
        assert found.state == checks.CHECK_WATCH
        assert "electric vehicles in FI00" in found.result

    def test_a_digest_without_the_chapters_is_not_judged(self):
        assert checks.check_storage_dummies(run()).state == checks.CHECK_NOT_RUN


class TestFuelAndCO2StandBesideBackbonesSums:
    @staticmethod
    def burning(cost=150.0, **over) -> dict:
        return run(chapters={digests.FUEL: fuel(**over)},
                   costs={"realized": 1000.0, "penalty": 0.0,
                          "parts": {"fuel and emissions": cost}})

    def test_fuel_sold_counts_against_fuel_bought(self):
        assert checks.check_fuel(self.burning()).state == checks.CHECK_OK

    def test_a_cost_the_chapter_does_not_add_up_to_is_worth_knowing(self):
        found = checks.check_fuel(self.burning(cost=170.0))
        assert found.state == checks.CHECK_WATCH
        assert "150" in found.result and "170" in found.result

    def test_co2_recorded_that_the_fuel_does_not_make_is_worth_knowing(self):
        assert checks.check_fuel(self.burning(recorded=1.2)).state == checks.CHECK_WATCH

    def test_a_digest_without_the_chapter_is_not_judged(self):
        assert checks.check_fuel(run()).state == checks.CHECK_NOT_RUN


class TestARowOfAllZonesSumsWhatCanBeSummed:
    def test_energy_is_summed_and_a_mean_price_is_not(self):
        two = water()
        two["zones"]["SE03"] = two["zones"]["FI00"]
        _, headers, rows, total = results_page.chapter_table(two)
        assert [row[0] for row in rows] == ["FI00", "SE03"]
        assert total[headers.index("inflow")] == "20.00"
        assert total[headers.index("water value, mean")] == ""

    def test_fuel_sold_has_a_column_of_its_own(self):
        _, headers, rows, _ = results_page.chapter_table(fuel())
        assert rows[0][headers.index("gas")] == "4.00"
        assert rows[0][headers.index("SNG, sold")] == "0.50"
        assert rows[0][headers.index("cost of the fuel")] == "100"

    def test_what_rounds_to_nothing_has_no_sign(self):
        _, headers, rows, total = results_page.chapter_table(water(stored=-0.001))
        assert rows[0][headers.index("left in storage")] == "0.00"
        assert total[headers.index("left in storage")] == "0.00"


class TestArgumentsThatDoNotGoTogether:
    """Each stops before a run is read, with exit code 2."""

    @pytest.mark.parametrize("argv", [
        ["a", "b"],                                    # several runs and no --name
        ["a", "b", "c", "d", "e", "--name", "x"],      # more than a page sets side by side
        ["a", "b", "--name", "x", "--input", "f"],     # --input cannot say which run
        ["a", "--label", "one", "two"],                # more labels than runs
    ])
    def test_exit_code(self, argv, capsys):
        assert results_report.main(argv) == 2
        assert capsys.readouterr().out.strip()
