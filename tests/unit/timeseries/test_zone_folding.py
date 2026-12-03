"""A model zone made of several zones of a source file.

Southern Italy is five zones in the weather and demand files and one zone, ITS0,
in the model. A spec's ``zone_folding`` says which source zones a model zone is
made of, and each processor combines them the way its quantity allows: energy is
summed, a capacity factor takes the mean weighted by the capacity in each zone.

The helpers are tested here, with the config check and the two processors that
sum. The weighted mean is with the wind and solar processor, in test_vre_pecd.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.infrastructure.config_reader import _validate_spec_zone_folding
from src.timeseries.timeseries_helpers import (
    fold_zone_rows,
    fold_zone_series,
    read_zone_folding,
)
from tests.unit.timeseries.processors import test_elec_demand as elec
from tests.unit.timeseries.processors import test_hydro_inflow as hydro


class TestReadingTheSpec:
    def test_a_list_gives_every_source_a_weight_of_one(self):
        assert read_zone_folding({"ITS0": ["ITCS", "ITS1"]}) == {
            "ITS0": {"ITCS": 1.0, "ITS1": 1.0}
        }

    def test_a_dict_keeps_its_weights(self):
        assert read_zone_folding({"ITS0": {"ITCS": 3, "ITS1": 1}}) == {
            "ITS0": {"ITCS": 3.0, "ITS1": 1.0}
        }

    def test_zone_codes_are_upper_cased(self):
        assert read_zone_folding({"its0": ["itcs"]}) == {"ITS0": {"ITCS": 1.0}}

    def test_a_source_with_no_weight_is_left_out(self):
        assert read_zone_folding({"ITS0": {"ITCS": 3, "ITCA": 0}}) == {"ITS0": {"ITCS": 3.0}}

    @pytest.mark.parametrize("nothing", [None, {}])
    def test_no_folding_is_an_empty_dict(self, nothing):
        assert read_zone_folding(nothing) == {}


class TestFoldingColumns:
    FRAME = pd.DataFrame({"A": [1.0, 2.0, np.nan], "B": [10.0, 20.0, 30.0]})

    def test_a_sum_adds_the_columns(self):
        folded = fold_zone_series(self.FRAME, {"A": 1.0, "B": 1.0}, how="sum")
        assert folded.iloc[:2].tolist() == [11.0, 22.0]

    def test_a_mean_is_weighted_and_the_weights_need_not_sum_to_one(self):
        folded = fold_zone_series(self.FRAME, {"A": 3000, "B": 1000}, how="mean")
        assert folded.iloc[:2].tolist() == pytest.approx([3.25, 6.5])

    @pytest.mark.parametrize("how", ["sum", "mean"])
    def test_a_gap_in_one_source_is_a_gap_in_the_fold(self, how):
        """Filling it from the other source would hide it from the repair rules."""
        folded = fold_zone_series(self.FRAME, {"A": 1.0, "B": 1.0}, how=how)
        assert np.isnan(folded.iloc[2])

    def test_any_other_way_of_folding_is_refused(self):
        with pytest.raises(ValueError):
            fold_zone_series(self.FRAME, {"A": 1.0}, how="max")


class TestFoldingRows:
    FRAME = pd.DataFrame({
        "zone": ["A", "A", "B", "B", "C", "C"],
        "week": [1, 2, 1, 2, 1, 2],
        "inflow": [1.0, 2.0, 10.0, np.nan, 100.0, 200.0],
    })

    def fold(self, folding):
        return fold_zone_rows(self.FRAME, read_zone_folding(folding), zone_column="zone",
                              key_columns=["week"], value_columns=["inflow"])

    def test_the_folded_zone_gets_rows_of_its_own(self):
        frame, missing = self.fold({"X": ["A", "B"]})
        folded = frame[frame["zone"] == "X"].set_index("week")["inflow"]
        assert folded[1] == 11.0
        assert missing == {}

    def test_a_period_is_summed_over_the_zones_that_report_it(self):
        """These files write "no plant here" as an empty zone; it must not blank the fold."""
        frame, _ = self.fold({"X": ["A", "B"]})
        assert frame[frame["zone"] == "X"].set_index("week")["inflow"][2] == 2.0

    def test_the_other_zones_are_left_as_they_were(self):
        frame, _ = self.fold({"X": ["A", "B"]})
        assert frame[frame["zone"] == "C"]["inflow"].tolist() == [100.0, 200.0]

    def test_a_source_the_file_has_no_rows_for_is_reported(self):
        _, missing = self.fold({"X": ["A", "Z"]})
        assert missing == {"X": ["Z"]}

    def test_no_folding_returns_the_frame_untouched(self):
        frame, missing = fold_zone_rows(self.FRAME, {}, zone_column="zone",
                                        key_columns=["week"], value_columns=["inflow"])
        assert frame is self.FRAME and missing == {}


class TestTheConfigCheck:
    @staticmethod
    def check(folding):
        _validate_spec_zone_folding({"PV": {"zone_folding": folding}})

    @pytest.mark.parametrize("folding", [
        None,
        {"ITS0": ["ITCS", "ITS1"]},
        {"ITS0": {"ITCS": 5293.4, "ITS1": 10327, "ITCA": 0}},
    ])
    def test_a_well_formed_folding_passes(self, folding):
        self.check(folding)

    @pytest.mark.parametrize("folding, said", [
        (["ITS0"], "must be a dict"),
        ({"ITS0": "ITCS"}, "must be a list of source zones or a dict"),
        ({"ITS0": []}, "names no source zone"),
        ({"ITS0": {"ITCS": -1}}, "a weight is a number, zero or above"),
        ({"ITS0": {"ITCS": "many"}}, "a weight is a number, zero or above"),
        ({"ITS0": {"ITCS": 0}}, "no weight above zero"),
        ({"ITS0": [5]}, "not zone names"),
    ])
    def test_a_malformed_folding_stops_the_run_and_says_why(self, folding, said):
        with pytest.raises(ValueError, match=said):
            self.check(folding)


class TestElectricityDemandIsSummed:
    """The folded country's shape is the sum of its zones' profiles, so each zone
    weighs in by its own demand."""

    @pytest.fixture()
    def folder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(elec.elec_demand_TYNDP2024, "ALLOWED_COUNTRIES",
                            ("FI00", "ITCS", "ITS1", "ITCA"))
        flat, swinging = {y: 100.0 for y in elec.DEFAULT_YEARS}, dict(elec.DEFAULT_YEARS)
        return elec.write_workbook(tmp_path, {"FI00": swinging, "ITCS": flat, "ITS1": swinging})

    def test_the_shape_is_the_sum_of_the_zones(self, folder):
        demand, _ = elec.build(
            folder, elec.demands(elec.row("ITS0", "ITS0_elec", twh=10.0, share=0.0)),
            countries=["ITS0"], zone_folding={"ITS0": ["ITCS", "ITS1"]},
        )
        alone, _ = elec.build(
            folder, elec.demands(elec.row("FI00", "FI00_elec", twh=10.0, share=0.0)),
            countries=["FI00"],
        )
        folded, single = demand["ITS0_elec"], alone["FI00_elec"]
        # Half of the sum is flat, so the fold swings less than the swinging zone.
        assert folded.max() / folded.min() < single.max() / single.min()
        assert folded.sum() == pytest.approx(single.sum())

    def test_the_energy_is_still_the_demand_tables(self, folder):
        demand, logger = elec.build(
            folder, elec.demands(elec.row("ITS0", "ITS0_elec", twh=10.0, share=0.0)),
            countries=["ITS0"], zone_folding={"ITS0": ["ITCS", "ITS1"]},
        )
        assert demand["ITS0_elec"].sum() / 2 == pytest.approx(10.0e6)
        logger.assert_not_logged("folded country code")

    def test_a_zone_without_a_profile_is_named_and_the_rest_carry_the_shape(self, folder):
        demand, logger = elec.build(
            folder, elec.demands(elec.row("ITS0", "ITS0_elec", twh=10.0, share=0.0)),
            countries=["ITS0"], zone_folding={"ITS0": ["ITCS", "ITS1", "ITCA"]},
        )
        assert demand["ITS0_elec"].sum() / 2 == pytest.approx(10.0e6)
        logger.assert_logged("ITS0 (no ITCA)", level="warn")

    def test_no_zone_with_a_profile_means_no_demand(self, folder):
        _, logger = elec.build(
            folder, elec.demands(elec.row("ITS0", "ITS0_elec")),
            countries=["ITS0"], zone_folding={"ITS0": ["ITCA"]},
        )
        logger.assert_logged("none of the zones folded into it can be used")


class TestHydroInflowIsSummed:
    def run(self, tmp_path, zones, folding):
        folder = hydro.write_inputs(tmp_path, zones=zones)
        logger = hydro.FakeLogger()
        processor = hydro.hydro_inflow_MAF2019(
            input_folder=str(folder), country_codes=["XX00", "ITS0"],
            start_year=hydro.START_YEAR, end_year=hydro.END_YEAR,
            df_nodedata=hydro.nodedata("XX00_reservoir", "XX00_ror",
                                       "ITS0_reservoir", "ITS0_ror"),
            zone_folding=folding, logger=logger,
        )
        result = processor.run_processor().main_result
        return result.groupby("node")["value"].sum(), logger

    def test_two_zones_give_twice_one_zones_inflow(self, tmp_path):
        totals, _ = self.run(tmp_path, ("XX00", "ITCS", "ITS1"), {"ITS0": ["ITCS", "ITS1"]})
        assert totals["ITS0_reservoir"] == pytest.approx(2 * totals["XX00_reservoir"])
        assert totals["ITS0_ror"] == pytest.approx(2 * totals["XX00_ror"])

    def test_a_zone_the_files_lack_is_said_once_and_the_rest_is_summed(self, tmp_path):
        totals, logger = self.run(tmp_path, ("XX00", "ITCS"), {"ITS0": ["ITCS", "ITCA"]})
        assert totals["ITS0_reservoir"] == pytest.approx(totals["XX00_reservoir"])
        logger.assert_logged("ITS0 (no ITCA)", level="info")
        assert not logger.warnings
