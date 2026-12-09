"""``values_over_t``: a parameter's records as one row per t label.

GAMS writes no zeros, and reads a key with no record as zero. The readers return
what a file holds; this is the separate step that fills the hours in, and it is
told which hours to fill, because records cannot say where their own range ends:
with its first or last hour at zero, a series would start late or end early.
"""

import numpy as np
import pandas as pd
import pytest

import src.GDX_exchange as gdx
from src.timeseries.timeseries_helpers import t_range


def _records(rows, keys=("node",)):
    return pd.DataFrame(rows, columns=[*keys, "t", "value"])


class TestEveryLabelIsARow:
    def test_a_missing_first_and_last_hour_are_zeros_in_their_places(self):
        names, matrix = gdx.values_over_t(_records([("A", "t000002", 5.0)]), "node",
                                          t_range(3))
        assert names == ["A"]
        assert matrix[:, 0].tolist() == [0.0, 5.0, 0.0]

    def test_a_series_with_no_record_in_an_hour_others_have_is_zero_there(self):
        records = _records([("A", "t000001", 1.0), ("A", "t000003", 3.0), ("B", "t000002", 2.0)])
        names, matrix = gdx.values_over_t(records, "node", t_range(3))
        column = dict(zip(names, matrix.T))
        assert column["A"].tolist() == [1.0, 0.0, 3.0]
        assert column["B"].tolist() == [0.0, 2.0, 0.0]

    def test_a_label_outside_the_range_is_not_a_row(self):
        """t000000 is the step before the first hour, which ts_node carries for Backbone."""
        records = _records([("A", "t000000", 9.0), ("A", "t000001", 1.0), ("A", "t000004", 4.0)])
        _, matrix = gdx.values_over_t(records, "node", t_range(3))
        assert matrix[:, 0].tolist() == [1.0, 0.0, 0.0]

    def test_categorical_columns_are_read_as_gams_transfer_returns_them(self):
        records = _records([("A", "t000002", 2.0), ("B", "t000001", 1.0)]).astype(
            {"node": "category", "t": "category"})
        names, matrix = gdx.values_over_t(records, "node", t_range(2))
        assert names == ["A", "B"]
        assert matrix.tolist() == [[0.0, 1.0], [2.0, 0.0]]


class TestSeries:
    def test_names_are_sorted_whatever_order_the_file_holds_them_in(self):
        records = _records([("B", "t000001", 1.0), ("A", "t000001", 2.0)])
        names, matrix = gdx.values_over_t(records, "node", t_range(1))
        assert names == ["A", "B"] and matrix.tolist() == [[2.0, 1.0]]

    def test_several_key_columns_make_tuple_names(self):
        records = _records([("elec", "FI00", "t000001", 1.0), ("H2", "FI00", "t000001", 2.0)],
                           keys=("grid", "node"))
        names, _ = gdx.values_over_t(records, ["grid", "node"], t_range(1))
        assert names == [("H2", "FI00"), ("elec", "FI00")]

    def test_a_dimension_the_keys_leave_out_is_summed_over(self):
        records = _records([("elec", "FI00", "t000001", 1.0), ("H2", "FI00", "t000001", 2.0)],
                           keys=("grid", "node"))
        names, matrix = gdx.values_over_t(records, "node", t_range(1))
        assert names == ["FI00"] and matrix.tolist() == [[3.0]]

    def test_a_nan_value_stays_nan(self):
        _, matrix = gdx.values_over_t(_records([("A", "t000001", np.nan)]), "node",
                                      t_range(2))
        assert np.isnan(matrix[0, 0]) and matrix[1, 0] == 0.0

    def test_no_records_is_none_not_zeros(self):
        """Whether an empty file is zero or no data is the caller's question."""
        assert gdx.values_over_t(pd.DataFrame(), "node", t_range(3)) is None
        assert gdx.values_over_t(None, "node", t_range(3)) is None


@pytest.mark.parametrize("args, labels", [((2,), ["t000001", "t000002"]),
                                          ((3, 2), ["t000002", "t000003"])])
def test_t_range_is_the_labels_the_build_writes(args, labels):
    assert t_range(*args) == labels
