import numpy as np
import polars as pl
import pytest

from dau_timeseries import asof_backward_numpy, asof_backward_polars, asof_backward_reference
from dau_timeseries.tests.streams import sorted_rows


def _polars_index(left: dict[str, np.ndarray], right: dict[str, np.ndarray], tolerance: int | None) -> np.ndarray:
    left_frame = pl.LazyFrame({"key": left["key"], "time": left["time"]})
    right_frame = pl.LazyFrame({"key": right["key"], "right_time": right["time"], "index": np.arange(len(right["key"]))})
    joined = asof_backward_polars(left_frame, right_frame, left_on="time", right_on="right_time", by="key", tolerance=tolerance)
    return joined.collect()["index"].fill_null(-1).to_numpy()


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("tolerance", [None, 0, 25])
def test_forms_agree(seed, tolerance):
    left = sorted_rows(seed, 400, keys=9)
    right = sorted_rows(seed + 100, 300, keys=7)
    reference = asof_backward_reference(left["key"], left["time"], right["key"], right["time"], tolerance=tolerance)
    assert (reference >= 0).any() and (reference < 0).any()
    np.testing.assert_array_equal(asof_backward_numpy(left["key"], left["time"], right["key"], right["time"], tolerance=tolerance), reference)
    np.testing.assert_array_equal(_polars_index(left, right, tolerance), reference)


def test_equal_times_take_the_last_right_row():
    left = {"key": np.array([1, 1, 2, 4]), "time": np.array([5, 9, 5, 5])}
    right = {"key": np.array([1, 1, 1, 2, 2]), "time": np.array([5, 5, 9, 6, 7])}
    expected = np.array([1, 2, -1, -1])
    for form in (asof_backward_reference, asof_backward_numpy):
        np.testing.assert_array_equal(form(left["key"], left["time"], right["key"], right["time"]), expected)
    np.testing.assert_array_equal(_polars_index(left, right, None), expected)


def test_empty_left():
    empty = np.zeros(0, dtype=np.int64)
    assert len(asof_backward_numpy(empty, empty, np.array([1]), np.array([1]))) == 0
