import numpy as np
import polars as pl
import pytest

from dau_timeseries import (
    rolling_moments_numpy,
    rolling_moments_polars,
    rolling_moments_reference,
    rolling_window_numpy,
    rolling_window_polars,
    rolling_window_reference,
)
from dau_timeseries.temporal import RollingOp
from dau_timeseries.tests.streams import frame, sorted_rows


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("window", [1, 3, 20])
def test_forms_agree(seed, window):
    rows = sorted_rows(seed, 500)
    reference = rolling_moments_reference(rows["key"], rows["value"], window=window)
    assert reference["valid"].any()
    for name in ("sum", "sum_sq"):
        assert (rolling_moments_numpy(rows["key"], rows["value"], window=window)[name] == reference[name]).all()
    expected = frame(reference)
    assert frame(rolling_moments_numpy(rows["key"], rows["value"], window=window)).equals(expected)
    assert rolling_moments_polars(pl.LazyFrame(rows), window=window).select("sum", "sum_sq").collect().equals(expected)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("window", [1, 2, 3, 20])
@pytest.mark.parametrize("op", list(RollingOp))
def test_rolling_window_forms_agree(seed, window, op):
    rows = sorted_rows(seed, 500)
    if seed == 3:
        # sums past int32 are exact int64 in all three forms
        rows["value"] = np.random.default_rng(seed).choice(np.array([-(1 << 31), (1 << 31) - 1, -1, 1]), 500)
    reference = rolling_window_reference(rows["key"], rows["value"], window=window, op=op)
    assert (rolling_window_numpy(rows["key"], rows["value"], window=window, op=op) == reference).all()
    rolled = rolling_window_polars(pl.LazyFrame(rows), window=window, op=op).collect()["rolling"]
    assert rolled.to_list() == reference.tolist()


def test_rolling_window_numpy_on_no_rows():
    assert rolling_window_numpy(np.array([], dtype=np.int64), np.array([], dtype=np.int64), window=3, op=RollingOp.MAX).tolist() == []
