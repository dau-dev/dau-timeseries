import polars as pl
import pytest

from dau_timeseries import rolling_moments_numpy, rolling_moments_polars, rolling_moments_reference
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
