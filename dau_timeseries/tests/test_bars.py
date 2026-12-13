import polars as pl
import pytest

from dau_timeseries import (
    bar_aggs,
    bars_numpy,
    threshold_bars_numpy,
    threshold_bars_polars,
    threshold_bars_reference,
    time_bars_numpy,
    time_bars_polars,
    time_bars_reference,
)
from dau_timeseries.tests.streams import sorted_rows


def _assert_all_equal(reference, numpy_bars, polars_bars):
    expected = pl.DataFrame(reference)
    assert expected.height > 1
    assert pl.DataFrame(numpy_bars).equals(expected)
    assert polars_bars.collect().equals(expected)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("width", [1, 7, 60, 1000])
def test_time_bars_agree(seed, width):
    rows = sorted_rows(seed, 600)
    args = (rows["key"], rows["time"], rows["price"], rows["size"])
    _assert_all_equal(
        time_bars_reference(*args, width=width),
        time_bars_numpy(*args, width=width),
        time_bars_polars(pl.LazyFrame(rows), width=width),
    )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("threshold", [1, 500, 5_000])
def test_volume_bars_agree(seed, threshold):
    rows = sorted_rows(seed, 600)
    args = (rows["key"], rows["price"], rows["size"], rows["size"])
    _assert_all_equal(
        threshold_bars_reference(*args, threshold=threshold),
        threshold_bars_numpy(*args, threshold=threshold),
        threshold_bars_polars(pl.LazyFrame(rows), threshold=threshold, weight=pl.col("size")),
    )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("threshold", [10**8, 10**9])
def test_dollar_bars_agree(seed, threshold):
    rows = sorted_rows(seed, 600)
    notional = rows["price"] * rows["size"]
    args = (rows["key"], rows["price"], rows["size"], notional)
    _assert_all_equal(
        threshold_bars_reference(*args, threshold=threshold),
        threshold_bars_numpy(*args, threshold=threshold),
        threshold_bars_polars(pl.LazyFrame(rows), threshold=threshold, weight=pl.col("price") * pl.col("size")),
    )


def test_volume_bar_closes_on_the_crossing_row():
    rows = {"key": [1, 1, 1, 1, 2], "price": [10, 11, 12, 13, 14], "size": [60, 50, 100, 10, 500]}
    bars = threshold_bars_polars(pl.LazyFrame(rows), threshold=100, weight=pl.col("size")).collect()
    assert bars["count"].to_list() == [2, 1, 1, 1]
    assert bars["bar"].to_list() == [0, 1, 2, 0]


def test_extra_sums():
    rows = sorted_rows(0, 600)
    bars = bars_numpy(rows["key"], rows["time"] // 60, rows["price"], rows["size"], sums={"value": rows["value"]})
    expected = (
        pl.LazyFrame(rows).group_by("key", (pl.col("time") // 60).alias("bar"), maintain_order=True).agg(*bar_aggs(), pl.col("value").sum()).collect()
    )
    assert pl.DataFrame(bars).equals(expected)
