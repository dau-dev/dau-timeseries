import numpy as np
import polars as pl
import pytest

from dau_timeseries import (
    local_peak_numpy,
    local_peak_polars,
    local_peak_reference,
    partition_lag_numpy,
    partition_lag_polars,
    partition_lag_reference,
    partition_scan_numpy,
    partition_scan_polars,
    partition_scan_reference,
    partition_skip_numpy,
    partition_skip_polars,
    partition_skip_reference,
)
from dau_timeseries.temporal import LagOp, PeakOp, ScanOp
from dau_timeseries.tests.streams import sorted_rows


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("op", list(ScanOp))
@pytest.mark.parametrize(("column", "threshold", "fill"), [("value", 0, 0), ("time", 40, -7)])
def test_partition_scan_forms_agree(seed, op, column, threshold, fill):
    rows = sorted_rows(seed, 500)
    reference = partition_scan_reference(rows["key"], rows[column], op=op, threshold=threshold, fill=fill)
    assert (partition_scan_numpy(rows["key"], rows[column], op=op, threshold=threshold, fill=fill) == reference).all()
    scanned = partition_scan_polars(pl.LazyFrame(rows), op=op, threshold=threshold, fill=fill, value=column).collect()["scan"]
    assert scanned.to_list() == reference.tolist()


@pytest.mark.parametrize("op", list(ScanOp))
def test_partition_scan_numpy_on_no_rows(op):
    assert partition_scan_numpy(np.array([], dtype=np.int64), np.array([], dtype=np.int64), op=op).tolist() == []


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("count", [-1, 0, 1, 3, 1000])
def test_partition_skip_forms_agree(seed, count):
    rows = sorted_rows(seed, 500)
    keep = partition_skip_reference(rows["key"], count=count)
    assert (partition_skip_numpy(rows["key"], count=count) == keep).all()
    assert partition_skip_polars(pl.LazyFrame(rows), count=count).collect().equals(pl.DataFrame(rows).filter(pl.Series(keep)))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("op", list(PeakOp))
@pytest.mark.parametrize(("keys", "values"), [(7, 3), (100, 3), (7, None)])
def test_local_peak_forms_agree(seed, op, keys, values):
    """Over many short keys (100 keys in 500 rows), and values drawn from
    -1, 0 and 1 (equal neighbors and peaks against the 0 at a key's ends
    are common) or from a wide range."""
    rows = sorted_rows(seed, 500, keys=keys)
    value = rows["value"] if values is None else np.random.default_rng(seed).integers(-1, 2, 500)
    reference = local_peak_reference(rows["key"], value, op=op)
    assert (local_peak_numpy(rows["key"], value, op=op) == reference).all()
    peaks = local_peak_polars(pl.LazyFrame({"key": rows["key"], "value": value}), op=op).collect()["peak"]
    assert peaks.to_list() == reference.tolist()


@pytest.mark.parametrize("op", list(PeakOp))
def test_local_peak_numpy_on_no_rows(op):
    assert local_peak_numpy(np.array([], dtype=np.int64), np.array([], dtype=np.int64), op=op).tolist() == []


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("op", list(LagOp))
@pytest.mark.parametrize("lag", [1, 2, 7, 600])
@pytest.mark.parametrize("fill", [0, -9])
def test_partition_lag_forms_agree(seed, op, lag, fill):
    """Lags shorter than most keys' runs, and one longer than every run."""
    rows = sorted_rows(seed, 500)
    reference = partition_lag_reference(rows["key"], rows["value"], op=op, lag=lag, fill=fill)
    assert (partition_lag_numpy(rows["key"], rows["value"], op=op, lag=lag, fill=fill) == reference).all()
    lagged = partition_lag_polars(pl.LazyFrame(rows), op=op, lag=lag, fill=fill).collect()["lag"]
    assert lagged.to_list() == reference.tolist()


@pytest.mark.parametrize("op", list(LagOp))
def test_partition_lag_numpy_on_no_rows(op):
    assert partition_lag_numpy(np.array([], dtype=np.int64), np.array([], dtype=np.int64), op=op, lag=2).tolist() == []
