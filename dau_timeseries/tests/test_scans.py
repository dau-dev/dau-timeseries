import numpy as np
import polars as pl
import pytest

from dau_timeseries import (
    partition_scan_numpy,
    partition_scan_polars,
    partition_scan_reference,
    partition_skip_numpy,
    partition_skip_polars,
    partition_skip_reference,
)
from dau_timeseries.temporal import ScanOp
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
