"""Running scans per key, local peaks per key, lags per key, and dropping
each key's first rows.

``partition_scan_*`` give one value per row: a difference from the key's
previous row, a cumulative sum, count, maximum or minimum, a gap flag, a
session number, a counter increase, the previous value or the number of the
run of equal values the row is in (:class:`ScanOp`).
A key's first row has no previous row; where polars would give null the
scans take ``fill`` (``0`` for the gap flag), so every row has a value.
``local_peak_*`` say whether each row's value is above (or below) both its
neighbors in its key, a key's first and last rows comparing against 0 where
they have no neighbor, as polars' ``peak_max`` and ``peak_min`` do.
``partition_lag_*`` give each row its key's value ``lag`` rows earlier, or
the difference from it (:class:`LagOp`), with ``fill`` on a key's first
``lag`` rows where polars would give null.
``partition_skip_*`` keep the rows of each key after its first ``count``.

Rows must be sorted by key (and by time within a key). Values are integers
and results are exact int64.
"""

import numpy as np
import polars as pl

from dau_timeseries.bars import run_starts
from dau_timeseries.temporal import LagOp, PeakOp, ScanOp

__all__ = (
    "local_peak_numpy",
    "local_peak_polars",
    "local_peak_reference",
    "partition_lag_numpy",
    "partition_lag_polars",
    "partition_lag_reference",
    "partition_scan_expression",
    "partition_scan_numpy",
    "partition_scan_polars",
    "partition_scan_reference",
    "partition_skip_numpy",
    "partition_skip_polars",
    "partition_skip_reference",
)


def partition_scan_reference(key: np.ndarray, value: np.ndarray, *, op: ScanOp, threshold: int = 0, fill: int = 0) -> np.ndarray:
    """One value per row, from a loop carrying each key's previous value and
    running total."""
    out = []
    previous: dict[int, tuple[int, int]] = {}  # key -> (previous value, running value)
    for k, v in zip(key.tolist(), value.tolist()):
        if k not in previous:
            first = {ScanOp.CUM_SUM: v, ScanOp.CUM_COUNT: 1, ScanOp.CUM_MAX: v, ScanOp.CUM_MIN: v, ScanOp.GAP: 0, ScanOp.SESSION: 0, ScanOp.RUN_ID: 0}
            result = first.get(op, fill)
        else:
            prev, running = previous[k]
            d = v - prev
            result = {
                ScanOp.DIFF: d,
                ScanOp.CUM_SUM: running + v,
                ScanOp.CUM_COUNT: running + 1,
                ScanOp.CUM_MAX: max(running, v),
                ScanOp.CUM_MIN: min(running, v),
                ScanOp.GAP: int(d > threshold),
                ScanOp.SESSION: running + (d > threshold),
                ScanOp.INCREASE: v if d < 0 else d,
                ScanOp.SHIFT: prev,
                ScanOp.RUN_ID: running + (d != 0),
            }[op]
        previous[k] = (v, result)
        out.append(result)
    return np.array(out, dtype=np.int64)


def _segmented_cumsum(values: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    running = np.cumsum(values, dtype=np.int64)
    before = np.repeat(running[starts] - values[starts], lengths)
    return running - before


def partition_scan_numpy(key: np.ndarray, value: np.ndarray, *, op: ScanOp, threshold: int = 0, fill: int = 0) -> np.ndarray:
    """One value per row, from whole-array operations over the key runs."""
    value = value.astype(np.int64)
    if len(value) == 0:
        return value
    starts = run_starts(key)
    lengths = np.diff(np.append(starts, len(key)))
    first = np.zeros(len(key), dtype=bool)
    first[starts] = True
    prev = np.concatenate(([0], value[:-1]))
    d = value - prev
    if op is ScanOp.DIFF:
        return np.where(first, fill, d)
    if op is ScanOp.CUM_SUM:
        return _segmented_cumsum(value, starts, lengths)
    if op is ScanOp.CUM_COUNT:
        return np.arange(len(key)) - np.repeat(starts, lengths) + 1
    if op in (ScanOp.CUM_MAX, ScanOp.CUM_MIN):
        accumulate = np.maximum.accumulate if op is ScanOp.CUM_MAX else np.minimum.accumulate
        return np.concatenate([accumulate(value[start : start + length]) for start, length in zip(starts, lengths)])
    over = ~first & (d > threshold)
    if op is ScanOp.GAP:
        return over.astype(np.int64)
    if op is ScanOp.SESSION:
        return _segmented_cumsum(over.astype(np.int64), starts, lengths)
    if op is ScanOp.INCREASE:
        return np.where(first, fill, np.where(d < 0, value, d))
    if op is ScanOp.RUN_ID:
        return _segmented_cumsum((~first & (d != 0)).astype(np.int64), starts, lengths)
    return np.where(first, fill, prev)


def partition_scan_expression(op: ScanOp, *, key: str = "key", value: str = "value", threshold: int = 0, fill: int = 0) -> pl.Expr:
    """The polars expression for ``op``, as the ``partition-scan`` tiles
    declare it."""
    column = pl.col(value)
    if op is ScanOp.DIFF:
        return column.diff().over(key).fill_null(fill)
    if op is ScanOp.CUM_SUM:
        return column.cum_sum().over(key)
    if op is ScanOp.CUM_COUNT:
        return column.cum_count().over(key)
    if op is ScanOp.CUM_MAX:
        return column.cum_max().over(key)
    if op is ScanOp.CUM_MIN:
        return column.cum_min().over(key)
    if op is ScanOp.GAP:
        return (column.diff().over(key) > threshold).fill_null(False)
    if op is ScanOp.SESSION:
        return (column.diff() > threshold).fill_null(False).cum_sum().over(key)
    if op is ScanOp.INCREASE:
        return pl.when(column.diff() < 0).then(column).otherwise(column.diff()).over(key).fill_null(fill)
    if op is ScanOp.RUN_ID:
        return column.rle_id().over(key)
    return column.shift(1).over(key).fill_null(fill)


def partition_scan_polars(
    frame: pl.LazyFrame, *, op: ScanOp, threshold: int = 0, fill: int = 0, key: str = "key", value: str = "value"
) -> pl.LazyFrame:
    """``frame`` with a ``scan`` column (Int64)."""
    expression = partition_scan_expression(op, key=key, value=value, threshold=threshold, fill=fill)
    return frame.with_columns(expression.cast(pl.Int64).alias("scan"))


def local_peak_reference(key: np.ndarray, value: np.ndarray, *, op: PeakOp) -> np.ndarray:
    """Whether each row is a peak, from a loop over each row and its
    neighbors in the same key."""
    keys, values = key.tolist(), value.tolist()
    out = []
    for index, (k, v) in enumerate(zip(keys, values)):
        left = values[index - 1] if index > 0 and keys[index - 1] == k else 0
        right = values[index + 1] if index + 1 < len(values) and keys[index + 1] == k else 0
        out.append(left < v > right if op is PeakOp.MAX else left > v < right)
    return np.array(out, dtype=bool)


def local_peak_numpy(key: np.ndarray, value: np.ndarray, *, op: PeakOp) -> np.ndarray:
    """Whether each row is a peak, from each row's value against the shifted
    values, 0 across a key change."""
    value = value.astype(np.int64)
    if len(value) == 0:
        return np.zeros(0, dtype=bool)
    same = key[1:] == key[:-1]
    left = np.concatenate(([0], np.where(same, value[:-1], 0)))
    right = np.concatenate((np.where(same, value[1:], 0), [0]))
    if op is PeakOp.MAX:
        return (value > left) & (value > right)
    return (value < left) & (value < right)


def local_peak_polars(frame: pl.LazyFrame, *, op: PeakOp, key: str = "key", value: str = "value") -> pl.LazyFrame:
    """``frame`` with a ``peak`` column (Boolean): the polars snippet the
    ``peaks`` tile answers."""
    column = pl.col(value)
    peak = column.peak_max() if op is PeakOp.MAX else column.peak_min()
    return frame.with_columns(peak.over(key).alias("peak"))


def partition_lag_reference(key: np.ndarray, value: np.ndarray, *, op: LagOp, lag: int, fill: int = 0) -> np.ndarray:
    """One value per row, from a loop keeping each key's values so far."""
    out = []
    seen: dict[int, list[int]] = {}
    for k, v in zip(key.tolist(), value.tolist()):
        earlier = seen.setdefault(k, [])
        if len(earlier) < lag:
            out.append(fill)
        else:
            out.append(v - earlier[-lag] if op is LagOp.DIFF else earlier[-lag])
        earlier.append(v)
    return np.array(out, dtype=np.int64)


def partition_lag_numpy(key: np.ndarray, value: np.ndarray, *, op: LagOp, lag: int, fill: int = 0) -> np.ndarray:
    """One value per row, from the values shifted by ``lag`` and each row's
    index within its key run."""
    value = value.astype(np.int64)
    if len(value) == 0:
        return value
    starts = run_starts(key)
    lengths = np.diff(np.append(starts, len(key)))
    index = np.arange(len(key)) - np.repeat(starts, lengths)
    prev = np.concatenate((np.zeros(min(lag, len(value)), dtype=np.int64), value[: max(len(value) - lag, 0)]))
    return np.where(index >= lag, value - prev if op is LagOp.DIFF else prev, fill)


def partition_lag_polars(frame: pl.LazyFrame, *, op: LagOp, lag: int, fill: int = 0, key: str = "key", value: str = "value") -> pl.LazyFrame:
    """``frame`` with a ``lag`` column (Int64): ``diff(lag)`` or ``shift(lag)``
    over each key, its nulls filled with ``fill``."""
    column = pl.col(value)
    lagged = column.diff(lag) if op is LagOp.DIFF else column.shift(lag)
    return frame.with_columns(lagged.over(key).fill_null(fill).cast(pl.Int64).alias("lag"))


def partition_skip_reference(key: np.ndarray, *, count: int) -> np.ndarray:
    """Whether each row is kept: it is not among its key's first ``count``."""
    seen: dict[int, int] = {}
    keep = []
    for k in key.tolist():
        keep.append(seen.get(k, 0) >= count)
        seen[k] = seen.get(k, 0) + 1
    return np.array(keep, dtype=bool)


def partition_skip_numpy(key: np.ndarray, *, count: int) -> np.ndarray:
    """Whether each row is kept, from each row's index within its key run."""
    starts = run_starts(key)
    lengths = np.diff(np.append(starts, len(key)))
    return np.arange(len(key)) - np.repeat(starts, lengths) >= count


def partition_skip_polars(frame: pl.LazyFrame, *, count: int, key: str = "key") -> pl.LazyFrame:
    """``frame`` less each key's first ``count`` rows."""
    return frame.filter(pl.int_range(pl.len()).over(key) >= count)
