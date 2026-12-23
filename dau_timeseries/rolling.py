"""Rolling sum and sum of squares, and rolling sum, minimum or maximum, over
the last ``window`` rows of each key.

Rows must be sorted by key (and by time within a key). For the
``rolling_moments_*`` forms the first ``window - 1`` rows of each key have no
full window and are invalid (null in the polars form), as with
``rolling_sum(window).over(key)``. Values are
integers; mean and variance come from ``sum`` and ``sum_sq`` with one division
on the caller's side. The caller keeps ``sum_sq`` inside int64: the square of
a value near ``2**31`` is already ``2**62``.

The ``rolling_window_*`` forms give a value on every row: the first
``window - 1`` rows of a key take the partial window of its rows so far, as
``rolling_*(window, min_samples=1)`` does in polars and as the
``rolling-window`` core does. Their results are exact int64.
"""

from collections import deque

import numpy as np
import polars as pl

from dau_timeseries.bars import run_starts
from dau_timeseries.temporal import RollingOp

__all__ = (
    "rolling_moments_numpy",
    "rolling_moments_polars",
    "rolling_moments_reference",
    "rolling_window_numpy",
    "rolling_window_polars",
    "rolling_window_reference",
)


def rolling_moments_reference(key: np.ndarray, value: np.ndarray, *, window: int) -> dict[str, np.ndarray]:
    """``sum``, ``sum_sq`` and ``valid`` arrays, one entry per row."""
    windows: dict[int, deque[int]] = {}
    total, total_sq, valid = [], [], []
    for k, v in zip(key.tolist(), value.tolist()):
        buffer = windows.setdefault(k, deque(maxlen=window))
        buffer.append(v)
        full = len(buffer) == window
        total.append(sum(buffer) if full else 0)
        total_sq.append(sum(x * x for x in buffer) if full else 0)
        valid.append(full)
    return {
        "sum": np.array(total, dtype=np.int64),
        "sum_sq": np.array(total_sq, dtype=np.int64),
        "valid": np.array(valid, dtype=bool),
    }


def rolling_moments_numpy(key: np.ndarray, value: np.ndarray, *, window: int) -> dict[str, np.ndarray]:
    """``sum``, ``sum_sq`` and ``valid`` arrays, one entry per row; invalid rows hold 0.

    Differences of one running sum. Integer overflow in the running sum wraps
    and cancels in the difference, so a window sum is exact whenever it fits.
    """
    starts = run_starts(key)
    row = np.arange(len(key))
    first = np.repeat(starts, np.diff(np.append(starts, len(key))))
    valid = row - first >= window - 1
    low = np.maximum(row + 1 - window, 0)
    out = {}
    for name, values in (("sum", value), ("sum_sq", value * value)):
        running = np.concatenate(([0], np.cumsum(values, dtype=np.int64)))
        out[name] = np.where(valid, running[1:] - running[low], 0)
    out["valid"] = valid
    return out


def rolling_moments_polars(frame: pl.LazyFrame, *, window: int, key: str = "key", value: str = "value") -> pl.LazyFrame:
    """``frame`` with ``sum`` and ``sum_sq`` columns, null where the window is not full."""
    return frame.with_columns(
        pl.col(value).rolling_sum(window).over(key).alias("sum"),
        (pl.col(value) * pl.col(value)).rolling_sum(window).over(key).alias("sum_sq"),
    )


def rolling_window_reference(key: np.ndarray, value: np.ndarray, *, window: int, op: RollingOp) -> np.ndarray:
    """The sum, minimum or maximum of each row's window, one per row."""
    reduce = {RollingOp.SUM: sum, RollingOp.MIN: min, RollingOp.MAX: max}[op]
    windows: dict[int, deque[int]] = {}
    out = []
    for k, v in zip(key.tolist(), value.tolist()):
        buffer = windows.setdefault(k, deque(maxlen=window))
        buffer.append(v)
        out.append(reduce(buffer))
    return np.array(out, dtype=np.int64)


def rolling_window_numpy(key: np.ndarray, value: np.ndarray, *, window: int, op: RollingOp) -> np.ndarray:
    """The sum, minimum or maximum of each row's window, one per row.

    The column is padded ahead of every key run, with zeros for the sum and
    with the run's first value for the extremes, so a full-width window over
    the padded column is the partial window over the run."""
    value = value.astype(np.int64)
    if len(value) == 0:
        return value
    starts = run_starts(key)
    lengths = np.diff(np.append(starts, len(key)))
    pad = window - 1
    filler = np.zeros_like(value) if op is RollingOp.SUM else value
    padded = np.concatenate([np.concatenate((np.full(pad, filler[start]), value[start : start + length])) for start, length in zip(starts, lengths)])
    if op is RollingOp.SUM:
        running = np.concatenate(([0], np.cumsum(padded)))
        windowed = running[window:] - running[:-window]
    else:
        view = np.lib.stride_tricks.sliding_window_view(padded, window)
        windowed = view.min(axis=1) if op is RollingOp.MIN else view.max(axis=1)
    # run i starts pad * i further along the padded column, and the window
    # ending on its row j starts at its row j
    keep = np.concatenate([start + pad * index + np.arange(length) for index, (start, length) in enumerate(zip(starts, lengths))])
    return windowed[keep]


def rolling_window_polars(frame: pl.LazyFrame, *, window: int, op: RollingOp, key: str = "key", value: str = "value") -> pl.LazyFrame:
    """``frame`` with a ``rolling`` column: the polars snippet the
    ``rolling-row`` tile answers."""
    column = pl.col(value)
    rolled = {RollingOp.SUM: column.rolling_sum, RollingOp.MIN: column.rolling_min, RollingOp.MAX: column.rolling_max}[op]
    return frame.with_columns(rolled(window_size=window, min_samples=1).over(key).alias("rolling"))
