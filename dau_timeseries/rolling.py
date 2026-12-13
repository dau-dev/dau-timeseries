"""Rolling sum and sum of squares over the last ``window`` rows of each key.

Rows must be sorted by key (and by time within a key). The first
``window - 1`` rows of each key have no full window and are invalid (null in
the polars form), as with ``rolling_sum(window).over(key)``. Values are
integers; mean and variance come from ``sum`` and ``sum_sq`` with one division
on the caller's side. The caller keeps ``sum_sq`` inside int64: the square of
a value near ``2**31`` is already ``2**62``.
"""

from collections import deque

import numpy as np
import polars as pl

from dau_timeseries.bars import run_starts

__all__ = ("rolling_moments_numpy", "rolling_moments_polars", "rolling_moments_reference")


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
