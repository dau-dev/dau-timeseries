"""Backward as-of match.

Each left row takes the last right row with the same key whose time is at or
before the left row's time. With a tolerance, the match must also be no more
than ``tolerance`` older than the left row. When several right rows share the
matched time, the last of them wins, which is what ``polars`` does.

Both sides must be sorted by ``(key, time)``. Keys and times are integers;
times are nanoseconds in any epoch, as long as both sides use the same one.
"""

import numpy as np
import polars as pl

from dau_timeseries.bars import run_starts

__all__ = ("asof_backward_numpy", "asof_backward_polars", "asof_backward_reference")


def asof_backward_reference(
    left_by: np.ndarray,
    left_on: np.ndarray,
    right_by: np.ndarray,
    right_on: np.ndarray,
    *,
    tolerance: int | None = None,
) -> np.ndarray:
    """Row index of the matched right row for every left row, ``-1`` where none qualifies.

    One cursor per key walks forward through that key's right rows.
    """
    right_rows: dict[int, list[tuple[int, int]]] = {}
    for index, (key, time) in enumerate(zip(right_by.tolist(), right_on.tolist())):
        right_rows.setdefault(key, []).append((time, index))
    cursor: dict[int, int] = {}
    out = np.full(len(left_on), -1, dtype=np.int64)
    for row, (key, time) in enumerate(zip(left_by.tolist(), left_on.tolist())):
        rows = right_rows.get(key, [])
        position = cursor.get(key, -1)
        while position + 1 < len(rows) and rows[position + 1][0] <= time:
            position += 1
        cursor[key] = position
        if position < 0:
            continue
        right_time, index = rows[position]
        if tolerance is None or time - right_time <= tolerance:
            out[row] = index
    return out


def asof_backward_numpy(
    left_by: np.ndarray,
    left_on: np.ndarray,
    right_by: np.ndarray,
    right_on: np.ndarray,
    *,
    tolerance: int | None = None,
) -> np.ndarray:
    """Row index of the matched right row for every left row, ``-1`` where none qualifies.

    One ``np.searchsorted`` per key over that key's slice of the right side.
    """
    out = np.full(len(left_on), -1, dtype=np.int64)
    starts = run_starts(left_by)
    if len(starts) == 0:
        return out
    ends = np.append(starts[1:], len(left_by))
    keys = left_by[starts]
    right_starts = np.searchsorted(right_by, keys, side="left")
    right_ends = np.searchsorted(right_by, keys, side="right")
    for start, end, right_start, right_end in zip(starts.tolist(), ends.tolist(), right_starts.tolist(), right_ends.tolist()):
        if right_start == right_end:
            continue
        position = np.searchsorted(right_on[right_start:right_end], left_on[start:end], side="right") - 1
        out[start:end] = np.where(position >= 0, position + right_start, -1)
    if tolerance is not None:
        matched = out >= 0
        stale = left_on - right_on[np.where(matched, out, 0)] > tolerance
        out[matched & stale] = -1
    return out


def asof_backward_polars(
    left: pl.LazyFrame,
    right: pl.LazyFrame,
    *,
    left_on: str,
    right_on: str,
    by: str,
    tolerance: int | None = None,
) -> pl.LazyFrame:
    """``left`` with the matched right row's columns attached (null where none qualifies)."""
    return left.join_asof(
        right,
        left_on=left_on,
        right_on=right_on,
        by=by,
        strategy="backward",
        tolerance=tolerance,
        check_sortedness=False,
    )
