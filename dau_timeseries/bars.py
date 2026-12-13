"""OHLCV bars per key: time bars and volume or dollar (threshold) bars.

Rows must be sorted by ``(key, time)``. Prices are integers in a fixed-point
scale the caller chooses (for example micro-dollars, ``1_000_000`` per dollar)
and sizes are integer shares, so every bar column but ``vwap`` is an exact
integer:

- ``open``, ``high``, ``low``, ``close``: price, first/max/min/last in row order
- ``volume``: sum of size
- ``notional``: sum of ``price * size``, in price-scale times shares
- ``vwap``: ``notional / volume`` as a float, in the price scale
- ``count``: number of rows

A time bar holds the rows of one key whose ``time // width`` is equal; its
``bar`` value is the bucket start, ``(time // width) * width``. A threshold bar
numbers rows by the running total of a weight within the key, before the row:
``bar = total_before // threshold``. A bar therefore closes on the row that
takes the running total to or past a multiple of ``threshold``, and that row
belongs to the bar it closes. Pass size as the weight for volume bars and
``price * size`` for dollar bars.
"""

from collections.abc import Mapping

import numpy as np
import polars as pl

__all__ = (
    "BAR_COLUMNS",
    "bar_aggs",
    "bars_numpy",
    "run_starts",
    "threshold_bars_numpy",
    "threshold_bars_polars",
    "threshold_bars_reference",
    "time_bars_numpy",
    "time_bars_polars",
    "time_bars_reference",
)

BAR_COLUMNS = ("key", "bar", "open", "high", "low", "close", "volume", "notional", "vwap", "count")


def run_starts(*columns: np.ndarray) -> np.ndarray:
    """Indices where any of ``columns`` changes value, starting at 0 (empty for empty input)."""
    size = len(columns[0])
    if size == 0:
        return np.zeros(0, dtype=np.int64)
    change = np.zeros(size, dtype=bool)
    change[0] = True
    for column in columns:
        change[1:] |= column[1:] != column[:-1]
    return np.flatnonzero(change)


def _bars_reference(key: np.ndarray, bar: np.ndarray, price: np.ndarray, size: np.ndarray) -> dict[str, np.ndarray]:
    bars: dict[tuple[int, int], list[int]] = {}
    for k, b, p, s in zip(key.tolist(), bar.tolist(), price.tolist(), size.tolist()):
        current = bars.get((k, b))
        if current is None:
            bars[(k, b)] = [p, p, p, p, s, p * s, 1]
        else:
            current[1] = max(current[1], p)
            current[2] = min(current[2], p)
            current[3] = p
            current[4] += s
            current[5] += p * s
            current[6] += 1
    integer_columns = ("key", "bar", "open", "high", "low", "close", "volume", "notional", "count")
    rows = [(k, b, *values) for (k, b), values in bars.items()]
    out: dict[str, np.ndarray] = {name: np.array([row[i] for row in rows], dtype=np.int64) for i, name in enumerate(integer_columns)}
    out["vwap"] = out["notional"] / out["volume"]
    return {name: out[name] for name in BAR_COLUMNS}


def bars_numpy(
    key: np.ndarray,
    bar: np.ndarray,
    price: np.ndarray,
    size: np.ndarray,
    sums: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Aggregate rows into one bar per run of equal ``(key, bar)``.

    ``sums`` adds one column per entry, the per-bar sum of that array.
    """
    starts = run_starts(key, bar)
    ends = np.append(starts[1:], len(key))
    volume = np.add.reduceat(size, starts)
    notional = np.add.reduceat(price * size, starts)
    out = {
        "key": key[starts],
        "bar": bar[starts],
        "open": price[starts],
        "high": np.maximum.reduceat(price, starts),
        "low": np.minimum.reduceat(price, starts),
        "close": price[ends - 1],
        "volume": volume,
        "notional": notional,
        "vwap": notional / volume,
        "count": (ends - starts).astype(np.int64),
    }
    for name, values in (sums or {}).items():
        out[name] = np.add.reduceat(values, starts)
    return out


def bar_aggs(price: str = "price", size: str = "size") -> list[pl.Expr]:
    """The bar columns after the key and bar, as ``group_by().agg()`` expressions."""
    return [
        pl.col(price).first().alias("open"),
        pl.col(price).max().alias("high"),
        pl.col(price).min().alias("low"),
        pl.col(price).last().alias("close"),
        pl.col(size).sum().alias("volume"),
        (pl.col(price) * pl.col(size)).sum().alias("notional"),
        ((pl.col(price) * pl.col(size)).sum() / pl.col(size).sum()).alias("vwap"),
        pl.len().cast(pl.Int64).alias("count"),
    ]


def time_bars_reference(key: np.ndarray, time: np.ndarray, price: np.ndarray, size: np.ndarray, *, width: int) -> dict[str, np.ndarray]:
    return _bars_reference(key, np.array([t // width * width for t in time.tolist()], dtype=np.int64), price, size)


def time_bars_numpy(key: np.ndarray, time: np.ndarray, price: np.ndarray, size: np.ndarray, *, width: int) -> dict[str, np.ndarray]:
    return bars_numpy(key, time // width * width, price, size)


def time_bars_polars(
    frame: pl.LazyFrame,
    *,
    width: int,
    key: str = "key",
    time: str = "time",
    price: str = "price",
    size: str = "size",
) -> pl.LazyFrame:
    return frame.group_by(key, (pl.col(time) // width * width).alias("bar"), maintain_order=True).agg(bar_aggs(price, size)).rename({key: "key"})


def threshold_bars_reference(key: np.ndarray, price: np.ndarray, size: np.ndarray, weight: np.ndarray, *, threshold: int) -> dict[str, np.ndarray]:
    bar = []
    totals: dict[int, int] = {}
    for k, w in zip(key.tolist(), weight.tolist()):
        before = totals.get(k, 0)
        bar.append(before // threshold)
        totals[k] = before + w
    return _bars_reference(key, np.array(bar, dtype=np.int64), price, size)


def threshold_bars_numpy(key: np.ndarray, price: np.ndarray, size: np.ndarray, weight: np.ndarray, *, threshold: int) -> dict[str, np.ndarray]:
    starts = run_starts(key)
    before = np.cumsum(weight) - weight
    before -= np.repeat(before[starts], np.diff(np.append(starts, len(key))))
    return bars_numpy(key, before // threshold, price, size)


def threshold_bars_polars(
    frame: pl.LazyFrame,
    *,
    threshold: int,
    weight: pl.Expr,
    key: str = "key",
    price: str = "price",
    size: str = "size",
) -> pl.LazyFrame:
    return (
        frame.with_columns(((weight.cum_sum() - weight) // threshold).over(key).alias("bar"))
        .group_by(key, "bar", maintain_order=True)
        .agg(bar_aggs(price, size))
        .rename({key: "key"})
    )
