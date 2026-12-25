# dau timeseries

Time-series cores and software for dau: as-of joins, bars and rolling windows

[![Build Status](https://github.com/dau-dev/dau-timeseries/actions/workflows/build.yaml/badge.svg?branch=main&event=push)](https://github.com/dau-dev/dau-timeseries/actions/workflows/build.yaml)
[![codecov](https://codecov.io/gh/dau-dev/dau-timeseries/branch/main/graph/badge.svg)](https://codecov.io/gh/dau-dev/dau-timeseries)
[![License](https://img.shields.io/github/license/dau-dev/dau-timeseries)](https://github.com/dau-dev/dau-timeseries)
[![PyPI](https://img.shields.io/pypi/v/dau-timeseries.svg)](https://pypi.python.org/pypi/dau-timeseries)

## Overview

Host-side building blocks for time-series analytics over integer data, each in three forms that agree exactly:
a plain reference loop, a whole-array NumPy form, and a polars form.

- `asof_backward_*`: backward as-of match by key, with an optional tolerance. On equal times the last right row wins, as in polars `join_asof`.
- `time_bars_*` and `threshold_bars_*`: OHLCV bars per key with exact volume, notional (`price * size`), VWAP and count. Threshold bars cover volume bars (weight = size) and dollar bars (weight = `price * size`).
- `rolling_moments_*`: rolling sum and sum of squares over the last `window` rows of each key.
- `rolling_window_*`: rolling sum, minimum or maximum over the last `window` rows of each key, the first rows taking the partial window (`min_samples=1`).
- `rolling_time_window_*`: per key, the sum or number of rows with time in `(t - period, t]` for each row's time `t`, rows of equal time sharing one window.
- `partition_scan_*`: per key, the difference from the previous row, cumulative sum, count, maximum or minimum, a gap flag, a session number, a counter increase, the previous value or the number of the run of equal values.
- `local_peak_*`: per key, whether each row's value is above (or below) both its neighbors, a key's first and last rows comparing against 0, as polars' `peak_max` and `peak_min` do.
- `partition_lag_*`: per key, the value `lag` rows earlier or the difference from it, the first `lag` rows taking `fill`.
- `partition_skip_*`: drops the first `count` rows of each key.

Inputs are sorted by `(key, time)`. Times are int64 nanoseconds, prices are int64 fixed point at a scale you choose (for example micro-dollars, `1_000_000` per dollar) and sizes are int64 shares.

```python
import numpy as np
import polars as pl

from dau_timeseries import time_bars_numpy, time_bars_polars

rows = {
    "key": np.array([1, 1, 1, 2]),
    "time": np.array([0, 30, 70, 10]) * 1_000_000_000,
    "price": np.array([101_000_000, 102_500_000, 100_000_000, 50_000_000]),
    "size": np.array([100, 200, 300, 50]),
}
width = 60 * 1_000_000_000
bars = time_bars_numpy(rows["key"], rows["time"], rows["price"], rows["size"], width=width)
assert pl.DataFrame(bars).equals(time_bars_polars(pl.LazyFrame(rows), width=width).collect())
print(bars["high"], bars["volume"])
```

## Documentation

The full documentation is at
[dau-dev.github.io/dau-timeseries](https://dau-dev.github.io/dau-timeseries/).

- **Tutorial**: [Follow a core end to end](docs/src/tutorial/follow-a-core-end-to-end.md)
  takes `partition-scan` from its registry entry through its golden and polars
  shape to its simulation.
- **How-to guides**: [Add a core](docs/src/how-to/add-a-core.md) ·
  [Test a core in simulation](docs/src/how-to/test-a-core.md) ·
  [Develop and contribute](docs/src/how-to/develop.md).
- **Reference**: [Cores and tiles](docs/src/reference/cores-and-tiles.md) the
  group declares, with their parameters and polars shapes.
- **Explanation**: [Why the cores are an opt-in group](docs/src/explanation/why-the-cores-are-an-opt-in-group.md).

## Cores

The package also carries the hardware for these shapes: SystemVerilog cores for [dau-core](https://github.com/dau-dev/dau-core)'s registry, each with an exact integer golden in `dau_timeseries.temporal` and a cocotb bench.

`rolling-window`, `rolling-time-window`, `partition-scan`, `local-peak` and `partition-lag` are row stages: every row in is a row out, with one field written and the others passed through, so several of them can sit in one lane ahead of a filter or a grouped aggregation. A result that does not fit the int32 field is an error, never a wrapped value.

| Core                    | What it computes                                                                           |
| ----------------------- | ------------------------------------------------------------------------------------------ |
| `asof-backward`         | Keyed backward as-of join over one merged, `(key, time)`-sorted stream, optional tolerance |
| `time-bucket-key`       | Rewrites a row's key to `(key, time bucket)` so a grouped aggregator emits time windows    |
| `rolling-moments`       | Count, sum and sum of squares over the last `WINDOW` values of each key                    |
| `rolling-extremum`      | Rolling maximum or minimum over the last `WINDOW` values of each key                       |
| `grid-sampled-variance` | Per key, the sum of squared changes of a value sampled on an evenly spaced time grid       |
| `rolling-window`        | Writes the rolling sum, minimum or maximum of one field over the last `WINDOW` rows        |
| `rolling-time-window`   | Writes the sum or count of the key's rows within `cfg_period` before each row in time      |
| `partition-scan`        | Writes a running function of one field over the key's rows so far (diff, cum_sum, ...)     |
| `partition-skip`        | Drops the first `cfg_count` rows of each key, or rows repeating the previous row's value   |
| `local-peak`            | Writes whether one field is a local maximum or minimum of the key's rows                   |
| `partition-lag`         | Writes one field as it was `LAG` rows earlier in the key, or its change since then         |

Four tiles put them behind polars shapes: `asof-join` (`join_asof`), `time-bars` (`group_by_dynamic`, on `time-bucket-key` and dau-core's `grouped-field-aggregation`), `rolling` (`rolling_sum`, `rolling_mean`, `rolling_var`, `rolling_std`) and `realized-variance`.

Ten more answer the per-partition snippets:

| Tile              | Core                  | Polars, each `.over("partition")`                                                                                                      |
| ----------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `rolling-row`     | `rolling-window`      | `rolling_sum` / `rolling_min` / `rolling_max` written into the row: with `min_samples=1`, or with the default followed by `drop_nulls` |
| `cumulative`      | `partition-scan`      | `cum_sum`, `cum_count`, `cum_max`, `cum_min`                                                                                           |
| `difference`      | `partition-scan`      | `diff`, `shift(1)` and the counter increase, the first row filled with a constant                                                      |
| `sessions`        | `partition-scan`      | `diff() > max_gap` and its running count, a session number                                                                             |
| `skip-first`      | `partition-skip`      | `filter(pl.int_range(pl.len()).over("partition") >= count)`: full windows only                                                         |
| `rolling-by-time` | `rolling-time-window` | `rolling_sum_by("time", window_size=...)`, and `sum()` / `count()` `.rolling(index_column="time", period=...)`                         |
| `runs`            | `partition-scan`      | `rle_id()`, the number of the run of equal values                                                                                      |
| `skip-repeats`    | `partition-skip`      | `filter(pl.col("value").ne_missing(pl.col("value").shift(1)))`: drops consecutive repeats                                              |
| `peaks`           | `local-peak`          | `peak_max()`, `peak_min()`                                                                                                             |
| `lag`             | `partition-lag`       | `diff(n)`, `shift(n)`, followed by `drop_nulls`                                                                                        |

They are a hydra config group, `dau-timeseries`, that the package's `hydra.lernaplugins` entry point puts on the search path.
Being on the search path makes the group available; a design that places one of the cores selects it in its defaults list, and an override selects it by hand:

```python
from dau_core.config import load_config
from dau_core.registry import core_group

load_config(["+dau-timeseries=cores"], overwrite=True)
print(core_group("asof-backward"))  # dau-timeseries
```

## Installation

Requires Python 3.12 or newer.

```bash
pip install dau-timeseries
```

For development:

```bash
git clone https://github.com/dau-dev/dau-timeseries.git
cd dau-timeseries
pip install -e ".[develop]"
```

> [!NOTE]
> This library was generated using [copier](https://copier.readthedocs.io/en/stable/) from the [Base Python Project Template repository](https://github.com/python-project-templates/base).
