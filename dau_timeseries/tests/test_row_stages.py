"""The row-stage goldens against polars itself, on quad rows staged grouped by
partition: every row of a row stage matches polars' total form exactly, the
skip filter keeps the rows polars keeps, and a result outside int32 is
refused rather than wrapped."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dau_timeseries.scans import partition_scan_expression
from dau_timeseries.temporal import (
    INT32_MAX,
    INT32_MIN,
    LagOp,
    PeakOp,
    RollingOp,
    ScanOp,
    SkipOp,
    TimeWindowOp,
    local_peak_rows,
    partition_lag_rows,
    partition_scan_rows,
    partition_skip_rows,
    rolling_time_window_rows,
    rolling_window_rows,
)
from dau_timeseries.tests.streams import sorted_rows

_FIELDS = ("f0", "f1", "f2", "f3")


def _quad_rows(seed: int, rows: int = 400, *, span: int = 500, values: int | None = None, keys: int = 7) -> list[tuple[int, int, int, int]]:
    """Rows sorted by key and time; ``values`` draws field 1 from that many
    values, so runs of equal values are common."""
    source = sorted_rows(seed, rows, keys=keys, span=span)
    rng = np.random.default_rng(seed)
    value = source["value"] if values is None else rng.integers(0, values, rows)
    columns = [source["key"], value, source["time"], rng.integers(-1000, 1000, rows)]
    return [(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(*columns)]


def _frame(rows) -> pl.DataFrame:
    # Int64, as the user's columns usually are: the int32 fields encode them
    return pl.DataFrame(rows, schema=dict.fromkeys(_FIELDS, pl.Int64), orient="row")


def _through_polars(rows, dst: int, expression: pl.Expr) -> list[tuple[int, ...]]:
    out = _frame(rows).with_columns(expression.cast(pl.Int64).alias(_FIELDS[dst]))
    return [tuple(row) for row in out.iter_rows()]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("window", [1, 2, 4, 16])
@pytest.mark.parametrize("op", list(RollingOp))
@pytest.mark.parametrize(("src", "dst"), [(1, 2), (1, 1), (3, 0), (2, 3)])
def test_rolling_window_rows_is_polars(seed, window, op, src, dst) -> None:
    rows = _quad_rows(seed)
    column = pl.col(_FIELDS[src])
    rolled = {RollingOp.SUM: column.rolling_sum, RollingOp.MIN: column.rolling_min, RollingOp.MAX: column.rolling_max}[op]
    expected = _through_polars(rows, dst, rolled(window_size=window, min_samples=1).over("f0"))
    assert rolling_window_rows(rows, cfg_src_field=src, cfg_dst_field=dst, cfg_op=op, WINDOW=window) == expected


def test_rolling_window_rows_restarts_on_a_later_run_of_the_same_key() -> None:
    """Partitions are runs of equal keys, as the core sees them: a key that
    comes back starts a fresh window."""
    rows = [(1, 5, 0, 0), (1, 6, 0, 0), (2, 1, 0, 0), (1, 7, 0, 0), (1, 8, 0, 0)]
    out = rolling_window_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=RollingOp.SUM, WINDOW=2)
    assert [row[2] for row in out] == [5, 11, 1, 7, 15]


def test_rolling_window_rows_refuses_a_sum_outside_int32_but_not_one_on_its_bounds() -> None:
    edge = [(1, INT32_MAX, 0, 0), (1, INT32_MIN, 0, 0), (1, INT32_MAX, 0, 0), (2, INT32_MIN, 0, 0)]
    assert [row[2] for row in rolling_window_rows(edge, cfg_src_field=1, cfg_dst_field=2, cfg_op=RollingOp.SUM, WINDOW=2)] == [
        INT32_MAX,
        -1,
        -1,
        INT32_MIN,
    ]
    with pytest.raises(ValueError, match="does not fit the int32 field"):
        rolling_window_rows([(1, INT32_MAX, 0, 0), (1, 1, 0, 0)], cfg_src_field=1, cfg_dst_field=2, cfg_op=RollingOp.SUM, WINDOW=2)


@pytest.mark.parametrize(("src", "dst"), [(4, 0), (0, -1)])
def test_row_stage_goldens_refuse_a_fifth_field(src, dst) -> None:
    with pytest.raises(ValueError, match="four fields"):
        rolling_window_rows([], cfg_src_field=src, cfg_dst_field=dst, cfg_op=RollingOp.SUM, WINDOW=2)
    with pytest.raises(ValueError, match="four fields"):
        partition_scan_rows([], cfg_src_field=src, cfg_dst_field=dst, cfg_op=ScanOp.DIFF, cfg_threshold=0, cfg_fill=0)


def test_rolling_window_rows_refuses_an_empty_window_and_an_unknown_operation() -> None:
    with pytest.raises(ValueError, match="WINDOW must be positive"):
        rolling_window_rows([], cfg_src_field=1, cfg_dst_field=1, cfg_op=RollingOp.SUM, WINDOW=0)
    with pytest.raises(ValueError, match="is not a valid RollingOp"):
        rolling_window_rows([], cfg_src_field=1, cfg_dst_field=1, cfg_op=3, WINDOW=2)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("op", list(ScanOp))
@pytest.mark.parametrize(("src", "dst", "threshold", "fill"), [(1, 3, 0, 0), (2, 2, 40, -7), (3, 0, -5, 9)])
def test_partition_scan_rows_is_polars(seed, op, src, dst, threshold, fill) -> None:
    rows = _quad_rows(seed)
    expected = _through_polars(rows, dst, partition_scan_expression(op, key="f0", value=_FIELDS[src], threshold=threshold, fill=fill))
    assert partition_scan_rows(rows, cfg_src_field=src, cfg_dst_field=dst, cfg_op=op, cfg_threshold=threshold, cfg_fill=fill) == expected


@pytest.mark.parametrize(
    ("op", "values"),
    [
        (ScanOp.CUM_SUM, (INT32_MAX, 1)),
        (ScanOp.CUM_SUM, (INT32_MIN, -1)),
        (ScanOp.DIFF, (-1, INT32_MAX)),
        (ScanOp.DIFF, (1, INT32_MIN)),
        (ScanOp.INCREASE, (-1, INT32_MAX)),
    ],
)
def test_partition_scan_rows_refuses_a_result_outside_int32(op, values) -> None:
    rows = [(1, value, 0, 0) for value in values]
    with pytest.raises(ValueError, match="does not fit the int32 field"):
        partition_scan_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=op, cfg_threshold=0, cfg_fill=0)


def test_partition_scan_rows_compares_the_exact_difference() -> None:
    """The gap test reads the difference before any narrowing: INT32_MAX -
    INT32_MIN is past int32 but still compares, and wrapping would get it
    wrong."""
    rows = [(1, INT32_MIN, 0, 0), (1, INT32_MAX, 0, 0)]
    out = partition_scan_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=ScanOp.GAP, cfg_threshold=0, cfg_fill=0)
    assert [row[2] for row in out] == [0, 1]


@pytest.mark.parametrize("name", ["cfg_threshold", "cfg_fill"])
def test_partition_scan_rows_refuses_a_config_value_outside_int32(name) -> None:
    config = {"cfg_threshold": 0, "cfg_fill": 0, name: INT32_MAX + 1}
    with pytest.raises(ValueError, match=f"{name} .* is not an int32"):
        partition_scan_rows([], cfg_src_field=1, cfg_dst_field=1, cfg_op=ScanOp.DIFF, **config)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("count", [INT32_MIN, -1, 0, 1, 3, 1000])
def test_partition_skip_rows_is_polars(seed, count) -> None:
    rows = _quad_rows(seed)
    kept = _frame(rows).filter(pl.int_range(pl.len()).over("f0") >= count)
    assert partition_skip_rows(rows, cfg_op=SkipOp.FIRST, cfg_src_field=0, cfg_count=count) == [tuple(row) for row in kept.iter_rows()]


def test_partition_skip_rows_refuses_a_count_outside_int32() -> None:
    with pytest.raises(ValueError, match="cfg_count .* is not an int32"):
        partition_skip_rows([], cfg_op=SkipOp.FIRST, cfg_src_field=0, cfg_count=INT32_MAX + 1)


def test_rolling_and_skip_give_the_full_windows() -> None:
    """A query keeping full windows only, rolling_sum(window) then
    drop_nulls, is the partial-window stage followed by the skip filter."""
    rows = _quad_rows(0)
    window = 4
    full = _frame(rows).with_columns(pl.col("f1").rolling_sum(window_size=window).over("f0").alias("f2")).drop_nulls()
    staged = partition_skip_rows(
        rolling_window_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=RollingOp.SUM, WINDOW=window),
        cfg_op=SkipOp.FIRST,
        cfg_src_field=0,
        cfg_count=window - 1,
    )
    assert staged == [tuple(row) for row in full.iter_rows()]


def _time_window(rows, *, src: int, dst: int, op: int, period: int, depth: int = 1 << 20):
    return rolling_time_window_rows(rows, cfg_src_field=src, cfg_time_field=2, cfg_dst_field=dst, cfg_op=op, cfg_period=period, DEPTH=depth)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("span", [30, 500])
@pytest.mark.parametrize("period", [1, 2, 7, 40, INT32_MAX])
@pytest.mark.parametrize(("src", "dst"), [(1, 3), (1, 1), (3, 0), (2, 2)])
def test_rolling_time_window_rows_is_the_tiles_polars(seed, span, period, src, dst) -> None:
    """Each shape the rolling-by-time tile declares, run by polars over rows
    sorted by key and time with many equal times (span 30) or few, against
    the golden with the operator the shape selects."""
    from dau_core.registry import contributed_tiles

    rows = _quad_rows(seed, span=span)
    names = {"value": _FIELDS[src], "time": "f2", "partition": "f0"}
    for shape in contributed_tiles()["rolling-by-time"].expressions:
        text = shape.text
        for placeholder, column in names.items():
            text = text.replace(f'"{placeholder}"', f'"{column}"')
        expression = shape.model_copy(update={"expression": text}).evaluate(period=period)
        operator = shape.config["cfg_op"]
        assert isinstance(operator, str)
        op = TimeWindowOp[operator]
        assert _time_window(rows, src=src, dst=dst, op=op, period=period) == _through_polars(rows, dst, expression), shape.text


def test_rolling_time_window_rows_shares_a_window_across_equal_times() -> None:
    rows = [(1, 1, 0, 0), (1, 2, 1, 0), (1, 4, 1, 0), (1, 8, 3, 0), (2, 32, 3, 0), (2, 64, 3, 0)]
    assert [row[3] for row in _time_window(rows, src=1, dst=3, op=TimeWindowOp.SUM, period=2)] == [1, 7, 7, 8, 96, 96]
    assert [row[3] for row in _time_window(rows, src=1, dst=3, op=TimeWindowOp.COUNT, period=2)] == [1, 3, 3, 1, 2, 2]


def test_rolling_time_window_rows_refuses_what_the_core_reports() -> None:
    with pytest.raises(ValueError, match="reports CONFIG"):
        _time_window([], src=1, dst=3, op=TimeWindowOp.SUM, period=0)
    with pytest.raises(ValueError, match="reports CONFIG"):
        _time_window([], src=1, dst=3, op=TimeWindowOp.SUM, period=INT32_MAX + 1)
    with pytest.raises(ValueError, match="reports TIME_ORDER"):
        _time_window([(1, 0, 5, 0), (1, 0, 4, 0)], src=1, dst=3, op=TimeWindowOp.SUM, period=2)
    # a key that comes back is a new partition, so its earlier time is not a step back
    assert len(_time_window([(1, 0, 5, 0), (2, 0, 4, 0), (1, 0, 3, 0)], src=1, dst=3, op=TimeWindowOp.SUM, period=2)) == 3
    ties = [(1, 0, 5, 0)] * 3
    assert _time_window(ties, src=1, dst=3, op=TimeWindowOp.COUNT, period=1, depth=3)[0][3] == 3
    with pytest.raises(ValueError, match="reports CAPACITY"):
        _time_window(ties, src=1, dst=3, op=TimeWindowOp.COUNT, period=1, depth=2)
    with pytest.raises(ValueError, match="reports RANGE"):
        _time_window([(1, INT32_MAX, 0, 0), (1, 1, 1, 0)], src=1, dst=3, op=TimeWindowOp.SUM, period=2)
    edge = [(1, INT32_MAX, 0, 0), (1, INT32_MIN, 1, 0), (1, INT32_MIN, 3, 0)]
    assert [row[3] for row in _time_window(edge, src=1, dst=3, op=TimeWindowOp.SUM, period=2)] == [INT32_MAX, -1, INT32_MIN]
    with pytest.raises(ValueError, match="DEPTH must be positive"):
        _time_window([], src=1, dst=3, op=TimeWindowOp.SUM, period=1, depth=0)
    with pytest.raises(ValueError, match="four fields"):
        rolling_time_window_rows([], cfg_src_field=1, cfg_time_field=4, cfg_dst_field=3, cfg_op=TimeWindowOp.SUM, cfg_period=1, DEPTH=2)


def test_rolling_time_window_rows_defaults_depth_to_the_cores_default() -> None:
    """A tile fixes no DEPTH, so a compiler calls the golden without one and
    places the core's default build."""
    import inspect

    from dau_core.registry import core

    default = inspect.signature(rolling_time_window_rows).parameters["DEPTH"].default
    assert default == core("rolling-time-window").parameters["DEPTH"].default


def _tile_shapes(name: str, columns: dict[str, str], **arguments: int):
    """Each shape the tile declares, over the frame's columns and with the
    tile's arguments, with the config it selects."""
    from dau_core.registry import contributed_tiles

    for shape in contributed_tiles()[name].expressions:
        text = shape.text
        for placeholder, column in columns.items():
            text = text.replace(f'"{placeholder}"', f'"{column}"')
        yield shape, shape.model_copy(update={"expression": text}).evaluate(**arguments)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("values", [2, 5, None])
@pytest.mark.parametrize(("src", "dst"), [(1, 3), (1, 1), (2, 0), (3, 2)])
def test_run_ids_are_the_tiles_polars(seed, values, src, dst) -> None:
    """The runs tile's shapes against the RUN_ID scan, on rows where runs of
    equal values are common (values drawn from 2 or 5) or rare."""
    rows = _quad_rows(seed, values=values)
    scanned = partition_scan_rows(rows, cfg_src_field=src, cfg_dst_field=dst, cfg_op=ScanOp.RUN_ID, cfg_threshold=0, cfg_fill=0)
    for shape, expression in _tile_shapes("runs", {"value": _FIELDS[src], "partition": "f0"}):
        assert shape.config["cfg_op"] == "RUN_ID"
        assert _through_polars(rows, dst, expression) == scanned, shape.text


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("values", [2, 5, None])
@pytest.mark.parametrize("src", range(4))
def test_partition_skip_rows_drops_repeats_as_the_tiles_polars(seed, values, src) -> None:
    rows = _quad_rows(seed, values=values)
    kept = partition_skip_rows(rows, cfg_op=SkipOp.REPEAT, cfg_src_field=src, cfg_count=0)
    for _shape, expression in _tile_shapes("skip-repeats", {"value": _FIELDS[src], "partition": "f0"}):
        assert kept == [tuple(row) for row in _frame(rows).filter(expression).iter_rows()]


def test_partition_skip_rows_keeps_a_repeat_across_a_key_change_and_reads_no_count_for_repeats() -> None:
    rows = [(1, 5, 0, 0), (1, 5, 0, 0), (2, 5, 0, 0), (2, 6, 0, 0), (2, 6, 0, 0), (1, 6, 0, 0)]
    assert partition_skip_rows(rows, cfg_op=SkipOp.REPEAT, cfg_src_field=1, cfg_count=INT32_MAX) == [rows[0], rows[2], rows[3], rows[5]]


def test_partition_skip_rows_refuses_an_unknown_operation_and_a_fifth_field() -> None:
    with pytest.raises(ValueError, match="is not a valid SkipOp"):
        partition_skip_rows([], cfg_op=2, cfg_src_field=0, cfg_count=0)
    with pytest.raises(ValueError, match="four fields"):
        partition_skip_rows([], cfg_op=SkipOp.REPEAT, cfg_src_field=4, cfg_count=0)


def test_run_ids_compare_the_exact_difference() -> None:
    """A change from INT32_MIN to INT32_MAX, a difference past int32, starts
    a new run like any other."""
    rows = [(1, value, 0, 0) for value in (INT32_MIN, INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN)]
    out = partition_scan_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=ScanOp.RUN_ID, cfg_threshold=0, cfg_fill=0)
    assert [row[2] for row in out] == [0, 1, 1, 2, 2]


def _short_partitions(seed: int, rows: int = 400, *, values: int) -> list[tuple[int, int, int, int]]:
    """Rows in partitions of 1 to 5 rows, field 1 drawn from ``values``
    values centered on 0, so a partition of one row, equal neighbors and a
    first or last row compared against 0 are all common."""
    rng = np.random.default_rng(seed)
    key = np.repeat(np.arange(rows), rng.integers(1, 6, rows))[:rows]
    value = rng.integers(-(values // 2), values - values // 2, rows)
    return [(int(k), int(v), int(t), int(a)) for k, v, t, a in zip(key, value, rng.integers(0, 100, rows), rng.integers(-1000, 1000, rows))]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("values", [3, 7, None])
@pytest.mark.parametrize(("src", "dst"), [(1, 3), (1, 1), (2, 0), (3, 2)])
def test_local_peaks_are_the_tiles_polars(seed, values, src, dst) -> None:
    """The peaks tile's shapes against the golden with the operator each
    selects, on short partitions with field 1 from a few values around 0,
    and on long ones."""
    rows = _quad_rows(seed) if values is None else _short_partitions(seed, values=values)
    for shape, expression in _tile_shapes("peaks", {"value": _FIELDS[src], "partition": "f0"}):
        operator = shape.config["cfg_op"]
        assert isinstance(operator, str)
        peaks = local_peak_rows(rows, cfg_src_field=src, cfg_dst_field=dst, cfg_op=PeakOp[operator])
        assert peaks == _through_polars(rows, dst, expression), shape.text


def test_local_peaks_compare_a_partitions_ends_against_zero() -> None:
    rows = [(1, 5, 0, 0), (2, -5, 0, 0), (3, 0, 0, 0), (4, 3, 0, 0), (4, 1, 0, 0), (4, 1, 0, 0), (4, 2, 0, 0), (5, -2, 0, 0), (5, -2, 0, 0)]
    peaks = {op: [row[3] for row in local_peak_rows(rows, cfg_src_field=1, cfg_dst_field=3, cfg_op=op)] for op in PeakOp}
    assert peaks[PeakOp.MAX] == [1, 0, 0, 1, 0, 0, 1, 0, 0]
    assert peaks[PeakOp.MIN] == [0, 1, 0, 0, 0, 0, 0, 0, 0]


def test_local_peaks_compare_values_at_the_int32_bounds() -> None:
    rows = [(1, value, 0, 0) for value in (INT32_MIN, INT32_MAX, INT32_MIN, INT32_MIN, INT32_MAX)]
    assert [row[2] for row in local_peak_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=PeakOp.MAX)] == [0, 1, 0, 0, 1]
    assert [row[2] for row in local_peak_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=PeakOp.MIN)] == [1, 0, 0, 0, 0]


def test_local_peak_rows_refuses_an_unknown_operation_and_a_fifth_field() -> None:
    with pytest.raises(ValueError, match="is not a valid PeakOp"):
        local_peak_rows([], cfg_src_field=1, cfg_dst_field=2, cfg_op=2)
    with pytest.raises(ValueError, match="four fields"):
        local_peak_rows([], cfg_src_field=4, cfg_dst_field=2, cfg_op=PeakOp.MAX)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("lag", [1, 2, 5, 64])
@pytest.mark.parametrize(("src", "dst", "fill"), [(1, 3, 0), (1, 1, -7), (2, 0, INT32_MIN), (3, 2, INT32_MAX)])
def test_partition_lag_rows_is_the_tiles_polars(seed, lag, src, dst, fill) -> None:
    """Each shape of the lag tile, run by polars with its nulls filled, against
    the golden with the operator the shape selects, on long partitions and on
    partitions shorter than the lag."""
    for rows in (_quad_rows(seed), _quad_rows(seed, keys=60)):
        for shape, expression in _tile_shapes("lag", {"value": _FIELDS[src], "partition": "f0"}, n=lag):
            operator = shape.config["cfg_op"]
            assert isinstance(operator, str)
            lagged = partition_lag_rows(rows, cfg_src_field=src, cfg_dst_field=dst, cfg_op=LagOp[operator], cfg_fill=fill, LAG=lag)
            assert lagged == _through_polars(rows, dst, expression.fill_null(fill)), shape.text


def test_partition_lag_rows_restarts_on_a_later_run_of_the_same_key() -> None:
    rows = [(1, 5, 0, 0), (1, 6, 0, 0), (1, 9, 0, 0), (2, 1, 0, 0), (1, 7, 0, 0), (1, 8, 0, 0), (1, 20, 0, 0)]
    out = partition_lag_rows(rows, cfg_src_field=1, cfg_dst_field=2, cfg_op=LagOp.DIFF, cfg_fill=-1, LAG=2)
    assert [row[2] for row in out] == [-1, -1, 4, -1, -1, -1, 13]


def test_partition_lag_rows_refuses_a_difference_outside_int32_but_not_one_on_its_bounds() -> None:
    edge = [(1, value, 0, 0) for value in (-1, 0, INT32_MAX - 1, INT32_MIN)]
    out = partition_lag_rows(edge, cfg_src_field=1, cfg_dst_field=2, cfg_op=LagOp.DIFF, cfg_fill=0, LAG=2)
    assert [row[2] for row in out] == [0, 0, INT32_MAX, INT32_MIN]
    with pytest.raises(ValueError, match="does not fit the int32 field"):
        partition_lag_rows(
            [(1, -2, 0, 0), (1, 0, 0, 0), (1, INT32_MAX, 0, 0)], cfg_src_field=1, cfg_dst_field=2, cfg_op=LagOp.DIFF, cfg_fill=0, LAG=2
        )


def test_partition_lag_rows_refuses_what_the_core_cannot_take() -> None:
    with pytest.raises(ValueError, match="is not a valid LagOp"):
        partition_lag_rows([], cfg_src_field=1, cfg_dst_field=2, cfg_op=2, cfg_fill=0, LAG=2)
    with pytest.raises(ValueError, match="cfg_fill .* is not an int32"):
        partition_lag_rows([], cfg_src_field=1, cfg_dst_field=2, cfg_op=LagOp.SHIFT, cfg_fill=INT32_MAX + 1, LAG=2)
    with pytest.raises(ValueError, match="LAG must be positive"):
        partition_lag_rows([], cfg_src_field=1, cfg_dst_field=2, cfg_op=LagOp.SHIFT, cfg_fill=0, LAG=0)
    with pytest.raises(ValueError, match="four fields"):
        partition_lag_rows([], cfg_src_field=4, cfg_dst_field=2, cfg_op=LagOp.SHIFT, cfg_fill=0, LAG=2)
