"""The cocotb bench for ``rolling-window``: every row against the golden, for
each operation, under backpressure on both sides, plus the partial windows at
a partition start, batch reuse, the three error close-outs and the declared
rate."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.triggers import RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_timeseries.temporal import RollingOp, RowStageErrorCode, rolling_window_rows
from dau_timeseries.tests.row_stage_tb import (
    INT32_MAX,
    INT32_MIN,
    assert_quiet,
    collect,
    drive_config,
    expect_error,
    pack_rows,
    run,
    send_words,
    start,
    unpack_rows,
)

# the rate probe reads the core's declared ingest from the registry
load_config(["+dau-timeseries=cores"])

WINDOW = int(os.environ.get("DAU_ROLLING_WINDOW", "4"))

# (key, field1, field2, field3): partitions contiguous, as the host stages
# them, sized to the window: one that slides, one shorter than the window,
# one that slides twice as far
_RNG = random.Random(WINDOW)
_ROWS = [
    (key, _RNG.randint(-100, 100), index, -index)
    for key, length in ((7, WINDOW + 5), (9, WINDOW - 1), (11, 2 * WINDOW + 1))
    for index in range(length)
]


def _config(src: int, dst: int, op: int) -> dict[str, int]:
    return {"cfg_src_field": src, "cfg_dst_field": dst, "cfg_op": op}


def _golden(rows, src: int, dst: int, op: int):
    return rolling_window_rows(rows, **_config(src, dst, op), WINDOW=WINDOW)


@cocotb.test()
async def every_operation_matches_golden(dut):
    await start(dut, _config(0, 0, 0))
    for op in RollingOp:
        for src, dst in ((1, 2), (1, 1), (3, 0), (2, 3)):
            assert await run(dut, _ROWS, _config(src, dst, op)) == _golden(_ROWS, src, dst, op), (op, src, dst)


@cocotb.test()
async def sums_reaching_the_int32_bounds_are_exact(dut):
    """Partial sums run wider than int32, so a window whose sub-sums leave
    int32 but whose total is back inside is written exactly, and a total of
    exactly INT32_MAX or INT32_MIN is not an error."""
    await start(dut, _config(0, 0, 0))
    rows = [(1, INT32_MAX, 0, 0), (1, INT32_MIN, 0, 0)] * WINDOW
    rows += [(2, INT32_MAX, 0, 0), (3, INT32_MIN, 0, 0), (4, INT32_MIN + 1, 0, 0), (4, -1, 0, 0)]
    for op in RollingOp:
        assert await run(dut, rows, _config(1, 2, op)) == _golden(rows, 1, 2, op), op


@cocotb.test()
async def a_sum_outside_int32_drains_the_batch_then_reports_range(dut):
    await start(dut, _config(0, 0, 0))
    rows = [(1, 5, 0, 0)] * (WINDOW + 2) + [(2, INT32_MAX, 0, 0), (2, 1, 0, 0)] + [(3, 1, 0, 0)] * WINDOW
    try:
        _golden(rows, 1, 2, RollingOp.SUM)
        raise AssertionError("the golden must refuse a sum outside int32")
    except ValueError:
        pass
    drive_config(dut, _config(1, 2, RollingOp.SUM))
    send = cocotb.start_soon(send_words(dut, pack_rows(rows)))
    await expect_error(dut, RowStageErrorCode.RANGE)
    await send
    await assert_quiet(dut)
    # the extremes of the same rows are fine, and the core is ready for them
    assert await run(dut, rows, _config(1, 2, RollingOp.MAX)) == _golden(rows, 1, 2, RollingOp.MAX)


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config(0, 0, 0))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1))):
        for op in RollingOp:
            out = await run(dut, _ROWS, _config(1, 3, op), ready_pattern=ready, valid_pattern=valid)
            assert out == _golden(_ROWS, 1, 3, op), (op, ready, valid)


@cocotb.test()
async def a_new_partition_starts_a_fresh_window(dut):
    """A key change is a window boundary: the next partition never sees the
    previous partition's values, however extreme."""
    await start(dut, _config(0, 0, 0))
    rows = [(1, 10**6, 0, 0)] * WINDOW + [(2, -3, 0, 0)] * WINDOW
    for op in RollingOp:
        out = await run(dut, rows, _config(1, 2, op))
        assert out == _golden(rows, 1, 2, op)
        expected = [-3 * (index + 1) for index in range(WINDOW)] if op is RollingOp.SUM else [-3] * WINDOW
        assert [row[2] for row in out if row[0] == 2] == expected


@cocotb.test()
async def a_single_row_batch_is_its_own_window(dut):
    await start(dut, _config(0, 0, 0))
    for op in RollingOp:
        assert await run(dut, [(5, -7, 1, 2)], _config(1, 3, op)) == [(5, -7, 1, -7)]


@cocotb.test()
async def a_second_batch_starts_fresh_on_the_same_key(dut):
    """No reset between batches: the second opens on the key the first closed
    on, and must start its window again rather than continue the first."""
    await start(dut, _config(0, 0, 0))
    batch = [(7, value, value, 0) for value in range(1, WINDOW + 2)]
    for op in RollingOp:
        for _ in range(2):
            assert await run(dut, batch, _config(1, 2, op)) == _golden(batch, 1, 2, op)


@cocotb.test()
async def configuration_latches_per_batch(dut):
    """Changing the config ports mid-batch changes nothing until the next
    batch's first row."""
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, RollingOp.MAX))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _config(3, 0, RollingOp.SUM))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _golden(_ROWS, 1, 2, RollingOp.MAX)


@cocotb.test()
async def an_unknown_operation_drains_the_batch_then_reports_config(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, 3))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    await expect_error(dut, RowStageErrorCode.CONFIG)
    await send
    await assert_quiet(dut)
    assert await run(dut, _ROWS, _config(1, 2, RollingOp.SUM)) == _golden(_ROWS, 1, 2, RollingOp.SUM)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, RollingOp.SUM))
    # a batch's rows, then a lone first word carrying input_last
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)[:-1]))
    await expect_error(dut, RowStageErrorCode.STREAM)
    await send
    await assert_quiet(dut)
    assert await run(dut, _ROWS, _config(1, 2, RollingOp.MAX)) == _golden(_ROWS, 1, 2, RollingOp.MAX)


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config(0, 0, 0))
    rng = random.Random(0x5EED + WINDOW)
    for trial in range(40):
        rows = []
        for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 4))):
            for _ in range(rng.randint(1, 3 * WINDOW)):
                a, b, c = (rng.choice((INT32_MIN, INT32_MAX, 0, -1)) if rng.random() < 0.05 else rng.randint(-1000, 1000) for _ in range(3))
                rows.append((key, a, b, c))
        src, dst = rng.randrange(4), rng.randrange(4)
        # a sum over the int32 extremes would leave int32: that case has its own test
        extreme = any(abs(row[src]) > 1000 for row in rows)
        op = rng.choice((RollingOp.MIN, RollingOp.MAX)) if extreme else rng.choice(list(RollingOp))
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _config(src, dst, op), ready_pattern=ready, valid_pattern=valid)
        assert out == _golden(rows, src, dst, op), f"trial {trial}"


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, RollingOp.SUM))
    words = pack_rows([(index // 64, index, -index, index) for index in range(256)])
    await assert_sustained_ingest(
        dut, "rolling-window", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2, params={"WINDOW": WINDOW}
    )
