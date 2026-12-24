"""The cocotb bench for ``rolling-time-window``: every row against the golden,
for both operations over a range of periods, under backpressure on both
sides, plus runs of equal times, windows at and past DEPTH, batch reuse, the
error close-outs and the declared rate. The bench reads DEPTH from
``DAU_TIME_WINDOW_DEPTH`` so its golden matches the elaborated DUT."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.triggers import RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_timeseries.temporal import RowStageErrorCode, TimeWindowOp, rolling_time_window_rows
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

DEPTH = int(os.environ.get("DAU_TIME_WINDOW_DEPTH", "16"))

# (key, value, time, aux): partitions contiguous and in time order, as the
# host stages them, with runs of equal times, a partition of one row and a
# key that comes back later
_ROWS = [
    (3, 5, 0, 1),
    (3, -2, 1, 2),
    (3, 7, 1, 3),
    (3, 4, 2, 4),
    (3, 9, 6, 5),
    (3, 1, 7, 6),
    (5, 17, 4, -1),
    (8, 10, -3, 0),
    (8, -6, -3, 0),
    (8, 2, -3, 0),
    (8, 8, 9, 0),
    (3, 11, 2, 0),
    (3, 12, 30, 0),
]

# rows two time steps apart: at a period of 3 no window passes two rows, so
# these fit every DEPTH
_SPREAD = [(key, 3 * index - 7, 2 * index, index) for key in (1, 4) for index in range(6)]


def _config(src: int, time: int, dst: int, op: int, period: int) -> dict[str, int]:
    return {"cfg_src_field": src, "cfg_time_field": time, "cfg_dst_field": dst, "cfg_op": op, "cfg_period": period}


def _expected(rows, config) -> tuple[list, RowStageErrorCode | None]:
    """The golden's rows, or the error it names where the core reports one."""
    try:
        return rolling_time_window_rows(rows, **config, DEPTH=DEPTH), None
    except ValueError as refusal:
        return [], RowStageErrorCode[str(refusal).rsplit("the core reports ", 1)[1]]


async def _check(dut, rows, config, *, ready=(1,), valid=(1,)) -> None:
    expected, code = _expected(rows, config)
    if code is None:
        assert await run(dut, rows, config, ready_pattern=ready, valid_pattern=valid) == expected, config
        return
    drive_config(dut, config)
    send = cocotb.start_soon(send_words(dut, pack_rows(rows), valid_pattern=valid))
    await expect_error(dut, code)
    await send
    await assert_quiet(dut)


@cocotb.test()
async def every_operation_matches_golden(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    for op in TimeWindowOp:
        for period in (1, 2, 3, 8, INT32_MAX):
            for src, time, dst in ((1, 2, 3), (1, 2, 1), (3, 2, 0), (2, 2, 2)):
                await _check(dut, _ROWS, _config(src, time, dst, op, period))


@cocotb.test()
async def equal_times_share_one_window(dut):
    """A run of equal times leaves together, each row with the window that
    includes the rows after it, whether a later time, a new key or the
    batch's end closes the run."""
    await start(dut, _config(0, 0, 0, 0, 1))
    run_length = min(DEPTH, 5)
    rows = [(1, value, 7, 0) for value in range(1, run_length + 1)]
    rows += [(1, 100, 8, 0)] + [(2, value, 8, 0) for value in range(run_length)]
    for op in TimeWindowOp:
        for period in (1, 2):
            await _check(dut, rows, _config(1, 2, 3, op, period))


@cocotb.test()
async def a_window_of_depth_rows_fits_and_one_more_is_capacity(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    full = [(4, index, index, 0) for index in range(DEPTH)]
    assert _expected(full, _config(1, 2, 3, TimeWindowOp.COUNT, DEPTH))[0][-1][3] == DEPTH
    for rows in (full, [*full[:-1], (4, 99, DEPTH - 2, 0)]):
        await _check(dut, rows, _config(1, 2, 3, TimeWindowOp.COUNT, DEPTH))
    for over in ([*full, (4, 99, DEPTH - 1, 0)], [*full, (4, 99, DEPTH, 0)]):
        assert _expected(over, _config(1, 2, 3, TimeWindowOp.SUM, DEPTH + 1))[1] is RowStageErrorCode.CAPACITY
        await _check(dut, over, _config(1, 2, 3, TimeWindowOp.SUM, DEPTH + 1))
    # the same rows with a shorter period evict and fit
    await _check(dut, [*full, (4, 99, DEPTH, 0)], _config(1, 2, 3, TimeWindowOp.SUM, DEPTH))
    await _check(dut, _ROWS, _config(1, 2, 3, TimeWindowOp.SUM, 2))


@cocotb.test()
async def times_and_sums_at_the_int32_bounds(dut):
    """Time differences are exact past int32, and sums that reach the int32
    bounds exactly are written, not refused."""
    await start(dut, _config(0, 0, 0, 0, 1))
    times = [(1, 1, INT32_MIN, 0), (1, 2, -1, 0), (1, 3, 0, 0), (1, 4, INT32_MAX, 0)]
    for period in (1, INT32_MAX):
        for op in TimeWindowOp:
            await _check(dut, times, _config(1, 2, 3, op, period))
    sums = [(2, INT32_MAX - 1, 0, 0), (2, 1, 1, 0), (5, INT32_MIN + 1, 0, 0), (5, -1, 0, 0)]
    await _check(dut, sums, _config(1, 2, 3, TimeWindowOp.SUM, 4))


@cocotb.test()
async def a_sum_outside_int32_drains_the_batch_then_reports_range(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    for rows in (
        [(1, 3, 0, 0), (2, INT32_MAX, 0, 0), (2, 1, 1, 0), (2, 5, 2, 0), (3, 1, 0, 0)],
        [(1, INT32_MIN, 0, 0), (1, -1, 0, 0)],
    ):
        assert _expected(rows, _config(1, 2, 3, TimeWindowOp.SUM, 4))[1] is RowStageErrorCode.RANGE
        await _check(dut, rows, _config(1, 2, 3, TimeWindowOp.SUM, 4))
        await _check(dut, rows, _config(1, 2, 3, TimeWindowOp.COUNT, 4))


@cocotb.test()
async def a_time_running_backwards_reports_time_order(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    for rows in ([(1, 1, 5, 0), (1, 2, 4, 0)], [(1, 1, 0, 0), (1, 2, 3, 0), (1, 3, 3, 0), (1, 4, 2, 0), (1, 5, 9, 0)]):
        assert _expected(rows, _config(1, 2, 3, TimeWindowOp.SUM, 2))[1] is RowStageErrorCode.TIME_ORDER
        await _check(dut, rows, _config(1, 2, 3, TimeWindowOp.SUM, 2))
    # an earlier time on a new key is a new partition, not a step back
    await _check(dut, [(1, 1, 5, 0), (2, 2, 4, 0)], _config(1, 2, 3, TimeWindowOp.SUM, 2))


@cocotb.test()
async def a_period_below_one_drains_the_batch_then_reports_config(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    for period in (0, -1, INT32_MIN):
        await _check(dut, _ROWS, _config(1, 2, 3, TimeWindowOp.SUM, period))
    await _check(dut, _ROWS[:1], _config(1, 2, 3, TimeWindowOp.SUM, 0))
    await _check(dut, _ROWS, _config(1, 2, 3, TimeWindowOp.SUM, 3))


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1)), ((0, 0, 0, 1), (1,))):
        for op in TimeWindowOp:
            await _check(dut, _ROWS, _config(1, 2, 3, op, 3), ready=ready, valid=valid)


@cocotb.test()
async def a_second_batch_starts_fresh_on_the_same_key(dut):
    """No reset between batches: the second opens on the key and time the
    first closed on, and must start its window from its own first row."""
    await start(dut, _config(0, 0, 0, 0, 1))
    batch = [(7, value, value // 2, 0) for value in range(1, 6)]
    for op in TimeWindowOp:
        for _ in range(2):
            await _check(dut, batch, _config(1, 2, 3, op, 3))
    await _check(dut, [(9, 4, 0, 0)], _config(1, 2, 3, TimeWindowOp.SUM, 3))
    await _check(dut, [(9, 4, 0, 0)], _config(1, 2, 3, TimeWindowOp.SUM, 3))


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    config = _config(1, 2, 3, TimeWindowOp.SUM, 3)
    drive_config(dut, config)
    send = cocotb.start_soon(send_words(dut, pack_rows(_SPREAD)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _config(3, 1, 2, TimeWindowOp.COUNT, 0))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _expected(_SPREAD, config)[0]


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    drive_config(dut, _config(1, 2, 3, TimeWindowOp.SUM, 3))
    send = cocotb.start_soon(send_words(dut, pack_rows(_SPREAD)[:-1]))
    await expect_error(dut, RowStageErrorCode.STREAM)
    await send
    await assert_quiet(dut)
    await _check(dut, _SPREAD, _config(1, 2, 3, TimeWindowOp.COUNT, 3))


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config(0, 0, 0, 0, 1))
    rng = random.Random(0x71AE)
    for trial in range(80):
        rows = []
        for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 4))):
            time = rng.randint(-100, 100)
            for _ in range(rng.randint(1, 12)):
                time += rng.choice((0, 0, 1, 2, 3, 7))
                value = rng.choice((INT32_MIN, INT32_MAX, 0, -1)) if rng.random() < 0.03 else rng.randint(-1000, 1000)
                rows.append((key, value, time, rng.randint(-5, 5)))
        if rng.random() < 0.05:
            index = rng.randrange(len(rows))
            rows[index] = (rows[index][0], rows[index][1], rows[index][2] - 50, rows[index][3])
        src, dst = rng.randrange(4), rng.randrange(4)
        op = rng.choice(list(TimeWindowOp))
        period = rng.choice((1, 2, 3, 5, 10, 40, INT32_MAX))
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        dut._log.debug("trial %d", trial)
        await _check(dut, rows, _config(src, 2, dst, op, period), ready=ready, valid=valid)


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    """Each row evicts one: one row per two cycles, well above the floor."""
    await start(dut, _config(0, 0, 0, 0, 1))
    drive_config(dut, _config(1, 2, 3, TimeWindowOp.SUM, DEPTH))
    words = pack_rows([(index // 128, index, index, -index) for index in range(256)])
    await assert_sustained_ingest(
        dut, "rolling-time-window", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2, params={"DEPTH": DEPTH}
    )


@cocotb.test()
async def runs_of_equal_times_still_meet_the_floor(dut):
    """The slowest stream found: runs of DEPTH - 1 equal times, each closed by
    one row that must wait for the run's forwarding before the next run
    evicts all of it."""
    await start(dut, _config(0, 0, 0, 0, 1))
    drive_config(dut, _config(1, 2, 3, TimeWindowOp.COUNT, 2))
    rows = []
    while len(rows) < 256:
        time = 2 * (len(rows) // DEPTH)
        rows += [(0, 1, time, 0)] * (DEPTH - 1) + [(0, 1, time + 1, 0)]
    words = pack_rows(rows[:256])
    await assert_sustained_ingest(
        dut, "rolling-time-window", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2, params={"DEPTH": DEPTH}
    )
