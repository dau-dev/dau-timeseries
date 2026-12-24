"""The cocotb bench for ``partition-scan``: every row against the golden, for
each scan, under backpressure on both sides, plus the filled first rows,
batch reuse, the three error close-outs and the declared rate."""

from __future__ import annotations

import random

import cocotb
from cocotb.triggers import RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_timeseries.temporal import RowStageErrorCode, ScanOp, partition_scan_rows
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

_RNG = random.Random(0x5CA9)
# (key, value, time, aux): partitions contiguous and in time order, as the
# host stages them; one partition of a single row, one with a counter reset
_ROWS = (
    [(3, _RNG.randint(-50, 50), 10 * index + _RNG.randint(0, 25), index) for index in range(9)]
    + [(5, 17, 4, -1)]
    + [(8, value, time, 0) for value, time in ((10, 0), (14, 3), (20, 40), (2, 41), (9, 90), (9, 91), (0, 92))]
)
# ops whose result can leave int32
_ARITHMETIC = (ScanOp.DIFF, ScanOp.CUM_SUM, ScanOp.INCREASE)


def _config(src: int, dst: int, op: int, threshold: int = 12, fill: int = -9) -> dict[str, int]:
    return {"cfg_src_field": src, "cfg_dst_field": dst, "cfg_op": op, "cfg_threshold": threshold, "cfg_fill": fill}


def _golden(rows, src: int, dst: int, op: int, threshold: int = 12, fill: int = -9):
    return partition_scan_rows(rows, **_config(src, dst, op, threshold, fill))


@cocotb.test()
async def every_scan_matches_golden(dut):
    await start(dut, _config(0, 0, 0))
    for op in ScanOp:
        for src, dst in ((1, 3), (2, 2), (1, 0), (3, 1)):
            assert await run(dut, _ROWS, _config(src, dst, op)) == _golden(_ROWS, src, dst, op), (op, src, dst)


@cocotb.test()
async def comparisons_read_the_exact_difference(dut):
    """The gap and session tests compare the exact 33-bit difference, so a
    difference past int32 still compares right, and results that reach the
    int32 bounds exactly are written, not refused."""
    await start(dut, _config(0, 0, 0))
    rows = [(1, value, 0, 0) for value in (INT32_MAX, INT32_MIN, INT32_MAX, -1, 0, INT32_MIN)]
    for op in (ScanOp.GAP, ScanOp.SESSION, ScanOp.CUM_MAX, ScanOp.CUM_MIN, ScanOp.CUM_COUNT, ScanOp.SHIFT, ScanOp.RUN_ID):
        for threshold in (0, INT32_MAX, INT32_MIN):
            assert await run(dut, rows, _config(1, 2, op, threshold)) == _golden(rows, 1, 2, op, threshold), (op, threshold)
    sums = [(2, INT32_MAX - 1, 0, 0), (2, 1, 0, 0), (5, INT32_MIN + 1, 0, 0), (5, -1, 0, 0)]
    assert await run(dut, sums, _config(1, 2, ScanOp.CUM_SUM)) == _golden(sums, 1, 2, ScanOp.CUM_SUM)
    differences = [(3, -1, 0, 0), (3, INT32_MAX - 1, 0, 0), (4, 0, 0, 0), (4, INT32_MIN, 0, 0)]
    for op in (ScanOp.DIFF, ScanOp.INCREASE):
        assert await run(dut, differences, _config(1, 2, op)) == _golden(differences, 1, 2, op), op


@cocotb.test()
async def runs_of_equal_values_number_from_zero_in_each_partition(dut):
    """A run that continues across a key change is a new run in the new
    partition, and a partition that is one run numbers every row 0."""
    await start(dut, _config(0, 0, 0))
    rows = [(1, value, 0, 0) for value in (5, 5, 6, 6, 5, 5, 5)] + [(2, value, 0, 0) for value in (5, 5, 7)] + [(3, 4, 0, 0)] * 4
    out = await run(dut, rows, _config(1, 3, ScanOp.RUN_ID))
    assert out == _golden(rows, 1, 3, ScanOp.RUN_ID)
    assert [row[3] for row in out] == [0, 0, 1, 1, 2, 2, 2, 0, 0, 1, 0, 0, 0, 0]


@cocotb.test()
async def a_result_outside_int32_drains_the_batch_then_reports_range(dut):
    await start(dut, _config(0, 0, 0))
    cases = {
        ScanOp.CUM_SUM: [(1, 3, 0, 0), (2, INT32_MAX, 0, 0), (2, 1, 0, 0), (2, 5, 0, 0), (3, 1, 0, 0)],
        ScanOp.DIFF: [(1, 3, 0, 0), (1, INT32_MIN, 0, 0), (1, 1, 0, 0)],
        ScanOp.INCREASE: [(1, -2, 0, 0), (1, INT32_MAX, 0, 0)],
    }
    for op, rows in cases.items():
        try:
            _golden(rows, 1, 2, op)
            raise AssertionError(f"the golden must refuse a {op.name} outside int32")
        except ValueError:
            pass
        drive_config(dut, _config(1, 2, op))
        send = cocotb.start_soon(send_words(dut, pack_rows(rows)))
        await expect_error(dut, RowStageErrorCode.RANGE)
        await send
        await assert_quiet(dut)
        assert await run(dut, rows, _config(1, 2, ScanOp.CUM_MAX)) == _golden(rows, 1, 2, ScanOp.CUM_MAX)


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config(0, 0, 0))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1))):
        for op in ScanOp:
            out = await run(dut, _ROWS, _config(2, 3, op), ready_pattern=ready, valid_pattern=valid)
            assert out == _golden(_ROWS, 2, 3, op), (op, ready, valid)


@cocotb.test()
async def first_rows_take_the_fill(dut):
    await start(dut, _config(0, 0, 0))
    firsts = [(key, 100 + key, key, key) for key in range(4)]
    for op in ScanOp:
        for fill in (0, INT32_MIN, 5):
            assert await run(dut, firsts, _config(1, 2, op, fill=fill)) == _golden(firsts, 1, 2, op, fill=fill), (op, fill)


@cocotb.test()
async def a_second_batch_starts_fresh_on_the_same_key(dut):
    """No reset between batches: the second opens on the key the first closed
    on, and must scan from its own first row."""
    await start(dut, _config(0, 0, 0))
    batch = [(7, value, 3 * value, 0) for value in range(1, 6)]
    for op in ScanOp:
        for _ in range(2):
            assert await run(dut, batch, _config(1, 2, op, 2)) == _golden(batch, 1, 2, op, 2), op


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, ScanOp.CUM_SUM))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _config(3, 0, ScanOp.DIFF, -5, 77))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _golden(_ROWS, 1, 2, ScanOp.CUM_SUM)


@cocotb.test()
async def an_unknown_operation_drains_the_batch_then_reports_config(dut):
    await start(dut, _config(0, 0, 0))
    for op in (len(ScanOp), 15):
        drive_config(dut, _config(1, 2, op))
        send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
        await expect_error(dut, RowStageErrorCode.CONFIG)
        await send
        await assert_quiet(dut)
    assert await run(dut, _ROWS, _config(1, 2, ScanOp.SHIFT)) == _golden(_ROWS, 1, 2, ScanOp.SHIFT)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, ScanOp.CUM_SUM))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)[:-1]))
    await expect_error(dut, RowStageErrorCode.STREAM)
    await send
    await assert_quiet(dut)
    assert await run(dut, _ROWS, _config(1, 2, ScanOp.DIFF)) == _golden(_ROWS, 1, 2, ScanOp.DIFF)


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config(0, 0, 0))
    rng = random.Random(0xD1FF)
    for trial in range(60):
        rows = []
        for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 4))):
            time = rng.randint(-100, 100)
            for _ in range(rng.randint(1, 8)):
                time += rng.randint(0, 30)
                value = rng.choice((INT32_MIN, INT32_MAX, 0, -1)) if rng.random() < 0.05 else rng.randint(-1000, 1000)
                rows.append((key, value, time, rng.randint(-5, 5)))
        src, dst, threshold, fill = rng.randrange(4), rng.randrange(4), rng.randint(-20, 40), rng.randint(-9, 9)
        # arithmetic over the int32 extremes would leave int32: that case has its own test
        extreme = any(abs(row[src]) > 1000 for row in rows)
        op = rng.choice([op for op in ScanOp if not (extreme and op in _ARITHMETIC)])
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _config(src, dst, op, threshold, fill), ready_pattern=ready, valid_pattern=valid)
        assert out == _golden(rows, src, dst, op, threshold, fill), f"trial {trial}"


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, ScanOp.DIFF))
    words = pack_rows([(index // 64, index, -index, index) for index in range(256)])
    await assert_sustained_ingest(dut, "partition-scan", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2)
