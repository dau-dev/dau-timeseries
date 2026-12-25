"""The cocotb bench for ``local-peak``: every row against the golden, for both
operations, under backpressure on both sides, plus a partition's ends
against 0, partitions of one row, values at the int32 bounds, batch reuse,
the torn-row error and the declared rate."""

from __future__ import annotations

import random

import cocotb
from cocotb.triggers import RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_timeseries.temporal import PeakOp, RowStageErrorCode, local_peak_rows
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

# (key, value, time, aux): partitions contiguous, as the host stages them,
# with peaks inside a partition and at its ends, equal neighbors, negative
# values, partitions of one row and a key that comes back later
_ROWS = [
    (3, 4, 0, 1),
    (3, 1, 1, 2),
    (3, 6, 2, 3),
    (3, 6, 3, 4),
    (3, 2, 4, 5),
    (3, 9, 5, 6),
    (5, 17, 6, -1),
    (6, -4, 7, 0),
    (8, -3, 8, 2),
    (8, -7, 9, 1),
    (8, -1, 10, 3),
    (8, -1, 11, 3),
    (8, -5, 12, -2),
    (9, 0, 13, 0),
    (3, 11, 14, 0),
    (3, 12, 15, 0),
]


def _config(src: int, dst: int, op: int) -> dict[str, int]:
    return {"cfg_src_field": src, "cfg_dst_field": dst, "cfg_op": op}


def _golden(rows, src: int, dst: int, op: int):
    return local_peak_rows(rows, **_config(src, dst, op))


@cocotb.test()
async def every_operation_matches_golden(dut):
    await start(dut, _config(0, 0, 0))
    for op in PeakOp:
        for src, dst in ((1, 3), (1, 1), (2, 0), (3, 2), (0, 1)):
            assert await run(dut, _ROWS, _config(src, dst, op)) == _golden(_ROWS, src, dst, op), (op, src, dst)


@cocotb.test()
async def a_partitions_ends_compare_against_zero(dut):
    """A partition of one row is a maximum above 0 and a minimum below it, a
    first or last row compares against 0 where it has no neighbor, and a
    batch's last row takes no neighbor from the batch after it."""
    await start(dut, _config(0, 0, 0))
    singles = [(key, value, 0, 0) for key, value in enumerate((5, -5, 0, 1, -1, INT32_MAX, INT32_MIN))]
    ends = [(1, 3, 0, 0), (1, 1, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (2, -2, 0, 0), (2, -1, 0, 0), (2, -2, 0, 0), (3, 0, 0, 0), (3, 0, 0, 0)]
    for op in PeakOp:
        for rows in (singles, ends, singles[:1], singles[1:2], singles[2:3], ends[:4], ends[4:7]):
            assert await run(dut, rows, _config(1, 3, op)) == _golden(rows, 1, 3, op), (op, rows)


@cocotb.test()
async def values_at_the_int32_bounds_compare_signed(dut):
    await start(dut, _config(0, 0, 0))
    rows = [(1, value, 0, 0) for value in (INT32_MIN, INT32_MAX, INT32_MIN, INT32_MIN, INT32_MAX, -1, 0, 1, 0)]
    rows += [(2, INT32_MAX, 0, 0), (2, INT32_MAX - 1, 0, 0), (2, INT32_MIN + 1, 0, 0), (2, INT32_MIN, 0, 0)]
    for op in PeakOp:
        assert await run(dut, rows, _config(1, 2, op)) == _golden(rows, 1, 2, op), op


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config(0, 0, 0))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1)), ((0, 0, 0, 1), (1,))):
        for op in PeakOp:
            for rows in (_ROWS, _ROWS[6:7]):
                out = await run(dut, rows, _config(1, 3, op), ready_pattern=ready, valid_pattern=valid)
                assert out == _golden(rows, 1, 3, op), (op, ready, valid)


@cocotb.test()
async def a_second_batch_starts_fresh_on_the_same_key(dut):
    """No reset between batches: the second opens on the key the first closed
    on, and its first row compares against 0, not the first batch's last."""
    await start(dut, _config(0, 0, 0))
    for batch in ([(7, 5, 0, 0), (7, 3, 0, 0)], [(7, 3, 0, 0), (7, 5, 0, 0)], [(7, -2, 0, 0)], [(7, 2, 0, 0)]):
        for op in PeakOp:
            for _ in range(2):
                assert await run(dut, batch, _config(1, 2, op)) == _golden(batch, 1, 2, op), (op, batch)


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, PeakOp.MAX))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _config(3, 0, PeakOp.MIN))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _golden(_ROWS, 1, 2, PeakOp.MAX)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    """The torn word arrives with a row held: the rows before the held one
    are forwarded, the held one is dropped, and the next batch starts
    fresh."""
    await start(dut, _config(0, 0, 0))
    for rows in (_ROWS, _ROWS[:1]):
        drive_config(dut, _config(1, 2, PeakOp.MAX))
        send = cocotb.start_soon(send_words(dut, pack_rows(rows)[:-1]))
        await expect_error(dut, RowStageErrorCode.STREAM)
        await send
        await assert_quiet(dut)
        assert await run(dut, _ROWS, _config(1, 2, PeakOp.MIN)) == _golden(_ROWS, 1, 2, PeakOp.MIN)


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config(0, 0, 0))
    rng = random.Random(0x9EA4)
    for trial in range(80):
        rows = []
        spread = rng.choice((1, 3, 1000))
        for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 5))):
            for _ in range(rng.choice((1, 1, 2, 3, 6))):
                value = rng.choice((INT32_MIN, INT32_MAX)) if rng.random() < 0.03 else rng.randint(-spread, spread)
                rows.append((key, value, rng.randint(-5, 5), rng.randint(-5, 5)))
        src, dst, op = rng.randrange(4), rng.randrange(4), rng.choice(list(PeakOp))
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _config(src, dst, op), ready_pattern=ready, valid_pattern=valid)
        assert out == _golden(rows, src, dst, op), f"trial {trial}"


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, PeakOp.MAX))
    words = pack_rows([(index // 64, (index * 7) % 13, -index, index) for index in range(256)])
    await assert_sustained_ingest(dut, "local-peak", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2)
