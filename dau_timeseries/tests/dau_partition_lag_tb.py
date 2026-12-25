"""The cocotb bench for ``partition-lag``: every row against the golden, for
both operations, under backpressure on both sides, plus partitions shorter
and longer than the lag, the filled first rows, differences at the int32
bounds, batch reuse, the two error close-outs and the declared rate. The
bench reads LAG from the DUT, so its golden matches the elaborated build."""

from __future__ import annotations

import random
from typing import Any

import cocotb
from cocotb.triggers import RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_timeseries.temporal import LagOp, RowStageErrorCode, partition_lag_rows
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

# the elaborated build's LAG; a handle's parameters are not typed
_TOP: Any = cocotb.top
LAG = int(_TOP.LAG.value)

_RNG = random.Random(0x1A6)
# (key, value, time, aux): partitions contiguous, as the host stages them,
# of one row, of fewer rows than the lag, of exactly the lag, one more, and
# longer, then a key that comes back later
_ROWS = [
    (key, _RNG.randint(-50, 50), index, _RNG.randint(-5, 5))
    for key, length in ((3, 1), (4, max(LAG - 1, 1)), (5, LAG), (6, LAG + 1), (8, 2 * LAG + 3), (3, LAG + 2))
    for index in range(length)
]


def _config(src: int, dst: int, op: int, fill: int = -9) -> dict[str, int]:
    return {"cfg_src_field": src, "cfg_dst_field": dst, "cfg_op": op, "cfg_fill": fill}


def _golden(rows, src: int, dst: int, op: int, fill: int = -9):
    return partition_lag_rows(rows, **_config(src, dst, op, fill), LAG=LAG)


def _ramp(key: int, values) -> list[tuple[int, int, int, int]]:
    """A partition whose rows LAG apart hold ``values`` in turn."""
    return [(key, value, index, 0) for value in values for index in range(LAG)]


@cocotb.test()
async def every_operation_matches_golden(dut):
    await start(dut, _config(0, 0, 0))
    for op in LagOp:
        for src, dst in ((1, 3), (1, 1), (2, 0), (3, 2), (0, 1)):
            assert await run(dut, _ROWS, _config(src, dst, op)) == _golden(_ROWS, src, dst, op), (op, src, dst)


@cocotb.test()
async def first_rows_take_the_fill(dut):
    await start(dut, _config(0, 0, 0))
    for op in LagOp:
        for fill in (0, INT32_MIN, INT32_MAX, 5):
            assert await run(dut, _ROWS, _config(1, 2, op, fill)) == _golden(_ROWS, 1, 2, op, fill), (op, fill)


@cocotb.test()
async def differences_at_the_int32_bounds_are_written(dut):
    """Differences that reach the int32 bounds exactly are written, and
    shifted values at the bounds pass through unchanged."""
    await start(dut, _config(0, 0, 0))
    rows = _ramp(1, (-1, INT32_MAX - 1)) + _ramp(2, (0, INT32_MIN)) + _ramp(3, (INT32_MIN, -1, 0, INT32_MAX))
    for op in LagOp:
        assert await run(dut, rows, _config(1, 2, op)) == _golden(rows, 1, 2, op), op


@cocotb.test()
async def a_difference_outside_int32_drains_the_batch_then_reports_range(dut):
    await start(dut, _config(0, 0, 0))
    for rows in (_ramp(1, (-2, INT32_MAX)), [(9, 1, 0, 0), *_ramp(2, (1, INT32_MIN, 0)), (5, 1, 0, 0)]):
        try:
            _golden(rows, 1, 2, LagOp.DIFF)
            raise AssertionError("the golden must refuse a difference outside int32")
        except ValueError:
            pass
        drive_config(dut, _config(1, 2, LagOp.DIFF))
        send = cocotb.start_soon(send_words(dut, pack_rows(rows)))
        await expect_error(dut, RowStageErrorCode.RANGE)
        await send
        await assert_quiet(dut)
        assert await run(dut, rows, _config(1, 2, LagOp.SHIFT)) == _golden(rows, 1, 2, LagOp.SHIFT)


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config(0, 0, 0))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1)), ((0, 0, 0, 1), (1,))):
        for op in LagOp:
            out = await run(dut, _ROWS, _config(2, 3, op), ready_pattern=ready, valid_pattern=valid)
            assert out == _golden(_ROWS, 2, 3, op), (op, ready, valid)


@cocotb.test()
async def a_second_batch_starts_fresh_on_the_same_key(dut):
    """No reset between batches: the second opens on the key the first closed
    on, and its first LAG rows take the fill, not the first batch's values."""
    await start(dut, _config(0, 0, 0))
    batch = [(7, 10 * index, index, 0) for index in range(LAG + 2)]
    for op in LagOp:
        for _ in range(2):
            assert await run(dut, batch, _config(1, 2, op)) == _golden(batch, 1, 2, op), op
    for _ in range(2):
        assert await run(dut, batch[:1], _config(1, 2, LagOp.SHIFT)) == _golden(batch[:1], 1, 2, LagOp.SHIFT)


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, LagOp.DIFF))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _config(3, 0, LagOp.SHIFT, 77))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _golden(_ROWS, 1, 2, LagOp.DIFF)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, LagOp.DIFF))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)[:-1]))
    await expect_error(dut, RowStageErrorCode.STREAM)
    await send
    await assert_quiet(dut)
    assert await run(dut, _ROWS, _config(1, 2, LagOp.SHIFT)) == _golden(_ROWS, 1, 2, LagOp.SHIFT)


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config(0, 0, 0))
    rng = random.Random(0x1A60)
    for trial in range(40):
        rows = []
        for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 4))):
            for index in range(rng.choice((1, 2, max(LAG - 1, 1), LAG, LAG + 1, 2 * LAG + rng.randint(0, 5)))):
                value = rng.choice((INT32_MIN, INT32_MAX, 0, -1)) if rng.random() < 0.03 else rng.randint(-1000, 1000)
                rows.append((key, value, index, rng.randint(-5, 5)))
        src, dst, fill = rng.randrange(4), rng.randrange(4), rng.randint(-9, 9)
        # a difference over the int32 extremes would leave int32: that case has its own test
        extreme = any(abs(row[src]) > 1000 for row in rows)
        op = LagOp.SHIFT if extreme else rng.choice(list(LagOp))
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _config(src, dst, op, fill), ready_pattern=ready, valid_pattern=valid)
        assert out == _golden(rows, src, dst, op, fill), f"trial {trial}"


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, _config(0, 0, 0))
    drive_config(dut, _config(1, 2, LagOp.DIFF))
    words = pack_rows([(index // 64, index, -index, index) for index in range(256)])
    await assert_sustained_ingest(
        dut, "partition-lag", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2, params={"LAG": LAG}
    )
