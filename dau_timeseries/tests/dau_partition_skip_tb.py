"""The cocotb bench for ``partition-skip``: the forwarded rows against the
golden for a range of counts and for dropped repeats of each field, under
backpressure on both sides, plus output_last on the last forwarded row, the
empty-batch close-out, batch reuse, the torn-row error and the declared
rate."""

from __future__ import annotations

import random

import cocotb
from cocotb.triggers import RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_timeseries.temporal import RowStageErrorCode, SkipOp, partition_skip_rows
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
    status_fires_once,
    unpack_rows,
)

# the rate probe reads the core's declared ingest from the registry
load_config(["+dau-timeseries=cores"])

# (key, ...): partitions of 6, 1, 3 and 9 rows, the fields telling rows apart
_ROWS = [(key, index, -index, key * index) for key, length in ((2, 6), (4, 1), (6, 3), (8, 9)) for index in range(length)]


# (key, value, ...): runs of repeated values in fields 1 and 2, a repeat
# across a key change that must be kept, a partition of one row and a
# partition that is one run
_REPEATS = [
    (1, 5, 0, 0),
    (1, 5, 0, 1),
    (1, 6, 0, 2),
    (1, 6, 1, 3),
    (1, 5, 1, 4),
    (2, 5, 1, 5),
    (2, 5, 2, 6),
    (3, 7, 7, 7),
    (4, 9, 9, 0),
    (4, 9, 9, 0),
    (4, 9, 9, 0),
]


def _config(count: int, op: int = SkipOp.FIRST, src: int = 0) -> dict[str, int]:
    return {"cfg_op": op, "cfg_src_field": src, "cfg_count": count}


def _golden(rows, count: int, op: int = SkipOp.FIRST, src: int = 0):
    return partition_skip_rows(rows, **_config(count, op, src))


def _repeats(src: int) -> dict[str, int]:
    # a count that FIRST would drop everything with: REPEAT must not read it
    return _config(INT32_MAX, SkipOp.REPEAT, src)


@cocotb.test()
async def every_count_matches_golden(dut):
    await start(dut, _config(0))
    for count in (0, 1, 2, 3, 5, 8, -1, INT32_MIN):
        assert await run(dut, _ROWS, _config(count)) == _golden(_ROWS, count), count


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config(0))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1))):
        for count in (0, 2, 4):
            out = await run(dut, _ROWS, _config(count), ready_pattern=ready, valid_pattern=valid)
            assert out == _golden(_ROWS, count), (count, ready, valid)


@cocotb.test()
async def last_rides_the_final_forwarded_row(dut):
    """The trailing partition drops whole; output_last still lands on the
    last row forwarded (run checks it closes the batch). And when the final
    row is itself forwarded, right behind another."""
    await start(dut, _config(0))
    rows = [*_ROWS, (9, 1, 1, 1), (9, 2, 2, 2)]
    assert await run(dut, rows, _config(4)) == _golden(rows, 4)
    assert await run(dut, _ROWS, _config(4)) == _golden(_ROWS, 4)


@cocotb.test()
async def a_batch_that_forwards_nothing_closes_out_once(dut):
    await start(dut, _config(0))
    for count in (9, INT32_MAX):
        assert _golden(_ROWS, count) == []
        assert await run(dut, _ROWS, _config(count), expect_close_out=True) == []
        await status_fires_once(dut)
    assert await run(dut, _ROWS, _config(1)) == _golden(_ROWS, 1)


@cocotb.test()
async def a_second_batch_starts_fresh_on_the_same_key(dut):
    await start(dut, _config(0))
    batch = [(7, index, 0, 0) for index in range(5)]
    for _ in range(2):
        assert await run(dut, batch, _config(3)) == _golden(batch, 3)


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, _config(0))
    drive_config(dut, _config(2))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _repeats(1))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _golden(_ROWS, 2)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, _config(0))
    drive_config(dut, _config(1))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)[:-1]))
    await expect_error(dut, RowStageErrorCode.STREAM)
    await send
    await assert_quiet(dut)
    assert await run(dut, _ROWS, _config(2)) == _golden(_ROWS, 2)


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config(0))
    rng = random.Random(0x5C1F)
    for trial in range(60):
        rows = [
            (key, rng.randint(-99, 99), index, 0)
            for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 4)))
            for index in range(rng.randint(1, 8))
        ]
        count = rng.randint(-2, 9)
        expected = _golden(rows, count)
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _config(count), ready_pattern=ready, valid_pattern=valid, expect_close_out=not expected)
        assert out == expected, f"trial {trial}"


@cocotb.test()
async def repeats_of_every_field_match_golden(dut):
    await start(dut, _config(0))
    for src in range(4):
        for rows in (_REPEATS, _ROWS):
            assert await run(dut, rows, _repeats(src)) == partition_skip_rows(rows, **_repeats(src)), src


@cocotb.test()
async def dropped_repeats_at_the_end_leave_last_on_the_final_forwarded_row(dut):
    """The batch ends in a run of repeats: output_last is set on the run's
    first row, the last one forwarded."""
    await start(dut, _config(0))
    rows = [*_REPEATS, (4, 3, 0, 0), (4, 3, 1, 1), (4, 3, 2, 2)]
    assert await run(dut, rows, _repeats(1)) == partition_skip_rows(rows, **_repeats(1))
    assert await run(dut, [(6, 1, 0, 0)], _repeats(1)) == [(6, 1, 0, 0)]
    assert await run(dut, [(6, 1, 0, 0)] * 5, _repeats(1)) == [(6, 1, 0, 0)]


@cocotb.test()
async def repeats_under_backpressure_on_both_sides(dut):
    await start(dut, _config(0))
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1))):
        out = await run(dut, _REPEATS, _repeats(1), ready_pattern=ready, valid_pattern=valid)
        assert out == partition_skip_rows(_REPEATS, **_repeats(1)), (ready, valid)


@cocotb.test()
async def a_second_batch_keeps_its_first_row_on_the_same_key_and_value(dut):
    """No reset between batches: the second opens on the key and value the
    first closed on, and its first row is still a partition's first."""
    await start(dut, _config(0))
    batch = [(7, 4, 0, 0), (7, 4, 1, 0)]
    for _ in range(2):
        assert await run(dut, batch, _repeats(1)) == [(7, 4, 0, 0)]
    assert await run(dut, batch, _config(1)) == [(7, 4, 1, 0)]


@cocotb.test()
async def random_repeats_match_golden(dut):
    await start(dut, _config(0))
    rng = random.Random(0x2E9E)
    for trial in range(60):
        rows = [
            (key, rng.choice((INT32_MIN, INT32_MAX, 0, 1)), rng.randint(0, 2), index)
            for key in sorted(rng.sample(range(-50, 50), rng.randint(1, 4)))
            for index in range(rng.randint(1, 8))
        ]
        src = rng.randrange(4)
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _repeats(src), ready_pattern=ready, valid_pattern=valid)
        assert out == partition_skip_rows(rows, **_repeats(src)), f"trial {trial}"


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, _config(0))
    drive_config(dut, _config(3))
    words = pack_rows([(index // 64, index, -index, index) for index in range(256)])
    await assert_sustained_ingest(dut, "partition-skip", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2)
