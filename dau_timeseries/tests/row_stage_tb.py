"""Shared cocotb driving for the row-stage cores: quad rows in, quad rows out,
config ports set by name."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

MASK32 = 0xFFFF_FFFF
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

Row = tuple[int, int, int, int]


def signed32(value: int) -> int:
    value &= MASK32
    return value - (1 << 32) if value >> 31 else value


def drive_config(dut, config: Mapping[str, int]) -> None:
    for name, value in config.items():
        signal = getattr(dut, name)
        signal.value = value & ((1 << len(signal)) - 1)


async def start(dut, config: Mapping[str, int]) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start(start_high=False))
    dut.rst.value = 1
    drive_config(dut, dict.fromkeys(config, 0))
    dut.input_valid.value = 0
    dut.input_data.value = 0
    dut.input_last.value = 0
    dut.output_ready.value = 0
    dut.status_ready.value = 0
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


def pack_rows(rows: Sequence[Row]) -> list[int]:
    words = []
    for field0, field1, field2, field3 in rows:
        words.append(((field1 & MASK32) << 32) | (field0 & MASK32))
        words.append(((field3 & MASK32) << 32) | (field2 & MASK32))
    return words


def unpack_rows(words: Sequence[int]) -> list[Row]:
    return [(signed32(w0), signed32(w0 >> 32), signed32(w1), signed32(w1 >> 32)) for w0, w1 in zip(words[::2], words[1::2], strict=True)]


async def send_words(dut, words: Sequence[int], *, valid_pattern: Sequence[int] = (1,)) -> None:
    index = 0
    tick = 0
    while index < len(words):
        offer = valid_pattern[tick % len(valid_pattern)] == 1
        tick += 1
        dut.input_valid.value = int(offer)
        dut.input_data.value = words[index]
        dut.input_last.value = int(index == len(words) - 1)
        await ReadOnly()
        fired = offer and int(dut.input_ready.value) == 1
        await RisingEdge(dut.clk)
        if fired:
            index += 1
    dut.input_valid.value = 0
    dut.input_last.value = 0


async def collect(dut, *, ready_pattern: Sequence[int] = (1,), expect_close_out: bool = False) -> list[int]:
    """Output words up to the one carrying output_last, or none and a clean
    close-out when ``expect_close_out``. A stalled beat must stay asserted and
    unchanged until it fires."""
    words: list[int] = []
    held = None
    dut.status_ready.value = int(expect_close_out)
    for index in range(100_000):
        ready = ready_pattern[index % len(ready_pattern)]
        dut.output_ready.value = ready
        await ReadOnly()
        valid = int(dut.output_valid.value) == 1
        beat = (int(dut.output_data.value), int(dut.output_last.value))
        status = int(dut.status_valid.value) == 1
        status_word = (int(dut.status_error.value), int(dut.status_error_code.value))
        if held is not None:
            assert valid and beat == held, "output beat changed while stalled"
        fired = ready == 1 and valid
        held = None if (fired or not valid) else beat
        await RisingEdge(dut.clk)
        if status:
            assert expect_close_out, f"unexpected status {status_word} after {len(words)} words"
            assert status_word == (0, 0), f"a batch that forwards nothing closes out clean, got {status_word}"
            assert not words, "a close-out after forwarded rows"
            dut.status_ready.value = 0
            dut.output_ready.value = 0
            return words
        if fired:
            words.append(beat[0])
            if beat[1]:
                assert not expect_close_out, "rows forwarded where none were expected"
                assert len(words) % 2 == 0, "output_last on a row's first word"
                dut.output_ready.value = 0
                await assert_quiet(dut)
                return words
    raise AssertionError(f"timed out collecting output ({len(words)} words)")


async def assert_quiet(dut, cycles: int = 8) -> None:
    """A batch that forwarded rows is silent: the downstream core closes it
    out, and nothing follows the last row."""
    dut.output_ready.value = 1
    dut.status_ready.value = 1
    for _ in range(cycles):
        await ReadOnly()
        assert int(dut.output_valid.value) == 0 and int(dut.status_valid.value) == 0, "beat after the batch completed"
        await RisingEdge(dut.clk)
    dut.output_ready.value = 0
    dut.status_ready.value = 0


async def run(
    dut,
    rows: Sequence[Row],
    config: Mapping[str, int],
    *,
    ready_pattern: Sequence[int] = (1,),
    valid_pattern: Sequence[int] = (1,),
    expect_close_out: bool = False,
) -> list[Row]:
    drive_config(dut, config)
    send = cocotb.start_soon(send_words(dut, pack_rows(rows), valid_pattern=valid_pattern))
    words = await collect(dut, ready_pattern=ready_pattern, expect_close_out=expect_close_out)
    await send
    return unpack_rows(words)


async def expect_error(dut, code: int) -> None:
    dut.output_ready.value = 1
    dut.status_ready.value = 1
    for _ in range(4096):
        await ReadOnly()
        fired = int(dut.status_valid.value) == 1
        observed = (int(dut.status_error.value), int(dut.status_error_code.value))
        await RisingEdge(dut.clk)
        if fired:
            assert observed == (1, code), f"status {observed} != (1, {code})"
            dut.status_ready.value = 0
            dut.output_ready.value = 0
            return
    raise AssertionError("timed out waiting for an error close-out")


async def status_fires_once(dut, cycles: int = 64) -> None:
    """No further status after a close-out was accepted: it is a pulse."""
    dut.status_ready.value = 1
    for _ in range(cycles):
        await ReadOnly()
        assert int(dut.status_valid.value) == 0, "the close-out fired again"
        await RisingEdge(dut.clk)
    dut.status_ready.value = 0
