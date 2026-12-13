"""Agreement with the integer goldens in ``dau_core.temporal``."""

import numpy as np
import pytest
from dau_core import temporal

from dau_timeseries import asof_backward_numpy, rolling_moments_numpy, threshold_bars_numpy, time_bars_numpy


def _stream(seed: int) -> tuple[temporal.MarketStream, np.ndarray, np.ndarray]:
    stream = temporal.generate_market_stream(seed=seed, num_symbols=6, quotes_per_symbol=40, trades_per_symbol=80)
    return stream, np.array(stream.trades, dtype=np.int64), np.array(stream.quotes, dtype=np.int64)


def _bars_as_rows(bars: dict[str, np.ndarray]) -> list[tuple[int, ...]]:
    names = ("key", "open", "high", "low", "close", "volume", "notional", "count")
    return list(zip(*(bars[name].tolist() for name in names)))


def _golden_bars_as_rows(bars: list[temporal.TemporalBar]) -> list[tuple[int, ...]]:
    return [(b.symbol_id, b.open, b.high, b.low, b.close, b.volume, b.dollar, b.count) for b in bars]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("tolerance", [None, 2])
def test_asof_backward(seed, tolerance):
    stream, trades, quotes = _stream(seed)
    golden = temporal.asof_backward(stream.trades, stream.quotes, tolerance=tolerance)
    index = asof_backward_numpy(trades[:, 0], trades[:, 1], quotes[:, 0], quotes[:, 1], tolerance=tolerance)
    ours = [None if i < 0 else (*trades[row].tolist(), *quotes[i, 2:].tolist()) for row, i in enumerate(index.tolist())]
    assert ours == golden


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("width", [3, 10])
def test_time_bars(seed, width):
    stream, _, _ = _stream(seed)
    rows = temporal.matched_rows(temporal.asof_backward(stream.trades, stream.quotes))
    market = np.array(rows, dtype=np.int64)
    bars = time_bars_numpy(market[:, 0], market[:, 1], market[:, 2], market[:, 3], width=width)
    golden = temporal.time_bars(rows, bar_width=width)
    assert _bars_as_rows(bars) == _golden_bars_as_rows(golden)
    assert bars["bar"].tolist() == [b.open_time // width * width for b in golden]


@pytest.mark.parametrize("seed", range(4))
def test_volume_bars_without_overshoot(seed):
    """The golden resets the running total when a bar closes and this module does not;
    with every size dividing the threshold no bar overshoots and the two agree."""
    stream, _, _ = _stream(seed)
    rows = [(*row[:3], 100, *row[4:]) for row in temporal.matched_rows(temporal.asof_backward(stream.trades, stream.quotes))]
    market = np.array(rows, dtype=np.int64)
    bars = threshold_bars_numpy(market[:, 0], market[:, 2], market[:, 3], market[:, 3], threshold=300)
    assert _bars_as_rows(bars) == _golden_bars_as_rows(temporal.volume_bars(rows, threshold=300))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("window", [1, 3, 5])
def test_rolling(seed, window):
    _, trades, _ = _stream(seed)
    pairs = [(int(s), int(p)) for s, p in trades[:, [0, 2]]]
    ours = rolling_moments_numpy(trades[:, 0], trades[:, 2], window=window)
    sums = [s if v else None for s, v in zip(ours["sum"].tolist(), ours["valid"].tolist())]
    assert sums == temporal.rolling_sum(pairs, window=window)
    moments = [
        temporal.RollingMoment(window, s, q) if v else None for s, q, v in zip(ours["sum"].tolist(), ours["sum_sq"].tolist(), ours["valid"].tolist())
    ]
    assert moments == temporal.rolling_moments(pairs, window=window)
