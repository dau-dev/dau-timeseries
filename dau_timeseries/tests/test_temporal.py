from __future__ import annotations

import pytest

from dau_timeseries.temporal import (
    GridVariance,
    GridVarianceErrorCode,
    MarketStream,
    asof_backward,
    deltas,
    dollar_bars,
    ewma,
    gaps,
    generate_market_stream,
    grid_sampled_variance,
    imbalance_bars,
    keyed_asof_join_rows,
    matched_rows,
    midpoint,
    moment_mean,
    moment_var,
    rolling_max,
    rolling_min,
    rolling_moments,
    rolling_sum,
    signed_volume,
    time_bars,
    time_bucket_key_rows,
    trade_sign,
    volume_bars,
    vwap_numerator,
)


def test_asof_backward_matches_most_recent_quote_including_equal_time() -> None:
    quotes = [(0, 10, 100, 102), (0, 20, 104, 106), (0, 30, 108, 110)]
    trades = [(0, 5, 101, 1), (0, 10, 101, 1), (0, 25, 105, 1), (0, 35, 109, 1)]
    aligned = asof_backward(trades, quotes)
    assert aligned == [
        None,  # before the first quote
        (0, 10, 101, 1, 100, 102),  # equal time takes that quote (backward)
        (0, 25, 105, 1, 104, 106),  # most recent <= 25 is the t=20 quote
        (0, 35, 109, 1, 108, 110),
    ]


def test_asof_backward_equal_time_ties_take_the_last_quote() -> None:
    quotes = [(0, 20, 1, 2), (0, 20, 3, 4)]  # two quotes at t=20
    trades = [(0, 20, 0, 1)]
    assert asof_backward(trades, quotes) == [(0, 20, 0, 1, 3, 4)]  # last one wins


def test_asof_backward_tolerance_makes_a_stale_quote_a_miss() -> None:
    quotes = [(0, 30, 108, 110)]
    trades = [(0, 33, 0, 1), (0, 35, 0, 1)]
    assert asof_backward(trades, quotes, tolerance=4) == [(0, 33, 0, 1, 108, 110), None]


def test_asof_backward_keeps_symbols_independent() -> None:
    quotes = [(0, 10, 1, 2), (1, 5, 30, 31)]
    trades = [(0, 12, 0, 1), (1, 12, 0, 1)]
    assert asof_backward(trades, quotes) == [(0, 12, 0, 1, 1, 2), (1, 12, 0, 1, 30, 31)]


def test_matched_rows_drops_the_misses() -> None:
    aligned = [(0, 1, 0, 0, 0, 0), None, (0, 2, 0, 0, 0, 0)]
    assert matched_rows(aligned) == [(0, 1, 0, 0, 0, 0), (0, 2, 0, 0, 0, 0)]


def test_bar_primitives() -> None:
    assert midpoint(100, 104) == 102
    assert midpoint(100, 105) == 102  # floor
    assert trade_sign(103, 100, 104) == 1
    assert trade_sign(101, 100, 104) == -1
    assert trade_sign(102, 100, 104) == 0
    assert signed_volume(103, 5, 100, 104) == 5
    assert signed_volume(101, 5, 100, 104) == -5
    assert vwap_numerator(103, 5) == 515


def test_time_bars_bucket_by_floor_and_close_on_bucket_or_symbol_change() -> None:
    rows = [
        (0, 3, 100, 10, 99, 101),
        (0, 7, 110, 20, 99, 101),  # same bucket 0
        (0, 12, 90, 30, 99, 101),  # bucket 1
        (1, 4, 50, 5, 49, 51),  # symbol change
    ]
    bars = time_bars(rows, bar_width=10)
    assert len(bars) == 3
    b0 = bars[0]
    assert (b0.symbol_id, b0.open, b0.high, b0.low, b0.close, b0.volume, b0.count) == (0, 100, 110, 100, 110, 30, 2)
    assert (b0.open_time, b0.close_time) == (3, 7)
    assert bars[1].symbol_id == 0 and bars[1].count == 1 and bars[1].close == 90
    assert bars[2].symbol_id == 1


def test_time_bars_rejects_nonpositive_width() -> None:
    with pytest.raises(ValueError, match="bar_width must be positive"):
        time_bars([], bar_width=0)


def test_volume_bars_close_on_the_crossing_trade_and_emit_the_partial() -> None:
    # sizes 40, 30, 50, 20 with threshold 100 -> [40+30+50=120 closes], [20 partial]
    rows = [(0, t, 100, s, 99, 101) for t, s in ((1, 40), (2, 30), (3, 50), (4, 20))]
    bars = volume_bars(rows, threshold=100)
    assert [b.volume for b in bars] == [120, 20]
    assert [b.count for b in bars] == [3, 1]
    assert (bars[0].open_time, bars[0].close_time) == (1, 3)


def test_dollar_bars_close_on_cumulative_notional() -> None:
    # price*size: 100*3=300, 100*4=400 -> cum 300, 700 (>=600 closes on 2nd)
    rows = [(0, 1, 100, 3, 99, 101), (0, 2, 100, 4, 99, 101), (0, 3, 100, 1, 99, 101)]
    bars = dollar_bars(rows, threshold=600)
    assert [b.dollar for b in bars] == [700, 100]
    assert [b.count for b in bars] == [2, 1]


def test_imbalance_bars_close_on_absolute_net_signed_flow() -> None:
    # buys at 102(+), sells at 98(-) against mid 100; sizes chosen for |cum|>=5
    rows = [
        (0, 1, 102, 3, 99, 101),  # +3
        (0, 2, 102, 3, 99, 101),  # +3 -> cum +6 >= 5 closes
        (0, 3, 98, 4, 99, 101),  # -4 partial
    ]
    bars = imbalance_bars(rows, threshold=5)
    assert [b.signed_volume for b in bars] == [6, -4]
    assert [b.count for b in bars] == [2, 1]


def test_bar_volume_and_dollar_accumulators_are_exact() -> None:
    rows = [(0, t, p, s, p - 1, p + 1) for t, p, s in ((1, 100, 3), (2, 110, 4), (3, 90, 5))]
    (bar,) = time_bars(rows, bar_width=1000)
    assert bar.volume == 12
    assert bar.dollar == 100 * 3 + 110 * 4 + 90 * 5


def test_rolling_sum_min_max_warm_up_to_none_then_full_window() -> None:
    vals = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]
    assert rolling_sum(vals, window=3) == [None, None, 6, 9, 12]
    assert rolling_min(vals, window=3) == [None, None, 1, 2, 3]
    assert rolling_max(vals, window=3) == [None, None, 3, 4, 5]


def test_rolling_resets_per_symbol() -> None:
    vals = [(0, 1), (0, 2), (1, 9), (1, 8)]
    assert rolling_sum(vals, window=2) == [None, 3, None, 17]


def test_rolling_moments_and_derived_mean_variance() -> None:
    vals = [(0, 1), (0, 2), (0, 3)]
    moments = rolling_moments(vals, window=3)
    assert moments[:2] == [None, None]
    m = moments[2]
    assert m is not None
    assert (m.count, m.total, m.total_sq) == (3, 6, 14)
    assert moment_mean(m) == 2.0
    assert moment_var(m, ddof=1) == 1.0
    assert moment_var(m, ddof=0) == pytest.approx(2 / 3)


def test_moment_var_is_exact_at_fixed_point_magnitudes() -> None:
    # three consecutive values near 1e9: a float sum*sum/count subtraction
    # cancels the variance to 0.0; the integer numerator keeps it exact at 1.0
    base = 10**9
    m = rolling_moments([(0, base), (0, base + 1), (0, base + 2)], window=3)[-1]
    assert m is not None
    assert moment_var(m, ddof=1) == 1.0


def test_rolling_moments_refuses_a_window_that_overflows_the_cores_sum_of_squares() -> None:
    """The core's INT64 sum_sq wraps silently; Python's integers do not. If the
    golden answered anyway the two would disagree over exactly the inputs the
    contract excludes, so it refuses instead."""
    big = 2**31 - 1  # the top of the int32 domain: big**2 is already 2**61
    with pytest.raises(ValueError, match="more than the core's INT64"):
        rolling_moments([(0, big), (0, big), (0, big), (0, big)], window=4)

    # and the window the header calls the only safe one at full range is fine
    (_, moment) = rolling_moments([(0, big), (0, big)], window=2)
    assert moment is not None
    assert moment.total_sq == 2 * big * big


def test_grid_sampled_variance_samples_the_last_build_at_or_before_each_point() -> None:
    # step 4, points 0..20: a build ON a point counts for it, empty cells carry,
    # a probe is skipped, a build past g_last moves nothing
    records = [(0, 1, 0, 10, 10), (0, 1, 4, 15, 15), (1, 1, 6, 999, 999), (0, 1, 13, 50, 50), (0, 1, 30, 500, 500)]
    # values 20, 30, 30, 30, 100, 100
    assert grid_sampled_variance(records, shift=2, last=5) == ([GridVariance(key=1, total=10**2 + 70**2, count=5)], GridVarianceErrorCode.OK)


def test_grid_sampled_variance_counts_pairs_from_the_first_defined_point() -> None:
    records = [
        (1, 2, 1, 1, 1),  # probe only before the build
        (0, 2, 9, 3, 4),  # one build: defined from g12, carried to g20
        (1, 3, 2, 5, 5),  # a key of probes: an empty record
        (0, 4, 21, 8, 8),  # first build past g_last: nothing defined
        (0, 5, -3, 1, 1),  # before g0, superseded at g0
        (0, 5, 0, 3, 3),
        (0, 5, 1, 5, 5),
    ]
    assert grid_sampled_variance(records, shift=2, last=5) == (
        [GridVariance(2, 0, 2), GridVariance(3, 0, 0), GridVariance(4, 0, 0), GridVariance(5, 16, 5)],
        GridVarianceErrorCode.OK,
    )


def test_grid_sampled_variance_restarts_on_a_reappearing_key() -> None:
    records = [(0, 3, 0, 1, 1), (0, 3, 1, 4, 4), (0, 4, 0, 9, 9), (0, 3, 1, 7, 7)]
    assert grid_sampled_variance(records, shift=0, last=1) == (
        [GridVariance(3, 36, 1), GridVariance(4, 0, 1), GridVariance(3, 0, 0)],
        GridVarianceErrorCode.OK,
    )


def test_grid_sampled_variance_refuses_a_total_past_int64() -> None:
    """The core reports ERR_RANGE rather than wrap; the golden returns the
    same code and no records, because the error invalidates the batch."""
    big = 3_000_000_000  # one square fits INT64, two do not
    fits = [(0, 1, 0, 0, 0), (0, 1, 1, big // 2, big - big // 2)]
    assert grid_sampled_variance(fits, shift=0, last=1) == ([GridVariance(1, big * big, 1)], GridVarianceErrorCode.OK)
    assert grid_sampled_variance([(0, 0, 0, 1, 1), *fits, (0, 1, 2, 0, 0)], shift=0, last=2) == ([], GridVarianceErrorCode.RANGE)


def test_grid_sampled_variance_rejects_config_the_core_cannot_hold() -> None:
    with pytest.raises(ValueError, match="shift"):
        grid_sampled_variance([], shift=64, last=1)
    with pytest.raises(ValueError, match="last"):
        grid_sampled_variance([], shift=0, last=1 << 32)


def test_moment_var_rejects_underdetermined_window() -> None:
    (m,) = rolling_moments([(0, 5)], window=1)
    assert m is not None
    with pytest.raises(ValueError, match="count > ddof"):
        moment_var(m, ddof=1)


def test_ewma_non_adjusted_recursion_per_symbol() -> None:
    assert ewma([(0, 10), (0, 20), (0, 30)], alpha=0.5) == [10.0, 15.0, 22.5]
    assert ewma([(0, 10), (1, 100)], alpha=0.5) == [10.0, 100.0]  # per-symbol seed


def test_ewma_rejects_out_of_range_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        ewma([(0, 1)], alpha=0.0)


def test_deltas_first_difference_per_symbol() -> None:
    assert deltas([(0, 10), (0, 13), (0, 9), (1, 5)]) == [None, 3, -4, None]


def test_gaps_flag_time_jumps_over_the_threshold() -> None:
    assert gaps([(0, 0), (0, 5), (0, 20), (1, 0)], max_gap=10) == [False, False, True, False]


def test_generate_market_stream_is_replay_deterministic() -> None:
    a = generate_market_stream(seed=7)
    b = generate_market_stream(seed=7)
    assert a == b
    assert isinstance(a, MarketStream)
    assert generate_market_stream(seed=8) != a


@pytest.mark.parametrize("seed", [0, 1, 3, 42])
def test_generated_streams_are_sorted_and_guarantee_both_paths(seed: int) -> None:
    stream = generate_market_stream(seed=seed, num_symbols=3)
    assert list(stream.quotes) == sorted(stream.quotes, key=lambda r: (r[0], r[1]))
    assert list(stream.trades) == sorted(stream.trades, key=lambda r: (r[0], r[1]))
    aligned = asof_backward(stream.trades, stream.quotes)
    assert len(aligned) == len(stream.trades)
    assert any(row is not None for row in aligned), "no matches"
    assert any(row is None for row in aligned), "no misses (both paths must be exercised)"


def test_generated_stream_feeds_the_full_fused_pipeline() -> None:
    stream = generate_market_stream(seed=5)
    rows = matched_rows(asof_backward(stream.trades, stream.quotes))
    bars = time_bars(rows, bar_width=3)
    # every bar's volume equals the summed sizes of its constituent trades
    total_bar_volume = sum(b.volume for b in bars)
    assert total_bar_volume == sum(r[3] for r in rows)


def test_time_bucket_key_passes_trailing_words_through() -> None:
    big = (1 << 63) - 1
    # the bucket core passes the trailing words through behind the quad row
    assert time_bucket_key_rows([(1, 2, 9, 3, 4, big, -5)], bucket_shift=3, bucket_bits=16) == [((1 << 16) | 1, 2, 3, 4, big, -5)]


def test_quote_trade_asof_is_the_generic_keyed_asof_join() -> None:
    # the as-of decomposition: the quote/trade backward as-of (quote=build
    # {bid,ask}, trade=probe {price,size}) is exactly the generic keyed as-of
    # join over opaque payloads — the quote/trade vocabulary lives in the host
    # merge, not the core
    stream = generate_market_stream(seed=7, num_symbols=3)
    trades, quotes = list(stream.trades), list(stream.quotes)
    merged = [(0, s, t, bid, ask) for s, t, bid, ask in quotes] + [(1, s, t, p, sz) for s, t, p, sz in trades]
    merged.sort(key=lambda r: (r[1], r[2], r[0]))  # (key, time), build before probe

    for tol in (None, 3, 10):
        generic = keyed_asof_join_rows(merged, tolerance=tol)
        st = sorted(trades, key=lambda r: (r[0], r[1]))
        sq = sorted(quotes, key=lambda r: (r[0], r[1]))
        quote_trade = [tuple(r) for r in matched_rows(asof_backward(st, sq, tolerance=tol))]
        assert generic == quote_trade


def test_keyed_asof_join_holds_one_build_per_key() -> None:
    # build b, probe p; a fresh key resets the held build; tolerance drops stale
    records = [
        (0, 5, 100, 10, 12),  # build for key 5
        (1, 5, 105, 1, 2),  # probe -> joins the 100 build
        (0, 5, 110, 11, 13),  # newer build
        (1, 5, 130, 3, 4),  # probe -> joins the 110 build
        (1, 7, 100, 9, 9),  # probe for key 7, no build -> drop
        (0, 7, 101, 50, 52),  # build for key 7
        (1, 7, 101, 5, 6),  # probe at equal time -> joins (allow_eq)
    ]
    assert keyed_asof_join_rows(records) == [
        (5, 105, 1, 2, 10, 12),
        (5, 130, 3, 4, 11, 13),
        (7, 101, 5, 6, 50, 52),
    ]
    assert keyed_asof_join_rows(records, tolerance=5) == [
        (5, 105, 1, 2, 10, 12),  # age 5 <= 5
        (7, 101, 5, 6, 50, 52),  # age 0
    ]


def test_bucket_then_generic_aggregator_composes_to_time_bars() -> None:
    # the MODULAR bar stage, fully generic: time-bucket key rewrite + the GENERIC
    # multi-field aggregator + the OHLCV field/stat select == time_bars. No
    # finance-specific bar core — the whole bar stage is generic primitives.
    from dau_core.operators import bars_from_field_aggregate, grouped_field_aggregate_rows

    stream = generate_market_stream(seed=5, num_symbols=3)
    market = matched_rows(asof_backward(list(stream.trades), list(stream.quotes)))
    shift, bits, width = 3, 16, 8  # bar_width = 2**shift = 8

    # (partition=symbol, payload_hi=price, time, payload2=size, payload3=signed_volume)
    rows = [(sym, price, time, size, signed_volume(price, size, bid, ask)) for sym, time, price, size, bid, ask in market]
    bucketed = time_bucket_key_rows(rows, bucket_shift=shift, bucket_bits=bits)  # (key, price, size, signed_volume)
    composed = bars_from_field_aggregate(grouped_field_aggregate_rows(bucketed))
    golden = {(bar.symbol_id, bar.open_time >> shift): bar for bar in time_bars(market, bar_width=width)}

    assert len(composed) == len(golden)
    for bar in composed:
        symbol, bucket = bar.key >> bits, bar.key & ((1 << bits) - 1)
        ref = golden[(symbol, bucket)]
        assert (bar.open, bar.high, bar.low, bar.close) == (ref.open, ref.high, ref.low, ref.close)
        assert bar.shares == ref.volume  # Σ size
        assert bar.frac == ref.signed_volume  # Σ signed_volume
        assert bar.count == ref.count


def test_bars_over_an_empty_stream_are_empty() -> None:
    assert time_bars([], bar_width=8) == []
    assert volume_bars([], threshold=10) == []


@pytest.mark.parametrize("bars", [volume_bars, dollar_bars, imbalance_bars])
def test_threshold_bars_reject_a_nonpositive_threshold(bars) -> None:
    with pytest.raises(ValueError, match="threshold must be positive"):
        bars([], threshold=0)


def test_rolling_rejects_a_nonpositive_window() -> None:
    with pytest.raises(ValueError, match="window must be positive"):
        rolling_sum([(0, 1)], window=0)


def test_moment_std_is_the_root_of_moment_var() -> None:
    from dau_timeseries.temporal import moment_std

    moment = rolling_moments([(0, 1), (0, 3), (0, 8)], window=3)[-1]
    assert moment is not None
    assert moment_std(moment) == moment_var(moment) ** 0.5


def test_generate_market_stream_rejects_empty_counts() -> None:
    with pytest.raises(ValueError, match="counts must be positive"):
        generate_market_stream(seed=0, num_symbols=0)
