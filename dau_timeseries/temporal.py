"""Integer goldens for the time-series cores.

The CPU reference the as-of, time-bucket, rolling and grid-variance cores
byte-compare against, and the semantics the NumPy and polars forms in this
package agree with:

    quotes ─┐
            ├─> backward as-of ─> time/vol/$ bars ─> rolling features
    trades ─┘

Everything here operates on the **encoded integer domain** the hardware sees:
keys are int32 dictionary codes, timestamps are int64, prices and sizes are
int64 fixed point (the host quantizes at a chosen scale before staging). The
models are therefore scale-agnostic integer arithmetic: a caller that
quantizes price and size at scales ``Sp`` and ``Ss`` gets dollar volume in
``Sp*Ss`` units and must express dollar-bar thresholds in the same units.
Division is **deferred**: bars and rolling windows emit exact integer
accumulators (sum / sum-of-squares / count) and the host divides once, so
every value on the wire is exact.

State is **bounded and per-key**: the as-of core holds one current quote per
key partition; a bar holds one open bar; a rolling core holds one window.
Both streams are ordered by ``(key, time)``; the host sorts them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import IntEnum
from itertools import groupby, pairwise

# Row conventions in the encoded domain (all fields int; symbol_id int32):
#   quote row  = (symbol_id, time, bid, ask)
#   trade row  = (symbol_id, time, price, size)
#   market row = (symbol_id, time, price, size, bid, ask)   # a trade + its quote
QuoteRow = tuple[int, int, int, int]
TradeRow = tuple[int, int, int, int]
MarketRow = tuple[int, int, int, int, int, int]


def asof_backward(
    trades: Iterable[TradeRow],
    quotes: Iterable[QuoteRow],
    *,
    tolerance: int | None = None,
) -> list[MarketRow | None]:
    """Backward as-of join: each trade attached to the most recent quote for
    the same symbol whose ``quote_time <= trade_time`` (and, when ``tolerance``
    is set, ``trade_time - quote_time <= tolerance``). Emits one entry per input
    trade, in input order — a matched ``(symbol_id, time, price, size, bid,
    ask)`` market row, or ``None`` when no quote qualifies (the miss is a typed
    residue; :func:`matched_rows` drops them).

    Matches ``polars.DataFrame.join_asof(strategy="backward", by="symbol",
    tolerance=...)``: on equal timestamps the *last* qualifying quote wins.
    Both streams must be pre-sorted by ``(symbol_id, time)``. The core holds one
    current quote per symbol partition and advances it monotonically — bounded
    state, one pass.
    """
    per_symbol_quotes: dict[int, list[QuoteRow]] = {}
    for quote in quotes:
        per_symbol_quotes.setdefault(quote[0], []).append(tuple(quote))  # type: ignore[arg-type]

    cursor: dict[int, int] = {}  # symbol -> index of the held (current) quote, -1 = none yet
    out: list[MarketRow | None] = []
    for symbol_id, time, price, size in (tuple(trade) for trade in trades):  # type: ignore[misc]
        qs = per_symbol_quotes.get(symbol_id, ())
        idx = cursor.get(symbol_id, -1)
        # advance while the NEXT quote is still <= this trade's time (lands on
        # the last quote with quote_time <= time; equal-time ties take the last)
        while idx + 1 < len(qs) and qs[idx + 1][1] <= time:
            idx += 1
        cursor[symbol_id] = idx
        if idx < 0:
            out.append(None)
            continue
        _, quote_time, bid, ask = qs[idx]
        if tolerance is not None and time - quote_time > tolerance:
            out.append(None)
        else:
            out.append((symbol_id, time, price, size, bid, ask))
    return out


def matched_rows(aligned: Iterable[MarketRow | None]) -> list[MarketRow]:
    """Drop the as-of misses — the aligned market rows the downstream fused
    stages consume."""
    return [row for row in aligned if row is not None]


def keyed_asof_join_rows(
    records: Iterable[tuple[int, int, int, int, int]], *, tolerance: int | None = None
) -> list[tuple[int, int, int, int, int, int]]:
    """Golden semantics for the generic keyed backward as-of join core: one
    host-merged, ``(key, time)``-sorted stream of BUILD and PROBE records
    (build-before-probe at equal key/time). Each record is
    ``(rec_type, key, time, a, b)`` — ``rec_type`` bit0: 0 = build, 1 = probe;
    ``a``/``b`` are two opaque INT32 payload fields. Because the stream is
    key-grouped, exactly one build is live at a time: a build updates the held
    ``(time, a, b)`` for its key (reset on key change), and a probe attaches the
    most recent build with ``build_time <= probe_time`` (within ``tolerance`` on
    the time axis, ``None`` = unbounded), emitting the joined row
    ``(key, time, probe_a, probe_b, build_a, build_b)``. A probe with no live
    build (or one older than tolerance) drops — the core emits matched joins
    only. Workload-agnostic: the temporal-finance backward as-of (quote = build
    ``{bid, ask}``, trade = probe ``{price, size}``) is exactly this join, and
    :func:`asof_backward` on sorted inputs agrees with it."""
    out: list[tuple[int, int, int, int, int, int]] = []
    cur_key: int | None = None
    held: tuple[int, int, int] | None = None  # (build_time, a, b)
    for rec_type, key, time, a, b in records:
        if key != cur_key:
            cur_key = key
            held = None
        if rec_type & 1:  # probe
            if held is not None and (tolerance is None or time - held[0] <= tolerance):
                out.append((key, time, a, b, held[1], held[2]))
        else:  # build
            held = (time, a, b)
    return out


def midpoint(bid: int, ask: int) -> int:
    """``(bid + ask) // 2`` (floor). The quote midpoint in the price scale."""
    return (bid + ask) // 2


def trade_sign(price: int, bid: int, ask: int) -> int:
    """The stateless quote-rule trade sign: ``+1`` above the midpoint, ``-1``
    below, ``0`` at it. The midpoint is floored; :func:`midrange_sign` is the
    exact comparison."""
    mid = midpoint(bid, ask)
    if price > mid:
        return 1
    if price < mid:
        return -1
    return 0


def signed_volume(price: int, size: int, bid: int, ask: int) -> int:
    """``trade_sign * size`` — size credited to the initiating side."""
    return trade_sign(price, bid, ask) * size


def vwap_numerator(price: int, size: int) -> int:
    """``price * size``: VWAP = ``sum(price*size) / sum(size)``, accumulated
    over a bar and divided once by the host."""
    return price * size


INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
"""The on-wire accumulator width. The bar/rolling sums are ``int64`` on the
stream contract, so the host's encoding audit must choose
price/size scales such that a bar's ``volume``/``dollar``/``signed_volume``
accumulators stay in ``[INT64_MIN, INT64_MAX]`` — the same fixed-point-fit rule
the TPC-H columns already obey. These goldens compute in exact Python integers
(the true in-range semantics); staging values that would overflow int64 is a
host error, not silently wrapped here. The fixture generator stays well within
range (micro-dollar prices × integer share counts)."""


@dataclass(frozen=True)
class TemporalBar:
    """One closed bar over aligned market rows. OHLC on price, plus exact
    integer accumulators (volume, dollar/vwap-numerator, signed volume, count)
    so VWAP and averages divide once on the host — ``int64`` on the wire (see
    :data:`INT64_MAX`). ``open_time``/``close_time`` carry the ordering keys for
    associative cross-batch merge."""

    symbol_id: int
    open: int
    high: int
    low: int
    close: int
    volume: int
    dollar: int
    signed_volume: int
    count: int
    open_time: int
    close_time: int

    def _extend(self, time: int, price: int, size: int, signed: int) -> TemporalBar:
        return TemporalBar(
            symbol_id=self.symbol_id,
            open=self.open,
            high=max(self.high, price),
            low=min(self.low, price),
            close=price,
            volume=self.volume + size,
            dollar=self.dollar + price * size,
            signed_volume=self.signed_volume + signed,
            count=self.count + 1,
            open_time=self.open_time,
            close_time=time,
        )


def _open_bar(symbol_id: int, time: int, price: int, size: int, signed: int) -> TemporalBar:
    return TemporalBar(
        symbol_id=symbol_id,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=size,
        dollar=price * size,
        signed_volume=signed,
        count=1,
        open_time=time,
        close_time=time,
    )


def time_bars(rows: Iterable[MarketRow], *, bar_width: int) -> list[TemporalBar]:
    """Fixed-width time bars: trades bucket by ``time // bar_width``; a bar spans
    one ``(symbol_id, bucket)`` and closes when the bucket or symbol changes.
    Rows must be pre-sorted by ``(symbol_id, time)``. Matches
    ``group_by_dynamic(every=bar_width, closed="left")`` per symbol."""
    if bar_width <= 0:
        raise ValueError(f"bar_width must be positive, got {bar_width}")
    out: list[TemporalBar] = []
    current: TemporalBar | None = None
    current_bucket: int | None = None
    for symbol_id, time, price, size, bid, ask in rows:
        signed = signed_volume(price, size, bid, ask)
        bucket = time // bar_width
        if current is None or symbol_id != current.symbol_id or bucket != current_bucket:
            if current is not None:
                out.append(current)
            current = _open_bar(symbol_id, time, price, size, signed)
            current_bucket = bucket
        else:
            current = current._extend(time, price, size, signed)
    if current is not None:
        out.append(current)
    return out


def time_bucket_key_rows(rows: Iterable[tuple[int, ...]], *, bucket_shift: int, bucket_bits: int) -> list[tuple[int, ...]]:
    """Golden semantics for the generic time-bucket key core: rewrite each row's
    partition key into a composite ``(partition, time-bucket)`` group key so a
    downstream key-grouped aggregator produces fixed-width time-windowed groups
    per partition. Window = ``2**bucket_shift``; key =
    ``(partition[:PART_BITS] << bucket_bits) | (time >> bucket_shift)[:bucket_bits]``
    with ``PART_BITS = 32 - bucket_bits``. Input rows are
    ``(partition, payload_hi, time, payload2, payload3, *payload)``; output the
    aggregator's quad rows ``(key, payload_hi, payload2, payload3, *payload)``,
    the trailing 64-bit payload words passed through. Workload-agnostic — any
    time-windowed aggregation composes it before the generic aggregator."""
    part_bits = 32 - bucket_bits
    part_mask = (1 << part_bits) - 1
    bucket_mask = (1 << bucket_bits) - 1
    out: list[tuple[int, ...]] = []
    for partition, payload_hi, time, payload2, payload3, *payload in rows:
        key = ((partition & part_mask) << bucket_bits) | ((time >> bucket_shift) & bucket_mask)
        out.append((key, payload_hi, payload2, payload3, *payload))
    return out


def _accumulator_bars(rows: Iterable[MarketRow], *, threshold: int, metric: str) -> list[TemporalBar]:
    """Threshold-clock bars: accumulate ``metric`` per symbol and close the bar
    on the trade that reaches ``threshold`` (the crossing trade is included —
    the López de Prado convention). A symbol change closes the open bar. Emits a
    trailing partial bar at end-of-stream."""
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    out: list[TemporalBar] = []
    current: TemporalBar | None = None
    for symbol_id, time, price, size, bid, ask in rows:
        signed = signed_volume(price, size, bid, ask)
        if current is not None and symbol_id != current.symbol_id:
            out.append(current)
            current = None
        current = _open_bar(symbol_id, time, price, size, signed) if current is None else current._extend(time, price, size, signed)
        if metric == "volume":
            reached = current.volume
        elif metric == "dollar":
            reached = current.dollar
        else:  # imbalance
            reached = abs(current.signed_volume)
        if reached >= threshold:
            out.append(current)
            current = None
    if current is not None:
        out.append(current)
    return out


def volume_bars(rows: Iterable[MarketRow], *, threshold: int) -> list[TemporalBar]:
    """Volume bars: close when cumulative traded size reaches ``threshold``."""
    return _accumulator_bars(rows, threshold=threshold, metric="volume")


def dollar_bars(rows: Iterable[MarketRow], *, threshold: int) -> list[TemporalBar]:
    """Dollar bars: close when cumulative notional (``sum price*size``) reaches
    ``threshold`` (same units as :func:`vwap_numerator`)."""
    return _accumulator_bars(rows, threshold=threshold, metric="dollar")


def imbalance_bars(rows: Iterable[MarketRow], *, threshold: int) -> list[TemporalBar]:
    """Imbalance bars: close when ``|cumulative signed volume|`` reaches
    ``threshold`` — a bar per unit of net directional flow."""
    return _accumulator_bars(rows, threshold=threshold, metric="imbalance")


# Rolling windows are count-based (the last ``window`` observations) and reset
# per symbol — matching ``pl.col(x).rolling_*(window_size=w).over("symbol")``
# with the default ``min_periods == window`` (warm-up rows are ``None``).


def _rolling[T](values: Iterable[tuple[int, int]], *, window: int, reduce: Callable[[list[int]], T]) -> list[T | None]:
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    out: list[T | None] = []
    buffers: dict[int, list[int]] = {}
    for symbol_id, value in values:
        buf = buffers.setdefault(symbol_id, [])
        buf.append(value)
        if len(buf) > window:
            buf.pop(0)
        out.append(reduce(buf) if len(buf) == window else None)
    return out


def rolling_sum(values: Iterable[tuple[int, int]], *, window: int) -> list[int | None]:
    """Per-symbol rolling sum of the last ``window`` values (exact int)."""
    return _rolling(values, window=window, reduce=sum)


def rolling_min(values: Iterable[tuple[int, int]], *, window: int) -> list[int | None]:
    """Per-symbol rolling minimum of the last ``window`` values."""
    return _rolling(values, window=window, reduce=min)


def rolling_max(values: Iterable[tuple[int, int]], *, window: int) -> list[int | None]:
    """Per-symbol rolling maximum of the last ``window`` values."""
    return _rolling(values, window=window, reduce=max)


@dataclass(frozen=True)
class RollingMoment:
    """The exact integer accumulators of one full rolling window — mean and
    variance divide once on the host (:func:`moment_mean`, :func:`moment_var`)."""

    count: int
    total: int
    total_sq: int


def rolling_moments(values: Iterable[tuple[int, int]], *, window: int) -> list[RollingMoment | None]:
    """Per-symbol rolling ``(count, sum, sum_of_squares)`` over the last
    ``window`` values — the deferred-division form of rolling mean/variance.

    REFUSES a window whose sum of squares leaves a signed 64-bit accumulator.
    That is the core's arithmetic precondition, and it binds inside the int32
    domain: ``(2**31-1)**2`` is already ``2**61``, so a full-range int32 column
    overflows ``sum_sq`` from window 3. The core cannot check it — it sees one
    row at a time and has no bound to compare against — and it wraps silently
    into a wrong variance rather than erroring. Python integers do not wrap, so
    a golden that computed the exact value would DISAGREE with the hardware
    over exactly the inputs the contract excludes, and the bench comparing the
    two would be the only thing that ever noticed. Raising instead keeps the
    reference and the datapath from ever quietly parting company: inside the
    precondition they are equal, and outside it neither claims an answer.

    The proof properly lives further upstream — dau-polars refuses to route a
    rolling scan whose value column declares no ``magnitude_bits`` — so this is
    a backstop for a direct caller, not the primary check."""

    limit = 1 << 63

    def reduce(buf: list[int]) -> RollingMoment:
        total_sq = sum(v * v for v in buf)
        if not -limit <= total_sq <= limit - 1:
            raise ValueError(
                f"rolling window of {len(buf)} values needs {total_sq.bit_length()} bits of sum_sq, "
                f"more than the core's INT64; reduce the window or rescale the column"
            )
        return RollingMoment(count=len(buf), total=sum(buf), total_sq=total_sq)

    return _rolling(values, window=window, reduce=reduce)


def moment_mean(moment: RollingMoment) -> float:
    """Mean from a rolling moment."""
    return moment.total / moment.count


def moment_var(moment: RollingMoment, *, ddof: int = 1) -> float:
    """Variance from a rolling moment (``ddof=1`` sample variance, matching
    ``polars.rolling_var``). Raises on an under-determined window.

    The numerator ``count*sum_sq - sum*sum`` is formed in **exact integers**
    before the single float divide — dividing ``sum*sum`` first (float) would
    cancel the variance away at fixed-point magnitudes (e.g. three consecutive
    values near ``1e9``)."""
    denom = moment.count - ddof
    if denom <= 0:
        raise ValueError(f"variance needs count > ddof, got count={moment.count} ddof={ddof}")
    numerator = moment.count * moment.total_sq - moment.total * moment.total
    return numerator / (moment.count * denom)


def moment_std(moment: RollingMoment, *, ddof: int = 1) -> float:
    """Sample standard deviation from a rolling moment.

    The root of :func:`moment_var`, and deliberately defined in terms of it
    rather than independently: polars' ``rolling_std`` is the root of its
    ``rolling_var``, so any other formulation would disagree with the
    reference in the last place for no benefit.

    On device this is where the divide and sqrt cores land -- variance
    divides before it roots -- which is why the numerator stays exact
    integers right up to the single divide.
    """
    return math.sqrt(moment_var(moment, ddof=ddof))


QuadRow = tuple[int, int, int, int]
"""A row-stream row: four int32 fields, field 0 the partition key. On the
wire it is two 64-bit words, ``w0 = {field1, field0}`` and
``w1 = {field3, field2}``."""

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def _check_fields(src: int, dst: int) -> None:
    if not 0 <= src <= 3 or not 0 <= dst <= 3:
        raise ValueError(f"a quad row has four fields: source {src} and destination {dst} must be in [0, 3]")


def _write_field(row: QuadRow, dst: int, value: int, what: str) -> QuadRow:
    """``row`` with field ``dst`` set to ``value``, refusing a value outside
    int32: the fields encode the user's columns, so a wrapped value would be
    a wrong answer. The core reports RANGE for the same input."""
    if not INT32_MIN <= value <= INT32_MAX:
        raise ValueError(f"{what} {value} does not fit the int32 field; the core reports RANGE")
    fields = list(row)
    fields[dst] = value
    return (fields[0], fields[1], fields[2], fields[3])


def _partitions(rows: Iterable[QuadRow]) -> Iterable[list[QuadRow]]:
    """The runs of equal keys (field 0): a row stage's partitions. A key that
    comes back later is a new partition, as it is in the core."""
    for _, run in groupby(rows, key=lambda row: row[0]):
        yield list(run)


class RowStageErrorCode(IntEnum):
    """Status codes of the row-stage cores (rolling-window,
    rolling-time-window, partition-scan, partition-skip, local-peak,
    partition-lag); the values are their ``status_error_code`` wire encoding. The goldens raise
    ``ValueError`` where a core reports one, naming the code."""

    OK = 0
    CONFIG = 1  # an operation code with no operation, or a period below 1
    STREAM = 2  # hardware only: a row torn by input_last on its first word
    CAPACITY = 3  # a time window of more rows than the core buffers
    RANGE = 4  # a result outside int32; the goldens raise ValueError
    TIME_ORDER = 5  # a row earlier in time than the row before it in its partition


class RollingOp(IntEnum):
    """What the rolling-window core computes over a window; the values are its
    ``cfg_op`` encoding."""

    SUM = 0
    MIN = 1
    MAX = 2


def rolling_window_rows(rows: Iterable[QuadRow], *, cfg_src_field: int, cfg_dst_field: int, cfg_op: int, WINDOW: int) -> list[QuadRow]:
    """Golden semantics for the rolling-window row stage: every row, with field
    ``cfg_dst_field`` replaced by the sum, minimum or maximum
    (:class:`RollingOp`) of field ``cfg_src_field`` over the last ``WINDOW``
    rows of its partition (field 0), the row itself included. The keywords
    are the core's config ports and module parameter, by name.

    Matches ``pl.col(x).rolling_sum/min/max(window_size=WINDOW,
    min_samples=1).over(key)``: the first ``WINDOW - 1`` rows of a partition
    take the partial window of the rows so far, so no row is null and none
    drops. Rows are staged grouped by partition. Raises ``ValueError`` for a
    window sum outside int32, where the core reports RANGE."""
    _check_fields(cfg_src_field, cfg_dst_field)
    if WINDOW < 1:
        raise ValueError(f"WINDOW must be positive, got {WINDOW}")
    reduce = {RollingOp.SUM: sum, RollingOp.MIN: min, RollingOp.MAX: max}[RollingOp(cfg_op)]
    out: list[QuadRow] = []
    for partition in _partitions(rows):
        values = [row[cfg_src_field] for row in partition]
        for index, row in enumerate(partition):
            out.append(_write_field(row, cfg_dst_field, reduce(values[max(0, index + 1 - WINDOW) : index + 1]), "a rolling sum"))
    return out


class ScanOp(IntEnum):
    """What the partition-scan core writes; the values are its ``cfg_op``
    encoding. ``v`` is the source field, ``prev`` the previous row's in the
    same partition and ``d = v - prev``; on a partition's first row, where
    polars has no ``prev``, the scan writes ``fill`` (``cfg_fill``) or 0."""

    DIFF = 0  # d; fill on the first row
    CUM_SUM = 1  # running sum
    CUM_COUNT = 2  # rows so far, from 1
    CUM_MAX = 3  # running maximum
    CUM_MIN = 4  # running minimum
    GAP = 5  # 1 where d > threshold, else 0; 0 on the first row
    SESSION = 6  # how many rows so far had d > threshold, from 0
    INCREASE = 7  # v where d < 0 (a counter reset), else d; fill on the first row
    SHIFT = 8  # prev; fill on the first row
    RUN_ID = 9  # how many rows so far had d != 0, from 0: the run of equal values


def partition_scan_rows(
    rows: Iterable[QuadRow], *, cfg_src_field: int, cfg_dst_field: int, cfg_op: int, cfg_threshold: int, cfg_fill: int
) -> list[QuadRow]:
    """Golden semantics for the partition-scan row stage: every row, with field
    ``cfg_dst_field`` replaced by a running function of field
    ``cfg_src_field`` over the rows of its partition (field 0) so far, as
    :class:`ScanOp` defines; the other fields pass through. The keywords are
    the core's config ports, by name; ``cfg_threshold`` is read by the gap and
    session scans and ``cfg_fill`` by diff, increase and shift.

    Matches, each ``.over(key)``: ``diff().fill_null(fill)``, ``cum_sum()``,
    ``cum_count()``, ``cum_max()``, ``cum_min()``,
    ``(diff() > threshold).fill_null(False)``,
    ``(diff() > threshold).fill_null(False).cum_sum()``,
    ``when(diff() < 0).then(x).otherwise(diff()).fill_null(fill)``,
    ``shift(1).fill_null(fill)`` and ``rle_id()``. ``d`` is exact; a written value outside
    int32 (a difference, an increase or a running sum) raises ``ValueError``,
    where the core reports RANGE."""
    _check_fields(cfg_src_field, cfg_dst_field)
    scan = ScanOp(cfg_op)
    for name, value in (("cfg_threshold", cfg_threshold), ("cfg_fill", cfg_fill)):
        if not INT32_MIN <= value <= INT32_MAX:
            raise ValueError(f"{name} {value} is not an int32")
    out: list[QuadRow] = []
    for partition in _partitions(rows):
        prev: int | None = None
        acc = 0
        for row in partition:
            value = row[cfg_src_field]
            if prev is None:
                acc = {ScanOp.CUM_SUM: value, ScanOp.CUM_COUNT: 1, ScanOp.CUM_MAX: value, ScanOp.CUM_MIN: value}.get(scan, 0)
                if scan in (ScanOp.DIFF, ScanOp.INCREASE, ScanOp.SHIFT):
                    acc = cfg_fill
            else:
                delta = value - prev
                if scan is ScanOp.DIFF:
                    acc = delta
                elif scan is ScanOp.CUM_SUM:
                    acc += value
                elif scan is ScanOp.CUM_COUNT:
                    acc += 1
                elif scan is ScanOp.CUM_MAX:
                    acc = max(acc, value)
                elif scan is ScanOp.CUM_MIN:
                    acc = min(acc, value)
                elif scan is ScanOp.GAP:
                    acc = int(delta > cfg_threshold)
                elif scan is ScanOp.SESSION:
                    acc += delta > cfg_threshold
                elif scan is ScanOp.INCREASE:
                    acc = value if delta < 0 else delta
                elif scan is ScanOp.RUN_ID:
                    acc += delta != 0
                else:
                    acc = prev
            prev = value
            out.append(_write_field(row, cfg_dst_field, acc, f"a {scan.name.lower()} result"))
    return out


class SkipOp(IntEnum):
    """Which rows the partition-skip filter drops; the values are its
    ``cfg_op`` encoding."""

    FIRST = 0  # a partition's first cfg_count rows
    REPEAT = 1  # a row whose source field equals the previous row's in its partition


def partition_skip_rows(rows: Iterable[QuadRow], *, cfg_op: int, cfg_src_field: int, cfg_count: int) -> list[QuadRow]:
    """Golden semantics for the partition-skip filter: the rows it keeps,
    untouched. The keywords are the core's config ports, by name.

    With :attr:`SkipOp.FIRST`, the rows of each partition (field 0) after its
    first ``cfg_count``; a ``cfg_count`` of zero or less keeps every row.
    Matches ``frame.filter(pl.int_range(pl.len()).over(key) >= count)``,
    which is how a query keeps the full windows of a rolling statistic. With
    :attr:`SkipOp.REPEAT`, each partition's first row and every row whose
    field ``cfg_src_field`` differs from the previous row's, which drops
    consecutive repeats. Matches
    ``frame.filter(pl.col(x).ne_missing(pl.col(x).shift(1)).over(key))``."""
    skip = SkipOp(cfg_op)
    if not 0 <= cfg_src_field <= 3:
        raise ValueError(f"a quad row has four fields: source {cfg_src_field} must be in [0, 3]")
    if not INT32_MIN <= cfg_count <= INT32_MAX:
        raise ValueError(f"cfg_count {cfg_count} is not an int32")
    if skip is SkipOp.FIRST:
        return [row for partition in _partitions(rows) for index, row in enumerate(partition) if index >= cfg_count]
    return [
        row
        for partition in _partitions(rows)
        for index, row in enumerate(partition)
        if index == 0 or row[cfg_src_field] != partition[index - 1][cfg_src_field]
    ]


class TimeWindowOp(IntEnum):
    """What the rolling-time-window core computes over a window; the values
    are its ``cfg_op`` encoding."""

    SUM = 0
    COUNT = 1


def rolling_time_window_rows(
    rows: Iterable[QuadRow], *, cfg_src_field: int, cfg_time_field: int, cfg_dst_field: int, cfg_op: int, cfg_period: int, DEPTH: int = 16
) -> list[QuadRow]:
    """Golden semantics for the rolling-time-window row stage: every row, with
    field ``cfg_dst_field`` replaced by the sum of field ``cfg_src_field``, or
    the number of rows (:class:`TimeWindowOp`), over the rows of its
    partition (field 0) whose time (field ``cfg_time_field``) is in
    ``(t - cfg_period, t]`` for the row's time ``t``. Rows of equal time share
    one window, so it includes the rows of the same time that follow. The
    keywords are the core's config ports and module parameter, by name, and
    ``DEPTH`` defaults to the core's default, the build a tile places.

    Matches ``pl.col(x).rolling_sum_by(time, window_size=f"{cfg_period}i")``,
    ``pl.col(x).sum().rolling(index_column=time, period=f"{cfg_period}i")``
    and ``pl.col(x).count().rolling(...)``, each ``.over(key)``, for rows
    staged grouped by partition in time order. Raises ``ValueError`` where
    the core reports an error: a ``cfg_period`` below 1 (CONFIG), a time
    earlier than the row before it in the partition (TIME_ORDER), a window of
    more than ``DEPTH`` rows (CAPACITY) and a window sum outside int32
    (RANGE)."""
    _check_fields(cfg_src_field, cfg_dst_field)
    _check_fields(cfg_time_field, cfg_dst_field)
    op = TimeWindowOp(cfg_op)
    if not 1 <= cfg_period <= INT32_MAX:
        raise ValueError(f"cfg_period {cfg_period} is not a positive int32; the core reports CONFIG")
    if DEPTH < 1:
        raise ValueError(f"DEPTH must be positive, got {DEPTH}")
    out: list[QuadRow] = []
    for partition in _partitions(rows):
        times = [row[cfg_time_field] for row in partition]
        if any(later < earlier for earlier, later in pairwise(times)):
            raise ValueError(f"times {times} of partition {partition[0][0]} run backwards; the core reports TIME_ORDER")
        start = end = 0
        for row, time in zip(partition, times, strict=True):
            while times[start] <= time - cfg_period:
                start += 1
            while end < len(partition) and times[end] <= time:
                end += 1
            window = partition[start:end]
            if len(window) > DEPTH:
                raise ValueError(f"a window of {len(window)} rows is more than DEPTH {DEPTH}; the core reports CAPACITY")
            value = len(window) if op is TimeWindowOp.COUNT else sum(member[cfg_src_field] for member in window)
            out.append(_write_field(row, cfg_dst_field, value, "a window sum"))
    return out


class PeakOp(IntEnum):
    """Which peaks the local-peak core marks; the values are its ``cfg_op``
    encoding."""

    MAX = 0  # v above both neighbors
    MIN = 1  # v below both neighbors


def local_peak_rows(rows: Iterable[QuadRow], *, cfg_src_field: int, cfg_dst_field: int, cfg_op: int) -> list[QuadRow]:
    """Golden semantics for the local-peak row stage: every row, with field
    ``cfg_dst_field`` replaced by 1 where field ``cfg_src_field`` is a local
    maximum or minimum (:class:`PeakOp`) of its partition (field 0), else 0;
    the other fields pass through. A value is a maximum when it is above both
    neighbors, the partition's previous and next rows, and a minimum when it
    is below both. A partition's first row takes 0 as its previous neighbor
    and its last row 0 as its next, as polars does, so a partition of one row
    is a maximum when its value is above 0 and a minimum when it is below.
    The keywords are the core's config ports, by name.

    Matches ``pl.col(x).peak_max().over(key)`` and
    ``pl.col(x).peak_min().over(key)``, for rows staged grouped by
    partition in order."""
    _check_fields(cfg_src_field, cfg_dst_field)
    op = PeakOp(cfg_op)
    out: list[QuadRow] = []
    for partition in _partitions(rows):
        values = [row[cfg_src_field] for row in partition]
        for index, row in enumerate(partition):
            value = values[index]
            left = values[index - 1] if index > 0 else 0
            right = values[index + 1] if index + 1 < len(values) else 0
            peak = left < value > right if op is PeakOp.MAX else left > value < right
            out.append(_write_field(row, cfg_dst_field, int(peak), "a peak flag"))
    return out


class LagOp(IntEnum):
    """What the partition-lag core writes; the values are its ``cfg_op``
    encoding. ``prev`` is the source field ``LAG`` rows earlier in the same
    partition."""

    DIFF = 0  # v - prev; fill on the partition's first LAG rows
    SHIFT = 1  # prev; fill on the partition's first LAG rows


def partition_lag_rows(rows: Iterable[QuadRow], *, cfg_src_field: int, cfg_dst_field: int, cfg_op: int, cfg_fill: int, LAG: int) -> list[QuadRow]:
    """Golden semantics for the partition-lag row stage: every row, with field
    ``cfg_dst_field`` replaced by field ``cfg_src_field`` of the row ``LAG``
    rows earlier in its partition (field 0), or the change since then
    (:class:`LagOp`); the other fields pass through. A partition's first
    ``LAG`` rows have no earlier row and take ``cfg_fill``. The keywords are
    the core's config ports and module parameter, by name.

    Matches ``pl.col(x).diff(LAG).over(key)`` and
    ``pl.col(x).shift(LAG).over(key)`` with the nulls on each partition's
    first ``LAG`` rows filled with ``cfg_fill``, for rows staged grouped by
    partition in order. The difference is exact; one outside int32 raises
    ``ValueError``, where the core reports RANGE."""
    _check_fields(cfg_src_field, cfg_dst_field)
    lag = LagOp(cfg_op)
    if not INT32_MIN <= cfg_fill <= INT32_MAX:
        raise ValueError(f"cfg_fill {cfg_fill} is not an int32")
    if LAG < 1:
        raise ValueError(f"LAG must be positive, got {LAG}")
    out: list[QuadRow] = []
    for partition in _partitions(rows):
        values = [row[cfg_src_field] for row in partition]
        for index, row in enumerate(partition):
            if index < LAG:
                result = cfg_fill
            elif lag is LagOp.DIFF:
                result = values[index] - values[index - LAG]
            else:
                result = values[index - LAG]
            out.append(_write_field(row, cfg_dst_field, result, f"a {lag.name.lower()} result"))
    return out


class GridVarianceErrorCode(IntEnum):
    """Status codes for the grid-sampled-variance core; the values are its
    ``status_error_code`` wire encoding."""

    OK = 0
    STREAM = 2  # hardware only: a record torn by input_last before its third word
    RANGE = 3  # a key's sum of squared steps left INT64


@dataclass(frozen=True)
class GridVariance:
    """One key's realized variance on the grid: the sum of squared steps
    between consecutive defined grid points and the number of such steps
    (unchanged steps included, so the host divides by ``count``)."""

    key: int
    total: int
    count: int


def grid_sampled_variance(
    records: Iterable[tuple[int, int, int, int, int]], *, shift: int, last: int
) -> tuple[list[GridVariance], GridVarianceErrorCode]:
    """Golden semantics for the grid-sampled-variance core: realized variance
    of each key's BUILD records sampled on a fixed time grid.

    ``records`` are ``(rec_type, key, time, a, b)`` in the as-of core's
    format (``rec_type`` bit0: 0 = build, 1 = probe), sorted by
    ``(key, time)``. Probes are skipped; a build's value is ``a + b``. The
    grid is ``g_i = i << shift`` for ``i`` in ``[0, last]``; point ``i``
    takes the value of the key's last build with ``time <= g_i`` (undefined
    before the first build), so a build exactly on a grid point counts for
    it, empty cells carry the previous value, the last build carries to
    ``g_last``, and builds after ``g_last`` move nothing.

    One record per run of equal keys (any record type opens it, so a
    reappearing key is a second record, as in the as-of core): ``total`` is
    the sum of ``(v_i - v_{i-1})**2`` over consecutive grid points that are
    both defined, ``count`` the number of such pairs. A ``total`` past INT64
    is ``RANGE`` and returns no records: an error close-out invalidates the
    batch. For quotes ``{bid, ask}`` the value is twice the midpoint, so the
    host scales ``total`` by 1/4."""
    if not 0 <= shift <= 63:
        raise ValueError(f"shift must be in [0, 63], got {shift}")
    if not 0 <= last <= 0xFFFF_FFFF:
        raise ValueError(f"last must fit 32 bits unsigned, got {last}")
    out: list[GridVariance] = []
    for key, group in groupby(records, key=lambda record: record[1]):
        builds = [(time, a + b) for rec_type, _, time, a, b in group if not rec_type & 1]
        mids: list[int | None] = []
        value: int | None = None
        cursor = 0
        for index in range(last + 1):
            while cursor < len(builds) and builds[cursor][0] <= index << shift:
                value = builds[cursor][1]
                cursor += 1
            mids.append(value)
        steps = [b - a for a, b in pairwise(mids) if a is not None and b is not None]
        total = sum(step * step for step in steps)
        if total > INT64_MAX:
            return [], GridVarianceErrorCode.RANGE
        out.append(GridVariance(key=key, total=total, count=len(steps)))
    return out, GridVarianceErrorCode.OK


def ewma(values: Iterable[tuple[int, int]], *, alpha: float) -> list[float]:
    """Per-symbol exponentially weighted moving average, non-adjusted recursion
    (``e[0] = x[0]``; ``e[i] = alpha*x[i] + (1-alpha)*e[i-1]``) — matches
    ``pl.col(x).ewm_mean(alpha=alpha, adjust=False).over("symbol")``. Float: the
    reference real-valued semantics the fixed-point core approximates under its
    declared error budget."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    out: list[float] = []
    state: dict[int, float] = {}
    for symbol_id, value in values:
        prev = state.get(symbol_id)
        cur = float(value) if prev is None else alpha * value + (1.0 - alpha) * prev
        state[symbol_id] = cur
        out.append(cur)
    return out


def deltas(values: Iterable[tuple[int, int]]) -> list[int | None]:
    """Per-symbol first difference (``value[i] - value[i-1]``; ``None`` for the
    first row of each symbol) — matches ``pl.col(x).diff().over("symbol")``."""
    out: list[int | None] = []
    prev: dict[int, int] = {}
    for symbol_id, value in values:
        p = prev.get(symbol_id)
        out.append(None if p is None else value - p)
        prev[symbol_id] = value
    return out


def gaps(times: Iterable[tuple[int, int]], *, max_gap: int) -> list[bool]:
    """Per-symbol gap flags: ``True`` where ``time[i] - time[i-1] > max_gap``
    (the first row of each symbol is never a gap)."""
    out: list[bool] = []
    prev: dict[int, int] = {}
    for symbol_id, time in times:
        p = prev.get(symbol_id)
        out.append(False if p is None else (time - p) > max_gap)
        prev[symbol_id] = time
    return out


@dataclass(frozen=True)
class MarketStream:
    """A deterministic (seeded) quote/trade fixture in the encoded domain, both
    streams sorted by ``(symbol_id, time)``."""

    quotes: tuple[QuoteRow, ...]
    trades: tuple[TradeRow, ...]


def generate_market_stream(
    *,
    seed: int,
    num_symbols: int = 4,
    quotes_per_symbol: int = 24,
    trades_per_symbol: int = 40,
    price_scale: int = 1_000_000,
) -> MarketStream:
    """Generate a deterministic quote/trade fixture: per symbol, a random-walk
    two-sided quote (micro-dollar prices) and interleaved trades in integer
    share sizes priced near the prevailing midpoint — so dollar-volume
    accumulators stay comfortably in int64. Same ``seed`` ⇒ byte-identical
    output (replay determinism). Uses only the stdlib ``random``.

    **Both paths are exercised by construction**: one trade per symbol is placed
    just before that symbol's first quote, so :func:`asof_backward` always
    produces at least one miss as well as matches."""
    import random

    if num_symbols <= 0 or quotes_per_symbol <= 0 or trades_per_symbol <= 0:
        raise ValueError("symbol / quote / trade counts must be positive")
    rng = random.Random(seed)
    quotes: list[QuoteRow] = []
    trades: list[TradeRow] = []
    for symbol_id in range(num_symbols):
        mid = rng.randint(50, 500) * price_scale  # a per-symbol base price
        time = 1  # first quote lands at >= 2, leaving room for a pre-quote miss
        quote_times: list[tuple[int, int, int]] = []  # (time, bid, ask)
        for _ in range(quotes_per_symbol):
            time += rng.randint(1, 5)
            mid += rng.randint(-3, 3) * (price_scale // 100)  # ~cent-scale walk
            half = rng.randint(1, 5) * (price_scale // 100)
            bid, ask = mid - half, mid + half
            quote_times.append((time, bid, ask))
            quotes.append((symbol_id, time, bid, ask))
        first_time, first_bid, first_ask = quote_times[0]
        last_time = quote_times[-1][0]
        # a guaranteed pre-first-quote trade (as-of miss), integer shares
        trades.append((symbol_id, first_time - 1, (first_bid + first_ask) // 2, rng.randint(1, 5000)))
        for _ in range(trades_per_symbol):
            t = rng.randint(1, last_time)
            # the prevailing quote at t (backward), for a realistic price
            q = max((qt for qt in quote_times if qt[0] <= t), default=quote_times[0])
            _, bid, ask = q
            price = rng.randint(bid - (price_scale // 100), ask + (price_scale // 100))
            size = rng.randint(1, 5000)  # integer shares
            trades.append((symbol_id, t, price, size))
    quotes.sort(key=lambda r: (r[0], r[1]))
    trades.sort(key=lambda r: (r[0], r[1]))
    return MarketStream(quotes=tuple(quotes), trades=tuple(trades))
