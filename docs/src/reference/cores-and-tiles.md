# Cores and tiles

The `dau-timeseries` config group declares eleven cores and fourteen tiles in
`dau_timeseries/config/dau-timeseries/cores.yaml`. The package's
`hydra.lernaplugins` entry point puts the group on the Hydra search path.
Selecting it, with the override `+dau-timeseries=cores` or from a defaults
list, composes each core into the ccflow `ModelRegistry` at
`/dau-timeseries/<core-name>` and each tile at `/dau-timeseries/<tile-name>`,
beside dau-core's palette. Until the group is selected, none of them is in the
registry.

Every core here is a `CoreDefinition` of kind `operator` with
`source_package: dau_timeseries.hdl`. Every golden is in
`dau_timeseries.temporal`, and every bench in `dau_timeseries.tests`.
Field names follow dau-core's
[`CoreDefinition` reference](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/core-definition.md)
and [tile catalog](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/tile-catalog.md).

## Cores

| Core                    | What it computes                                                             |
| ----------------------- | ---------------------------------------------------------------------------- |
| `asof-backward`         | Keyed backward as-of join over one merged stream, with an optional tolerance |
| `time-bucket-key`       | Rewrites a row's key to `(key, time bucket)` for a grouped aggregator        |
| `rolling-moments`       | Count, sum and sum of squares over the last `WINDOW` values of each key      |
| `rolling-extremum`      | Rolling maximum or minimum over the last `WINDOW` values of each key         |
| `grid-sampled-variance` | Per key, the sum of squared changes of a value sampled on a time grid        |
| `rolling-window`        | Writes a rolling sum, minimum or maximum of one field into another           |
| `rolling-time-window`   | Writes the sum or count of the rows within a time period into another field  |
| `partition-scan`        | Writes a running function of one field into another                          |
| `partition-skip`        | Drops the first `cfg_count` rows of each key, or repeats of a field's value  |
| `local-peak`            | Writes whether one field is a local maximum or minimum into another          |
| `partition-lag`         | Writes one field as it was `LAG` rows earlier, or its change, into another   |

The row stages, `rolling-window`, `rolling-time-window`, `partition-scan`,
`partition-skip`, `local-peak` and `partition-lag`, work
on quad rows: four int32 fields in two 64-bit words, `w0 = {field1, field0}`
and `w1 = {field3, field2}`, with field 0 the partition key. Rows are staged
grouped by partition, so a key change or a new batch starts fresh state.
Config ports latch on a batch's first row.

### `asof-backward`

Keyed backward as-of join over one stream of build and probe records, merged by the host and sorted by key and time, with the build record first on a tie. Each probe is joined to the latest build with the same key at or before its time, optionally within `cfg_tolerance`, and a probe with no match is dropped. A record is three words: `{rec_type, key}`, the time, and two int32 payload fields. A joined row is four words. A record torn by `input_last` is `ERR_STREAM`.

| Field                   | Value                                          |
| ----------------------- | ---------------------------------------------- |
| Module                  | `dau_asof_backward`                            |
| Golden                  | `dau_timeseries.temporal:keyed_asof_join_rows` |
| Bench                   | `dau_timeseries.tests.dau_asof_backward_tb`    |
| Contract                | `row-stream`                                   |
| Words per input record  | 3                                              |
| Words per output record | 4                                              |
| Declared ingest         | 1 row per 8 cycles                             |
| Closes out on success   | yes                                            |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`         |

### `time-bucket-key`

Replaces a row's partition key with a composite `{partition, time >> cfg_bucket_shift}` key, so a downstream grouped aggregator produces fixed-width time windows per partition. A partition or bucket that does not fit its bits is `ERR_RANGE`. Mid-lane: silent on success, one row out per row in, with `PAYLOAD_WORDS` 64-bit payload words after the time word passed through.

| Field                   | Value                                          |
| ----------------------- | ---------------------------------------------- |
| Module                  | `dau_time_bucket_key`                          |
| Golden                  | `dau_timeseries.temporal:time_bucket_key_rows` |
| Bench                   | `dau_timeseries.tests.dau_time_bucket_key_tb`  |
| Contract                | `row-stream`                                   |
| Words per input record  | 3 + `PAYLOAD_WORDS`                            |
| Words per output record | 2 + `PAYLOAD_WORDS`                            |
| Declared ingest         | 1 row per 7 cycles                             |
| Closes out on success   | no                                             |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`         |

| Parameter       | Default | Allowed |
| --------------- | ------- | ------- |
| `BUCKET_BITS`   | 16      | 1 to 31 |
| `KEY_WIDTH`     | int32   | int32   |
| `PAYLOAD_WORDS` | 0       | 0 to 16 |

### `rolling-moments`

For each full window of the last `WINDOW` values of a key, emits the count, sum and sum of squares, from which the host computes a rolling sum, mean, variance or standard deviation. Rows before the window fills are dropped. The host must keep `WINDOW * max(|value|)**2` within int64, because the core cannot check it.

| Field                   | Value                                         |
| ----------------------- | --------------------------------------------- |
| Module                  | `dau_rolling_moments`                         |
| Golden                  | `dau_timeseries.temporal:rolling_moments`     |
| Bench                   | `dau_timeseries.tests.dau_rolling_moments_tb` |
| Contract                | `row-stream`                                  |
| Words per input record  | 1                                             |
| Words per output record | 3                                             |
| Declared ingest         | 1 row per 8 cycles                            |
| Closes out on success   | yes                                           |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`        |

| Parameter     | Default | Allowed   |
| ------------- | ------- | --------- |
| `WINDOW`      | 4       | 2 or more |
| `VALUE_WIDTH` | int32   | int32     |

### `rolling-extremum`

Rolling maximum (`FIND_MAX=1`) or minimum (`FIND_MAX=0`) over the last `WINDOW` values of a key, as a segmented network of `log2(WINDOW)` stages. Rows before the window fills are dropped. `VALUE_WIDTH` and `RECORD_WORDS` select 32-bit values in one word or 64-bit values in two. The golden is `rolling_max`, and the bench also checks the minimum build against `rolling_min`.

| Field                   | Value                                          |
| ----------------------- | ---------------------------------------------- |
| Module                  | `dau_rolling_extremum`                         |
| Golden                  | `dau_timeseries.temporal:rolling_max`          |
| Bench                   | `dau_timeseries.tests.dau_rolling_extremum_tb` |
| Contract                | `row-stream`                                   |
| Words per input record  | `RECORD_WORDS`                                 |
| Words per output record | `RECORD_WORDS`                                 |
| Declared ingest         | 1 row per 2 cycles                             |
| Closes out on success   | no                                             |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`         |

| Parameter      | Default | Allowed                  |
| -------------- | ------- | ------------------------ |
| `WINDOW`       | 4       | 2 to 256, a power of two |
| `VALUE_WIDTH`  | int32   | int32, int64             |
| `RECORD_WORDS` | 1       | 1, 2                     |
| `FIND_MAX`     | 1       | 0, 1                     |

### `grid-sampled-variance`

Per key, samples `payload_a + payload_b` of the build records of an `asof-backward` stream on the grid `i * 2**cfg_shift` for `i` up to `cfg_last`, and emits one two-word record with the number of consecutive sampled pairs and the sum of their squared changes. A sum past int64 is `ERR_RANGE`.

| Field                   | Value                                               |
| ----------------------- | --------------------------------------------------- |
| Module                  | `dau_grid_sampled_variance`                         |
| Golden                  | `dau_timeseries.temporal:grid_sampled_variance`     |
| Bench                   | `dau_timeseries.tests.dau_grid_sampled_variance_tb` |
| Contract                | `row-stream`                                        |
| Words per input record  | 3                                                   |
| Words per output record | 2                                                   |
| Declared ingest         | 1 row per 3 cycles                                  |
| Closes out on success   | yes                                                 |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`              |

### `rolling-window`

Row stage. Writes the rolling sum, minimum or maximum (`cfg_op`) of field `cfg_src_field` over the last `WINDOW` rows of the partition into field `cfg_dst_field`. A partition's first rows take the partial window, as polars does with `min_samples=1`. A sum outside int32 is `ERR_RANGE`, and `cfg_op` 3 is `ERR_CONFIG`.

| Field                   | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Module                  | `dau_rolling_window`                                          |
| Golden                  | `dau_timeseries.temporal:rolling_window_rows`                 |
| Bench                   | `dau_timeseries.tests.dau_rolling_window_tb`                  |
| Contract                | `row-stream`                                                  |
| Words per input record  | 2                                                             |
| Words per output record | same as input                                                 |
| Declared ingest         | 1 row per 2 cycles                                            |
| Closes out on success   | no                                                            |
| Config operators        | `cfg_op`: `dau_timeseries.temporal:RollingOp`                 |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

| Parameter | Default | Allowed                  |
| --------- | ------- | ------------------------ |
| `WINDOW`  | 4       | 2 to 256, a power of two |

### `rolling-time-window`

Row stage. Writes the sum of field `cfg_src_field` (`cfg_op` 0), or the number of rows (`cfg_op` 1), over the partition's rows whose time, field `cfg_time_field`, is in `(t - cfg_period, t]` for the row's time `t`, into field `cfg_dst_field`. Rows of equal time share one window, the later rows of that time included, so a row is forwarded once a later time, a new partition or the batch's end closes its run of equal times. Rows are staged grouped by partition in time order. The window waits in a buffer of `DEPTH` rows. `cfg_period` below 1 is `ERR_CONFIG`, a window of more than `DEPTH` rows `ERR_CAPACITY`, a sum outside int32 `ERR_RANGE`, and a time earlier than the previous row's in the partition `ERR_TIME_ORDER`. Rows sustain one per two cycles when each evicts at most one row; the declared rate is the worst case over a batch.

| Field                   | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Module                  | `dau_rolling_time_window`                                     |
| Golden                  | `dau_timeseries.temporal:rolling_time_window_rows`            |
| Bench                   | `dau_timeseries.tests.dau_rolling_time_window_tb`             |
| Contract                | `row-stream`                                                  |
| Words per input record  | 2                                                             |
| Words per output record | same as input                                                 |
| Declared ingest         | 1 row per 5 cycles                                            |
| Closes out on success   | no                                                            |
| Config operators        | `cfg_op`: `dau_timeseries.temporal:TimeWindowOp`              |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

| Parameter | Default | Allowed                  |
| --------- | ------- | ------------------------ |
| `DEPTH`   | 16      | 2 to 256, a power of two |

### `partition-scan`

Row stage. Writes a running function of field `cfg_src_field` over the partition's rows so far into field `cfg_dst_field`: a difference, cumulative sum, count, maximum or minimum, a gap flag or session number against `cfg_threshold`, a counter increase, the previous value, or the number of the run of equal values the row is in. A partition's first row takes `cfg_fill` where polars would leave a null. A result outside int32 is `ERR_RANGE`, and `cfg_op` 10 to 15 is `ERR_CONFIG`.

| Field                   | Value                                                                                   |
| ----------------------- | --------------------------------------------------------------------------------------- |
| Module                  | `dau_partition_scan`                                                                    |
| Golden                  | `dau_timeseries.temporal:partition_scan_rows`                                           |
| Bench                   | `dau_timeseries.tests.dau_partition_scan_tb`                                            |
| Contract                | `row-stream`                                                                            |
| Words per input record  | 2                                                                                       |
| Words per output record | same as input                                                                           |
| Declared ingest         | 1 row per 2 cycles                                                                      |
| Closes out on success   | no                                                                                      |
| Config operators        | `cfg_op`: `dau_timeseries.temporal:ScanOp`                                              |
| Resource points         | `xc7a200tfbg484-2` (misses 8 ns by 1.107 ns), `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

### `partition-skip`

Filter stage. Drops rows of each partition and forwards the rest unchanged. With `cfg_op` `FIRST` it drops the first `cfg_count` rows, and with `REPEAT` it drops a row whose field `cfg_src_field` equals the previous row's, keeping each partition's first row. A batch that forwards no rows still closes out.

| Field                   | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Module                  | `dau_partition_skip`                                          |
| Golden                  | `dau_timeseries.temporal:partition_skip_rows`                 |
| Bench                   | `dau_timeseries.tests.dau_partition_skip_tb`                  |
| Contract                | `row-stream`                                                  |
| Words per input record  | 2                                                             |
| Words per output record | same as input                                                 |
| Declared ingest         | 1 row per 2 cycles                                            |
| Closes out on success   | no                                                            |
| Config operators        | `cfg_op`: `dau_timeseries.temporal:SkipOp`                    |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

### `local-peak`

Row stage. Writes 1 into field `cfg_dst_field` where field `cfg_src_field` is a local maximum (`cfg_op` `MAX`) or minimum (`MIN`) of the partition, else 0: above, or below, both the previous and the next row's value, compared signed. A partition's first row takes 0 as its previous neighbor and its last row 0 as its next, as polars does, so the field must hold the column's value, not an offset from it. Each row waits for the next row, a new partition or the batch's end before it is forwarded. A row torn by `input_last` is `ERR_STREAM`.

| Field                   | Value                                      |
| ----------------------- | ------------------------------------------ |
| Module                  | `dau_local_peak`                           |
| Golden                  | `dau_timeseries.temporal:local_peak_rows`  |
| Bench                   | `dau_timeseries.tests.dau_local_peak_tb`   |
| Contract                | `row-stream`                               |
| Words per input record  | 2                                          |
| Words per output record | same as input                              |
| Declared ingest         | 1 row per 2 cycles                         |
| Closes out on success   | no                                         |
| Config operators        | `cfg_op`: `dau_timeseries.temporal:PeakOp` |
| Resource points         | none yet                                   |

### `partition-lag`

Row stage. Writes field `cfg_src_field` as it was `LAG` rows earlier in the partition (`cfg_op` `SHIFT`), or its change since then (`DIFF`), into field `cfg_dst_field`. A partition's first `LAG` rows, where polars would leave a null, take `cfg_fill`. A difference outside int32 is `ERR_RANGE`. Polars computes `diff` in the column's own type, so over an int32 column it wraps such a difference, and the two agree wherever the difference fits int32.

| Field                   | Value                                        |
| ----------------------- | -------------------------------------------- |
| Module                  | `dau_partition_lag`                          |
| Golden                  | `dau_timeseries.temporal:partition_lag_rows` |
| Bench                   | `dau_timeseries.tests.dau_partition_lag_tb`  |
| Contract                | `row-stream`                                 |
| Words per input record  | 2                                            |
| Words per output record | same as input                                |
| Declared ingest         | 1 row per 2 cycles                           |
| Closes out on success   | no                                           |
| Config operators        | `cfg_op`: `dau_timeseries.temporal:LagOp`    |
| Resource points         | none yet                                     |

| Parameter | Default | Allowed  |
| --------- | ------- | -------- |
| `LAG`     | 2       | 1 to 256 |

## Operation and error codes

The values of each enum are the wire encoding of the port it describes.

| Enum                    | Port                                        | Members                                                                                                                   |
| ----------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `RollingOp`             | `rolling-window` `cfg_op`                   | `SUM` 0, `MIN` 1, `MAX` 2                                                                                                 |
| `TimeWindowOp`          | `rolling-time-window` `cfg_op`              | `SUM` 0, `COUNT` 1                                                                                                        |
| `ScanOp`                | `partition-scan` `cfg_op`                   | `DIFF` 0, `CUM_SUM` 1, `CUM_COUNT` 2, `CUM_MAX` 3, `CUM_MIN` 4, `GAP` 5, `SESSION` 6, `INCREASE` 7, `SHIFT` 8, `RUN_ID` 9 |
| `SkipOp`                | `partition-skip` `cfg_op`                   | `FIRST` 0, `REPEAT` 1                                                                                                     |
| `PeakOp`                | `local-peak` `cfg_op`                       | `MAX` 0, `MIN` 1                                                                                                          |
| `LagOp`                 | `partition-lag` `cfg_op`                    | `DIFF` 0, `SHIFT` 1                                                                                                       |
| `RowStageErrorCode`     | row stages' `status_error_code`             | `OK` 0, `CONFIG` 1, `STREAM` 2, `CAPACITY` 3, `RANGE` 4, `TIME_ORDER` 5                                                   |
| `GridVarianceErrorCode` | `grid-sampled-variance` `status_error_code` | `OK` 0, `STREAM` 2, `RANGE` 3                                                                                             |

## Tiles

Each tile lists the polars shapes it answers. A shape's placeholder columns
match the query's columns. An argument is a number the shape reads where
polars takes one, and a literal is a placeholder column that matches a
literal in the query. Where a shape selects a config operator, it is given in
parentheses.

### `asof-join`

Attaches to each row the latest row of a second table with the same key at or before its time, and drops rows with no match. The host merges the two tables into one stream in key and time order.

| Field | Value           |
| ----- | --------------- |
| Kind  | `join`          |
| Cores | `asof-backward` |

- `frame.join_asof(other, on="time", by="key", strategy="backward").filter(pl.col("payload").is_not_null())`

### `time-bars`

First, last, minimum, maximum and sum of up to three columns, sums of up to sixteen 64-bit columns, and the row count, per key over fixed-width time windows. The host stages time so each window starts on a power of two. `grouped-field-aggregation` is a dau-core core.

| Field     | Value                                          |
| --------- | ---------------------------------------------- |
| Kind      | `grouped-aggregate`                            |
| Cores     | `time-bucket-key`, `grouped-field-aggregation` |
| Arguments | `width`                                        |

- `frame.group_by_dynamic("time", every=f"{width}i", group_by="key").agg(pl.col("value").first())`
- `frame.group_by_dynamic("time", every=f"{width}i", group_by="key").agg(pl.col("value").last())`
- `frame.group_by_dynamic("time", every=f"{width}i", group_by="key").agg(pl.col("value").min())`
- `frame.group_by_dynamic("time", every=f"{width}i", group_by="key").agg(pl.col("value").max())`
- `frame.group_by_dynamic("time", every=f"{width}i", group_by="key").agg(pl.col("value").sum())`
- `frame.group_by_dynamic("time", every=f"{width}i", group_by="key").agg(pl.len())`

### `rolling`

Rolling sum, mean, variance and standard deviation over the last `window` rows of each partition. The core returns the count, sum and sum of squares of each full window, and the host divides.

| Field     | Value             |
| --------- | ----------------- |
| Kind      | `window`          |
| Cores     | `rolling-moments` |
| Arguments | `window`          |

- `pl.col("value").rolling_sum(window_size=window).over("partition")`
- `pl.col("value").rolling_mean(window_size=window).over("partition")`
- `pl.col("value").rolling_var(window_size=window).over("partition")`
- `pl.col("value").rolling_std(window_size=window).over("partition")`

### `realized-variance`

Per key, the sum of squared changes of `a + b` sampled on an evenly spaced time grid, each point taking the key's latest row at or before it, and the number of changes summed. The host stages time so the grid starts at zero and its interval is a power of two.

| Field     | Value                   |
| --------- | ----------------------- |
| Kind      | `grouped-aggregate`     |
| Cores     | `grid-sampled-variance` |
| Arguments | `interval`, `points`    |

- `frame.select("key").unique(maintain_order=True).join(pl.LazyFrame({"time": pl.int_range(0, points, eager=True) * interval}), how="cross", maintain_order="left_right").join_asof(frame, on="time", by="key").group_by("key", maintain_order=True).agg(((pl.col("a") + pl.col("b")).diff() ** 2).sum().alias("total"), (pl.col("a") + pl.col("b")).diff().count().alias("count"))`

### `rolling-row`

Writes the rolling sum, minimum or maximum of a column into each row. The shapes without `min_samples=1` are null on each partition's first `window - 1` rows, and run on the same stage when the query drops those rows.

| Field     | Value            |
| --------- | ---------------- |
| Kind      | `map`            |
| Cores     | `rolling-window` |
| Arguments | `window`         |

- `pl.col("value").rolling_sum(window_size=window, min_samples=1).over("partition")` (cfg_op=SUM)
- `pl.col("value").rolling_min(window_size=window, min_samples=1).over("partition")` (cfg_op=MIN)
- `pl.col("value").rolling_max(window_size=window, min_samples=1).over("partition")` (cfg_op=MAX)
- `pl.col("value").rolling_sum(window_size=window).over("partition")` (cfg_op=SUM), null on the first `window - 1` rows
- `pl.col("value").rolling_min(window_size=window).over("partition")` (cfg_op=MIN), null on the first `window - 1` rows
- `pl.col("value").rolling_max(window_size=window).over("partition")` (cfg_op=MAX), null on the first `window - 1` rows

### `cumulative`

Writes the running sum, count, maximum or minimum of a column over the partition's rows so far into each row.

| Field | Value            |
| ----- | ---------------- |
| Kind  | `map`            |
| Cores | `partition-scan` |

- `pl.col("value").cum_sum().over("partition")` (cfg_op=CUM_SUM)
- `pl.col("value").cum_count().over("partition")` (cfg_op=CUM_COUNT)
- `pl.col("value").cum_max().over("partition")` (cfg_op=CUM_MAX)
- `pl.col("value").cum_min().over("partition")` (cfg_op=CUM_MIN)

### `difference`

Writes a column's change from the partition's previous row, the previous row's value, or the increase of a counter that may reset, with the literal `fill` on each partition's first row.

| Field    | Value            |
| -------- | ---------------- |
| Kind     | `map`            |
| Cores    | `partition-scan` |
| Literals | `fill`           |

- `pl.col("value").diff().over("partition").fill_null(pl.col("fill"))` (cfg_op=DIFF)
- `pl.col("value").shift(1).over("partition").fill_null(pl.col("fill"))` (cfg_op=SHIFT)
- `pl.when(pl.col("value").diff() < 0).then(pl.col("value")).otherwise(pl.col("value").diff()).over("partition").fill_null(pl.col("fill"))` (cfg_op=INCREASE)

### `sessions`

Writes whether a row's time is more than `max_gap` after the partition's previous row, or the running number of such gaps, a session number from 0.

| Field    | Value            |
| -------- | ---------------- |
| Kind     | `map`            |
| Cores    | `partition-scan` |
| Literals | `max_gap`        |

- `(pl.col("time").diff().over("partition") > pl.col("max_gap")).fill_null(False)` (cfg_op=GAP)
- `(pl.col("time").diff() > pl.col("max_gap")).fill_null(False).cum_sum().over("partition")` (cfg_op=SESSION)

### `skip-first`

Keeps the rows of each partition after its first `count` rows. After a rolling statistic with `min_samples=1`, it keeps only the full windows.

| Field    | Value            |
| -------- | ---------------- |
| Kind     | `filter`         |
| Cores    | `partition-skip` |
| Literals | `count`          |

- `pl.int_range(pl.len()).over("partition") >= pl.col("count")`

### `rolling-by-time`

Writes the sum of a column, or the number of rows, over the rows of the partition less than `period` before each row in time, rows of the same time included. The table is staged grouped by partition in time order.

| Field     | Value                 |
| --------- | --------------------- |
| Kind      | `map`                 |
| Cores     | `rolling-time-window` |
| Arguments | `period`              |

- `pl.col("value").rolling_sum_by("time", window_size=f"{period}i").over("partition")` (cfg_op=SUM)
- `pl.col("value").sum().rolling(index_column="time", period=f"{period}i").over("partition")` (cfg_op=SUM)
- `pl.col("value").count().rolling(index_column="time", period=f"{period}i").over("partition")` (cfg_op=COUNT)

### `runs`

Writes the number of the run of equal values a row is in, counted from 0 in each partition. A row starts a new run when its value differs from the previous row's.

| Field | Value            |
| ----- | ---------------- |
| Kind  | `map`            |
| Cores | `partition-scan` |

- `pl.col("value").rle_id().over("partition")` (cfg_op=RUN_ID)

### `skip-repeats`

Keeps each partition's first row and every row whose value differs from the previous row's, dropping consecutive repeats.

| Field | Value            |
| ----- | ---------------- |
| Kind  | `filter`         |
| Cores | `partition-skip` |

- `pl.col("value").ne_missing(pl.col("value").shift(1)).over("partition")`
- `(pl.col("value").diff().over("partition") != 0).fill_null(True)`

### `peaks`

Writes whether each row's value is a local maximum or minimum of its partition: above, or below, both the previous and the next row's value. A partition's first and last rows compare against 0 where they have no neighbor.

| Field | Value        |
| ----- | ------------ |
| Kind  | `map`        |
| Cores | `local-peak` |

- `pl.col("value").peak_max().over("partition")` (cfg_op=MAX)
- `pl.col("value").peak_min().over("partition")` (cfg_op=MIN)

### `lag`

Writes into each row its column's value `n` rows earlier in the partition, or the change since then. Polars leaves each partition's first `n` rows null, so the shapes run on the stage when the query drops those rows.

| Field     | Value           |
| --------- | --------------- |
| Kind      | `map`           |
| Cores     | `partition-lag` |
| Arguments | `n`             |

- `pl.col("value").diff(n).over("partition")` (cfg_op=DIFF), null on the first `n` rows
- `pl.col("value").shift(n).over("partition")` (cfg_op=SHIFT), null on the first `n` rows
