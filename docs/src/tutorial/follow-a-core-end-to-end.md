# Tutorial: follow a core end to end

In this tutorial we will take one core from this package, `partition-scan`,
and follow it from its registry entry to the simulation that proves its
hardware agrees with its golden. Along the way we will run the golden on a
few rows, check it against the polars expression a tile answers with it, and
find the SystemVerilog and the cocotb bench.

`partition-scan` writes a running function of one field into another field of
every row: a difference from the previous row, a cumulative sum, a session
number and so on, restarting at each new partition key.

You need `dau-timeseries` installed. The last step needs a clone of the
repository with the develop extras, and `verilator` on `PATH`.

## Step 1: select the group and look the core up

This package's cores are not in dau-core's registry until something selects
the `dau-timeseries` config group. Select it, then ask the registry for the
core:

```python
from dau_core.config import load_config
from dau_core.registry import core, core_group

load_config(["+dau-timeseries=cores"], overwrite=True)

scan = core("partition-scan")
print(core_group("partition-scan"))
print(scan.module)
print(scan.source_package)
```

You should see:

```
dau-timeseries
dau_partition_scan
dau_timeseries.hdl
```

The core is registered by the `dau-timeseries` group, its SystemVerilog
module is `dau_partition_scan`, and its source is read from this package.

## Step 2: run its golden

The `golden` field gives the function that defines what the core computes:

```python
print(scan.golden)
```

```
dau_timeseries.temporal:partition_scan_rows
```

The core works on quad rows: four int32 fields, field 0 the partition key.
Build five rows in two partitions, and ask for the difference of field 1 from
the previous row, written into field 3, with `-1` on each partition's first
row:

```python
from dau_timeseries.temporal import ScanOp, partition_scan_rows

rows = [(1, 10, 0, 0), (1, 14, 0, 0), (1, 9, 0, 0), (2, 5, 0, 0), (2, 8, 0, 0)]
out = partition_scan_rows(rows, cfg_src_field=1, cfg_dst_field=3, cfg_op=ScanOp.DIFF, cfg_threshold=0, cfg_fill=-1)
for row in out:
    print(row)
```

```
(1, 10, 0, -1)
(1, 14, 0, 4)
(1, 9, 0, -5)
(2, 5, 0, -1)
(2, 8, 0, 3)
```

Notice that every row came out, with only field 3 changed, and that the scan
started again at key `2`. The keyword arguments are the core's config ports,
by name.

## Step 3: find the polars shape it answers

A tile is what a polars user sees: an expression, and the cores that compute
it. Ask for the `difference` tile, which runs on this core:

```python
from dau_core.registry import tile

for shape in tile("difference").expressions:
    print(shape.config["cfg_op"], shape.expression)
```

```
DIFF pl.col("value").diff().over("partition").fill_null(pl.col("fill"))
SHIFT pl.col("value").shift(1).over("partition").fill_null(pl.col("fill"))
INCREASE pl.when(pl.col("value").diff() < 0).then(pl.col("value")).otherwise(pl.col("value").diff()).over("partition").fill_null(pl.col("fill"))
```

Each shape selects an operation of the core's `cfg_op` port. Run the first one
in polars over the same rows, with `-1` as the fill:

```python
import polars as pl

frame = pl.DataFrame(rows, schema=["partition", "value", "time", "out"], orient="row")
print(frame.select(pl.col("value").diff().over("partition").fill_null(-1))["value"].to_list())
print([row[3] for row in out])
```

```
[-1, 4, -5, -1, 3]
[-1, 4, -5, -1, 3]
```

Polars and the golden agree.

## Step 4: see what it refuses

The fields hold the user's columns, so a result that does not fit int32 is
refused instead of wrapped. Ask for a difference that is too large:

```python
try:
    partition_scan_rows([(1, -(2**31), 0, 0), (1, 1, 0, 0)], cfg_src_field=1, cfg_dst_field=3, cfg_op=ScanOp.DIFF, cfg_threshold=0, cfg_fill=0)
except ValueError as error:
    print(error)
```

```
a diff result 2147483649 does not fit the int32 field; the core reports RANGE
```

The golden raises where the hardware closes the batch out with a range error.

## Step 5: find the HDL

The registry resolves the sources the core needs, in compile order:

```python
from dau_core.registry import sources_for

for path in sources_for("partition-scan"):
    print(path.name)
```

```
dau_partition_scan.sv
```

Open that file in `dau_timeseries/hdl/` and read its header comment. It
lists the same nine operations you saw in `ScanOp`, with the same fill rule
for a partition's first row.

## Step 6: run the bench

The `bench` field names the cocotb bench that drives the HDL and compares
every row it emits with `partition_scan_rows`:

```python
print(scan.bench)
```

```
dau_timeseries.tests.dau_partition_scan_tb
```

From a clone of the repository, run it:

```bash
python -m pytest dau_timeseries/tests/test_benches.py -q -k partition_scan
```

Verilator compiles the core, and after a few seconds pytest reports one test
passed. If it reports one skipped instead, Verilator is not on `PATH`.

## What you have done

You followed one core through each place it is defined:

| Fact                                   | Where it is                                       |
| -------------------------------------- | ------------------------------------------------- |
| That it exists, and its ports' meaning | `dau_timeseries/config/dau-timeseries/cores.yaml` |
| What it computes                       | `dau_timeseries.temporal.partition_scan_rows`     |
| Which polars shapes it answers         | the tiles in the same yaml file                   |
| How it computes it                     | `dau_timeseries/hdl/dau_partition_scan.sv`        |
| That the hardware agrees               | `dau_timeseries/tests/dau_partition_scan_tb.py`   |

Adding a core means writing each of these. That is the subject of
[how to add a core](../how-to/add-a-core.md).
