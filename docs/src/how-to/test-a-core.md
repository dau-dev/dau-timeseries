# How to test a core in simulation

This guide shows you how to check that a core in this package does what its
golden says, from the golden's own tests to the cocotb bench on Verilator.

The benches run through [dau-sim](https://github.com/dau-dev/dau-sim), which
the develop extras install along with cocotb:

```bash
pip install -e ".[develop]"
```

dau-sim finds a `verilator` or a `verilator-cli` executable on `PATH`. When
neither is there, the bench tests skip instead of failing.

## Run the golden tests

These need no simulator and run in seconds:

```bash
python -m pytest dau_timeseries/tests/test_temporal.py dau_timeseries/tests/test_row_stages.py -q
```

`test_temporal.py` tests the goldens' properties, and `test_row_stages.py`
compares the row-stage goldens with polars on generated rows.

## Run one core's bench

Each core has a runner in `dau_timeseries/tests/test_benches.py`, named
after the core with underscores. Select it with `-k`:

```bash
python -m pytest dau_timeseries/tests/test_benches.py -q -k rolling_window
```

A runner looks the core up in the registry, compiles its `source_path()` with
Verilator, and runs the cocotb module named by its `bench` field. A runner
parametrized over a module parameter runs once per value, so `rolling_window`
runs at windows 2, 4 and 16.

To see why a test skipped, add `-rs`:

```bash
python -m pytest dau_timeseries/tests/test_benches.py -q -rs -k partition_skip
```

## Run every bench

```bash
python -m pytest dau_timeseries/tests/test_benches.py -v -rs
```

This is the command CI runs after installing Verilator. It includes
`test_bucket_agg_chain`, which simulates `time-bucket-key` feeding dau-core's
`grouped-field-aggregation`, the chain behind the `time-bars` tile.

## Run the registry checks

`dau_timeseries/tests/test_registry.py` checks the group as a whole: every
core composes under `dau-timeseries` with its source, golden and bench in
this package, every tile's ports and operators are ones its core declares,
measured resource points match the HDL they were measured from, and a second
declaration of a core is refused:

```bash
python -m pytest dau_timeseries/tests/test_registry.py -q
```

## Run the whole suite

```bash
python -m pytest dau_timeseries/tests -q
```

The test session selects the `dau-timeseries` group once, in
`dau_timeseries/tests/conftest.py`, so the tests can look up this package's
cores by name.
