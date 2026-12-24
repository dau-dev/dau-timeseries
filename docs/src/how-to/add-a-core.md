# How to add a core

This guide adds a new core to the `dau-timeseries` group: a golden, the
SystemVerilog, a cocotb bench and a registry entry, and optionally a tile
that puts the core behind a polars expression. It follows the order dau-core
uses, because each step is the test for the next one. dau-core's
[guide to adding an operator core](https://github.com/dau-dev/dau-core/blob/main/docs/src/how-to/add-an-operator-core.md)
covers the conventions shared by every core (stream ports, close-out,
naming). This page covers where each piece goes in this repository.

You need a clone with the develop extras installed and `verilator` on `PATH`.

## 1. Write the golden

Add a pure function to `dau_timeseries/temporal.py` that computes what the
core computes, over the integers the hardware sees. Name its keyword
arguments after the core's config ports and module parameters
(`cfg_src_field`, `WINDOW`), as `rolling_window_rows` does, so a bench can
pass the same mapping to the golden and to the DUT.

- If a config port selects an operation, add an `IntEnum` whose values are
  the port's encoding (`RollingOp`, `ScanOp`).
- If the core reports errors, give their `status_error_code` values in an
  `IntEnum`. A row stage reuses `RowStageErrorCode`.
- Raise `ValueError` where the core reports a range error. Never wrap.

## 2. Test the golden

Add property tests to `dau_timeseries/tests/test_temporal.py`. If the core
answers a polars expression, also prove the golden equal to polars on
generated rows, the way `test_row_stages.py` does for the row stages:

```bash
python -m pytest dau_timeseries/tests/test_temporal.py dau_timeseries/tests/test_row_stages.py -q
```

If the package's NumPy and polars forms gain a matching function (in
`rolling.py`, `scans.py` and the others), add it to the module's `__all__`
and test it against the golden in `test_temporal_agreement.py` or the
module's own test file.

## 3. Write the HDL

Put `dau_<name>.sv` in `dau_timeseries/hdl/`. Mirror the golden's operation
and error codes as localparams, and guard each module parameter's bounds
with an elaboration-time `$error`.

If the core includes dau-core's `types.svh`, include it by name. An include
resolves beside the file that includes it, so this package keeps a copy at
`dau_timeseries/hdl/types.svh`, and `test_the_copied_header_is_dau_cores`
fails when that copy differs from the installed dau-core's.

Lint it before simulating. The `-I` finds the header copy:

```bash
verilator --lint-only -Wall --timing -Idau_timeseries/hdl dau_timeseries/hdl/dau_<name>.sv
```

## 4. Write the bench

Add `dau_timeseries/tests/dau_<name>_tb.py`. It drives the HDL and compares
its output with the golden's over the same inputs, using no hand-written
expected values. A row stage can use the helpers in `row_stage_tb.py`
(`start`, `run`, `drive_config`, `expect_error`). To check the declared
ingest rate, call dau-core's rate probe, which reads the rate from the
registry. A bench that does so selects the group at import:

```python
from dau_core.config import load_config

load_config(["+dau-timeseries=cores"])
```

Then add a runner to `dau_timeseries/tests/test_benches.py`, one per
parameter value worth covering:

<!-- excerpt -->

```python
@pytest.mark.parametrize("window", [2, 4, 16])
def test_rolling_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: int) -> None:
    monkeypatch.setenv("DAU_ROLLING_WINDOW", str(window))
    _core(tmp_path, "rolling-window", {"WINDOW": window})
```

The parameter reaches Verilator through the last argument and the bench
through the environment variable. Set both, or the bench will drive the
default shape against a differently elaborated DUT.

## 5. Add the registry entry

Append a `CoreDefinition` to `dau_timeseries/config/dau-timeseries/cores.yaml`:

```yaml
<name>:
  _target_: dau_core.cores.CoreDefinition
  name: <name>
  kind: operator
  module: dau_<name>
  source: dau_<name>.sv
  source_package: dau_timeseries.hdl
  description: What the core does, its record layout and its errors.
  golden: dau_timeseries.temporal:<golden>
  bench: dau_timeseries.tests.dau_<name>_tb
  contract_kind: row-stream
  record_words: 2
  ingest:
    rows: 1
    per_cycles: 2
  success_close_out: false
```

`source_package` must be `dau_timeseries.hdl`, or the registry looks for the
source in dau-core. Add `config_operators` for a port that takes an `IntEnum`,
and `parameters` mirroring the HDL's guards. The
[`CoreDefinition` reference](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/core-definition.md)
lists every field.

Add the name to `CORES` in `dau_timeseries/tests/test_registry.py`, and to
`UNMEASURED` until the core has resource points. Check that it composes:

```bash
python -c "from dau_core.config import load_config; load_config(['+dau-timeseries=cores']); from dau_core.registry import core; print(core('<name>').module)"
```

## 6. Add a tile

If a polars expression maps to the new core, declare a `TileDefinition` in the
same yaml file, after the cores. Give its polars shapes, the core chain, and
which config port each placeholder sets. dau-core's
[tile catalog reference](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/tile-catalog.md)
describes each field. The `cumulative` tile is a short example:

```yaml
cumulative:
  _target_: dau_core.tiles.TileDefinition
  name: cumulative
  kind: map
  description: Writes into each row the running sum, count, maximum or minimum of a column over its partition's rows so
    far, for a table staged grouped by partition in order.
  expressions:
    - expression: pl.col("value").cum_sum().over("partition")
      config: {cfg_op: CUM_SUM}
  cores:
    - core: partition-scan
      inputs: {value: cfg_src_field, partition: {source: row-key}}
      output: {name: running, ports: [cfg_dst_field]}
      config: {cfg_threshold: 0, cfg_fill: 0}
```

Add the tile's name to `TILES` in `test_registry.py`. The parametrized
`test_the_tiles_set_ports_parameters_and_operators_their_cores_declare` then
checks that every port the tile sets is an input of the HDL and every
operator it names is a member of the port's `IntEnum`.

## 7. Run the suite

```bash
make lint
python -m pytest dau_timeseries/tests -q
```

Resource points come from dau-build's `synthesize-cores` task on a host with
Vivado, as described in dau-core's
[guide to measuring a resource envelope](https://github.com/dau-dev/dau-core/blob/main/docs/src/how-to/measure-a-resource-envelope.md).
When they are added, remove the core from `UNMEASURED`, and
`test_the_measured_envelopes_name_the_hdl_they_describe` checks that
`measured_from` matches the HDL.
