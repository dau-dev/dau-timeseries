"""This package's cores and tiles compose into dau-core's registry as the
``dau-timeseries`` group, once."""

from __future__ import annotations

import re
from importlib.util import find_spec
from pathlib import Path

import pytest
from ccflow import ModelRegistry
from omegaconf import OmegaConf

from dau_timeseries import temporal
from dau_timeseries.config import CONFIG_DIR

CORES = (
    "asof-backward",
    "time-bucket-key",
    "rolling-moments",
    "rolling-extremum",
    "grid-sampled-variance",
    "rolling-window",
    "rolling-time-window",
    "partition-scan",
    "partition-skip",
    "local-peak",
    "partition-lag",
)
# cores with no synthesis point yet: they price no design until measured, and
# this set only shrinks
UNMEASURED = frozenset({"local-peak", "partition-lag"})
TILES = (
    "asof-join",
    "time-bars",
    "rolling",
    "realized-variance",
    "rolling-row",
    "cumulative",
    "difference",
    "sessions",
    "skip-first",
    "rolling-by-time",
    "runs",
    "skip-repeats",
    "peaks",
    "lag",
)


def test_the_cores_compose_under_this_packages_group() -> None:
    from dau_core.registry import core_group, loaded_cores

    cores = loaded_cores()
    for name in CORES:
        definition = cores[name]
        assert core_group(name) == "dau-timeseries"
        assert definition.source_package == "dau_timeseries.hdl"
        assert definition.source_path().is_file()
        golden = definition.golden_callable()
        assert golden is getattr(temporal, golden.__name__)
        assert definition.bench is not None and find_spec(definition.bench) is not None
    # contributed, not a replacement: dau-core's own palette is still there
    assert any(definition.source_package == "dau_core.hdl" for definition in cores.values())


def test_the_measured_envelopes_name_the_hdl_they_describe() -> None:
    from dau_core.registry import loaded_cores

    cores = loaded_cores()
    for name in CORES:
        expected = None if name in UNMEASURED else cores[name].hdl_closure_digest(cores.get)
        assert cores[name].measured_from == expected, name
        assert (cores[name].resources is None) == (name in UNMEASURED), name


def test_the_tiles_compose_and_name_cores_the_registry_resolves() -> None:
    from dau_core.registry import contributed_tiles, core

    tiles = contributed_tiles()
    assert set(TILES) <= set(tiles)
    for name in TILES:
        for used in tiles[name].cores:
            core(used.core)
    # the bar tile chains this package's bucket key into dau-core's generic aggregator
    assert [used.core for used in tiles["time-bars"].cores] == ["time-bucket-key", "grouped-field-aggregation"]


def _input_ports(name: str) -> set[str]:
    from dau_core.registry import core

    return set(re.findall(r"input\s+wire\s+logic\s*(?:\[[^\]]*\])?\s*(\w+)", core(name).source_path().read_text()))


@pytest.mark.parametrize("name", TILES)
def test_the_tiles_set_ports_parameters_and_operators_their_cores_declare(name: str) -> None:
    """Every config port a tile wires or fixes is an input of the core's
    HDL, every parameter it sets is declared, and every operator it names is
    one of the port's operators."""
    from dau_core.registry import contributed_tiles, core

    declared = contributed_tiles()[name]
    for used in declared.cores:
        definition = core(used.core)
        ports = {port for expression in declared.expressions for port in declared.config_for(expression)[used.label]} | set(used.wired_ports())
        assert ports <= _input_ports(used.core), sorted(ports - _input_ports(used.core))
        assert set(used.parameters()) <= set(definition.parameters)
        for expression in declared.expressions:
            for port, value in declared.config_for(expression)[used.label].items():
                operator = definition.config_operator(port)
                if isinstance(value, str):
                    assert operator is not None and value in operator.__members__, (port, value)
                else:
                    assert operator is None, (port, value)


@pytest.mark.parametrize("window", [2, 4, 8])
def test_a_shape_is_null_on_the_rows_it_says(window: int) -> None:
    """``null_prefix`` against polars: over partitions shorter and longer
    than the window (the value of the tile's argument), every shape of a
    tile that declares one is null on that many of each partition's first
    rows and nowhere else."""
    import polars as pl
    from dau_core.registry import contributed_tiles

    frame = pl.DataFrame({"partition": [0] * 3 + [1] * 20 + [2] * 9, "value": range(32)})
    row = pl.int_range(pl.len()).over("partition")
    tiles = contributed_tiles()
    declaring = [tiles[name] for name in TILES if any(shape.null_prefix for shape in tiles[name].expressions)]
    assert [tile.name for tile in declaring] == ["rolling-row", "lag"]
    for declared in declaring:
        arguments = dict.fromkeys(declared.arguments, window)
        for shape in declared.expressions:
            nulls = frame.select(shape.evaluate(**arguments).is_null().alias("null"), (row < shape.null_rows(**arguments)).alias("said"))
            assert nulls["null"].to_list() == nulls["said"].to_list(), shape.text


def test_a_second_declaration_of_a_core_is_refused() -> None:
    from dau_core.registry import DuplicateCoreError, core, loaded_cores

    root = ModelRegistry.root()
    root.load_config(OmegaConf.create({"timeseries-again": OmegaConf.load(CONFIG_DIR / "dau-timeseries" / "cores.yaml")}))
    try:
        with pytest.raises(DuplicateCoreError, match="declared by more than one composed group"):
            loaded_cores()
        with pytest.raises(DuplicateCoreError, match="declared by more than one composed group"):
            core("asof-backward")
    finally:
        root.remove("timeseries-again")


def test_the_group_is_found_on_a_plain_hydra_searchpath() -> None:
    from dau_core.config import compose_config

    assert "dau-timeseries" not in compose_config().cfg
    composed = compose_config(["+dau-timeseries=cores", "hydra.searchpath=[pkg://dau_timeseries.config]"]).cfg
    assert set(CORES) | set(TILES) == set(composed["dau-timeseries"])


def test_composing_twice_keeps_one_declaration() -> None:
    from dau_core.config import load_config
    from dau_core.registry import loaded_cores

    load_config(["+dau-timeseries=cores"])
    assert sum(name in CORES for name in loaded_cores()) == len(CORES)


def test_the_copied_header_is_dau_cores() -> None:
    """time-bucket-key and rolling-moments include dau-core's types.svh, which
    an include resolves only beside the includer, so this package carries a
    copy. The copy must stay byte-identical to the installed dau-core's."""
    from dau_core.hdl import DAU_HDL_INCLUDE_DIR

    from dau_timeseries import hdl

    copy = Path(hdl.__file__).parent / "types.svh"
    assert copy.read_bytes() == (DAU_HDL_INCLUDE_DIR / "types.svh").read_bytes()
