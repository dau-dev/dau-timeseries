"""This package's cores and tiles compose into dau-core's registry as the
``dau-timeseries`` group, once."""

from __future__ import annotations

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
    "partition-scan",
    "partition-skip",
)
# cores with no synthesis point yet: they price no design until measured, and
# this set only shrinks
UNMEASURED = frozenset({"rolling-window", "partition-scan", "partition-skip"})
TILES = ("asof-join", "time-bars", "rolling", "realized-variance")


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
        if name in UNMEASURED:
            assert cores[name].resources is None and cores[name].measured_from is None, name
        else:
            assert cores[name].measured_from == cores[name].hdl_closure_digest(cores.get), name


def test_the_tiles_compose_and_name_cores_the_registry_resolves() -> None:
    from dau_core.registry import contributed_tiles, core

    tiles = contributed_tiles()
    assert set(TILES) <= set(tiles)
    for name in TILES:
        for used in tiles[name].cores:
            core(used.core)
    # the bar tile chains this package's bucket key into dau-core's generic aggregator
    assert [used.core for used in tiles["time-bars"].cores] == ["time-bucket-key", "grouped-field-aggregation"]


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
